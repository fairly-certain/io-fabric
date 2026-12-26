//! Event-driven local audio topology watcher and pure `pactl subscribe` line parser.

/// Notification emitted by an event-driven local audio topology watcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioWatchEvent {
    /// One or more relevant audio topology events occurred (debounced).
    TopologyChanged,
    /// One or more `source-output` events occurred (debounced).
    SourceOutputChanged,
    /// Periodic fallback timer elapsed.
    FallbackTick,
}

fn matches_pactl_event(line: &str, objects: &[&str]) -> bool {
    let line = line.trim();
    let Some(rest) = line.strip_prefix("Event '") else {
        return false;
    };
    let Some((action, after_action)) = rest.split_once("' on ") else {
        return false;
    };
    if !matches!(action, "new" | "remove" | "change") {
        return false;
    }

    let mut tail = after_action.split_whitespace();
    let Some(object) = tail.next() else {
        return false;
    };
    if !objects.contains(&object) {
        return false;
    }

    match (tail.next(), tail.next()) {
        (None, None) => true,
        (Some(id_tok), None) => id_tok
            .strip_prefix('#')
            .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())),
        _ => false,
    }
}

/// Return `true` when a `pactl subscribe` line describes an audio topology change.
///
/// Matches whole tokens of `Event '<action>' on <object> #<id>` (or without `#<id>`),
/// accepting only `<action>` in `{new, remove, change}` and `<object>` in
/// `{sink, source, card, server}`.
pub fn is_audio_topology_event(line: &str) -> bool {
    matches_pactl_event(line, &["sink", "source", "card", "server"])
}

/// Return `true` when a `pactl subscribe` line describes a `source-output` change
/// (used to trigger immediate busy-call detection probes on Linux).
pub fn is_source_output_event(line: &str) -> bool {
    matches_pactl_event(line, &["source-output"])
}

#[cfg(target_os = "linux")]
pub use linux::{DEFAULT_DEBOUNCE, DEFAULT_FALLBACK_INTERVAL, LinuxAudioWatcher};

#[cfg(target_os = "linux")]
mod linux {
    use super::{AudioWatchEvent, is_audio_topology_event, is_source_output_event};
    use std::process::Stdio;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader};
    use tokio::process::{Child, ChildStdout, Command};
    use tokio::sync::mpsc::error::TrySendError;
    use tokio::sync::{Notify, mpsc, oneshot};
    use tokio::task::JoinHandle;
    use tokio::time::{Instant, MissedTickBehavior};

    /// Default debounce window for coalescing bursts of `pactl subscribe` events.
    pub const DEFAULT_DEBOUNCE: Duration = Duration::from_millis(250);
    /// Default periodic fallback interval for Linux audio topology discovery.
    pub const DEFAULT_FALLBACK_INTERVAL: Duration = Duration::from_secs(60);
    const MAX_SUBSCRIBE_LINE_BYTES: usize = 4096;
    const EVENT_CHANNEL_CAPACITY: usize = 16;

    /// Event-driven Linux audio topology watcher backed by `pactl subscribe`.
    ///
    /// Coalesces bursts of `sink`, `source`, `card`, and `server` events using a debounce
    /// window and always emits a periodic [`AudioWatchEvent::FallbackTick`].
    pub struct LinuxAudioWatcher {
        rx: mpsc::Receiver<AudioWatchEvent>,
        shutdown_tx: Option<oneshot::Sender<()>>,
        task: Option<JoinHandle<()>>,
    }

    impl std::fmt::Debug for LinuxAudioWatcher {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("LinuxAudioWatcher")
                .field("running", &self.task.is_some())
                .finish_non_exhaustive()
        }
    }

    impl LinuxAudioWatcher {
        /// Spawn a watcher using [`DEFAULT_DEBOUNCE`] (250 ms) and [`DEFAULT_FALLBACK_INTERVAL`] (60 s).
        pub fn spawn_default() -> Self {
            Self::spawn_with_call_notify(DEFAULT_DEBOUNCE, DEFAULT_FALLBACK_INTERVAL, None)
        }

        /// Spawn a watcher using default timings that delivers debounced `source-output`
        /// notifications directly to `call_notify` without waiting behind topology discovery.
        pub fn spawn_default_with_call_notify(call_notify: Option<Arc<Notify>>) -> Self {
            Self::spawn_with_call_notify(DEFAULT_DEBOUNCE, DEFAULT_FALLBACK_INTERVAL, call_notify)
        }

        /// Spawn a watcher with explicit debounce and periodic fallback intervals.
        pub fn spawn(debounce: Duration, fallback_interval: Duration) -> Self {
            Self::spawn_with_call_notify(debounce, fallback_interval, None)
        }

        /// Spawn a watcher with explicit intervals and an optional direct `source-output` notifier.
        pub fn spawn_with_call_notify(
            debounce: Duration,
            fallback_interval: Duration,
            call_notify: Option<Arc<Notify>>,
        ) -> Self {
            let (tx, rx) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
            let (shutdown_tx, shutdown_rx) = oneshot::channel();
            let safe_fallback = fallback_interval.max(Duration::from_millis(1));
            let task = tokio::spawn(run_watcher_loop(
                tx,
                shutdown_rx,
                debounce,
                safe_fallback,
                call_notify,
            ));
            Self {
                rx,
                shutdown_tx: Some(shutdown_tx),
                task: Some(task),
            }
        }

        /// Wait for the next debounced topology event or fallback tick.
        pub async fn recv(&mut self) -> Option<AudioWatchEvent> {
            self.rx.recv().await
        }

        /// Stop the watcher and wait for the `pactl subscribe` child process to be reaped.
        pub async fn shutdown(mut self) {
            if let Some(tx) = self.shutdown_tx.take() {
                let _ = tx.send(());
            }
            if let Some(mut task) = self.task.take()
                && tokio::time::timeout(Duration::from_secs(2), &mut task)
                    .await
                    .is_err()
            {
                task.abort();
            }
        }
    }

    impl Drop for LinuxAudioWatcher {
        fn drop(&mut self) {
            drop(self.shutdown_tx.take());
            if let Some(task) = self.task.take() {
                task.abort();
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum ReadLineOutcome {
        Line,
        Truncated,
        Eof,
    }

    /// Read a single `\n`-delimited line into `buf` with a hard byte cap.
    ///
    /// Cancellation-safe when `buf` and `truncated` are owned by the caller across polls.
    pub(super) async fn read_bounded_line<R: AsyncBufRead + Unpin>(
        reader: &mut R,
        buf: &mut Vec<u8>,
        truncated: &mut bool,
        max_bytes: usize,
    ) -> std::io::Result<ReadLineOutcome> {
        loop {
            let available = reader.fill_buf().await?;
            if available.is_empty() {
                return Ok(if buf.is_empty() && !*truncated {
                    ReadLineOutcome::Eof
                } else if *truncated {
                    *truncated = false;
                    ReadLineOutcome::Truncated
                } else {
                    ReadLineOutcome::Line
                });
            }
            if let Some(pos) = available.iter().position(|&b| b == b'\n') {
                let consume_len = pos + 1;
                if !*truncated {
                    if buf.len() + pos <= max_bytes {
                        buf.extend_from_slice(&available[..pos]);
                    } else {
                        *truncated = true;
                        buf.clear();
                    }
                }
                reader.consume(consume_len);
                return if *truncated {
                    *truncated = false;
                    Ok(ReadLineOutcome::Truncated)
                } else {
                    Ok(ReadLineOutcome::Line)
                };
            }
            let len = available.len();
            if !*truncated {
                if buf.len() + len <= max_bytes {
                    buf.extend_from_slice(available);
                } else {
                    *truncated = true;
                    buf.clear();
                }
            }
            reader.consume(len);
        }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "home(watcher): long-lived pactl subscribe child with kill_on_drop and bounded line reader"
    )]
    fn spawn_pactl_subscribe() -> std::io::Result<(Child, ChildStdout)> {
        let mut child = Command::new("pactl")
            .arg("subscribe")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| std::io::Error::other("pactl subscribe stdout pipe unavailable"))?;
        Ok((child, stdout))
    }

    async fn reap_child(child: &mut Option<Child>) {
        if let Some(mut proc) = child.take() {
            let _ = proc.start_kill();
            let _ = proc.wait().await;
        }
    }

    async fn sleep_until_opt(deadline: Option<Instant>) {
        if let Some(d) = deadline {
            tokio::time::sleep_until(d).await;
        }
    }

    async fn read_from_opt(
        reader: &mut Option<BufReader<ChildStdout>>,
        buf: &mut Vec<u8>,
        truncated: &mut bool,
    ) -> std::io::Result<ReadLineOutcome> {
        match reader.as_mut() {
            Some(r) => read_bounded_line(r, buf, truncated, MAX_SUBSCRIBE_LINE_BYTES).await,
            None => std::future::pending().await,
        }
    }

    fn emit_event(tx: &mpsc::Sender<AudioWatchEvent>, event: AudioWatchEvent) -> bool {
        !matches!(tx.try_send(event), Err(TrySendError::Closed(_)))
    }

    async fn run_watcher_loop(
        tx: mpsc::Sender<AudioWatchEvent>,
        mut shutdown_rx: oneshot::Receiver<()>,
        debounce: Duration,
        fallback_interval: Duration,
        call_notify: Option<Arc<Notify>>,
    ) {
        let mut fallback = tokio::time::interval(fallback_interval);
        fallback.set_missed_tick_behavior(MissedTickBehavior::Delay);
        fallback.tick().await;

        let mut child: Option<Child> = None;
        let mut reader: Option<BufReader<ChildStdout>> = None;
        let mut retry_at: Option<Instant> = None;
        let mut topology_debounce_deadline: Option<Instant> = None;
        let mut source_output_debounce_deadline: Option<Instant> = None;
        let mut line_buf = Vec::with_capacity(256);
        let mut line_truncated = false;

        loop {
            if reader.is_none() && retry_at.is_none_or(|deadline| Instant::now() >= deadline) {
                match spawn_pactl_subscribe() {
                    Ok((c, stdout)) => {
                        child = Some(c);
                        reader = Some(BufReader::new(stdout));
                        retry_at = None;
                        line_buf.clear();
                        line_truncated = false;
                    }
                    Err(_) => {
                        retry_at = Some(Instant::now() + fallback_interval);
                    }
                }
            }

            tokio::select! {
                _ = &mut shutdown_rx => {
                    reap_child(&mut child).await;
                    break;
                }
                _ = fallback.tick() => {
                    if !emit_event(&tx, AudioWatchEvent::FallbackTick) {
                        reap_child(&mut child).await;
                        break;
                    }
                }
                () = sleep_until_opt(topology_debounce_deadline), if topology_debounce_deadline.is_some() => {
                    topology_debounce_deadline = None;
                    if !emit_event(&tx, AudioWatchEvent::TopologyChanged) {
                        reap_child(&mut child).await;
                        break;
                    }
                }
                () = sleep_until_opt(source_output_debounce_deadline), if source_output_debounce_deadline.is_some() => {
                    source_output_debounce_deadline = None;
                    if let Some(notify) = &call_notify {
                        notify.notify_one();
                    } else if !emit_event(&tx, AudioWatchEvent::SourceOutputChanged) {
                        reap_child(&mut child).await;
                        break;
                    }
                }
                () = sleep_until_opt(retry_at), if reader.is_none() && retry_at.is_some() => {
                    retry_at = None;
                }
                line_res = read_from_opt(&mut reader, &mut line_buf, &mut line_truncated), if reader.is_some() => {
                    match line_res {
                        Ok(ReadLineOutcome::Line) => {
                            if let Ok(line) = std::str::from_utf8(&line_buf) {
                                if is_audio_topology_event(line) {
                                    topology_debounce_deadline
                                        .get_or_insert_with(|| Instant::now() + debounce);
                                } else if is_source_output_event(line) {
                                    source_output_debounce_deadline
                                        .get_or_insert_with(|| Instant::now() + debounce);
                                }
                            }
                            line_buf.clear();
                        }
                        Ok(ReadLineOutcome::Truncated) => {
                            line_buf.clear();
                        }
                        Ok(ReadLineOutcome::Eof) | Err(_) => {
                            reader = None;
                            line_buf.clear();
                            line_truncated = false;
                            reap_child(&mut child).await;
                            retry_at = Some(Instant::now() + fallback_interval);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_relevant_pactl_topology_events() {
        assert!(is_audio_topology_event("Event 'new' on sink #42"));
        assert!(is_audio_topology_event("Event 'remove' on source #7"));
        assert!(is_audio_topology_event("Event 'change' on card #1"));
        assert!(is_audio_topology_event("Event 'change' on server"));
        assert!(is_audio_topology_event("Event 'new' on server #0\r\n"));
        assert!(is_audio_topology_event("  Event 'remove' on sink #100  "));
    }

    #[test]
    fn accepts_relevant_pactl_source_output_events() {
        assert!(is_source_output_event("Event 'new' on source-output #12"));
        assert!(is_source_output_event(
            "Event 'remove' on source-output #44"
        ));
        assert!(is_source_output_event(
            "Event 'change' on source-output #99"
        ));
        assert!(is_source_output_event("Event 'new' on source-output"));
        assert!(!is_source_output_event("Event 'new' on sink #1"));
        assert!(!is_source_output_event("Event 'new' on source #1"));
        assert!(!is_source_output_event(
            "Event 'unknown' on source-output #1"
        ));
        assert!(!is_source_output_event("Event 'new' on source-output #abc"));
        assert!(!is_source_output_event(
            "Event 'new' on source-output #1 extra"
        ));
    }

    #[test]
    fn rejects_unrelated_and_malformed_pactl_lines() {
        assert!(!is_audio_topology_event("Event 'new' on sink-input #12"));
        assert!(!is_audio_topology_event(
            "Event 'change' on source-output #99"
        ));
        assert!(!is_audio_topology_event("Event 'new' on client #10"));
        assert!(!is_audio_topology_event("Event 'remove' on module #5"));
        assert!(!is_audio_topology_event("Event 'new' on sample-cache #2"));
        assert!(!is_audio_topology_event("Event 'unknown' on sink #1"));
        assert!(!is_audio_topology_event("Event 'new' on sink #abc"));
        assert!(!is_audio_topology_event("Event 'new' on sink #"));
        assert!(!is_audio_topology_event("Event 'new' on sink #1 extra"));
        assert!(!is_audio_topology_event("Event 'new' on"));
        assert!(!is_audio_topology_event(""));
        assert!(!is_audio_topology_event("not an event line"));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn read_bounded_line_caps_oversized_lines() {
        use std::io::Cursor;
        use tokio::io::BufReader;

        let input = b"Event 'new' on sink #1\nxxxxxxxxxxxxxxxx\nEvent 'remove' on source #2";
        let mut reader = BufReader::new(Cursor::new(&input[..]));
        let mut buf = Vec::new();
        let mut truncated = false;

        let r1 = linux::read_bounded_line(&mut reader, &mut buf, &mut truncated, 32)
            .await
            .unwrap();
        assert_eq!(r1, linux::ReadLineOutcome::Line);
        assert_eq!(std::str::from_utf8(&buf).unwrap(), "Event 'new' on sink #1");
        buf.clear();

        let r2 = linux::read_bounded_line(&mut reader, &mut buf, &mut truncated, 8)
            .await
            .unwrap();
        assert_eq!(r2, linux::ReadLineOutcome::Truncated);
        assert_eq!(buf, Vec::<u8>::new());

        let r3 = linux::read_bounded_line(&mut reader, &mut buf, &mut truncated, 32)
            .await
            .unwrap();
        assert_eq!(r3, linux::ReadLineOutcome::Line);
        assert_eq!(
            std::str::from_utf8(&buf).unwrap(),
            "Event 'remove' on source #2"
        );
        buf.clear();

        let r4 = linux::read_bounded_line(&mut reader, &mut buf, &mut truncated, 32)
            .await
            .unwrap();
        assert_eq!(r4, linux::ReadLineOutcome::Eof);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn linux_watcher_emits_fallback_and_shuts_down_cleanly() {
        use std::time::Duration;

        let mut watcher =
            LinuxAudioWatcher::spawn(Duration::from_millis(50), Duration::from_millis(120));

        let saw_fallback = tokio::time::timeout(Duration::from_secs(2), async {
            while let Some(ev) = watcher.recv().await {
                if ev == AudioWatchEvent::FallbackTick {
                    return true;
                }
            }
            false
        })
        .await
        .expect("timed out waiting for FallbackTick");
        assert!(saw_fallback);

        tokio::time::timeout(Duration::from_secs(2), watcher.shutdown())
            .await
            .expect("watcher shutdown timed out");
    }
}
