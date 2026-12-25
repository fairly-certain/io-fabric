//! Fail-closed POSIX persistence for auto-restoring peer links (`~/.config/io-fabric/links.json`).

use crate::identity::NodeFingerprint;
use crate::quic::TransportError;
use crate::store::{default_config_dir, verify_private_file, write_private_atomic};
use io_fabric_protocol::{PeerId, PeerLinkSpec};
use std::fs;
use std::path::{Path, PathBuf};

/// Persisted auto-restore peer link store (`links.json`, `0600`).
#[derive(Clone, Debug)]
pub struct LinkStore {
    path: PathBuf,
}

impl LinkStore {
    /// Create a link store targeting `<dir>/links.json`.
    #[must_use]
    pub fn in_dir(dir: &Path) -> Self {
        Self {
            path: dir.join("links.json"),
        }
    }

    /// Create a link store in the default user configuration directory.
    pub fn default_user() -> Result<Self, TransportError> {
        Ok(Self::in_dir(&default_config_dir()?))
    }

    /// Path to the persisted `links.json` file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load all persisted peer links (empty list if `links.json` does not exist yet).
    ///
    /// Fails closed if the file is a symlink, non-regular file, group/world-readable, or
    /// contains corrupt JSON (never silently wipes or overwrites existing data).
    pub fn load(&self) -> Result<Vec<PeerLinkSpec>, TransportError> {
        if let Err(err) = self.path.symlink_metadata() {
            if err.kind() == std::io::ErrorKind::NotFound {
                return Ok(Vec::new());
            }
            return Err(err.into());
        }
        verify_private_file(&self.path)?;
        let raw = fs::read_to_string(&self.path)?;
        serde_json::from_str(&raw).map_err(|err| {
            TransportError::Config(format!(
                "corrupt persisted peer links file {}: {err}",
                self.path.display()
            ))
        })
    }

    /// Insert or replace a persisted peer link by `peer_id` (validating and normalizing `pin`).
    pub fn upsert(&self, spec: PeerLinkSpec) -> Result<Vec<PeerLinkSpec>, TransportError> {
        let normalized_pin = match spec.pin {
            Some(pin) => Some(NodeFingerprint::from_hex(&pin)?.to_hex()),
            None => None,
        };
        let normalized = PeerLinkSpec {
            pin: normalized_pin,
            fec: spec.fec,
            adaptive: spec.adaptive,
            ..spec
        };
        let mut links = self.load()?;
        if let Some(existing) = links.iter_mut().find(|l| l.peer_id == normalized.peer_id) {
            *existing = normalized;
        } else {
            links.push(normalized);
        }
        let json = serde_json::to_vec_pretty(&links)?;
        write_private_atomic(&self.path, &json)?;
        Ok(links)
    }

    /// Remove a persisted peer link by `peer_id`.
    ///
    /// Returns `Ok(true)` if an entry was removed, or `Ok(false)` if no entry matched.
    pub fn remove(&self, peer_id: &PeerId) -> Result<bool, TransportError> {
        let mut links = self.load()?;
        let before = links.len();
        links.retain(|l| l.peer_id != *peer_id);
        if links.len() == before {
            return Ok(false);
        }
        let json = serde_json::to_vec_pretty(&links)?;
        write_private_atomic(&self.path, &json)?;
        Ok(true)
    }

    /// Update the persisted gain (in tenths of a dB) for an existing peer link.
    ///
    /// Returns `Ok(true)` if an entry was updated, or `Ok(false)` if no entry matched.
    pub fn update_gain(
        &self,
        peer_id: &PeerId,
        gain_tenths_db: i16,
    ) -> Result<bool, TransportError> {
        let mut links = self.load()?;
        let Some(existing) = links.iter_mut().find(|l| l.peer_id == *peer_id) else {
            return Ok(false);
        };
        existing.gain_tenths_db = gain_tenths_db;
        let json = serde_json::to_vec_pretty(&links)?;
        write_private_atomic(&self.path, &json)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::FabricIdentity;

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn sample_spec(peer: &str, addr: &str, pin: Option<String>, gain: i16) -> PeerLinkSpec {
        PeerLinkSpec {
            peer_id: PeerId::new(peer).unwrap(),
            addr: addr.to_owned(),
            pin,
            capture_system_audio: true,
            system_audio_target: Some("sink.monitor".to_owned()),
            send_mic: true,
            mic_device: Some("MacBook Pro Microphone".to_owned()),
            play_remote_audio: true,
            out_device: Some("FreeBuds".to_owned()),
            virtual_mic: true,
            virtual_headphones: false,
            reported_latency_ms: 240,
            gain_tenths_db: gain,
            dtx: true,
            codec: Some(io_fabric_protocol::AudioCodec::PcmS16Le),
            fec: false,
            adaptive: true,
        }
    }

    #[test]
    fn load_returns_empty_when_file_absent() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        assert_eq!(store.path(), tmp.path().join("links.json"));
        assert_eq!(store.load().unwrap(), Vec::new());
    }

    #[test]
    fn roundtrip_preserves_all_fields_and_normalizes_pin_hex() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        let fp = FabricIdentity::generate().unwrap().fingerprint().to_hex();
        let upper_fp = fp.to_ascii_uppercase();

        let spec = sample_spec("mac", "192.168.0.12:45454", Some(upper_fp), -35);
        let saved = store.upsert(spec.clone()).unwrap();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].pin.as_deref(), Some(fp.as_str()));

        let loaded = store.load().unwrap();
        let expected = PeerLinkSpec {
            pin: Some(fp),
            ..spec
        };
        assert_eq!(loaded, vec![expected]);
    }

    #[test]
    fn upsert_rejects_invalid_pin_without_creating_file() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        let bad = sample_spec("mac", "192.168.0.12:45454", Some("not-hex".to_owned()), 0);
        assert!(store.upsert(bad).is_err());
        assert!(!store.path().exists());
    }

    #[test]
    fn upsert_replaces_existing_peer_in_place_and_preserves_others() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        let mac = sample_spec("mac", "192.168.0.12:45454", None, 0);
        let ipad = sample_spec("ipad", "192.168.0.13:45454", None, -10);
        store.upsert(mac).unwrap();
        store.upsert(ipad.clone()).unwrap();

        let mac_updated = PeerLinkSpec {
            addr: "100.64.0.12:45454".to_owned(),
            capture_system_audio: false,
            system_audio_target: None,
            gain_tenths_db: -60,
            ..sample_spec("mac", "192.168.0.12:45454", None, 0)
        };
        let links = store.upsert(mac_updated.clone()).unwrap();
        assert_eq!(links.len(), 2);
        assert_eq!(links[0], mac_updated);
        assert_eq!(links[1], ipad);
    }

    #[test]
    fn remove_existing_and_missing_peer() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        let mac = PeerId::new("mac").unwrap();
        let ipad = PeerId::new("ipad").unwrap();
        let ghost = PeerId::new("ghost").unwrap();

        store
            .upsert(sample_spec("mac", "192.168.0.12:45454", None, 0))
            .unwrap();
        store
            .upsert(sample_spec("ipad", "192.168.0.13:45454", None, -20))
            .unwrap();

        assert!(store.remove(&mac).unwrap());
        assert!(!store.remove(&ghost).unwrap());
        let remaining = store.load().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].peer_id, ipad);
        assert!(store.remove(&ipad).unwrap());
        assert_eq!(store.load().unwrap(), Vec::new());
    }

    #[test]
    fn update_gain_persists_and_returns_false_when_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        let mac = PeerId::new("mac").unwrap();
        let ghost = PeerId::new("ghost").unwrap();

        assert!(!store.update_gain(&ghost, -60).unwrap());

        store
            .upsert(sample_spec("mac", "192.168.0.12:45454", None, 0))
            .unwrap();
        assert!(store.update_gain(&mac, -60).unwrap());
        assert!(!store.update_gain(&ghost, -30).unwrap());

        let reloaded = store.load().unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].gain_tenths_db, -60);
    }

    #[cfg(unix)]
    #[test]
    fn unix_permissions_enforced_and_symlink_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        store
            .upsert(sample_spec("mac", "192.168.0.12:45454", None, 0))
            .unwrap();

        let mode = fs::symlink_metadata(store.path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        fs::set_permissions(store.path(), fs::Permissions::from_mode(0o644)).unwrap();
        assert!(store.load().is_err());

        let sym_dir = tmp.path().join("sym");
        fs::create_dir_all(&sym_dir).unwrap();
        let target = tmp.path().join("target.json");
        fs::write(&target, "[]").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
        let link_path = sym_dir.join("links.json");
        std::os::unix::fs::symlink(&target, &link_path).unwrap();
        let sym_store = LinkStore::in_dir(&sym_dir);
        assert!(sym_store.load().is_err());
    }

    #[test]
    fn corrupt_json_fails_closed_without_wiping_file() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        let corrupt = b"{not valid json!!!";
        write_private_atomic(store.path(), corrupt).unwrap();

        let err = store.load().unwrap_err();
        assert!(err.to_string().contains("corrupt"));
        assert_eq!(fs::read(store.path()).unwrap(), corrupt);
    }

    #[test]
    fn legacy_links_json_defaults_fec_and_adaptive_and_roundtrips_explicit_values() {
        let tmp = tempfile::tempdir().unwrap();
        let store = LinkStore::in_dir(tmp.path());
        let legacy = br#"[
            {
                "peer_id": "mac",
                "addr": "192.168.0.12:45454",
                "capture_system_audio": true,
                "send_mic": false,
                "play_remote_audio": true,
                "virtual_mic": false,
                "gain_tenths_db": 0,
                "dtx": true
            }
        ]"#;
        write_private_atomic(store.path(), legacy).unwrap();

        let loaded = store.load().unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(!loaded[0].virtual_headphones);
        assert_eq!(loaded[0].reported_latency_ms, 240);
        assert!(!loaded[0].fec);
        assert!(loaded[0].adaptive);

        let updated = PeerLinkSpec {
            virtual_headphones: true,
            reported_latency_ms: 190,
            fec: true,
            adaptive: false,
            ..loaded[0].clone()
        };
        store.upsert(updated.clone()).unwrap();

        let reloaded = store.load().unwrap();
        assert_eq!(reloaded, vec![updated]);
        assert!(reloaded[0].virtual_headphones);
        assert_eq!(reloaded[0].reported_latency_ms, 190);
        assert!(reloaded[0].fec);
        assert!(!reloaded[0].adaptive);
    }
}
