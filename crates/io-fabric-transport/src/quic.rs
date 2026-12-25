//! `quinn` QUIC endpoint & connection wrapper with `ML-DSA-65` RFC 7250 Raw Public Key
//! mutual TLS 1.3 authentication, RFC 9221 datagrams, and framed control streams.

use crate::identity::{FabricIdentity, NodeFingerprint, is_valid_ml_dsa_65_spki_der};
use crate::wire::{AudioFrame, ControlMessage, MAX_CONTROL_FRAME_LEN};
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::{
    ClientConfig, Connection, Endpoint, EndpointConfig, IdleTimeout, MtuDiscoveryConfig,
    RecvStream, SendStream, ServerConfig, TransportConfig,
};
use rustls::client::AlwaysResolvesClientRawPublicKeys;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, ServerName, SubjectPublicKeyInfoDer, UnixTime};
use rustls::server::AlwaysResolvesServerRawPublicKeys;
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{DigitallySignedStruct, DistinguishedName, SignatureScheme};
use socket2::{Domain, Protocol, Socket, Type};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;

const ALPN_IO_FABRIC: &[u8] = b"io-fabric/1";
const DATAGRAM_BUFFER_BYTES: usize = 512 * 1024;
const UDP_SOCKET_BUFFER_TARGET_BYTES: usize = 1024 * 1024;
const UDP_SOCKET_BUFFER_FALLBACKS: [usize; 3] =
    [UDP_SOCKET_BUFFER_TARGET_BYTES, 512 * 1024, 256 * 1024];
const QUIC_KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(5);
const QUIC_MAX_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const QUIC_INITIAL_MTU: u16 = 1280;
const QUIC_MTU_DISCOVERY_UPPER_BOUND: u16 = 1452;

/// Transport errors returned by [`QuicPeer`] and [`FabricConnection`].
#[derive(Debug, Error)]
pub enum TransportError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("identity error: {0}")]
    Identity(String),
    #[error("wire error: {0}")]
    Wire(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("quic connect error: {0}")]
    Connect(#[from] quinn::ConnectError),
    #[error("quic connection error: {0}")]
    Connection(#[from] quinn::ConnectionError),
    #[error("quic datagram send error: {0}")]
    DatagramSend(#[from] quinn::SendDatagramError),
    #[error("quic stream write error: {0}")]
    Write(#[from] quinn::WriteError),
    #[error("tls error: {0}")]
    Tls(#[from] rustls::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Incoming client authentication policy on a listening [`QuicPeer`].
#[derive(Clone, Debug)]
pub enum PeerPinPolicy {
    /// Accept any valid `ML-DSA-65` Raw Public Key peer (useful for initial LAN pairing).
    AnyMlDsa65Rpk,
    /// Require an exact SHA-256 SPKI fingerprint match before completing TLS 1.3 handshake.
    Pinned(NodeFingerprint),
    /// Accept any peer whose `ML-DSA-65` fingerprint appears in a live shared allowlist.
    AllowList(Arc<std::sync::RwLock<Vec<NodeFingerprint>>>),
}

fn verify_ml_dsa_65_tls13(
    provider: &CryptoProvider,
    message: &[u8],
    spki: &CertificateDer<'_>,
    dss: &DigitallySignedStruct,
) -> Result<HandshakeSignatureValid, rustls::Error> {
    if dss.scheme != SignatureScheme::ML_DSA_65 {
        return Err(rustls::Error::General(format!(
            "only ML_DSA_65 is accepted (got {:?})",
            dss.scheme
        )));
    }
    if !is_valid_ml_dsa_65_spki_der(spki.as_ref()) {
        return Err(rustls::Error::General(
            "peer credential is not a valid ML-DSA-65 SubjectPublicKeyInfoDer".into(),
        ));
    }
    rustls::crypto::verify_tls13_signature_with_raw_key(
        message,
        &SubjectPublicKeyInfoDer::from(spki.as_ref()),
        dss,
        &provider.signature_verification_algorithms,
    )
}

#[derive(Debug)]
struct RpkServerVerifier {
    provider: Arc<CryptoProvider>,
    expected: Option<NodeFingerprint>,
}

impl ServerCertVerifier for RpkServerVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if !intermediates.is_empty() {
            return Err(rustls::Error::General(
                "RFC 7250 RPK must not contain intermediates".into(),
            ));
        }
        if !is_valid_ml_dsa_65_spki_der(end_entity.as_ref()) {
            return Err(rustls::Error::General(
                "server credential is not a valid ML-DSA-65 RPK".into(),
            ));
        }
        if let Some(expected) = self.expected {
            let actual = NodeFingerprint::from_spki_der(end_entity.as_ref());
            if !actual.ct_eq(&expected) {
                return Err(rustls::Error::General(format!(
                    "server fingerprint mismatch: expected {expected:?}, got {actual:?}"
                )));
            }
        }
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.2 is disabled".into()))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_ml_dsa_65_tls13(&self.provider, message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ML_DSA_65]
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}

#[derive(Debug)]
struct RpkClientVerifier {
    provider: Arc<CryptoProvider>,
    policy: PeerPinPolicy,
}

impl ClientCertVerifier for RpkClientVerifier {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        if !intermediates.is_empty() {
            return Err(rustls::Error::General(
                "RFC 7250 RPK must not contain intermediates".into(),
            ));
        }
        if !is_valid_ml_dsa_65_spki_der(end_entity.as_ref()) {
            return Err(rustls::Error::General(
                "client credential is not a valid ML-DSA-65 RPK".into(),
            ));
        }
        match &self.policy {
            PeerPinPolicy::AnyMlDsa65Rpk => {}
            PeerPinPolicy::Pinned(expected) => {
                let actual = NodeFingerprint::from_spki_der(end_entity.as_ref());
                if !actual.ct_eq(expected) {
                    return Err(rustls::Error::General(format!(
                        "client fingerprint mismatch: expected {expected:?}, got {actual:?}"
                    )));
                }
            }
            PeerPinPolicy::AllowList(allowed) => {
                let actual = NodeFingerprint::from_spki_der(end_entity.as_ref());
                let guard = allowed
                    .read()
                    .map_err(|_| rustls::Error::General("trust allowlist poisoned".into()))?;
                if !guard.iter().any(|fp| actual.ct_eq(fp)) {
                    return Err(rustls::Error::General(format!(
                        "client fingerprint {actual:?} is not in trusted allowlist"
                    )));
                }
            }
        }
        Ok(ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.2 is disabled".into()))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_ml_dsa_65_tls13(&self.provider, message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ML_DSA_65]
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}

fn fabric_transport_config() -> Arc<TransportConfig> {
    let mut cfg = TransportConfig::default();
    cfg.max_idle_timeout(Some(
        IdleTimeout::try_from(QUIC_MAX_IDLE_TIMEOUT).expect("valid idle timeout"),
    ));
    cfg.keep_alive_interval(Some(QUIC_KEEP_ALIVE_INTERVAL));
    cfg.datagram_receive_buffer_size(Some(DATAGRAM_BUFFER_BYTES));
    cfg.datagram_send_buffer_size(DATAGRAM_BUFFER_BYTES);
    // Keep min_mtu at RFC 9000's 1200 default so 1280-MTU tunnels still handshake and
    // blackhole-recover, while immediately allowing 1200+ byte audio datagrams without fragmentation.
    cfg.initial_mtu(QUIC_INITIAL_MTU);
    let mut mtu_discovery = MtuDiscoveryConfig::default();
    mtu_discovery.upper_bound(QUIC_MTU_DISCOVERY_UPPER_BOUND);
    cfg.mtu_discovery_config(Some(mtu_discovery));
    Arc::new(cfg)
}

fn set_udp_buffer_best_effort(apply: impl Fn(usize) -> std::io::Result<()>) {
    for size in UDP_SOCKET_BUFFER_FALLBACKS {
        if apply(size).is_ok() {
            return;
        }
    }
}

fn bind_tuned_udp_socket(addr: SocketAddr) -> Result<std::net::UdpSocket, std::io::Error> {
    let socket = Socket::new(Domain::for_address(addr), Type::DGRAM, Some(Protocol::UDP))?;
    // Best-effort sizing: tolerate Linux rmem_max/wmem_max clamping and macOS ENOBUFS/maxsockbuf limits.
    set_udp_buffer_best_effort(|size| socket.set_recv_buffer_size(size));
    set_udp_buffer_best_effort(|size| socket.set_send_buffer_size(size));
    socket.bind(&addr.into())?;
    socket.set_nonblocking(true)?;
    Ok(socket.into())
}

/// Listening and dialling `io-fabric` QUIC peer.
#[derive(Debug)]
pub struct QuicPeer {
    endpoint: Endpoint,
    identity: FabricIdentity,
    provider: Arc<CryptoProvider>,
}

impl QuicPeer {
    /// Bind a new `ML-DSA-65` RPK QUIC peer on `addr`.
    pub fn bind(addr: SocketAddr, policy: PeerPinPolicy) -> Result<Self, TransportError> {
        let identity = FabricIdentity::generate()?;
        Self::bind_with_identity(addr, identity, policy)
    }

    /// Bind using an explicit [`FabricIdentity`].
    pub fn bind_with_identity(
        addr: SocketAddr,
        identity: FabricIdentity,
        policy: PeerPinPolicy,
    ) -> Result<Self, TransportError> {
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let certified = identity.certified_key(&provider)?;

        let verifier = Arc::new(RpkClientVerifier {
            provider: Arc::clone(&provider),
            policy,
        });
        let mut server_tls = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_client_cert_verifier(verifier)
            .with_cert_resolver(Arc::new(AlwaysResolvesServerRawPublicKeys::new(certified)));
        server_tls.alpn_protocols = vec![ALPN_IO_FABRIC.to_vec()];
        server_tls.max_early_data_size = 0;

        let quic_server = QuicServerConfig::try_from(server_tls)
            .map_err(|e| TransportError::Config(format!("quic server tls config: {e}")))?;
        let mut server_cfg = ServerConfig::with_crypto(Arc::new(quic_server));
        server_cfg.transport_config(fabric_transport_config());

        let udp_socket = bind_tuned_udp_socket(addr)?;
        let runtime = quinn::default_runtime().ok_or_else(|| {
            TransportError::Config("no async runtime found for QUIC endpoint".into())
        })?;
        let endpoint = Endpoint::new(
            EndpointConfig::default(),
            Some(server_cfg),
            udp_socket,
            runtime,
        )?;
        Ok(Self {
            endpoint,
            identity,
            provider,
        })
    }

    /// Local bound UDP address.
    pub fn local_addr(&self) -> Result<SocketAddr, TransportError> {
        Ok(self.endpoint.local_addr()?)
    }

    /// Local peer's `ML-DSA-65` SPKI SHA-256 fingerprint.
    #[must_use]
    pub const fn fingerprint(&self) -> NodeFingerprint {
        self.identity.fingerprint()
    }

    /// Accept the next incoming authenticated peer connection.
    pub async fn accept(&self) -> Result<FabricConnection, TransportError> {
        let incoming = self
            .endpoint
            .accept()
            .await
            .ok_or_else(|| TransportError::Config("QUIC endpoint closed".into()))?;
        let conn = incoming.await?;
        let peer_fp = peer_fingerprint(&conn)?;
        Ok(FabricConnection {
            conn,
            peer_fingerprint: peer_fp,
        })
    }

    /// Dial a remote `io-fabric` peer, optionally pinning its exact `ML-DSA-65` fingerprint.
    pub async fn connect(
        &self,
        addr: SocketAddr,
        expected_peer: Option<NodeFingerprint>,
    ) -> Result<FabricConnection, TransportError> {
        let certified = self.identity.certified_key(&self.provider)?;
        let verifier = Arc::new(RpkServerVerifier {
            provider: Arc::clone(&self.provider),
            expected: expected_peer,
        });
        let mut client_tls =
            rustls::ClientConfig::builder_with_provider(Arc::clone(&self.provider))
                .with_protocol_versions(&[&rustls::version::TLS13])?
                .dangerous()
                .with_custom_certificate_verifier(verifier)
                .with_client_cert_resolver(Arc::new(AlwaysResolvesClientRawPublicKeys::new(
                    certified,
                )));
        client_tls.alpn_protocols = vec![ALPN_IO_FABRIC.to_vec()];
        client_tls.enable_early_data = false;

        let quic_client = QuicClientConfig::try_from(client_tls)
            .map_err(|e| TransportError::Config(format!("quic client tls config: {e}")))?;
        let mut client_cfg = ClientConfig::new(Arc::new(quic_client));
        client_cfg.transport_config(fabric_transport_config());

        let conn = self
            .endpoint
            .connect_with(client_cfg, addr, "io-fabric.local")?
            .await?;
        let peer_fp = peer_fingerprint(&conn)?;
        Ok(FabricConnection {
            conn,
            peer_fingerprint: peer_fp,
        })
    }

    /// Close the endpoint cleanly.
    pub fn close(&self) {
        self.endpoint.close(0u32.into(), b"shutdown");
    }
}

fn peer_fingerprint(conn: &Connection) -> Result<NodeFingerprint, TransportError> {
    let any = conn
        .peer_identity()
        .ok_or_else(|| TransportError::Identity("missing peer RPK identity".into()))?;
    let certs = any
        .downcast_ref::<Vec<CertificateDer<'static>>>()
        .ok_or_else(|| TransportError::Identity("unexpected peer identity type".into()))?;
    let first = certs
        .first()
        .ok_or_else(|| TransportError::Identity("empty peer RPK list".into()))?;
    Ok(NodeFingerprint::from_spki_der(first.as_ref()))
}

/// Active encrypted peer connection carrying audio datagrams and framed control messages.
#[derive(Clone, Debug)]
pub struct FabricConnection {
    conn: Connection,
    peer_fingerprint: NodeFingerprint,
}

impl FabricConnection {
    /// Authenticated remote peer fingerprint.
    #[must_use]
    pub const fn peer_fingerprint(&self) -> NodeFingerprint {
        self.peer_fingerprint
    }

    /// Remote UDP address.
    #[must_use]
    pub fn remote_address(&self) -> SocketAddr {
        self.conn.remote_address()
    }

    /// Current smoothed QUIC RTT.
    #[must_use]
    pub fn rtt(&self) -> Duration {
        self.conn.rtt()
    }

    /// Current negotiated maximum QUIC RFC 9221 datagram payload size in bytes, if enabled.
    #[must_use]
    pub fn max_datagram_size(&self) -> Option<usize> {
        self.conn.max_datagram_size()
    }

    /// Send an unreliable low-latency `IOA1` audio datagram.
    pub fn send_audio_frame(&self, frame: &AudioFrame) -> Result<(), TransportError> {
        let encoded = frame.encode()?;
        self.conn.send_datagram(encoded)?;
        Ok(())
    }

    /// Receive the next unreliable `IOA1` audio datagram.
    pub async fn recv_audio_frame(&self) -> Result<AudioFrame, TransportError> {
        let raw = self.conn.read_datagram().await?;
        AudioFrame::decode(&raw)
    }

    /// Open a bidirectional reliable control stream (client side).
    pub async fn open_control_stream(
        &self,
    ) -> Result<(ControlSender, ControlReceiver), TransportError> {
        let (send, recv) = self.conn.open_bi().await?;
        Ok((ControlSender(send), ControlReceiver::new(recv)))
    }

    /// Accept a bidirectional reliable control stream (server side).
    pub async fn accept_control_stream(
        &self,
    ) -> Result<(ControlSender, ControlReceiver), TransportError> {
        let (send, recv) = self.conn.accept_bi().await?;
        Ok((ControlSender(send), ControlReceiver::new(recv)))
    }

    /// Close this peer connection immediately with an application reason.
    pub fn close(&self, reason: &[u8]) {
        self.conn.close(0u32.into(), reason);
    }
}

/// Framed JSON control-stream writer.
#[derive(Debug)]
pub struct ControlSender(SendStream);

impl ControlSender {
    /// Send a length-prefixed JSON [`ControlMessage`].
    pub async fn send(&mut self, msg: &ControlMessage) -> Result<(), TransportError> {
        let payload = serde_json::to_vec(msg)?;
        if payload.len() > MAX_CONTROL_FRAME_LEN {
            return Err(TransportError::Wire("control frame too large".into()));
        }
        let len = u32::try_from(payload.len())
            .map_err(|_| TransportError::Wire("control frame length overflow".into()))?;
        self.0.write_all(&len.to_le_bytes()).await?;
        self.0.write_all(&payload).await?;
        Ok(())
    }
}

/// Cancel-safe framed JSON control-stream reader.
#[derive(Debug)]
pub struct ControlReceiver {
    stream: RecvStream,
    header: [u8; 4],
    header_read: usize,
    expected_len: Option<usize>,
    body: Vec<u8>,
    body_read: usize,
}

impl ControlReceiver {
    fn new(stream: RecvStream) -> Self {
        Self {
            stream,
            header: [0u8; 4],
            header_read: 0,
            expected_len: None,
            body: Vec::new(),
            body_read: 0,
        }
    }

    /// Read the next length-prefixed JSON [`ControlMessage`].
    ///
    /// Dropping this future mid-frame preserves buffered bytes so it is cancel-safe inside
    /// `tokio::select!`.
    pub async fn recv(&mut self) -> Result<ControlMessage, TransportError> {
        loop {
            if let Some(len) = self.expected_len {
                if self.body_read == len {
                    let result = serde_json::from_slice(&self.body[..len]);
                    self.header_read = 0;
                    self.expected_len = None;
                    self.body.clear();
                    self.body_read = 0;
                    return Ok(result?);
                }
                let n = self
                    .stream
                    .read(&mut self.body[self.body_read..len])
                    .await
                    .map_err(|e| TransportError::Wire(format!("control body read failed: {e}")))?
                    .ok_or_else(|| {
                        TransportError::Wire("control body read failed: unexpected EOF".into())
                    })?;
                self.body_read += n;
            } else {
                while self.header_read < self.header.len() {
                    let n = self
                        .stream
                        .read(&mut self.header[self.header_read..])
                        .await
                        .map_err(|e| {
                            TransportError::Wire(format!("control header read failed: {e}"))
                        })?
                        .ok_or_else(|| {
                            TransportError::Wire(
                                "control header read failed: unexpected EOF".into(),
                            )
                        })?;
                    self.header_read += n;
                }
                let len = u32::from_le_bytes(self.header) as usize;
                if len == 0 || len > MAX_CONTROL_FRAME_LEN {
                    self.header_read = 0;
                    return Err(TransportError::Wire(format!(
                        "invalid control frame length {len}"
                    )));
                }
                self.body.resize(len, 0);
                self.body_read = 0;
                self.expected_len = Some(len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::WireCodec;
    use bytes::Bytes;
    use io_fabric_protocol::{CapabilityManifest, OsKind, PeerId};

    #[tokio::test]
    async fn ml_dsa_65_pinned_quic_duplex_audio_and_control_roundtrip() {
        let server =
            QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk).unwrap();
        let client =
            QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk).unwrap();
        let addr = server.local_addr().unwrap();
        let server_fp = server.fingerprint();
        let client_fp = client.fingerprint();

        let server_task = tokio::spawn(async move {
            let conn = server.accept().await.unwrap();
            assert_eq!(conn.peer_fingerprint(), client_fp);
            let (mut tx, mut rx) = conn.accept_control_stream().await.unwrap();
            let hello = rx.recv().await.unwrap();
            assert!(matches!(hello, ControlMessage::Hello { .. }));
            tx.send(&ControlMessage::Heartbeat { seq: 1 })
                .await
                .unwrap();

            let incoming = conn.recv_audio_frame().await.unwrap();
            assert_eq!(incoming.track_id, 1);
            assert_eq!(incoming.seq, 7);
            conn.send_audio_frame(&AudioFrame {
                track_id: 2,
                seq: 9,
                sample_rate_hz: 48_000,
                channels: 2,
                codec: WireCodec::PcmS16Le,
                flags: 0,
                payload: Bytes::from(vec![42u8; 960]),
            })
            .unwrap();
            tokio::time::sleep(Duration::from_millis(25)).await;
        });

        let conn = client.connect(addr, Some(server_fp)).await.unwrap();
        assert_eq!(conn.peer_fingerprint(), server_fp);
        let (mut tx, mut rx) = conn.open_control_stream().await.unwrap();
        tx.send(&ControlMessage::Hello {
            manifest: CapabilityManifest {
                peer_id: PeerId::new("mac").unwrap(),
                hostname: "mac".to_owned(),
                os: OsKind::MacOs,
                endpoints: vec![],
                bluetooth_devices: vec![],
            },
        })
        .await
        .unwrap();
        let hb = rx.recv().await.unwrap();
        assert_eq!(hb, ControlMessage::Heartbeat { seq: 1 });

        conn.send_audio_frame(&AudioFrame {
            track_id: 1,
            seq: 7,
            sample_rate_hz: 48_000,
            channels: 1,
            codec: WireCodec::PcmS16Le,
            flags: 0,
            payload: Bytes::from(vec![7u8; 480]),
        })
        .unwrap();
        let reply = conn.recv_audio_frame().await.unwrap();
        assert_eq!(reply.track_id, 2);
        assert_eq!(reply.seq, 9);
        assert_eq!(reply.payload.len(), 960);

        server_task.await.unwrap();
    }

    #[tokio::test]
    async fn wrong_server_pin_is_rejected_at_tls_handshake() {
        let server =
            QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk).unwrap();
        let client =
            QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk).unwrap();
        let addr = server.local_addr().unwrap();
        let wrong_pin = NodeFingerprint([0xAB; 32]);

        let _accept = tokio::spawn(async move {
            let _ = server.accept().await;
        });

        let result = client.connect(addr, Some(wrong_pin)).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn quic_300_datagram_burst_absorbs_with_zero_drops() {
        const BURST_COUNT: usize = 300;
        const PAYLOAD_LEN: usize = 960;

        let client =
            QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk).unwrap();
        let client_fp = client.fingerprint();
        let server = QuicPeer::bind(
            "127.0.0.1:0".parse().unwrap(),
            PeerPinPolicy::Pinned(client_fp),
        )
        .unwrap();
        let addr = server.local_addr().unwrap();
        let server_fp = server.fingerprint();
        let burst_enqueued = Arc::new(tokio::sync::Notify::new());
        let burst_enqueued_rx = Arc::clone(&burst_enqueued);

        let server_task = tokio::spawn(async move {
            let conn = server.accept().await.unwrap();
            // Hold off draining until the client has pushed the full 300-datagram burst so
            // Quinn's 512 KiB send/receive buffers and tuned UDP sockets must absorb the spike.
            burst_enqueued_rx.notified().await;

            let mut seen = [false; BURST_COUNT];
            let mut received = 0usize;

            tokio::time::timeout(Duration::from_secs(5), async {
                while received < BURST_COUNT {
                    let frame = conn.recv_audio_frame().await.unwrap();
                    assert_eq!(frame.track_id, 2);
                    assert_eq!(frame.payload.len(), PAYLOAD_LEN);
                    let seq = usize::try_from(frame.seq).unwrap();
                    assert!(seq < BURST_COUNT, "unexpected seq {seq}");
                    assert!(!seen[seq], "duplicate seq {seq}");
                    seen[seq] = true;
                    received += 1;
                }
            })
            .await
            .expect("timed out waiting for 300-datagram burst");

            let dropped = seen.iter().filter(|&&present| !present).count();
            assert_eq!(received, BURST_COUNT);
            assert_eq!(dropped, 0);
        });

        let conn = client.connect(addr, Some(server_fp)).await.unwrap();
        let payload = Bytes::from(vec![0x3Cu8; PAYLOAD_LEN]);
        for seq in 0..BURST_COUNT {
            conn.send_audio_frame(&AudioFrame {
                track_id: 2,
                seq: u32::try_from(seq).unwrap(),
                sample_rate_hz: 48_000,
                channels: 2,
                codec: WireCodec::PcmS16Le,
                flags: 0,
                payload: payload.clone(),
            })
            .unwrap();
        }
        burst_enqueued.notify_one();

        server_task.await.unwrap();
    }

    #[tokio::test]
    async fn quic_supports_1200_byte_audio_datagram_immediately() {
        const RAW_DGRAM_LEN: usize = 1220;

        let client =
            QuicPeer::bind("127.0.0.1:0".parse().unwrap(), PeerPinPolicy::AnyMlDsa65Rpk).unwrap();
        let client_fp = client.fingerprint();
        let server = QuicPeer::bind(
            "127.0.0.1:0".parse().unwrap(),
            PeerPinPolicy::Pinned(client_fp),
        )
        .unwrap();
        let addr = server.local_addr().unwrap();
        let server_fp = server.fingerprint();

        let expected_audio = Bytes::from(vec![0x5Au8; crate::wire::MAX_AUDIO_PAYLOAD_LEN]);
        let expected_audio_rx = expected_audio.clone();
        let expected_raw = Bytes::from(vec![0xA5u8; RAW_DGRAM_LEN]);
        let expected_raw_rx = expected_raw.clone();

        let server_task = tokio::spawn(async move {
            let conn = server.accept().await.unwrap();
            let frame = tokio::time::timeout(Duration::from_secs(5), conn.recv_audio_frame())
                .await
                .expect("timed out waiting for max-size IOA1 datagram")
                .unwrap();
            assert_eq!(frame.track_id, 1);
            assert_eq!(frame.seq, 0);
            assert_eq!(frame.payload, expected_audio_rx);

            let raw = tokio::time::timeout(Duration::from_secs(5), conn.conn.read_datagram())
                .await
                .expect("timed out waiting for 1220-byte raw QUIC datagram")
                .unwrap();
            assert_eq!(raw, expected_raw_rx);
        });

        let conn = client.connect(addr, Some(server_fp)).await.unwrap();
        let max_dgram = conn
            .conn
            .max_datagram_size()
            .expect("QUIC datagrams must be enabled");
        assert!(
            max_dgram >= RAW_DGRAM_LEN,
            "initial_mtu must allow >= {RAW_DGRAM_LEN}-byte datagrams immediately, got {max_dgram}"
        );

        conn.send_audio_frame(&AudioFrame {
            track_id: 1,
            seq: 0,
            sample_rate_hz: 48_000,
            channels: 2,
            codec: WireCodec::PcmS16Le,
            flags: 0,
            payload: expected_audio,
        })
        .unwrap();
        conn.conn.send_datagram(expected_raw).unwrap();

        server_task.await.unwrap();
    }
}
