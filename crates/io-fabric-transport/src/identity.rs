//! Native FIPS 204 `ML-DSA-65` RFC 7250 Raw Public Key identity and SHA-256 fingerprint pinning.

use aws_lc_rs::signature::{KeyPair, ML_DSA_65_SIGNING, PqdsaKeyPair};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::sign::CertifiedKey;
use sha2::{Digest, Sha256};
use std::fmt;
use std::sync::Arc;
use zeroize::Zeroizing;

use crate::quic::TransportError;

/// Exact DER length of an RFC 5280 `SubjectPublicKeyInfo` carrying a FIPS 204 `ML-DSA-65` key
/// (22-byte header + 1952-byte public key).
pub const ML_DSA_65_SPKI_DER_LEN: usize = 1974;

const ML_DSA_65_SPKI_DER_PREFIX: [u8; 22] = [
    0x30, 0x82, 0x07, 0xb2, 0x30, 0x0b, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03,
    0x12, 0x03, 0x82, 0x07, 0xa1, 0x00,
];

/// Validate that `spki_der` is strictly an RFC 5280 `ML-DSA-65` `SubjectPublicKeyInfoDer`.
pub(crate) fn is_valid_ml_dsa_65_spki_der(spki_der: &[u8]) -> bool {
    spki_der.len() == ML_DSA_65_SPKI_DER_LEN && spki_der.starts_with(&ML_DSA_65_SPKI_DER_PREFIX)
}

/// Constant-time 32-byte digest comparison (safe Rust).
pub(crate) fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

/// SHA-256 fingerprint over a peer's RFC 7250 `ML-DSA-65` `SubjectPublicKeyInfoDer`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeFingerprint(pub [u8; 32]);

impl NodeFingerprint {
    /// Hash an `ML-DSA-65` SPKI DER into its canonical 32-byte fingerprint.
    #[must_use]
    pub fn from_spki_der(spki_der: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(spki_der);
        Self(hasher.finalize().into())
    }

    /// Render as a 64-character lowercase hex string for CLI pinning.
    #[must_use]
    pub fn to_hex(&self) -> String {
        use fmt::Write as _;
        let mut out = String::with_capacity(64);
        for b in self.0 {
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// Parse a 64-character hex SHA-256 fingerprint.
    pub fn from_hex(hex: &str) -> Result<Self, TransportError> {
        let s = hex.trim();
        if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(TransportError::Config(format!(
                "invalid fingerprint hex (expected 64 hex chars, got {})",
                s.len()
            )));
        }
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
                .map_err(|e| TransportError::Config(format!("invalid fingerprint hex: {e}")))?;
        }
        Ok(Self(out))
    }

    /// Constant-time equality check against another fingerprint.
    #[must_use]
    pub fn ct_eq(&self, other: &Self) -> bool {
        ct_eq_32(&self.0, &other.0)
    }
}

impl fmt::Debug for NodeFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in &self.0[..8] {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Display for NodeFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Validated `ML-DSA-65` RFC 7250 Raw Public Key device identity.
#[derive(Clone)]
pub struct FabricIdentity {
    pkcs8_der: Zeroizing<Vec<u8>>,
    spki_der: Vec<u8>,
    fingerprint: NodeFingerprint,
}

impl fmt::Debug for FabricIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FabricIdentity")
            .field("algorithm", &"ML-DSA-65")
            .field("fingerprint", &self.fingerprint)
            .field("spki_der_len", &self.spki_der.len())
            .field("pkcs8_der", &"<redacted>")
            .finish_non_exhaustive()
    }
}

impl FabricIdentity {
    /// Generate a fresh ephemeral `ML-DSA-65` identity.
    pub fn generate() -> Result<Self, TransportError> {
        let key_pair = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING)
            .map_err(|_| TransportError::Identity("ML-DSA-65 key generation failed".into()))?;
        let pkcs8 = key_pair
            .to_pkcs8v1()
            .map_err(|_| TransportError::Identity("ML-DSA-65 PKCS#8 export failed".into()))?;
        let pkcs8_der = Zeroizing::new(pkcs8.as_ref().to_vec());

        // Build the canonical 1974-byte RFC 5280 SubjectPublicKeyInfoDer.
        let raw_pub = key_pair.public_key().as_ref();
        let mut spki_der = Vec::with_capacity(ML_DSA_65_SPKI_DER_LEN);
        spki_der.extend_from_slice(&ML_DSA_65_SPKI_DER_PREFIX);
        spki_der.extend_from_slice(raw_pub);
        if !is_valid_ml_dsa_65_spki_der(&spki_der) {
            return Err(TransportError::Identity(format!(
                "unexpected ML-DSA-65 SPKI length {}",
                spki_der.len()
            )));
        }

        let fingerprint = NodeFingerprint::from_spki_der(&spki_der);
        Ok(Self {
            pkcs8_der,
            spki_der,
            fingerprint,
        })
    }

    /// Load and validate a persisted `ML-DSA-65` PKCS#8 v1 private key.
    pub fn from_pkcs8_der(pkcs8_der: Zeroizing<Vec<u8>>) -> Result<Self, TransportError> {
        let key_pair = PqdsaKeyPair::from_pkcs8(&ML_DSA_65_SIGNING, pkcs8_der.as_slice())
            .map_err(|_| TransportError::Identity("invalid ML-DSA-65 PKCS#8 private key".into()))?;
        let raw_pub = key_pair.public_key().as_ref();
        let mut spki_der = Vec::with_capacity(ML_DSA_65_SPKI_DER_LEN);
        spki_der.extend_from_slice(&ML_DSA_65_SPKI_DER_PREFIX);
        spki_der.extend_from_slice(raw_pub);
        if !is_valid_ml_dsa_65_spki_der(&spki_der) {
            return Err(TransportError::Identity(format!(
                "unexpected ML-DSA-65 SPKI length {}",
                spki_der.len()
            )));
        }
        let fingerprint = NodeFingerprint::from_spki_der(&spki_der);
        Ok(Self {
            pkcs8_der,
            spki_der,
            fingerprint,
        })
    }

    /// Borrow the raw PKCS#8 DER bytes for secure persistence.
    #[must_use]
    pub fn pkcs8_der(&self) -> &[u8] {
        self.pkcs8_der.as_slice()
    }

    /// SHA-256 fingerprint of this identity's SPKI DER.
    #[must_use]
    pub const fn fingerprint(&self) -> NodeFingerprint {
        self.fingerprint
    }

    /// Raw 1974-byte SPKI DER bytes.
    #[must_use]
    pub fn spki_der(&self) -> &[u8] {
        &self.spki_der
    }

    /// Construct a `rustls` `CertifiedKey` presenting the raw public key.
    pub(crate) fn certified_key(
        &self,
        provider: &CryptoProvider,
    ) -> Result<Arc<CertifiedKey>, TransportError> {
        let pkcs8 = PrivatePkcs8KeyDer::from(self.pkcs8_der.as_slice().to_vec());
        let signing_key = provider
            .key_provider
            .load_private_key(PrivateKeyDer::Pkcs8(pkcs8))
            .map_err(|e| TransportError::Identity(format!("failed to load ML-DSA-65 key: {e}")))?;
        let cert = CertificateDer::from(self.spki_der.clone());
        Ok(Arc::new(CertifiedKey::new(vec![cert], signing_key)))
    }
}
