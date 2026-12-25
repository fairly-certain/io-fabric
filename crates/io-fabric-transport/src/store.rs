//! Fail-closed POSIX file persistence for durable `ML-DSA-65` identities and paired-peer
//! trust lists (`~/.config/io-fabric/`).

use crate::identity::{FabricIdentity, NodeFingerprint};
use crate::quic::TransportError;
use io_fabric_protocol::TrustedPeerRecord;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use zeroize::Zeroizing;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};

/// Default per-user configuration directory (`~/.config/io-fabric`).
pub fn default_config_dir() -> Result<PathBuf, TransportError> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Ok(PathBuf::from(xdg).join("io-fabric"));
    }
    let home =
        std::env::var_os("HOME").ok_or_else(|| TransportError::Config("HOME is not set".into()))?;
    Ok(PathBuf::from(home).join(".config").join("io-fabric"))
}

pub(crate) fn ensure_private_dir(dir: &Path) -> Result<(), TransportError> {
    if dir.exists() {
        let meta = fs::symlink_metadata(dir)?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(TransportError::Identity(format!(
                "refusing non-directory or symlink config dir {}",
                dir.display()
            )));
        }
        #[cfg(unix)]
        if meta.permissions().mode() & 0o077 != 0 {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        }
        return Ok(());
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(dir)?;
    Ok(())
}

pub(crate) fn verify_private_file(path: &Path) -> Result<(), TransportError> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(TransportError::Identity(format!(
            "refusing symlink or non-regular file {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    if meta.permissions().mode() & 0o077 != 0 {
        return Err(TransportError::Identity(format!(
            "refusing group/world-readable private file {} (mode {:o})",
            path.display(),
            meta.permissions().mode() & 0o777
        )));
    }
    Ok(())
}

fn write_sync_rename(
    mut file: fs::File,
    tmp: &Path,
    path: &Path,
    bytes: &[u8],
) -> Result<(), TransportError> {
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(tmp, path)?;
    Ok(())
}

pub(crate) fn write_private_atomic(path: &Path, bytes: &[u8]) -> Result<(), TransportError> {
    let parent = path
        .parent()
        .ok_or_else(|| TransportError::Config("missing parent directory".into()))?;
    ensure_private_dir(parent)?;
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(
        ".{}.tmp.{}.{seq}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id(),
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let file = opts.open(&tmp)?;
    let res = write_sync_rename(file, &tmp, path, bytes);
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// Fail-closed durable storage for this host's `ML-DSA-65` Raw Public Key identity.
#[derive(Clone, Debug)]
pub struct FileIdentityStore {
    key_path: PathBuf,
}

impl FileIdentityStore {
    /// Create a store targeting `<dir>/identity.pkcs8`.
    #[must_use]
    pub fn in_dir(dir: &Path) -> Self {
        Self {
            key_path: dir.join("identity.pkcs8"),
        }
    }

    /// Create a store in the default user configuration directory.
    pub fn default_user() -> Result<Self, TransportError> {
        Ok(Self::in_dir(&default_config_dir()?))
    }

    /// Load an existing `ML-DSA-65` identity or generate and persist a fresh one on first run.
    ///
    /// Fails closed if an existing key file is a symlink, group/world-readable, or corrupted
    /// (never silently overwrites existing key material).
    pub fn load_or_generate(&self) -> Result<FabricIdentity, TransportError> {
        if self.key_path.symlink_metadata().is_ok() {
            verify_private_file(&self.key_path)?;
            let raw = Zeroizing::new(fs::read(&self.key_path)?);
            return FabricIdentity::from_pkcs8_der(raw);
        }
        let identity = FabricIdentity::generate()?;
        write_private_atomic(&self.key_path, identity.pkcs8_der())?;
        Ok(identity)
    }

    /// Path to the persisted PKCS#8 private key file.
    #[must_use]
    pub fn key_path(&self) -> &Path {
        &self.key_path
    }
}

/// Persisted trusted-peer store (`trusted-peers.json`, `0600`).
#[derive(Clone, Debug)]
pub struct TrustStore {
    path: PathBuf,
}

impl TrustStore {
    /// Create a trust store targeting `<dir>/trusted-peers.json`.
    #[must_use]
    pub fn in_dir(dir: &Path) -> Self {
        Self {
            path: dir.join("trusted-peers.json"),
        }
    }

    /// Create a trust store in the default user configuration directory.
    pub fn default_user() -> Result<Self, TransportError> {
        Ok(Self::in_dir(&default_config_dir()?))
    }

    /// Load all trusted peer records (empty list if file does not exist yet).
    pub fn load(&self) -> Result<Vec<TrustedPeerRecord>, TransportError> {
        if self.path.symlink_metadata().is_err() {
            return Ok(Vec::new());
        }
        verify_private_file(&self.path)?;
        let raw = fs::read_to_string(&self.path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Add or update a trusted peer entry (validating its 64-hex `ML-DSA-65` fingerprint).
    pub fn upsert(
        &self,
        record: TrustedPeerRecord,
    ) -> Result<Vec<TrustedPeerRecord>, TransportError> {
        let canonical = NodeFingerprint::from_hex(&record.fingerprint)?.to_hex();
        let mut peers = self.load()?;
        let normalized = TrustedPeerRecord {
            fingerprint: canonical.clone(),
            ..record
        };
        if let Some(existing) = peers.iter_mut().find(|p| p.fingerprint == canonical) {
            *existing = normalized;
        } else {
            peers.push(normalized);
        }
        let json = serde_json::to_vec_pretty(&peers)?;
        write_private_atomic(&self.path, &json)?;
        Ok(peers)
    }

    /// Remove a trusted peer by fingerprint.
    pub fn remove(&self, fingerprint: &str) -> Result<bool, TransportError> {
        let canonical = NodeFingerprint::from_hex(fingerprint)?.to_hex();
        let mut peers = self.load()?;
        let before = peers.len();
        peers.retain(|p| p.fingerprint != canonical);
        if peers.len() == before {
            return Ok(false);
        }
        let json = serde_json::to_vec_pretty(&peers)?;
        write_private_atomic(&self.path, &json)?;
        Ok(true)
    }

    /// Resolve every stored record into typed [`NodeFingerprint`]s.
    pub fn fingerprints(&self) -> Result<Vec<NodeFingerprint>, TransportError> {
        let peers = self.load()?;
        let mut out = Vec::with_capacity(peers.len());
        for p in peers {
            out.push(NodeFingerprint::from_hex(&p.fingerprint)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_identity_store_persists_and_reloads_same_fingerprint() {
        let tmp = tempfile::tempdir().unwrap();
        let store = FileIdentityStore::in_dir(tmp.path());
        let first = store.load_or_generate().unwrap();
        let second = store.load_or_generate().unwrap();
        assert_eq!(first.fingerprint(), second.fingerprint());
    }

    #[cfg(unix)]
    #[test]
    fn file_identity_store_refuses_world_readable_key() {
        let tmp = tempfile::tempdir().unwrap();
        let store = FileIdentityStore::in_dir(tmp.path());
        let _ = store.load_or_generate().unwrap();
        fs::set_permissions(store.key_path(), fs::Permissions::from_mode(0o644)).unwrap();
        assert!(store.load_or_generate().is_err());
    }

    #[test]
    fn trust_store_roundtrip_upsert_and_remove() {
        let tmp = tempfile::tempdir().unwrap();
        let store = TrustStore::in_dir(tmp.path());
        let id = FabricIdentity::generate().unwrap();
        let fp = id.fingerprint().to_hex();

        let peers = store
            .upsert(TrustedPeerRecord {
                label: "mac".to_owned(),
                fingerprint: fp.clone(),
                default_addr: Some("192.168.0.12:45454".to_owned()),
            })
            .unwrap();
        assert_eq!(peers.len(), 1);
        assert_eq!(store.fingerprints().unwrap(), vec![id.fingerprint()]);
        assert!(store.remove(&fp).unwrap());
        assert_eq!(store.load().unwrap().len(), 0);
    }
}
