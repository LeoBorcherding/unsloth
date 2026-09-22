use super::{
    CatalogScan, DiagnosticStage, Frontend, Package, PluginRuntime, valid_plugin_id,
    validated_package,
};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

pub const INSTALL_RECEIPT_FILE_NAME: &str = ".mimir-install.json";

/// Host-written provenance, not a second package manifest or compatibility gate.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct InstallReceipt {
    pub requested: String,
    pub resolved: String,
    pub archive_sha256: Option<String>,
}

impl InstallReceipt {
    /// Reads optional provenance from an installed package.
    ///
    /// # Errors
    /// Returns malformed receipt or filesystem errors.
    pub fn read(package: &Path) -> Result<Option<Self>, String> {
        match fs::read(package.join(INSTALL_RECEIPT_FILE_NAME)) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|e| format!("invalid install receipt: {e}")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("cannot read install receipt: {e}")),
        }
    }
}

pub(super) fn catalog_lock(root: &Path) -> Result<fs::File, String> {
    let parent = root
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("cannot create catalog parent: {e}"))?;
    let name = root
        .file_name()
        .ok_or("catalog needs a directory name")?
        .to_string_lossy();
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(parent.join(format!(".{name}.lock")))
        .map_err(|e| format!("cannot open catalog lock: {e}"))?;
    file.lock_exclusive()
        .map_err(|e| format!("cannot lock catalog: {e}"))?;
    Ok(file)
}

/// Resolves a manifest identity while the caller holds the catalog lock.
/// Known identities with invalid artifacts can still be removed or repaired;
/// unknown directories and ambiguous identities must never be claimed by name.
pub(super) fn installed_package_path(root: &Path, id: &str) -> Result<Option<PathBuf>, String> {
    let scan = CatalogScan::scan_locked(root);
    let mut paths = BTreeSet::new();
    for package in scan.packages {
        if package.id == id {
            paths.insert(package.package_path);
        }
    }
    for diagnostic in scan.diagnostics {
        if diagnostic.stage == DiagnosticStage::Catalog && diagnostic.package_path == root {
            return Err(diagnostic.message);
        }
        if diagnostic.plugin_id.as_deref() == Some(id) {
            paths.insert(
                fs::canonicalize(&diagnostic.package_path)
                    .map_err(|error| format!("cannot resolve installed package {id}: {error}"))?,
            );
        }
    }
    if paths.len() > 1 {
        return Err(format!("duplicate plugin identity in catalog: {id}"));
    }
    Ok(paths.pop_first())
}

pub(super) fn prepare_receipt(
    receipt: Option<&InstallReceipt>,
    staged: &Path,
) -> Result<(), String> {
    if let Some(receipt) = receipt {
        let bytes = serde_json::to_vec_pretty(receipt).map_err(|e| e.to_string())?;
        fs::write(staged.join(INSTALL_RECEIPT_FILE_NAME), bytes)
            .map_err(|e| format!("cannot write install receipt: {e}"))?;
    }
    Ok(())
}

/// Static admission result. Runtime service availability still depends on the frontend and lifetime.
#[derive(Debug)]
pub struct PackageCheck {
    pub package: Package,
    pub imported_interfaces: Vec<String>,
    pub exported_interfaces: Vec<String>,
}

/// Opaque confirmation of one installed package's identity, path, and complete
/// directory contents. Capture before asking the user to confirm removal.
#[derive(Clone, Debug)]
pub struct RemoveConfirmation {
    id: String,
    catalog_root: PathBuf,
    package_path: PathBuf,
    revision: [u8; 32],
}

fn package_revision(path: &Path) -> Result<[u8; 32], String> {
    let mut digest = Sha256::new();
    hash_package_tree(path, &mut digest).map_err(|error| {
        format!(
            "cannot inspect package revision at {}: {error}",
            path.display()
        )
    })?;
    Ok(digest.finalize().into())
}

// Sorted names, entry types, and lengths make the encoding unambiguous. Hash
// all bytes, not just the manifest or executable: removal deletes the whole tree.
fn hash_package_tree(path: &Path, digest: &mut Sha256) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.is_dir() {
        digest.update(b"directory");
        let mut entries = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(fs::DirEntry::file_name);
        digest.update((entries.len() as u64).to_le_bytes());
        for entry in entries {
            let name = entry.file_name();
            let bytes = name.as_encoded_bytes();
            digest.update((bytes.len() as u64).to_le_bytes());
            digest.update(bytes);
            hash_package_tree(&entry.path(), digest)?;
        }
    } else if metadata.is_file() {
        digest.update(b"file");
        digest.update(metadata.len().to_le_bytes());
        let mut file = fs::File::open(path)?;
        let mut buffer = [0; 8192];
        loop {
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
        }
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "package entries must be ordinary files or directories, not symlinks",
        ));
    }
    Ok(())
}

impl PluginRuntime {
    /// Validates and prelinks a directory without instantiation or activation.
    ///
    /// # Errors
    /// Returns the same admission diagnostics as installation.
    pub fn check_package(&self, directory: &Path) -> Result<PackageCheck, String> {
        let package = validated_package(directory)?;
        let factory = self
            .compile(&package)
            .map_err(|e| e.attributed(Frontend::Headless))?;
        Ok(PackageCheck {
            imported_interfaces: factory.imported_interfaces(),
            exported_interfaces: factory.exported_interfaces(),
            package,
        })
    }

    /// Removes package bytes only; state and user configuration are untouched.
    /// Interactive callers should instead prepare before displaying confirmation,
    /// then pass that token to `remove_confirmed` after the user accepts.
    ///
    /// # Errors
    /// Returns invalid or duplicate identity, missing package, changed revision,
    /// symlink, or filesystem errors.
    pub fn remove_package(&self, id: &str, root: &Path) -> Result<(), String> {
        self.remove_confirmed(&self.prepare_remove(id, root)?)
    }

    /// Captures the selected package's path and complete contents under the
    /// catalog lock without retaining the lock while the user confirms.
    ///
    /// # Errors
    /// Returns invalid or duplicate identity, missing package, symlink, or
    /// filesystem errors. No package bytes are changed.
    pub fn prepare_remove(&self, id: &str, root: &Path) -> Result<RemoveConfirmation, String> {
        if !valid_plugin_id(id) {
            return Err("invalid plugin ID".into());
        }
        let root = std::path::absolute(root)
            .map_err(|error| format!("cannot resolve catalog path: {error}"))?;
        let _lock = catalog_lock(&root)?;
        let target = installed_package_path(&root, id)?
            .ok_or_else(|| format!("no installed package with identity {id}"))?;
        let revision = package_revision(&target)?;
        Ok(RemoveConfirmation {
            id: id.to_owned(),
            catalog_root: root,
            package_path: target,
            revision,
        })
    }

    /// Removes only the package revision captured before user confirmation.
    /// Identity resolution, revision comparison, and the removal transaction all
    /// hold the same catalog lock. Configuration and private state are untouched.
    ///
    /// # Errors
    /// Rejects changed bytes or paths, missing or ambiguous identities, symlinks,
    /// and filesystem failures. A stale confirmation must be prepared again.
    pub fn remove_confirmed(&self, confirmation: &RemoveConfirmation) -> Result<(), String> {
        let root = &confirmation.catalog_root;
        let _lock = catalog_lock(root)?;
        let target = installed_package_path(root, &confirmation.id)?
            .ok_or_else(|| format!("no installed package with identity {}", confirmation.id))?;
        if target != confirmation.package_path
            || package_revision(&target)? != confirmation.revision
        {
            return Err("package changed since removal was prepared; confirm removal again".into());
        }
        let transaction = tempfile::Builder::new()
            .prefix(".mimir-plugin-remove-")
            .tempdir_in(root.parent().unwrap_or_else(|| Path::new(".")))
            .map_err(|e| e.to_string())?;
        fs::rename(&target, transaction.path().join(&confirmation.id))
            .map_err(|e| format!("cannot remove package: {e}"))?;
        transaction
            .close()
            .map_err(|e| format!("package removed but temporary byte cleanup failed: {e}"))
    }
}
