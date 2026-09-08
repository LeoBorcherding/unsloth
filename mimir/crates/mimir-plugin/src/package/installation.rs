use super::{Frontend, Package, PluginRuntime, valid_plugin_id, validated_package};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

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
    ///
    /// # Errors
    /// Returns invalid identity, missing package, or filesystem errors.
    pub fn remove_package(&self, id: &str, root: &Path) -> Result<(), String> {
        if !valid_plugin_id(id) {
            return Err("invalid plugin ID".into());
        }
        let _lock = catalog_lock(root)?;
        let target = root.join(id);
        let metadata = fs::symlink_metadata(&target)
            .map_err(|e| format!("cannot inspect installed package {id}: {e}"))?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err("installed package must be an ordinary directory".into());
        }
        let transaction = tempfile::Builder::new()
            .prefix(".mimir-plugin-remove-")
            .tempdir_in(root.parent().unwrap_or_else(|| Path::new(".")))
            .map_err(|e| e.to_string())?;
        fs::rename(&target, transaction.path().join(id))
            .map_err(|e| format!("cannot remove package: {e}"))?;
        transaction
            .close()
            .map_err(|e| format!("package removed but temporary byte cleanup failed: {e}"))
    }
}
