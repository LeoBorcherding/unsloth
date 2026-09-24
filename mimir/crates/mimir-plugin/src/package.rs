//! Package discovery, validation, and transactional installation.

use crate::PluginRuntime;

mod installation;
#[cfg(test)]
mod mutation_tests;
pub use installation::{INSTALL_RECEIPT_FILE_NAME, InstallReceipt, PackageCheck};
use installation::{catalog_lock, installed_package_path};

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, fs,
    path::{Path, PathBuf},
};

use semver::Version;
use serde::Deserialize;

pub const MANIFEST_FILE_NAME: &str = "mimir-plugin.toml";
pub const SUPPORTED_MANIFEST_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "lowercase")]
pub enum Frontend {
    Tui,
    Headless,
    Acp,
}

impl Frontend {
    pub const ALL: [Self; 3] = [Self::Tui, Self::Headless, Self::Acp];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tui => "tui",
            Self::Headless => "headless",
            Self::Acp => "acp",
        }
    }
}

/// The owner of one plugin activation and its resources.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum PluginLifetime {
    #[default]
    Session,
    Runtime,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticStage {
    Catalog,
    Manifest,
    Artifact,
}

impl DiagnosticStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Catalog => "catalog",
            Self::Manifest => "manifest",
            Self::Artifact => "artifact",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    pub stage: DiagnosticStage,
    pub package_path: PathBuf,
    pub plugin_id: Option<String>,
    pub message: String,
}

impl Diagnostic {
    fn new(
        stage: DiagnosticStage,
        package_path: impl Into<PathBuf>,
        plugin_id: Option<&str>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            stage,
            package_path: package_path.into(),
            plugin_id: plugin_id.map(str::to_owned),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn attributed(&self, frontend: Frontend) -> String {
        format!(
            "plugin={} path={} frontend={} stage={}: {}",
            self.plugin_id.as_deref().unwrap_or("<unknown>"),
            self.package_path.display(),
            frontend.as_str(),
            self.stage.as_str(),
            self.message
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Package {
    pub id: String,
    pub version: Version,
    pub artifact: PathBuf,
    pub frontends: Vec<Frontend>,
    pub lifetime: PluginLifetime,

    /// Default configuration, overridden by global then project settings.
    pub configuration: Option<serde_json::Value>,
    /// JSON Schema the effective configuration must satisfy.
    pub configuration_schema: Option<serde_json::Value>,
    pub package_path: PathBuf,
    pub manifest_path: PathBuf,
    pub metadata: PackageMetadata,
    pub services: PackageServices,
}

impl Package {
    /// The manifest name, or the id when the package has none.
    pub fn display_name(&self) -> &str {
        self.metadata.name.as_deref().unwrap_or(&self.id)
    }
}

/// Plugin-to-plugin services (`mimir:bus`), by name.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PackageServices {
    /// Served by this plugin's `bus-provider` export.
    #[serde(default)]
    pub provides: Vec<String>,
    /// The plugin activates only once each has a provider.
    #[serde(default)]
    pub requires: Vec<String>,
    /// Used when present; the plugin reactivates when one appears or goes away.
    #[serde(default)]
    pub optional: Vec<String>,
}

impl PackageServices {
    fn validate(&self) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        for name in self
            .provides
            .iter()
            .chain(&self.requires)
            .chain(&self.optional)
        {
            if name.is_empty() || name.chars().any(char::is_whitespace) {
                return Err(format!("invalid service name {name:?}"));
            }
            if !seen.insert(name) {
                return Err(format!("service {name} is listed more than once"));
            }
        }
        Ok(())
    }
}

/// Optional descriptive manifest fields, shown by `mimir plugin list` and
/// `/extensions`. They never affect loading.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackageMetadata {
    /// Human-readable name; the id is shown when absent.
    pub name: Option<String>,
    pub description: Option<String>,
    pub authors: Vec<String>,
    pub homepage: Option<String>,
    pub license: Option<String>,
    pub keywords: Vec<String>,
}

#[derive(Debug, Default)]
pub struct CatalogScan {
    pub packages: Vec<Package>,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_field_names,
    reason = "field names retain explicit units and domain identity in serialized data or contract assertions"
)]
struct Manifest {
    manifest_version: u32,
    id: String,
    version: String,
    artifact: String,
    frontends: Option<Vec<Frontend>>,
    #[serde(default)]
    lifetime: PluginLifetime,

    configuration: Option<serde_json::Value>,
    configuration_schema: Option<serde_json::Value>,
    name: Option<String>,
    description: Option<String>,
    #[serde(default)]
    authors: Vec<String>,
    homepage: Option<String>,
    license: Option<String>,
    #[serde(default)]
    keywords: Vec<String>,
    #[serde(default)]
    services: PackageServices,
}

impl CatalogScan {
    /// Enumerates and validates one approved global catalog root.
    #[must_use]
    pub fn scan(root: &Path) -> Self {
        let _lock = match catalog_lock(root) {
            Ok(lock) => lock,
            Err(error) => {
                return Self {
                    packages: Vec::new(),
                    diagnostics: vec![Diagnostic::new(DiagnosticStage::Catalog, root, None, error)],
                };
            }
        };
        Self::scan_locked(root)
    }

    /// The caller must hold the catalog lock for the entire scan and mutation.
    #[expect(
        clippy::too_many_lines,
        reason = "catalog scanning preserves per-package diagnostics while resolving duplicate identities as one pass"
    )]
    fn scan_locked(root: &Path) -> Self {
        let metadata = match fs::symlink_metadata(root) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Self::default(),
            Err(error) => {
                return Self {
                    packages: Vec::new(),
                    diagnostics: vec![Diagnostic::new(
                        DiagnosticStage::Catalog,
                        root,
                        None,
                        format!("cannot inspect catalog: {error}"),
                    )],
                };
            }
        };
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Self {
                packages: Vec::new(),
                diagnostics: vec![Diagnostic::new(
                    DiagnosticStage::Catalog,
                    root,
                    None,
                    "catalog root must be an ordinary directory",
                )],
            };
        }

        let entries = match fs::read_dir(root) {
            Ok(entries) => entries,
            Err(error) => {
                return Self {
                    packages: Vec::new(),
                    diagnostics: vec![Diagnostic::new(
                        DiagnosticStage::Catalog,
                        root,
                        None,
                        format!("cannot enumerate catalog: {error}"),
                    )],
                };
            }
        };
        let mut paths = Vec::new();
        let mut diagnostics = Vec::new();
        for entry in entries {
            match entry {
                Ok(entry) => paths.push(entry.path()),
                Err(error) => diagnostics.push(Diagnostic::new(
                    DiagnosticStage::Catalog,
                    root,
                    None,
                    format!("cannot inspect catalog entry: {error}"),
                )),
            }
        }
        paths.sort();

        let mut packages = Vec::new();
        let mut manifest_id_paths: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
        for path in paths {
            match validate_package(&path) {
                PackageValidation::Valid(package) => {
                    manifest_id_paths
                        .entry(package.id.clone())
                        .or_default()
                        .push(path);
                    packages.push(*package);
                }
                PackageValidation::Invalid {
                    diagnostic,
                    manifest_id,
                } => {
                    if let Some(id) = manifest_id {
                        manifest_id_paths.entry(id).or_default().push(path);
                    }
                    diagnostics.push(diagnostic);
                }
            }
        }

        let duplicate_ids = manifest_id_paths
            .iter()
            .filter(|(_, paths)| paths.len() > 1)
            .map(|(id, _)| id.clone())
            .collect::<BTreeSet<_>>();
        packages.retain(|package| !duplicate_ids.contains(&package.id));
        for id in duplicate_ids {
            for path in &manifest_id_paths[&id] {
                diagnostics.push(Diagnostic::new(
                    DiagnosticStage::Manifest,
                    path,
                    Some(&id),
                    "duplicate plugin identity in catalog",
                ));
            }
        }
        packages.sort_by(|left, right| left.id.cmp(&right.id));
        diagnostics.sort_by(|left, right| {
            left.package_path
                .cmp(&right.package_path)
                .then_with(|| left.stage.as_str().cmp(right.stage.as_str()))
                .then_with(|| left.message.cmp(&right.message))
        });
        Self {
            packages,
            diagnostics,
        }
    }
}

impl PluginRuntime {
    /// Validates a package completely before atomically installing or replacing it.
    ///
    /// The caller owns global enablement settings; this operation changes only
    /// admitted package bytes, so an update preserves the existing enabled state.
    /// Existing packages are selected by manifest identity and updated in place,
    /// including manually placed directories whose names differ from their IDs.
    ///
    /// # Errors
    ///
    /// Returns an error if package validation, compilation, staging, or atomic installation fails. An invalid update does not replace the installed package.
    pub fn install_or_update(&self, source: &Path, catalog_root: &Path) -> Result<Package, String> {
        self.install_with_receipt(source, catalog_root, None)
    }

    /// Installs staged bytes and host-written provenance in the same transaction.
    ///
    /// # Errors
    /// Returns validation, provenance, or filesystem errors without replacing a valid prior package.
    pub fn install_with_receipt(
        &self,
        source: &Path,
        catalog_root: &Path,
        receipt: Option<&InstallReceipt>,
    ) -> Result<Package, String> {
        let _lock = catalog_lock(catalog_root)?;
        let source_package = validated_package(source)?;
        self.compile(&source_package)
            .map_err(|diagnostic| diagnostic.attributed(Frontend::Headless))?;

        ensure_catalog_root(catalog_root)?;
        let installed = installed_package_path(catalog_root, &source_package.id)?;
        let replaced = installed.is_some();
        let target = installed.unwrap_or_else(|| catalog_root.join(&source_package.id));
        if !replaced {
            match fs::symlink_metadata(&target) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(format!("cannot inspect installed package target: {error}"));
                }
                Ok(_) => {
                    return Err(format!(
                        "package target {} is occupied by unrelated bytes",
                        target.display()
                    ));
                }
            }
        }
        let transaction = tempfile::Builder::new()
            .prefix(".mimir-plugin-install-")
            .tempdir_in(catalog_root.parent().unwrap_or_else(|| Path::new(".")))
            .map_err(|error| format!("cannot create package transaction: {error}"))?;
        let staged_path = transaction.path().join(&source_package.id);
        copy_package_tree(source, &staged_path)?;
        let staged_receipt = staged_path.join(INSTALL_RECEIPT_FILE_NAME);
        if staged_receipt.exists() {
            fs::remove_file(&staged_receipt)
                .map_err(|error| format!("cannot discard copied receipt: {error}"))?;
        }
        installation::prepare_receipt(receipt, &staged_path)?;
        let staged_package = validated_package(&staged_path)?;
        if staged_package.id != source_package.id
            || staged_package.version != source_package.version
        {
            return Err("package identity/version changed while staging installation".into());
        }
        self.compile(&staged_package)
            .map_err(|diagnostic| diagnostic.attributed(Frontend::Headless))?;

        // Once prior installed bytes move, persist the transaction directory so
        // failed rollback can never make TempDir cleanup delete the only copy.
        let transaction_path = transaction.keep();
        let previous = transaction_path.join("previous");
        if replaced {
            fs::rename(&target, &previous).map_err(|error| {
                format!("cannot stage installed package for replacement: {error}")
            })?;
        }

        if let Err(commit_error) = fs::rename(&staged_path, &target) {
            if replaced {
                fs::rename(&previous, &target).map_err(|rollback_error| {
                    format!(
                        "cannot commit package transaction: {commit_error}; rollback failed: {rollback_error}; prior package retained at {}",
                        previous.display()
                    )
                })?;
            }
            let _ = fs::remove_dir_all(&transaction_path);
            return Err(format!("cannot commit package transaction: {commit_error}"));
        }

        match validated_package(&target) {
            Ok(package) => {
                let _ = fs::remove_dir_all(&transaction_path);
                Ok(package)
            }
            Err(validation_error) => {
                let failed = transaction_path.join("failed");
                fs::rename(&target, &failed).map_err(|rollback_error| {
                    format!(
                        "committed package failed validation: {validation_error}; cannot preserve failed candidate for rollback: {rollback_error}; prior package retained at {}",
                        previous.display()
                    )
                })?;
                if replaced {
                    fs::rename(&previous, &target).map_err(|rollback_error| {
                        format!(
                            "committed package failed validation: {validation_error}; rollback failed: {rollback_error}; prior package retained at {}",
                            previous.display()
                        )
                    })?;
                }
                let _ = fs::remove_dir_all(&transaction_path);
                Err(format!(
                    "committed package failed validation and was rolled back: {validation_error}"
                ))
            }
        }
    }
}

fn ensure_catalog_root(root: &Path) -> Result<(), String> {
    match fs::symlink_metadata(root) {
        Ok(metadata) if !metadata.file_type().is_symlink() && metadata.is_dir() => Ok(()),
        Ok(_) => Err(format!(
            "catalog root {} must be an ordinary directory",
            root.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => fs::create_dir_all(root)
            .map_err(|error| format!("cannot create catalog root {}: {error}", root.display())),
        Err(error) => Err(format!(
            "cannot inspect catalog root {}: {error}",
            root.display()
        )),
    }
}

fn copy_package_tree(source: &Path, destination: &Path) -> Result<(), String> {
    fs::create_dir(destination).map_err(|error| {
        format!(
            "cannot create staged package {}: {error}",
            destination.display()
        )
    })?;
    for entry in fs::read_dir(source)
        .map_err(|error| format!("cannot enumerate package {}: {error}", source.display()))?
    {
        let entry = entry.map_err(|error| format!("cannot inspect package entry: {error}"))?;
        let metadata = entry
            .file_type()
            .map_err(|error| format!("cannot inspect package entry type: {error}"))?;
        let target = destination.join(entry.file_name());
        if metadata.is_dir() {
            copy_package_tree(&entry.path(), &target)?;
        } else if metadata.is_file() {
            fs::copy(entry.path(), &target).map_err(|error| {
                format!(
                    "cannot copy package file {}: {error}",
                    entry.path().display()
                )
            })?;
        } else {
            return Err(format!(
                "package entry {} must be an ordinary file or directory",
                entry.path().display()
            ));
        }
    }
    Ok(())
}

fn validated_package(path: &Path) -> Result<Package, String> {
    match validate_package(path) {
        PackageValidation::Valid(package) => Ok(*package),
        PackageValidation::Invalid { diagnostic, .. } => Err(format!(
            "stage={} path={}: {}",
            diagnostic.stage.as_str(),
            diagnostic.package_path.display(),
            diagnostic.message
        )),
    }
}

enum PackageValidation {
    Valid(Box<Package>),
    Invalid {
        diagnostic: Diagnostic,
        manifest_id: Option<String>,
    },
}

fn invalid(
    stage: DiagnosticStage,
    path: &Path,
    id: Option<&str>,
    message: impl Into<String>,
) -> PackageValidation {
    PackageValidation::Invalid {
        diagnostic: Diagnostic::new(stage, path, id, message),
        manifest_id: id.map(str::to_owned),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "manifest and artifact validation produce one attributed package admission result"
)]
fn validate_package(path: &Path) -> PackageValidation {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => {
            return invalid(
                DiagnosticStage::Catalog,
                path,
                None,
                format!("cannot inspect package: {error}"),
            );
        }
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return invalid(
            DiagnosticStage::Catalog,
            path,
            None,
            "package must be an ordinary directory",
        );
    }
    let manifest_path = path.join(MANIFEST_FILE_NAME);
    let manifest_metadata = match fs::symlink_metadata(&manifest_path) {
        Ok(metadata) => metadata,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                None,
                format!("cannot inspect {}: {error}", manifest_path.display()),
            );
        }
    };
    if manifest_metadata.file_type().is_symlink() || !manifest_metadata.is_file() {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            None,
            format!("{} must be an ordinary file", manifest_path.display()),
        );
    }
    let source = match fs::read_to_string(&manifest_path) {
        Ok(source) => source,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                None,
                format!("cannot read {}: {error}", manifest_path.display()),
            );
        }
    };
    let manifest: Manifest = match toml::from_str(&source) {
        Ok(manifest) => manifest,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                None,
                format!("invalid strict manifest: {error}"),
            );
        }
    };
    let id = manifest.id.as_str();
    if !valid_plugin_id(id) {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            "id must be a lowercase reverse-DNS identity with at least two labels",
        );
    }
    if manifest.manifest_version != SUPPORTED_MANIFEST_VERSION {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            format!(
                "unsupported manifest version {}; expected {}",
                manifest.manifest_version, SUPPORTED_MANIFEST_VERSION
            ),
        );
    }
    let version = match Version::parse(&manifest.version) {
        Ok(version) => version,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                Some(id),
                format!("author version is not SemVer: {error}"),
            );
        }
    };
    if let Err(error) = manifest.services.validate() {
        return invalid(DiagnosticStage::Manifest, path, Some(id), error);
    }
    let frontends = manifest.frontends.unwrap_or_else(|| Frontend::ALL.to_vec());
    if frontends.is_empty() {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            "frontends must not be empty",
        );
    }
    if frontends.iter().copied().collect::<BTreeSet<_>>().len() != frontends.len() {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            "frontends must not contain duplicates",
        );
    }
    let relative_artifact = Path::new(&manifest.artifact);
    if relative_artifact.is_absolute() || relative_artifact.as_os_str().is_empty() {
        return invalid(
            DiagnosticStage::Artifact,
            path,
            Some(id),
            "artifact must be a non-empty package-relative path",
        );
    }
    if relative_artifact
        .extension()
        .and_then(|extension| extension.to_str())
        != Some("wasm")
    {
        return invalid(
            DiagnosticStage::Artifact,
            path,
            Some(id),
            "artifact must have the .wasm extension",
        );
    }
    let canonical_package = match fs::canonicalize(path) {
        Ok(path) => path,
        Err(error) => {
            return invalid(
                DiagnosticStage::Artifact,
                path,
                Some(id),
                format!("cannot canonicalize package: {error}"),
            );
        }
    };
    let unresolved_artifact = path.join(relative_artifact);
    let artifact_metadata = match fs::symlink_metadata(&unresolved_artifact) {
        Ok(metadata) => metadata,
        Err(error) => {
            return invalid(
                DiagnosticStage::Artifact,
                path,
                Some(id),
                format!(
                    "cannot inspect artifact {}: {error}",
                    unresolved_artifact.display()
                ),
            );
        }
    };
    if artifact_metadata.file_type().is_symlink() || !artifact_metadata.is_file() {
        return invalid(
            DiagnosticStage::Artifact,
            path,
            Some(id),
            format!(
                "artifact {} must be an ordinary file",
                unresolved_artifact.display()
            ),
        );
    }
    let artifact = match fs::canonicalize(&unresolved_artifact) {
        Ok(artifact) => artifact,
        Err(error) => {
            return invalid(
                DiagnosticStage::Artifact,
                path,
                Some(id),
                format!("cannot canonicalize artifact: {error}"),
            );
        }
    };
    if !artifact.starts_with(&canonical_package) {
        return invalid(
            DiagnosticStage::Artifact,
            path,
            Some(id),
            "artifact resolves outside its canonical package directory",
        );
    }

    PackageValidation::Valid(Box::new(Package {
        lifetime: manifest.lifetime,
        id: manifest.id,
        version,
        artifact,
        frontends,

        configuration: manifest.configuration,
        configuration_schema: manifest.configuration_schema,
        package_path: canonical_package,
        manifest_path,
        metadata: PackageMetadata {
            name: manifest.name,
            description: manifest.description,
            authors: manifest.authors,
            homepage: manifest.homepage,
            license: manifest.license,
            keywords: manifest.keywords,
        },
        services: manifest.services,
    }))
}

#[must_use]
pub fn valid_plugin_id(id: &str) -> bool {
    let labels = id.split('.').collect::<Vec<_>>();
    labels.len() >= 2
        && labels.iter().all(|label| {
            let bytes = label.as_bytes();
            !bytes.is_empty()
                && bytes[0]
                    .is_ascii_lowercase()
                    .then_some(())
                    .or_else(|| bytes[0].is_ascii_digit().then_some(()))
                    .is_some()
                && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
                && bytes
                    .iter()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
        })
}

impl fmt::Display for Frontend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn install(root: &Path, directory: &str, manifest: &str, artifact: &str) {
        let package = root.join(directory);
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join(MANIFEST_FILE_NAME), manifest).unwrap();
        fs::write(package.join(artifact), b"component").unwrap();
    }

    fn manifest(id: &str) -> String {
        format!(
            "manifest_version = 1\nid = {id:?}\nversion = \"1.2.3\"\nartifact = \"plugin.wasm\"\n"
        )
    }

    #[test]
    fn valid_reverse_dns_identity_is_strict() {
        assert!(valid_plugin_id("com.example.plugin-2"));
        for invalid in [
            "plugin",
            "Com.example",
            "com..plugin",
            "com.-bad",
            "com.bad-",
            "com.bad_name",
        ] {
            assert!(!valid_plugin_id(invalid), "{invalid}");
        }
    }

    #[test]
    fn valid_packages_are_lexically_ordered_and_default_to_all_frontends() {
        let temp = tempfile::tempdir().unwrap();
        install(
            temp.path(),
            "org.example.zed",
            &manifest("org.example.zed"),
            "plugin.wasm",
        );
        install(
            temp.path(),
            "com.example.alpha",
            &format!(
                "{}configuration = {{ schema = \"settings-v1\", description = \"Example settings\" }}\n",
                manifest("com.example.alpha")
            ),
            "plugin.wasm",
        );

        let scan = CatalogScan::scan(temp.path());

        assert!(scan.diagnostics.is_empty());
        assert_eq!(
            scan.packages
                .iter()
                .map(|package| package.id.as_str())
                .collect::<Vec<_>>(),
            ["com.example.alpha", "org.example.zed"]
        );
        assert_eq!(scan.packages[0].frontends, Frontend::ALL);
        assert_eq!(
            scan.packages[0].configuration,
            Some(serde_json::json!({
                "description": "Example settings",
                "schema": "settings-v1"
            }))
        );
    }

    #[test]
    fn malformed_siblings_each_produce_diagnostics_without_hiding_valid_packages() {
        let temp = tempfile::tempdir().unwrap();
        install(
            temp.path(),
            "com.example.good",
            &manifest("com.example.good"),
            "plugin.wasm",
        );
        install(
            temp.path(),
            "com.example.unknown",
            &format!("{}unknown = true\n", manifest("com.example.unknown")),
            "plugin.wasm",
        );

        install(
            temp.path(),
            "com.example.legacy",
            &format!(
                "{}contract = \"mimir:plugin@0.1.0\"\ncapabilities = [\"tool-catalog\"]\n",
                manifest("com.example.legacy")
            ),
            "plugin.wasm",
        );

        let scan = CatalogScan::scan(temp.path());

        assert_eq!(scan.packages.len(), 1);
        assert_eq!(scan.diagnostics.len(), 2);
        assert!(
            scan.diagnostics
                .iter()
                .any(|diagnostic| diagnostic.stage == DiagnosticStage::Manifest)
        );
        assert!(
            scan.diagnostics
                .iter()
                .all(|diagnostic| diagnostic.stage == DiagnosticStage::Manifest)
        );
    }

    #[test]
    fn receipt_reinstall_and_remove_preserve_user_data() {
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let source_root = temp.path().join("source");
        let id = "dev.example.receipt";
        install(&source_root, id, &manifest(id), "plugin.wasm");
        let source = source_root.join(id);
        fs::write(
            source.join("plugin.wasm"),
            mimir_test_support::guest("tool_catalog"),
        )
        .unwrap();
        fs::write(
            source.join(INSTALL_RECEIPT_FILE_NAME),
            "package-supplied junk",
        )
        .unwrap();
        let receipt = InstallReceipt {
            requested: "./source".into(),
            resolved: source.display().to_string(),
            archive_sha256: None,
        };
        let runtime = PluginRuntime::new(None).unwrap();
        let package = runtime
            .install_with_receipt(&source, &catalog, Some(&receipt))
            .unwrap();
        assert_eq!(
            InstallReceipt::read(&package.package_path).unwrap(),
            Some(receipt)
        );
        // Installing an installed local directory must not inherit stale provenance.
        runtime
            .install_or_update(&package.package_path, &catalog)
            .unwrap();
        assert_eq!(InstallReceipt::read(&package.package_path).unwrap(), None);
        assert_eq!(CatalogScan::scan(&catalog).packages.len(), 1);
        assert!(CatalogScan::scan(&catalog).diagnostics.is_empty());
        fs::write(temp.path().join("settings.json"), "settings").unwrap();
        fs::create_dir(temp.path().join("plugin-state")).unwrap();
        fs::write(temp.path().join("plugin-state/value"), "state").unwrap();
        runtime.remove_package(id, &catalog).unwrap();
        assert!(!package.package_path.exists());
        assert_eq!(
            fs::read_to_string(temp.path().join("settings.json")).unwrap(),
            "settings"
        );
        assert_eq!(
            fs::read_to_string(temp.path().join("plugin-state/value")).unwrap(),
            "state"
        );
        assert!(runtime.remove_package("../escape", &catalog).is_err());
    }

    #[test]
    fn managed_update_validates_before_replacing_installed_bytes() {
        static COMPONENT: std::sync::LazyLock<Vec<u8>> =
            std::sync::LazyLock::new(|| mimir_test_support::guest("tool_catalog"));
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let initial_root = temp.path().join("initial");
        let update_root = temp.path().join("update");
        let id = "com.example.transactional";
        install(&initial_root, id, &manifest(id), "plugin.wasm");
        fs::write(
            initial_root.join(id).join("plugin.wasm"),
            COMPONENT.as_slice(),
        )
        .unwrap();

        let runtime = PluginRuntime::new(None).unwrap();
        let installed = runtime
            .install_or_update(&initial_root.join(id), &catalog)
            .unwrap();
        let installed_bytes = fs::read(&installed.artifact).unwrap();

        install(
            &update_root,
            id,
            &manifest(id).replace("1.2.3", "2.0.0"),
            "plugin.wasm",
        );
        fs::write(update_root.join(id).join("plugin.wasm"), b"not a component").unwrap();
        let error = runtime
            .install_or_update(&update_root.join(id), &catalog)
            .unwrap_err();

        assert!(error.contains("cannot compile Component Model artifact"));
        assert_eq!(
            fs::read(catalog.join(id).join("plugin.wasm")).unwrap(),
            installed_bytes
        );
        assert_eq!(
            CatalogScan::scan(&catalog).packages[0].version,
            Version::new(1, 2, 3)
        );
    }

    #[test]
    fn manifest_names_packages_and_artifact_escape_is_rejected() {
        let temp = tempfile::tempdir().unwrap();
        install(
            temp.path(),
            "com.example.wrong",
            &manifest("com.example.other"),
            "plugin.wasm",
        );
        let outside = temp.path().join("outside.wasm");
        fs::write(&outside, b"outside").unwrap();
        let escape = temp.path().join("com.example.escape");
        fs::create_dir_all(&escape).unwrap();
        fs::write(
            escape.join(MANIFEST_FILE_NAME),
            manifest("com.example.escape").replace("plugin.wasm", "../outside.wasm"),
        )
        .unwrap();

        let scan = CatalogScan::scan(temp.path());

        assert_eq!(scan.packages.len(), 1);
        assert_eq!(scan.packages[0].id, "com.example.other");
        assert!(
            scan.diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("outside"))
        );
    }
}
