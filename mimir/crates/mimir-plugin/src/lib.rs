//! Strict package discovery for Mimir's sole post-install plugin carrier.
//!
//! This crate validates the global package format. Product selection, project
//! trust, settings precedence, and frontend presentation remain application
//! policy owned by `mimir-cli`.

mod agent_runtime;

mod carrier;
mod foundation;
mod host_system;

mod mcp_runtime;

mod model_runtime;
mod service_registry;

mod state;

mod tui;

#[cfg(test)]
mod carrier_tests;

pub use agent_runtime::{
    AgentRun, AgentRunBrief, AgentRunCallContext, AgentRunContinuation, AgentRunObservation,
    AgentRunOutcome, AgentRunRequest, AgentRunStatus, AgentRunUsage,
};

pub use carrier::{
    AGENT_RUNTIME_SERVICE, AgentInterceptionRegistration, AgentInterceptionService,
    AgentProfileRegistration, AgentRuntimeService, CarrierDiagnostic, CarrierStage,
    GuestAgentBackgroundHint, GuestAgentInterceptorCallback, GuestAgentIsolation,
    GuestAgentProfile, GuestComponent, GuestHumanCommandCallback, GuestInterceptor,
    GuestModelStreamNext, GuestObservation, GuestObservationSource, GuestToolExecutionNext,
    HUMAN_COMMANDS_SERVICE, HumanCommandArgument, HumanCommandDescriptor, HumanCommandRegistration,
    HumanCommandsService, InstanceFactory, MountedPlugin, PluginRuntime,
    SessionObservationRegistration, SessionObservationService, TOOL_CATALOG_SERVICE,
    ToolCatalogDescriptor, ToolCatalogMutation, ToolCatalogRegistration, ToolCatalogService,
    agent_types, human_command_handler, human_commands, session_observation, tool_catalog,
};

pub use foundation::{
    DiagnosticSeverity, FoundationDiagnostic, FoundationHost, OperationSnapshot,
    PROMPT_CONTEXT_SERVICE,
};
pub use host_system::{HOST_SYSTEM_RECOVERY_LIMITATIONS, HOST_SYSTEM_SERVICE, HostSystemService};

pub use mcp_runtime::{
    MCP_RUNTIME_MAX_CONCURRENT_OPERATIONS, MCP_RUNTIME_MAX_OWNED_OPERATIONS,
    MCP_RUNTIME_MAX_PULL_EVENTS, MCP_RUNTIME_SERVICE, MCP_RUNTIME_STREAM_CAPACITY, McpCallContext,
    McpCancellation, McpCapabilities, McpProgress, McpPull, McpRequest, McpResponse,
    McpRuntimeService, McpServerDescriptor, McpTerminal,
};

pub use model_runtime::{
    MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES, MODEL_RUNTIME_MAX_PULL_EVENTS, MODEL_RUNTIME_SERVICE,
    MODEL_RUNTIME_STREAM_CAPACITY, ModelCallContext, ModelCancellation, ModelCapabilities,
    ModelDescriptor, ModelEventStream, ModelPull, ModelRuntimeService, ModelTerminal,
};
pub use state::{
    PLUGIN_STATE_KEY_BYTES, PLUGIN_STATE_NAMESPACE_BYTES, PLUGIN_STATE_VALUE_BYTES,
    PluginStateService, StateCursor, StateEntry, StateError, StateMutation, StateMutationResult,
    StateScope,
};

pub use tui::{
    ContributionGeneration, Emphasis, FocusTarget, HostFocus, HostFrame, HostInputState, HostSlot,
    HostSlotHeights, InputDisposition, InputHandlerId, InputKey, InputModifiers, InputOutcome,
    LayoutClass, MAX_SCENE_HEIGHT, MAX_SCENE_WIDTH, PanelRole, PointerAction, PreparedScene,
    PreparedSurface, Question, QuestionAnswer, QuestionChoice, QuestionHandle, ResponsiveScenes,
    SceneBlock, SceneBounds, SceneCallback, SceneLine, SceneRect, SceneSnapshot, SceneSpan,
    SurfaceContribution, SurfaceKind, SurfaceRefresh, TUI_BROKER_SERVICE, Tone, TuiBrokerError,
    TuiBrokerService, TuiDiagnostic, TuiInput, TuiInputHandler, TuiOwner, TuiRegistration,
};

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

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tui => "tui",
            Self::Headless => "headless",
            Self::Acp => "acp",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticStage {
    Catalog,
    Manifest,
    Artifact,
}

impl DiagnosticStage {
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

    pub configuration: Option<serde_json::Value>,
    pub package_path: PathBuf,
    pub manifest_path: PathBuf,
}

#[derive(Debug, Default)]
pub struct CatalogScan {
    pub packages: Vec<Package>,
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    manifest_version: u32,
    id: String,
    version: String,
    artifact: String,
    frontends: Option<Vec<Frontend>>,

    configuration: Option<serde_json::Value>,
}

impl CatalogScan {
    /// Enumerates and validates one approved global catalog root.
    pub fn scan(root: &Path) -> Self {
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
                    packages.push(package);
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
    pub fn install_or_update(&self, source: &Path, catalog_root: &Path) -> Result<Package, String> {
        let source_package = validated_package(source)?;
        self.compile(&source_package)
            .map_err(|diagnostic| diagnostic.attributed(Frontend::Headless))?;

        ensure_catalog_root(catalog_root)?;
        let transaction = tempfile::Builder::new()
            .prefix(".mimir-plugin-install-")
            .tempdir_in(catalog_root)
            .map_err(|error| format!("cannot create package transaction: {error}"))?;
        let staged_path = transaction.path().join(&source_package.id);
        copy_package_tree(source, &staged_path)?;
        let staged_package = validated_package(&staged_path)?;
        self.compile(&staged_package)
            .map_err(|diagnostic| diagnostic.attributed(Frontend::Headless))?;

        let target = catalog_root.join(&source_package.id);
        let replaced = match fs::symlink_metadata(&target) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() || !metadata.is_dir() {
                    return Err(format!(
                        "installed package target {} is not an ordinary directory",
                        target.display()
                    ));
                }
                true
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(format!("cannot inspect installed package target: {error}")),
        };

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
        PackageValidation::Valid(package) => Ok(package),
        PackageValidation::Invalid { diagnostic, .. } => Err(format!(
            "stage={} path={}: {}",
            diagnostic.stage.as_str(),
            diagnostic.package_path.display(),
            diagnostic.message
        )),
    }
}

enum PackageValidation {
    Valid(Package),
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
    let Some(directory_id) = path.file_name().and_then(|name| name.to_str()) else {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            None,
            "package directory name must be UTF-8",
        );
    };
    let manifest_path = path.join(MANIFEST_FILE_NAME);
    let manifest_metadata = match fs::symlink_metadata(&manifest_path) {
        Ok(metadata) => metadata,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                Some(directory_id),
                format!("cannot inspect {}: {error}", manifest_path.display()),
            );
        }
    };
    if manifest_metadata.file_type().is_symlink() || !manifest_metadata.is_file() {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(directory_id),
            format!("{} must be an ordinary file", manifest_path.display()),
        );
    }
    let source = match fs::read_to_string(&manifest_path) {
        Ok(source) => source,
        Err(error) => {
            return invalid(
                DiagnosticStage::Manifest,
                path,
                Some(directory_id),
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
                Some(directory_id),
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
    if directory_id != id {
        return invalid(
            DiagnosticStage::Manifest,
            path,
            Some(id),
            format!("directory identity {directory_id:?} does not match manifest identity"),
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

    PackageValidation::Valid(Package {
        id: manifest.id,
        version,
        artifact,
        frontends,

        configuration: manifest.configuration,
        package_path: canonical_package,
        manifest_path,
    })
}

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
    fn managed_update_validates_before_replacing_installed_bytes() {
        const COMPONENT: &[u8] = include_bytes!("tool_catalog_guest.wasm");
        let temp = tempfile::tempdir().unwrap();
        let catalog = temp.path().join("catalog");
        let initial_root = temp.path().join("initial");
        let update_root = temp.path().join("update");
        let id = "com.example.transactional";
        install(&initial_root, id, &manifest(id), "plugin.wasm");
        fs::write(initial_root.join(id).join("plugin.wasm"), COMPONENT).unwrap();

        let runtime = PluginRuntime::new().unwrap();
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
    fn directory_mismatch_and_artifact_escape_are_rejected() {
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

        assert!(scan.packages.is_empty());
        assert!(
            scan.diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("does not match"))
        );
        assert!(
            scan.diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains("outside"))
        );
    }
}
