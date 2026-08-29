use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use fs2::FileExt;
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, MountId, ServiceKey, UseGate,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::Frontend;

pub const CONFIGURATION_CAPABILITY: &str = "configuration";
pub const OPERATION_CONTEXT_CAPABILITY: &str = "operation-context";
pub const DIAGNOSTICS_CAPABILITY: &str = "diagnostics";
pub const PRIVATE_STORAGE_CAPABILITY: &str = "private-storage";

pub const CONFIGURATION_SERVICE: ServiceKey<ConfigurationService> =
    ServiceKey::new("mimir.plugin.configuration");
pub const OPERATION_CONTEXT_SERVICE: ServiceKey<OperationContextService> =
    ServiceKey::new("mimir.plugin.operation-context");
pub const DIAGNOSTICS_SERVICE: ServiceKey<DiagnosticsService> =
    ServiceKey::new("mimir.plugin.diagnostics");
pub const PRIVATE_STORAGE_SERVICE: ServiceKey<PrivateStorageService> =
    ServiceKey::new("mimir.plugin.private-storage");

/// Marker for the immutable per-package configuration carried by the guest adapter.
#[derive(Clone, Copy, Debug)]
pub struct ConfigurationService;

/// Safe immutable values visible to one activation or capability call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperationSnapshot {
    pub frontend: Frontend,
    pub session_id: String,
    pub workspace_id: String,
    pub operation_id: String,
    pub deadline_remaining_ms: Option<u64>,
    pub cancelled: bool,
    pub available_capabilities: Vec<String>,
}

#[derive(Clone)]
pub struct OperationContextService {
    frontend: Frontend,
    session_id: Arc<str>,
    workspace_id: Arc<str>,
}

impl std::fmt::Debug for OperationContextService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OperationContextService")
            .field("frontend", &self.frontend)
            .field("session_id", &self.session_id)
            .field("workspace_id", &self.workspace_id)
            .finish()
    }
}

impl OperationContextService {
    fn new(frontend: Frontend, session_identity: &str, workspace_identity: &str) -> Self {
        Self {
            frontend,
            session_id: opaque_id("session", session_identity.as_bytes()).into(),
            workspace_id: opaque_id("workspace", workspace_identity.as_bytes()).into(),
        }
    }

    pub(crate) fn activation(
        &self,
        plugin_id: &str,
        owner: MountId,
        generation: u64,
        capabilities: &[String],
        gate: UseGate,
        deadline: Option<tokio::time::Instant>,
    ) -> OperationContext {
        let mut available_capabilities = capabilities.to_vec();
        available_capabilities.sort();
        available_capabilities.dedup();
        OperationContext {
            frontend: self.frontend,
            session_id: self.session_id.clone(),
            workspace_id: self.workspace_id.clone(),
            operation_id: opaque_id(
                "operation",
                format!("{plugin_id}:{owner}:{generation}").as_bytes(),
            )
            .into(),
            plugin_id: plugin_id.into(),
            owner,
            generation,
            available_capabilities: available_capabilities.into(),
            gate,
            deadline,
        }
    }
}

#[derive(Clone)]
pub(crate) struct OperationContext {
    frontend: Frontend,
    session_id: Arc<str>,
    workspace_id: Arc<str>,
    operation_id: Arc<str>,
    plugin_id: Arc<str>,
    owner: MountId,
    generation: u64,
    available_capabilities: Arc<[String]>,
    gate: UseGate,
    deadline: Option<tokio::time::Instant>,
}

impl OperationContext {
    pub(crate) fn snapshot(&self) -> OperationSnapshot {
        OperationSnapshot {
            frontend: self.frontend,
            session_id: self.session_id.to_string(),
            workspace_id: self.workspace_id.to_string(),
            operation_id: self.operation_id.to_string(),
            deadline_remaining_ms: self.deadline.map(|deadline| {
                u64::try_from(
                    deadline
                        .saturating_duration_since(tokio::time::Instant::now())
                        .as_millis(),
                )
                .unwrap_or(u64::MAX)
            }),
            cancelled: self.is_cancelled(),
            available_capabilities: self.available_capabilities.to_vec(),
        }
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        !self.gate.is_accepting()
            || self
                .deadline
                .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
    }
}

fn opaque_id(kind: &str, source: &[u8]) -> String {
    let digest = Sha256::digest(source);
    let mut value = String::with_capacity(kind.len() + 1 + 32);
    value.push_str(kind);
    value.push('-');
    for byte in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(value, "{byte:02x}");
    }
    value
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticSeverity {
    Info,
    Warning,
    Error,
}

impl DiagnosticSeverity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FoundationDiagnostic {
    pub plugin_id: String,
    pub owner: MountId,
    pub generation: u64,
    pub operation_id: String,
    pub severity: DiagnosticSeverity,
    pub code: String,
    pub message: String,
}

impl FoundationDiagnostic {
    pub fn attributed(&self, frontend: Frontend) -> String {
        format!(
            "plugin={} frontend={} stage=diagnostic owner={} generation={} operation={} severity={} code={}: {}",
            self.plugin_id,
            frontend.as_str(),
            self.owner,
            self.generation,
            self.operation_id,
            self.severity.as_str(),
            self.code,
            self.message,
        )
    }
}

#[derive(Clone, Default)]
pub struct DiagnosticsService {
    entries: Arc<Mutex<Vec<FoundationDiagnostic>>>,
}

impl std::fmt::Debug for DiagnosticsService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DiagnosticsService")
            .finish_non_exhaustive()
    }
}

impl DiagnosticsService {
    pub(crate) fn emit(
        &self,
        context: &OperationContext,
        severity: DiagnosticSeverity,
        code: String,
        message: String,
    ) {
        let diagnostic = FoundationDiagnostic {
            plugin_id: context.plugin_id.to_string(),
            owner: context.owner,
            generation: context.generation,
            operation_id: context.operation_id.to_string(),
            severity,
            code,
            message,
        };
        self.entries
            .lock()
            .expect("foundation diagnostics lock")
            .push(diagnostic);
    }

    fn take_for(&self, plugin_id: &str) -> Vec<FoundationDiagnostic> {
        let mut entries = self.entries.lock().expect("foundation diagnostics lock");
        let mut retained = Vec::with_capacity(entries.len());
        let mut selected = Vec::new();
        for diagnostic in entries.drain(..) {
            if diagnostic.plugin_id == plugin_id {
                selected.push(diagnostic);
            } else {
                retained.push(diagnostic);
            }
        }
        *entries = retained;
        selected
    }
}

pub const DEFAULT_STORAGE_QUOTA_BYTES: u64 = 1024 * 1024;
pub const DEFAULT_STORAGE_VALUE_BYTES: u64 = 256 * 1024;
const MAX_STORAGE_KEY_BYTES: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StorageScope {
    Global,
    Workspace,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StorageEntry {
    pub revision: u64,
    pub value: Vec<u8>,
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum StorageError {
    #[error("storage key is invalid")]
    InvalidKey,
    #[error("storage revision conflict; current revision is {current:?}")]
    RevisionConflict { current: Option<u64> },
    #[error("storage quota exceeded")]
    QuotaExceeded,
    #[error("private storage is unavailable: {0}")]
    Unavailable(String),
}

#[derive(Clone)]
pub struct PrivateStorageService {
    root: Arc<PathBuf>,
    workspace_id: Arc<str>,
    quota_bytes: u64,
    value_bytes: u64,
}

impl std::fmt::Debug for PrivateStorageService {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrivateStorageService")
            .field("quota_bytes", &self.quota_bytes)
            .field("value_bytes", &self.value_bytes)
            .finish_non_exhaustive()
    }
}

impl PrivateStorageService {
    fn new(root: PathBuf, workspace_identity: &str) -> Self {
        Self {
            root: Arc::new(root),
            workspace_id: opaque_id("workspace", workspace_identity.as_bytes()).into(),
            quota_bytes: DEFAULT_STORAGE_QUOTA_BYTES,
            value_bytes: DEFAULT_STORAGE_VALUE_BYTES,
        }
    }

    #[cfg(test)]
    fn with_limits(mut self, quota_bytes: u64, value_bytes: u64) -> Self {
        self.quota_bytes = quota_bytes;
        self.value_bytes = value_bytes;
        self
    }

    pub(crate) fn get(
        &self,
        plugin_id: &str,
        scope: StorageScope,
        key: &str,
    ) -> Result<Option<StorageEntry>, StorageError> {
        validate_storage_key(key)?;
        self.with_namespace(plugin_id, scope, |store| {
            Ok(store.entries.get(key).cloned())
        })
    }

    pub(crate) fn put(
        &self,
        plugin_id: &str,
        scope: StorageScope,
        key: &str,
        expected_revision: u64,
        value: Vec<u8>,
    ) -> Result<u64, StorageError> {
        validate_storage_key(key)?;
        if u64::try_from(value.len()).unwrap_or(u64::MAX) > self.value_bytes {
            return Err(StorageError::QuotaExceeded);
        }
        self.with_namespace_mut(plugin_id, scope, |store| {
            let current = store.entries.get(key).map(|entry| entry.revision);
            if current.unwrap_or(0) != expected_revision {
                return Err(StorageError::RevisionConflict { current });
            }
            let revision = store.next_revision;
            let next_revision = revision
                .checked_add(1)
                .ok_or(StorageError::RevisionConflict { current })?;
            let mut candidate = store.clone();
            candidate.next_revision = next_revision;
            candidate
                .entries
                .insert(key.to_string(), StorageEntry { revision, value });
            if persisted_size(&candidate)? > self.quota_bytes {
                return Err(StorageError::QuotaExceeded);
            }
            *store = candidate;
            Ok(revision)
        })
    }

    pub(crate) fn delete(
        &self,
        plugin_id: &str,
        scope: StorageScope,
        key: &str,
        expected_revision: u64,
    ) -> Result<(), StorageError> {
        validate_storage_key(key)?;
        self.with_namespace_mut(plugin_id, scope, |store| {
            let current = store.entries.get(key).map(|entry| entry.revision);
            if current != Some(expected_revision) {
                return Err(StorageError::RevisionConflict { current });
            }
            store.entries.remove(key);
            Ok(())
        })
    }

    fn namespace_path(
        &self,
        plugin_id: &str,
        scope: StorageScope,
    ) -> Result<PathBuf, StorageError> {
        if !crate::valid_plugin_id(plugin_id) {
            return Err(StorageError::Unavailable(
                "host supplied an invalid plugin identity".to_string(),
            ));
        }
        let scope = match scope {
            StorageScope::Global => PathBuf::from("global"),
            StorageScope::Workspace => PathBuf::from("workspaces").join(self.workspace_id.as_ref()),
        };
        Ok(self.root.join(plugin_id).join(scope))
    }

    fn with_namespace<T>(
        &self,
        plugin_id: &str,
        scope: StorageScope,
        operation: impl FnOnce(&StoredNamespace) -> Result<T, StorageError>,
    ) -> Result<T, StorageError> {
        let directory = self.namespace_path(plugin_id, scope)?;
        fs::create_dir_all(&directory).map_err(storage_io)?;
        let lock = lock_namespace(&directory)?;
        let store = read_namespace(&directory)?;
        let result = operation(&store);
        drop(lock);
        result
    }

    fn with_namespace_mut<T>(
        &self,
        plugin_id: &str,
        scope: StorageScope,
        operation: impl FnOnce(&mut StoredNamespace) -> Result<T, StorageError>,
    ) -> Result<T, StorageError> {
        let directory = self.namespace_path(plugin_id, scope)?;
        fs::create_dir_all(&directory).map_err(storage_io)?;
        let lock = lock_namespace(&directory)?;
        let mut store = read_namespace(&directory)?;
        let result = operation(&mut store)?;
        write_namespace(&directory, &store)?;
        drop(lock);
        Ok(result)
    }
}

fn validate_storage_key(key: &str) -> Result<(), StorageError> {
    if key.is_empty()
        || key == "."
        || key == ".."
        || key.len() > MAX_STORAGE_KEY_BYTES
        || !key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(StorageError::InvalidKey);
    }
    Ok(())
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct StoredNamespace {
    next_revision: u64,
    entries: BTreeMap<String, StorageEntry>,
}

impl Default for StoredNamespace {
    fn default() -> Self {
        Self {
            next_revision: 1,
            entries: BTreeMap::new(),
        }
    }
}

fn persisted_size(store: &StoredNamespace) -> Result<u64, StorageError> {
    serde_json::to_vec(store)
        .map(|bytes| u64::try_from(bytes.len()).unwrap_or(u64::MAX))
        .map_err(|error| StorageError::Unavailable(error.to_string()))
}

impl Serialize for StorageEntry {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        StoredEntryRef {
            revision: self.revision,
            value: &self.value,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for StorageEntry {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let entry = StoredEntryOwned::deserialize(deserializer)?;
        Ok(Self {
            revision: entry.revision,
            value: entry.value,
        })
    }
}

#[derive(Serialize)]
#[serde(deny_unknown_fields)]
struct StoredEntryRef<'a> {
    revision: u64,
    value: &'a [u8],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredEntryOwned {
    revision: u64,
    value: Vec<u8>,
}

fn lock_namespace(directory: &Path) -> Result<File, StorageError> {
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(directory.join("store.lock"))
        .map_err(storage_io)?;
    lock.lock_exclusive().map_err(storage_io)?;
    Ok(lock)
}

fn read_namespace(directory: &Path) -> Result<StoredNamespace, StorageError> {
    let path = directory.join("store.json");
    let mut file = match File::open(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(StoredNamespace::default());
        }
        Err(error) => return Err(storage_io(error)),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(storage_io)?;
    serde_json::from_slice(&bytes).map_err(|error| StorageError::Unavailable(error.to_string()))
}

fn write_namespace(directory: &Path, store: &StoredNamespace) -> Result<(), StorageError> {
    let bytes =
        serde_json::to_vec(store).map_err(|error| StorageError::Unavailable(error.to_string()))?;
    let mut temporary = tempfile::NamedTempFile::new_in(directory).map_err(storage_io)?;
    temporary.write_all(&bytes).map_err(storage_io)?;
    temporary.as_file().sync_all().map_err(storage_io)?;
    temporary
        .persist(directory.join("store.json"))
        .map_err(|error| storage_io(error.error))?;
    #[cfg(unix)]
    File::open(directory)
        .and_then(|directory| directory.sync_all())
        .map_err(storage_io)?;
    Ok(())
}

fn storage_io(error: std::io::Error) -> StorageError {
    StorageError::Unavailable(error.to_string())
}

/// Session root that provides all foundation capabilities through the Context.
#[derive(Clone, Debug)]
pub struct FoundationHost {
    configuration: ConfigurationService,
    operation_context: OperationContextService,
    diagnostics: DiagnosticsService,
    private_storage: PrivateStorageService,
}

impl FoundationHost {
    pub fn new(
        storage_root: PathBuf,
        frontend: Frontend,
        session_identity: &str,
        workspace_identity: &str,
    ) -> Self {
        Self {
            configuration: ConfigurationService,
            operation_context: OperationContextService::new(
                frontend,
                session_identity,
                workspace_identity,
            ),
            diagnostics: DiagnosticsService::default(),
            private_storage: PrivateStorageService::new(storage_root, workspace_identity),
        }
    }

    pub fn take_diagnostics(&self, plugin_id: &str) -> Vec<FoundationDiagnostic> {
        self.diagnostics.take_for(plugin_id)
    }
}

#[async_trait]
impl Component for FoundationHost {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
            .provide(CONFIGURATION_SERVICE)
            .provide(OPERATION_CONTEXT_SERVICE)
            .provide(DIAGNOSTICS_SERVICE)
            .provide(PRIVATE_STORAGE_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(CONFIGURATION_SERVICE, self.configuration)
            .await?;
        scope
            .provide(OPERATION_CONTEXT_SERVICE, self.operation_context.clone())
            .await?;
        scope
            .provide(DIAGNOSTICS_SERVICE, self.diagnostics.clone())
            .await?;
        scope
            .provide(PRIVATE_STORAGE_SERVICE, self.private_storage.clone())
            .await?;
        Ok(())
    }
}

pub(crate) fn foundation_requirements(capabilities: &[String]) -> ComponentSpec {
    let capabilities = capabilities
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let mut spec = ComponentSpec::new();

    if capabilities.iter().any(|capability| {
        matches!(
            *capability,
            CONFIGURATION_CAPABILITY
                | OPERATION_CONTEXT_CAPABILITY
                | DIAGNOSTICS_CAPABILITY
                | PRIVATE_STORAGE_CAPABILITY
        )
    }) {
        spec = spec.require(OPERATION_CONTEXT_SERVICE);
    }
    if capabilities.contains(CONFIGURATION_CAPABILITY) {
        spec = spec.require(CONFIGURATION_SERVICE);
    }
    if capabilities.contains(DIAGNOSTICS_CAPABILITY) {
        spec = spec.require(DIAGNOSTICS_SERVICE);
    }
    if capabilities.contains(PRIVATE_STORAGE_CAPABILITY) {
        spec = spec.require(PRIVATE_STORAGE_SERVICE);
    }
    spec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_isolated_by_plugin_and_explicit_scope() {
        let temp = tempfile::tempdir().unwrap();
        let storage = PrivateStorageService::new(temp.path().to_path_buf(), "workspace-a");
        let first = "com.example.first";
        let second = "com.example.second";

        assert_eq!(
            storage.put(first, StorageScope::Global, "key", 0, b"global".to_vec()),
            Ok(1)
        );
        assert_eq!(
            storage.put(
                first,
                StorageScope::Workspace,
                "key",
                0,
                b"workspace".to_vec()
            ),
            Ok(1)
        );
        assert_eq!(storage.get(second, StorageScope::Global, "key"), Ok(None));
        assert_eq!(
            storage.get(first, StorageScope::Global, "key").unwrap(),
            Some(StorageEntry {
                revision: 1,
                value: b"global".to_vec(),
            })
        );
        assert_eq!(
            storage.get(first, StorageScope::Workspace, "key").unwrap(),
            Some(StorageEntry {
                revision: 1,
                value: b"workspace".to_vec(),
            })
        );
    }

    #[test]
    fn storage_persists_across_service_recreation_and_never_uses_canonical_stores() {
        let temp = tempfile::tempdir().unwrap();
        let canonical = temp.path().join("usage.jsonl");
        fs::write(&canonical, b"canonical").unwrap();
        let root = temp.path().join("plugin-data");
        let first = PrivateStorageService::new(root.clone(), "workspace-a");
        first
            .put(
                "com.example.plugin",
                StorageScope::Global,
                "durable",
                0,
                b"value".to_vec(),
            )
            .unwrap();
        drop(first);

        let second = PrivateStorageService::new(root, "workspace-a");
        assert_eq!(
            second
                .get("com.example.plugin", StorageScope::Global, "durable")
                .unwrap()
                .unwrap()
                .value,
            b"value"
        );
        assert_eq!(fs::read(canonical).unwrap(), b"canonical");
    }

    #[test]
    fn revision_and_quota_failures_leave_existing_value_unchanged() {
        let temp = tempfile::tempdir().unwrap();
        let storage =
            PrivateStorageService::new(temp.path().to_path_buf(), "workspace").with_limits(90, 6);
        let plugin = "com.example.plugin";
        assert_eq!(
            storage.put(plugin, StorageScope::Global, "key", 0, b"one".to_vec()),
            Ok(1)
        );
        assert_eq!(
            storage.put(plugin, StorageScope::Global, "key", 0, b"stale".to_vec()),
            Err(StorageError::RevisionConflict { current: Some(1) })
        );
        assert_eq!(
            storage.put(plugin, StorageScope::Global, "large", 0, vec![0; 7]),
            Err(StorageError::QuotaExceeded)
        );
        assert_eq!(
            storage.put(plugin, StorageScope::Global, "other", 0, vec![0; 6]),
            Err(StorageError::QuotaExceeded)
        );
        assert_eq!(
            storage.get(plugin, StorageScope::Global, "key").unwrap(),
            Some(StorageEntry {
                revision: 1,
                value: b"one".to_vec(),
            })
        );
    }
    #[test]
    fn revisions_never_repeat_across_delete_and_recreate() {
        let temp = tempfile::tempdir().unwrap();
        let storage = PrivateStorageService::new(temp.path().to_path_buf(), "workspace");
        let plugin = "com.example.plugin";

        assert_eq!(
            storage.put(plugin, StorageScope::Global, "key", 0, b"first".to_vec()),
            Ok(1)
        );
        assert_eq!(
            storage.delete(plugin, StorageScope::Global, "key", 1),
            Ok(())
        );
        assert_eq!(
            storage.put(plugin, StorageScope::Global, "key", 0, b"second".to_vec()),
            Ok(2)
        );
        assert_eq!(
            storage.put(plugin, StorageScope::Global, "key", 1, b"stale".to_vec()),
            Err(StorageError::RevisionConflict { current: Some(2) })
        );
        assert_eq!(
            storage.get(plugin, StorageScope::Global, "key").unwrap(),
            Some(StorageEntry {
                revision: 2,
                value: b"second".to_vec(),
            })
        );
    }

    #[test]
    fn storage_quota_charges_keys_and_empty_entries() {
        let temp = tempfile::tempdir().unwrap();
        let storage =
            PrivateStorageService::new(temp.path().to_path_buf(), "workspace").with_limits(96, 6);
        let plugin = "com.example.plugin";

        assert_eq!(
            storage.put(plugin, StorageScope::Global, "entry-0", 0, Vec::new()),
            Ok(1)
        );
        assert_eq!(
            storage.put(plugin, StorageScope::Global, "entry-1", 0, Vec::new()),
            Err(StorageError::QuotaExceeded)
        );
        assert_eq!(
            storage
                .get(plugin, StorageScope::Global, "entry-0")
                .unwrap(),
            Some(StorageEntry {
                revision: 1,
                value: Vec::new(),
            })
        );
    }

    #[test]
    fn opaque_id_contains_no_source_identity_or_path() {
        let session = opaque_id("session", b"session-secret");
        let workspace = opaque_id("workspace", b"/workspace/private/project");
        assert!(!session.contains("session-secret"));
        assert!(!workspace.contains("/workspace/private/project"));
        assert!(session.starts_with("session-"));
        assert!(workspace.starts_with("workspace-"));
    }
}
