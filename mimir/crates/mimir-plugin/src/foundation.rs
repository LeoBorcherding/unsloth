use std::{
    collections::BTreeMap,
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

use crate::{
    Frontend,
    host_system::{HOST_SYSTEM_SERVICE, HostSystemService},
};

pub(crate) const PLUGIN_RUNTIME_SERVICE: ServiceKey<PluginRuntimeService> =
    ServiceKey::new("mimir.plugin-runtime");
pub(crate) const PLUGIN_STATE_SERVICE: ServiceKey<PrivateStorageService> =
    ServiceKey::new("mimir.plugin-state");

pub const PROMPT_CONTEXT_SERVICE: ServiceKey<mimir_tools::prompt_context::PromptContextRegistry> =
    ServiceKey::new("mimir.prompt-context-registry");

/// Safe immutable values visible to one activation or capability call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperationSnapshot {
    pub frontend: Frontend,
    pub session_id: String,
    pub workspace_id: String,
    pub operation_id: String,
    pub deadline_remaining_ms: Option<u64>,
    pub cancelled: bool,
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
    fn new(frontend: Frontend, session_identity: &str, workspace_identity: &Path) -> Self {
        Self {
            frontend,
            session_id: opaque_id("session", session_identity.as_bytes()).into(),
            workspace_id: opaque_path_id("workspace", workspace_identity).into(),
        }
    }

    pub(crate) fn activation(
        &self,
        plugin_id: &str,
        owner: MountId,
        generation: u64,
        gate: UseGate,
        deadline: Option<tokio::time::Instant>,
    ) -> OperationContext {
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
            gate,
            cancelled: None,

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
    gate: UseGate,
    cancelled: Option<Arc<std::sync::atomic::AtomicBool>>,

    deadline: Option<tokio::time::Instant>,
}

impl OperationContext {
    pub(crate) fn activation_identity(
        plugin_id: &str,
        owner: MountId,
        generation: u64,
        gate: UseGate,
        deadline: Option<tokio::time::Instant>,
    ) -> Self {
        Self {
            frontend: Frontend::Headless,
            session_id: "session-unavailable".into(),
            workspace_id: "workspace-unavailable".into(),
            operation_id: opaque_id(
                "operation",
                format!("{plugin_id}:{owner}:{generation}").as_bytes(),
            )
            .into(),
            plugin_id: plugin_id.into(),
            owner,
            generation,
            gate,
            cancelled: None,
            deadline,
        }
    }

    pub(crate) fn call(
        &self,
        kind: &str,
        sequence: u64,
        identity: Option<&str>,
        cancelled: Arc<std::sync::atomic::AtomicBool>,
        deadline: Option<tokio::time::Instant>,
    ) -> Self {
        let mut context = self.clone();
        let identity = identity
            .map(str::to_owned)
            .unwrap_or_else(|| sequence.to_string());
        context.operation_id = opaque_id(
            "operation",
            format!("{}:{kind}:{identity}", self.operation_id).as_bytes(),
        )
        .into();
        context.cancelled = Some(cancelled);
        context.deadline = deadline;
        context
    }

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
        }
    }

    pub(crate) fn deadline_reached(&self) -> bool {
        self.deadline
            .is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        !self.gate.is_accepting()
            || self
                .cancelled
                .as_ref()
                .is_some_and(|cancelled| cancelled.load(std::sync::atomic::Ordering::Acquire))
            || self.deadline_reached()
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

fn opaque_path_id(kind: &str, source: &Path) -> String {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        opaque_id(kind, source.as_os_str().as_bytes())
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt as _;
        let source = source
            .as_os_str()
            .encode_wide()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        opaque_id(kind, &source)
    }
    #[cfg(not(any(unix, windows)))]
    {
        opaque_id(kind, source.as_os_str().as_encoded_bytes())
    }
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

const MAX_DIAGNOSTIC_ENTRIES: usize = 64;
const MAX_DIAGNOSTIC_RETAINED_BYTES: usize = 64 * 1024;
const MAX_DIAGNOSTIC_CODE_BYTES: usize = 128;
const MAX_DIAGNOSTIC_MESSAGE_BYTES: usize = 4 * 1024;

#[derive(Default)]
struct DiagnosticBuffer {
    entries: Vec<FoundationDiagnostic>,
    retained_bytes: usize,
}

fn redact_diagnostic_text(text: &str) -> String {
    if let Ok(mut value) = serde_json::from_str::<serde_json::Value>(text) {
        redact_diagnostic_value(&mut value);
        return serde_json::to_string(&value).unwrap_or_else(|_| "[redacted]".to_string());
    }
    let lowered = text.to_ascii_lowercase();
    if lowered.starts_with("sk-")
        || lowered.contains("api_key=")
        || lowered.contains("apikey=")
        || lowered.contains("authorization:")
        || lowered.contains("bearer ")
        || lowered.contains("password=")
        || lowered.contains("token=")
    {
        "[redacted]".to_string()
    } else {
        text.to_string()
    }
}

fn redact_diagnostic_value(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            for (key, value) in object {
                let key = key.to_ascii_lowercase();
                if key.contains("api_key")
                    || key.contains("apikey")
                    || key.contains("authorization")
                    || key.contains("credential")
                    || key.contains("password")
                    || key.contains("secret")
                    || key.contains("token")
                {
                    *value = serde_json::Value::String("[redacted]".to_string());
                } else {
                    redact_diagnostic_value(value);
                }
            }
        }
        serde_json::Value::Array(values) => {
            values.iter_mut().for_each(redact_diagnostic_value);
        }
        serde_json::Value::String(text) => {
            let redacted = redact_diagnostic_text(text);
            *text = redacted;
        }
        _ => {}
    }
}

impl DiagnosticBuffer {
    fn push(&mut self, mut diagnostic: FoundationDiagnostic) {
        diagnostic.code = bounded_utf8(
            redact_diagnostic_text(&diagnostic.code),
            MAX_DIAGNOSTIC_CODE_BYTES,
        );
        diagnostic.message = bounded_utf8(
            redact_diagnostic_text(&diagnostic.message),
            MAX_DIAGNOSTIC_MESSAGE_BYTES,
        );
        let bytes = diagnostic_retained_bytes(&diagnostic);
        if self.entries.len() >= MAX_DIAGNOSTIC_ENTRIES
            || self.retained_bytes.saturating_add(bytes) > MAX_DIAGNOSTIC_RETAINED_BYTES
        {
            return;
        }
        self.retained_bytes += bytes;
        self.entries.push(diagnostic);
    }

    fn take_for(&mut self, plugin_id: &str) -> Vec<FoundationDiagnostic> {
        let mut retained = Vec::with_capacity(self.entries.len());
        let mut selected = Vec::new();
        for diagnostic in self.entries.drain(..) {
            if diagnostic.plugin_id == plugin_id {
                selected.push(diagnostic);
            } else {
                retained.push(diagnostic);
            }
        }
        self.retained_bytes = retained.iter().map(diagnostic_retained_bytes).sum();
        self.entries = retained;
        selected
    }
}

fn diagnostic_retained_bytes(diagnostic: &FoundationDiagnostic) -> usize {
    diagnostic
        .plugin_id
        .len()
        .saturating_add(diagnostic.operation_id.len())
        .saturating_add(diagnostic.code.len())
        .saturating_add(diagnostic.message.len())
}

fn bounded_utf8(mut value: String, max_bytes: usize) -> String {
    if value.len() > max_bytes {
        let mut end = max_bytes;
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        value.truncate(end);
    }
    value.into_boxed_str().into_string()
}

#[derive(Clone, Default)]
pub struct DiagnosticsService {
    entries: Arc<Mutex<DiagnosticBuffer>>,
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
        self.entries
            .lock()
            .expect("foundation diagnostics lock")
            .take_for(plugin_id)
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
    fn new(root: PathBuf, workspace_identity: impl AsRef<Path>) -> Self {
        Self {
            root: Arc::new(root),
            workspace_id: opaque_path_id("workspace", workspace_identity.as_ref()).into(),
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

/// Semantic Plugin Runtime Service shared by configuration, operation identity,
/// cancellation/deadline, and diagnostics interfaces.
#[derive(Clone, Debug)]
pub(crate) struct PluginRuntimeService {
    operation_context: OperationContextService,
    diagnostics: DiagnosticsService,
}

impl PluginRuntimeService {
    pub(crate) fn activation(
        &self,
        plugin_id: &str,
        owner: MountId,
        generation: u64,
        gate: UseGate,
        deadline: Option<tokio::time::Instant>,
    ) -> OperationContext {
        self.operation_context
            .activation(plugin_id, owner, generation, gate, deadline)
    }

    pub(crate) fn diagnostics(&self) -> DiagnosticsService {
        self.diagnostics.clone()
    }
}

/// Session root that provides the implemented semantic plugin Services.
#[derive(Clone, Debug)]
pub struct FoundationHost {
    host_system: HostSystemService,
    plugin_runtime: PluginRuntimeService,
    private_storage: PrivateStorageService,
    prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
}

impl FoundationHost {
    pub fn new(
        storage_root: PathBuf,
        frontend: Frontend,
        session_identity: &str,
        workspace_identity: impl AsRef<Path>,

        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    ) -> Self {
        let workspace_identity = workspace_identity.as_ref();
        let operation_context =
            OperationContextService::new(frontend, session_identity, workspace_identity);
        let diagnostics = DiagnosticsService::default();
        Self {
            host_system: HostSystemService::new(frontend, workspace_identity, diagnostics.clone()),
            plugin_runtime: PluginRuntimeService {
                operation_context,
                diagnostics,
            },
            private_storage: PrivateStorageService::new(storage_root, workspace_identity),
            prompt_context,
        }
    }

    pub fn take_diagnostics(&self, plugin_id: &str) -> Vec<FoundationDiagnostic> {
        self.plugin_runtime.diagnostics.take_for(plugin_id)
    }
}

#[async_trait]
impl Component for FoundationHost {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
            .provide(HOST_SYSTEM_SERVICE)
            .provide(PLUGIN_RUNTIME_SERVICE)
            .provide(PLUGIN_STATE_SERVICE)
            .provide(PROMPT_CONTEXT_SERVICE)
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(HOST_SYSTEM_SERVICE, self.host_system.clone())
            .await?;
        scope
            .provide(PLUGIN_RUNTIME_SERVICE, self.plugin_runtime.clone())
            .await?;
        scope
            .provide(PLUGIN_STATE_SERVICE, self.private_storage.clone())
            .await?;
        scope
            .provide(PROMPT_CONTEXT_SERVICE, self.prompt_context.clone())
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagnostic(
        plugin_id: &str,
        owner: MountId,
        code: String,
        message: String,
    ) -> FoundationDiagnostic {
        FoundationDiagnostic {
            plugin_id: plugin_id.to_string(),
            owner,
            generation: 1,
            operation_id: "operation-test".to_string(),
            severity: DiagnosticSeverity::Info,
            code,
            message,
        }
    }

    #[tokio::test]
    async fn diagnostic_retention_is_bounded_by_fields_count_and_total_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let context = mimir_runtime::Context::new();
        let mount = context
            .mount(Arc::new(FoundationHost::new(
                temp.path().to_path_buf(),
                Frontend::Headless,
                "session",
                temp.path(),
                mimir_tools::prompt_context::PromptContextRegistry::new(),
            )))
            .await
            .unwrap();
        let plugin = "com.example.plugin";
        let mut buffer = DiagnosticBuffer::default();

        let mut oversized_code = String::with_capacity(1024 * 1024);
        oversized_code.push_str(&"é".repeat(MAX_DIAGNOSTIC_CODE_BYTES));
        let mut oversized_message = String::with_capacity(1024 * 1024);
        oversized_message.push_str(&"🦀".repeat(MAX_DIAGNOSTIC_MESSAGE_BYTES));
        assert!(oversized_code.capacity() > MAX_DIAGNOSTIC_CODE_BYTES);
        assert!(oversized_message.capacity() > MAX_DIAGNOSTIC_MESSAGE_BYTES);

        buffer.push(diagnostic(
            plugin,
            mount.id(),
            oversized_code,
            oversized_message,
        ));
        assert!(buffer.entries[0].code.len() <= MAX_DIAGNOSTIC_CODE_BYTES);
        assert!(buffer.entries[0].code.capacity() <= MAX_DIAGNOSTIC_CODE_BYTES);
        assert!(buffer.entries[0].message.len() <= MAX_DIAGNOSTIC_MESSAGE_BYTES);
        assert!(buffer.entries[0].message.capacity() <= MAX_DIAGNOSTIC_MESSAGE_BYTES);
        assert!(
            buffer.entries[0]
                .code
                .is_char_boundary(buffer.entries[0].code.len())
        );
        assert!(
            buffer.entries[0]
                .message
                .is_char_boundary(buffer.entries[0].message.len())
        );

        for index in 0..(MAX_DIAGNOSTIC_ENTRIES * 2) {
            buffer.push(diagnostic(
                plugin,
                mount.id(),
                format!("code-{index}"),
                "x".repeat(MAX_DIAGNOSTIC_MESSAGE_BYTES),
            ));
        }
        assert!(buffer.entries.len() <= MAX_DIAGNOSTIC_ENTRIES);
        assert!(buffer.retained_bytes <= MAX_DIAGNOSTIC_RETAINED_BYTES);
        assert_eq!(
            buffer.retained_bytes,
            buffer
                .entries
                .iter()
                .map(diagnostic_retained_bytes)
                .sum::<usize>()
        );

        let selected = buffer.take_for(plugin);
        assert!(!selected.is_empty());
        assert!(buffer.entries.is_empty());
        assert_eq!(buffer.retained_bytes, 0);
        context.shutdown().await;
    }

    #[test]
    fn diagnostic_text_redacts_secret_shaped_text_and_json_values() {
        let json = redact_diagnostic_text(r#"{"token":"private-value","detail":"safe"}"#);
        let text = redact_diagnostic_text("Authorization: Bearer private-value");

        assert!(!json.contains("private-value"));
        assert!(json.contains("[redacted]"));
        assert_eq!(text, "[redacted]");
    }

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

    #[cfg(unix)]
    #[test]
    fn workspace_storage_identity_preserves_non_utf8_path_bytes() {
        use std::{ffi::OsString, os::unix::ffi::OsStringExt};

        let temp = tempfile::tempdir().unwrap();
        let first_workspace = PathBuf::from(OsString::from_vec(b"/workspace/\x80".to_vec()));
        let second_workspace = PathBuf::from(OsString::from_vec(b"/workspace/\x81".to_vec()));
        assert_eq!(
            first_workspace.to_string_lossy(),
            second_workspace.to_string_lossy()
        );
        let first = PrivateStorageService::new(temp.path().to_path_buf(), &first_workspace);
        let second = PrivateStorageService::new(temp.path().to_path_buf(), &second_workspace);
        let plugin = "com.example.plugin";

        first
            .put(
                plugin,
                StorageScope::Workspace,
                "isolated",
                0,
                b"first".to_vec(),
            )
            .unwrap();
        assert_eq!(
            second
                .get(plugin, StorageScope::Workspace, "isolated")
                .unwrap(),
            None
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
