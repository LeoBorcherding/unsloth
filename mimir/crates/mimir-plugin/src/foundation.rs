use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use mimir_runtime::{
    ActivationScope, Component, ComponentResult, ComponentSpec, MountId, ServiceKey, UseGate,
};
use sha2::{Digest, Sha256};

use crate::{
    Frontend,
    host_system::{HOST_SYSTEM_SERVICE, HostSystemService},
};

pub(crate) const PLUGIN_RUNTIME_SERVICE: ServiceKey<PluginRuntimeService> =
    ServiceKey::new("mimir.plugin-runtime");
pub(crate) const PLUGIN_STATE_SERVICE: ServiceKey<crate::PluginStateService> =
    ServiceKey::new("mimir.plugin-state");

pub const PROMPT_CONTEXT_SERVICE: ServiceKey<mimir_tools::prompt_context::PromptContextRegistry> =
    ServiceKey::new("mimir.prompt-context-registry");

/// Safe immutable values visible to one activation or capability call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperationSnapshot {
    pub frontend: Frontend,
    pub session_id: Option<String>,
    pub workspace_id: String,
    pub operation_id: String,
    pub deadline_remaining_ms: Option<u64>,
    pub cancelled: bool,
}

impl OperationContext {
    pub(crate) fn plugin_id(&self) -> &str {
        &self.plugin_id
    }

    pub(crate) fn agent_run_call(
        &self,
        activation_id: &str,
        sequence: u64,
    ) -> crate::AgentRunCallContext {
        crate::AgentRunCallContext {
            plugin_id: self.plugin_id.to_string(),
            activation_id: activation_id.to_string(),
            operation_id: opaque_id(
                "operation",
                format!("{}:agent-run:{sequence}", self.operation_id).as_bytes(),
            ),
            deadline: self.deadline,
            parent_cancelled: self.cancelled.clone(),
            gate: Some(self.gate.clone()),
        }
    }

    pub(crate) fn mcp_call(
        &self,
        activation_id: &str,
        sequence: u64,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> crate::McpCallContext {
        let operation_id = opaque_id(
            "operation",
            format!("{}:mcp-operation:{sequence}", self.operation_id).as_bytes(),
        );
        crate::McpCallContext {
            plugin_id: self.plugin_id.to_string(),
            activation_id: activation_id.to_string(),
            operation_id,
            deadline: self.deadline,
            cancellation,
            parent_cancelled: self.cancelled.clone(),
            gate: Some(self.gate.clone()),
            events: None,
        }
    }
}

#[derive(Clone)]
pub struct OperationContextService {
    frontend: Frontend,
    session_id: Option<Arc<str>>,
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
    fn new(frontend: Frontend, session_identity: Option<&str>, workspace_identity: &Path) -> Self {
        Self {
            frontend,
            session_id: session_identity.map(Into::into),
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
            command_invocation: None,
            workspace_id: self.workspace_id.clone(),
            operation_kind: "activation".into(),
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
    session_id: Option<Arc<str>>,
    command_invocation: Option<Arc<str>>,
    workspace_id: Arc<str>,
    operation_kind: Arc<str>,
    operation_id: Arc<str>,
    plugin_id: Arc<str>,
    owner: MountId,
    generation: u64,
    gate: UseGate,
    cancelled: Option<tokio_util::sync::CancellationToken>,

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
            session_id: None,
            command_invocation: None,
            workspace_id: "workspace-unavailable".into(),
            operation_kind: "activation".into(),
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
        cancelled: tokio_util::sync::CancellationToken,
        deadline: Option<tokio::time::Instant>,
    ) -> Self {
        let mut context = self.clone();
        context.operation_kind = kind.into();
        let identity = identity.map_or_else(|| sequence.to_string(), str::to_owned);
        context.operation_id = opaque_id(
            "operation",
            format!("{}:{kind}:{identity}", self.operation_id).as_bytes(),
        )
        .into();
        context.cancelled = Some(cancelled);
        context.deadline = deadline;
        context
    }
    pub(crate) fn allows_tool_updates(&self) -> bool {
        matches!(
            self.operation_kind.as_ref(),
            "tool-execution" | "contributed-tool"
        )
    }

    pub(crate) fn with_command(
        mut self,
        session_id: Option<Arc<str>>,
        invocation: Option<Arc<str>>,
    ) -> Self {
        self.session_id = session_id;
        self.command_invocation = invocation;
        self
    }

    pub(crate) fn tool_call(
        &self,
        parent: Option<mimir_tools::ToolContext>,
    ) -> crate::ToolCallContext {
        crate::ToolCallContext {
            plugin_id: self.plugin_id.to_string(),
            command_invocation: self.command_invocation.clone(),
            cancellation: self.cancelled.clone().unwrap_or_default(),
            deadline: self.deadline,
            parent,
        }
    }

    pub(crate) fn model_call(
        &self,
        activation_id: &str,
        sequence: u64,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> crate::ModelCallContext {
        let operation_id = opaque_id(
            "operation",
            format!("{}:model-inference:{sequence}", self.operation_id).as_bytes(),
        );
        crate::ModelCallContext {
            plugin_id: self.plugin_id.to_string(),
            activation_id: activation_id.to_string(),
            operation_id,
            deadline: self.deadline,
            cancellation,

            parent_cancelled: self.cancelled.clone(),
            gate: Some(self.gate.clone()),
        }
    }

    pub(crate) fn snapshot(&self) -> OperationSnapshot {
        OperationSnapshot {
            frontend: self.frontend,
            session_id: self.session_id.as_deref().map(str::to_owned),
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
                .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
            || self.deadline_reached()
    }

    pub(crate) async fn cancelled(&self) {
        let cancelled = async {
            match &self.cancelled {
                Some(cancelled) => cancelled.cancelled().await,
                None => std::future::pending().await,
            }
        };
        let expired = async {
            match self.deadline {
                Some(deadline) => tokio::time::sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            () = self.gate.closed() => {},
            () = cancelled => {},
            () = expired => {},
        }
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

pub(crate) fn opaque_path_id(kind: &str, source: &Path) -> String {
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
    #[must_use]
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
    #[must_use]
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
    plugin_state: crate::PluginStateService,
    prompt_context: Option<mimir_tools::prompt_context::PromptContextRegistry>,
}

impl FoundationHost {
    pub fn new(
        state_root: PathBuf,
        frontend: Frontend,
        session_identity: &str,
        workspace_identity: impl AsRef<Path>,

        prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    ) -> Self {
        let mut host = Self::for_runtime(state_root, frontend, workspace_identity);
        host.plugin_runtime.operation_context.session_id = Some(session_identity.into());
        host.prompt_context = Some(prompt_context);
        host
    }

    /// Process services have no implicit session or Prompt Context registry.
    pub fn for_runtime(
        state_root: PathBuf,
        frontend: Frontend,
        workspace_identity: impl AsRef<Path>,
    ) -> Self {
        let workspace_identity = workspace_identity.as_ref();
        let operation_context = OperationContextService::new(frontend, None, workspace_identity);
        let diagnostics = DiagnosticsService::default();
        Self {
            host_system: HostSystemService::new(frontend, workspace_identity, diagnostics.clone()),
            plugin_runtime: PluginRuntimeService {
                operation_context,
                diagnostics,
            },
            plugin_state: crate::PluginStateService::new(state_root, workspace_identity),
            prompt_context: None,
        }
    }

    #[must_use]
    pub fn take_diagnostics(&self, plugin_id: &str) -> Vec<FoundationDiagnostic> {
        self.plugin_runtime.diagnostics.take_for(plugin_id)
    }
}

#[async_trait]
impl Component for FoundationHost {
    fn spec(&self) -> ComponentSpec {
        let spec = ComponentSpec::new()
            .provide(HOST_SYSTEM_SERVICE)
            .provide(PLUGIN_RUNTIME_SERVICE)
            .provide(PLUGIN_STATE_SERVICE);
        if self.prompt_context.is_some() {
            spec.provide(PROMPT_CONTEXT_SERVICE)
        } else {
            spec
        }
    }

    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(HOST_SYSTEM_SERVICE, self.host_system.clone())
            .await?;
        scope
            .provide(PLUGIN_RUNTIME_SERVICE, self.plugin_runtime.clone())
            .await?;
        scope
            .provide(PLUGIN_STATE_SERVICE, self.plugin_state.clone())
            .await?;
        if let Some(prompt_context) = &self.prompt_context {
            scope
                .provide(PROMPT_CONTEXT_SERVICE, prompt_context.clone())
                .await?;
        }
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
    fn opaque_id_contains_no_source_identity_or_path() {
        let session = opaque_id("session", b"session-secret");
        let workspace = opaque_id("workspace", b"/workspace/private/project");
        assert!(!session.contains("session-secret"));
        assert!(!workspace.contains("/workspace/private/project"));
        assert!(session.starts_with("session-"));
        assert!(workspace.starts_with("workspace-"));
    }
}
