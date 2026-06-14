//! cersei-tools: Tool trait, built-in tool implementations, and permission system.

pub mod apply_patch;
pub mod ask_user;
pub mod bash;
pub mod code_search;
pub mod codebase_memory;
pub mod config_tool;
pub mod cron;
pub mod exa_search;
pub mod file_edit;
pub mod file_history;
pub mod file_read;
pub mod file_snapshot;
pub mod file_watcher;
pub mod file_write;
pub mod glob_tool;
pub mod grep_tool;
pub mod lsp_tool;
pub mod notebook_edit;
mod path_guidance;
pub mod permissions;
pub mod plan_mode;
pub mod powershell;
pub mod remote_trigger;
pub mod send_message;
pub mod skill_tool;
pub mod skills;
pub mod sleep;
pub mod submit_plan;
pub mod synthetic_output;
pub mod tasks;
#[cfg(test)]
pub(crate) mod test_support;
pub mod todo_write;
pub mod tool_presentation;
pub mod tool_primitives;
pub mod tool_search;
#[cfg(feature = "vms")]
pub mod vm_tools;
pub mod web_fetch;
pub mod web_search;
pub mod worktree;

use async_trait::async_trait;
use cersei_mcp::McpManager;
use cersei_types::{PlanProposal, ToolDefinition, Usage};
use permissions::PermissionTarget;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub use tool_presentation::{
    ToolDisplayKind, ToolPresentation, ToolPreviewPolicy, ToolResultState,
};

// ─── Tool trait ──────────────────────────────────────────────────────────────

#[async_trait]
pub trait Tool: Send + Sync {
    /// Tool name (used by the model to invoke it).
    fn name(&self) -> &str;

    /// Mimir-facing display category for transcript rendering.
    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::for_tool_name(self.name())
    }

    /// Human-readable description shown to the model.
    fn description(&self) -> &str;

    /// JSON Schema for the tool's input parameters.
    fn input_schema(&self) -> Value;

    /// Permission level required for this tool.
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    /// Returns which session modes may expose this tool to the model.
    fn use_scope(&self) -> ToolUseScope {
        ToolUseScope::AllModes
    }

    /// Returns whether this tool can be used in the current environment.
    fn is_available(&self) -> bool {
        true
    }

    /// Category for grouping in tool listings.
    fn category(&self) -> ToolCategory {
        ToolCategory::Custom
    }

    /// Permission targets affected by this invocation.
    fn permission_targets(&self, _input: &Value, _ctx: &ToolContext) -> Vec<PermissionTarget> {
        vec![
            PermissionTarget::tool(self.name()),
            PermissionTarget::category(self.category()),
        ]
    }

    /// Execute the tool with the given JSON input.
    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult;

    /// Convert to a `ToolDefinition` for the provider.
    fn to_definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name().to_string(),
            description: self.description().to_string(),
            input_schema: self.input_schema(),
        }
    }
}

/// Typed tool execution trait — used with `#[derive(Tool)]`.
#[async_trait]
pub trait ToolExecute: Send + Sync {
    type Input: serde::de::DeserializeOwned + schemars::JsonSchema;

    async fn run(&self, input: Self::Input, ctx: &ToolContext) -> ToolResult;
}

// ─── Permission levels ───────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionLevel {
    None,
    ReadOnly,
    Write,
    Execute,
    Dangerous,
    Forbidden,
}

// ─── Tool use scopes ────────────────────────────────────────────────────────

/// Declares which session modes may expose a tool to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolUseScope {
    /// The tool can be used in all session modes.
    AllModes,
    /// The tool is only visible while plan mode is active.
    PlanOnly,
}

// ─── Tool categories ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCategory {
    FileSystem,
    Shell,
    Web,
    Memory,
    Orchestration,
    Mcp,
    Custom,
}

// ─── Tool result ─────────────────────────────────────────────────────────────

/// Recoverable anchors preserved when tool output is compacted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalAnchor {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_handle: Option<String>,
}

impl RetrievalAnchor {
    /// Returns a compact model-facing anchor line.
    #[must_use]
    pub fn compact_line(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(label) = self.label.as_deref().filter(|label| !label.is_empty()) {
            parts.push(label.to_string());
        }
        if let Some(read_path) = self.read_hint() {
            parts.push(format!("read: {read_path}"));
        }
        if let Some(open_handle) = self
            .open_handle
            .as_deref()
            .filter(|handle| !handle.is_empty())
        {
            parts.push(format!("open: {open_handle}"));
        }

        (!parts.is_empty()).then(|| parts.join("; "))
    }

    /// Returns the `Read` hint for this anchor.
    #[must_use]
    pub fn read_hint(&self) -> Option<String> {
        let path = self.read_path.as_deref().filter(|path| !path.is_empty())?;
        Some(match (self.start_line, self.end_line) {
            (Some(start), Some(end)) if start != end => format!("{path}:{start}-{end}"),
            (Some(line), _) | (_, Some(line)) => format!("{path}:{line}"),
            (None, None) => path.to_string(),
        })
    }
}

/// Kind of structured retrieval result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalKind {
    Search,
    Trace,
    Source,
    Overview,
}

impl RetrievalKind {
    #[must_use]
    pub const fn is_source_bearing(self) -> bool {
        matches!(self, Self::Source)
    }

    #[must_use]
    pub const fn default_label(self) -> &'static str {
        match self {
            Self::Search => "RetrievalSearch",
            Self::Trace => "RetrievalTrace",
            Self::Source => "RetrievalSource",
            Self::Overview => "RetrievalOverview",
        }
    }
}

/// Structured summary of a retrieval result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalProfile {
    pub kind: RetrievalKind,
    pub subject: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shown: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<RetrievalAnchor>,
}

/// Typed compaction profile for a tool result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "profile", rename_all = "snake_case")]
pub enum ToolOutputProfile {
    #[default]
    Generic,
    FileRead {
        path: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        start_line: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        end_line: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        total_lines: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        lines_returned: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        requested_offset: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        requested_limit: Option<u64>,
    },
    Retrieval(RetrievalProfile),
}

impl ToolOutputProfile {
    pub const DETAILS_KEY: &'static str = "output_profile";

    /// Returns true when this profile carries no structured compaction data.
    #[must_use]
    pub const fn is_generic(&self) -> bool {
        matches!(self, Self::Generic)
    }

    /// Reads a profile previously stored in tool-result details.
    #[must_use]
    pub fn from_details(details: &Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    /// Writes this profile into a details object.
    pub fn write_to_details(&self, details: &mut Value) {
        if self.is_generic() {
            return;
        }
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(profile) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), profile);
        }
    }

    /// Returns a compact replacement preserving recovery instructions.
    #[must_use]
    pub fn compact_replacement(&self, tool_name: &str, max_anchors: usize) -> Option<String> {
        match self {
            Self::Generic => None,
            Self::FileRead {
                path,
                start_line,
                end_line,
                ..
            } => Some(compact_file_read(path, *start_line, *end_line)),
            Self::Retrieval(profile) => Some(compact_retrieval(tool_name, profile, max_anchors)),
        }
    }

    /// Stable label for diagnostics.
    #[must_use]
    pub const fn diagnostic_kind(&self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::FileRead { .. } => "file_read",
            Self::Retrieval(_) => "retrieval",
        }
    }
}

fn compact_file_read(path: &str, start_line: Option<u64>, end_line: Option<u64>) -> String {
    let anchor = RetrievalAnchor {
        label: None,
        read_path: Some(path.to_string()),
        start_line,
        end_line,
        open_handle: None,
    }
    .read_hint()
    .unwrap_or_else(|| path.to_string());
    format!(
        "Read compacted: {anchor}.\nRecovery: use Read with this file path/range if the contents are needed again."
    )
}

fn compact_retrieval(tool_name: &str, profile: &RetrievalProfile, max_anchors: usize) -> String {
    let label = if tool_name.trim().is_empty() {
        profile.kind.default_label()
    } else {
        tool_name.trim()
    };
    let subject = profile.subject.trim();
    let counts = match (profile.total, profile.shown) {
        (Some(total), Some(shown)) => format!(" total={total}; shown={shown}"),
        (Some(total), None) => format!(" total={total}"),
        (None, Some(shown)) => format!(" shown={shown}"),
        (None, None) => String::new(),
    };
    let mut summary_parts = Vec::new();
    if !subject.is_empty() {
        summary_parts.push(subject.to_string());
    }
    if !counts.trim().is_empty() {
        summary_parts.push(counts.trim().to_string());
    }
    let mut lines = if summary_parts.is_empty() {
        vec![format!("{label} compacted.")]
    } else {
        vec![format!("{label} compacted: {}.", summary_parts.join("; "))]
    };

    for anchor in profile
        .anchors
        .iter()
        .filter_map(RetrievalAnchor::compact_line)
        .take(max_anchors)
    {
        if !lines.iter().any(|line| line == &anchor) {
            lines.push(anchor);
        }
    }

    let retry = if matches!(profile.kind, RetrievalKind::Search) {
        format!("rerun {tool_name} with a narrower query")
    } else {
        format!("rerun {tool_name} with narrower input")
    };
    lines.push(format!(
        "Recovery: use Read with a `read:` path, an open-capable retrieval tool with an `open:` handle, or {retry}."
    ));
    lines.join("\n")
}

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub content: String,
    pub is_error: bool,
    pub metadata: Option<Value>,
    pub output_profile: ToolOutputProfile,
    pub presentation: Option<ToolPresentation>,
    pub signal: Option<ToolResultSignal>,
    pub retry_policy: ToolRetryPolicy,
}

/// A typed runtime signal produced by a tool result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolResultSignal {
    /// A plan was submitted for review.
    PlanSubmitted(PlanProposal),
}

/// How the agent should treat a failed tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolRetryPolicy {
    /// Runtime failure where retrying with adjusted context may help.
    Retryable,
    /// Tool arguments violated the contract; do not repeat the same call.
    ContractRejected,
    /// Tool is unavailable or hidden in the current mode.
    PolicyDenied,
}

impl ToolRetryPolicy {
    /// Stable label for traces and tool result details.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Retryable => "retryable",
            Self::ContractRejected => "contract_rejected",
            Self::PolicyDenied => "policy_denied",
        }
    }
}

impl ToolResult {
    pub fn success(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            metadata: None,
            output_profile: ToolOutputProfile::Generic,
            presentation: None,
            signal: None,
            retry_policy: ToolRetryPolicy::Retryable,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            metadata: None,
            output_profile: ToolOutputProfile::Generic,
            presentation: None,
            signal: None,
            retry_policy: ToolRetryPolicy::Retryable,
        }
    }

    #[must_use]
    pub fn with_metadata(mut self, meta: Value) -> Self {
        self.metadata = Some(meta);
        self
    }

    #[must_use]
    pub fn with_output_profile(mut self, profile: ToolOutputProfile) -> Self {
        self.output_profile = profile;
        self
    }

    /// Stores presentation metadata for transcript rendering.
    #[must_use]
    pub fn with_presentation(mut self, presentation: ToolPresentation) -> Self {
        self.presentation = Some(presentation);
        self
    }

    /// Stores a typed runtime signal for the agent runner.
    #[must_use]
    pub fn with_signal(mut self, signal: ToolResultSignal) -> Self {
        self.signal = Some(signal);
        self
    }

    /// Returns a submitted plan carried by this result.
    #[must_use]
    pub fn plan_submission(&self) -> Option<&PlanProposal> {
        match &self.signal {
            Some(ToolResultSignal::PlanSubmitted(plan)) => Some(plan),
            None => None,
        }
    }

    /// Returns presentation metadata, defaulting to the tool display kind.
    #[must_use]
    pub fn presentation_or(&self, display_kind: ToolDisplayKind) -> ToolPresentation {
        self.presentation
            .clone()
            .unwrap_or_else(|| ToolPresentation::new(display_kind))
    }

    /// Ensures this result carries presentation metadata.
    #[must_use]
    pub fn with_default_presentation(mut self, display_kind: ToolDisplayKind) -> Self {
        if self.presentation.is_none() {
            self.presentation = Some(ToolPresentation::new(display_kind));
        }
        self
    }

    #[must_use]
    pub fn with_retry_policy(mut self, retry_policy: ToolRetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    #[must_use]
    pub fn details(&self) -> Value {
        let mut details = self.metadata.clone().unwrap_or(Value::Null);
        self.output_profile.write_to_details(&mut details);
        if let Some(presentation) = &self.presentation {
            presentation.write_to_details(&mut details);
        }
        if self.is_error && self.retry_policy != ToolRetryPolicy::Retryable {
            if !details.is_object() {
                details = serde_json::json!({});
            }
            if let Some(map) = details.as_object_mut() {
                map.insert(
                    "retry_policy".to_string(),
                    Value::String(self.retry_policy.as_str().to_string()),
                );
            }
        }
        details
    }
}

// ─── Tool context ────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct ToolContext {
    pub working_dir: PathBuf,
    pub session_id: String,
    pub permission_scope_id: String,
    pub cancel_token: tokio_util::sync::CancellationToken,
    pub permissions: Arc<dyn permissions::PermissionPolicy>,
    pub permission_grants: permissions::PermissionGrantStore,
    pub task_store: tasks::TaskStore,
    pub tool_runtime: ToolRuntimeState,
    pub cost_tracker: Arc<CostTracker>,
    pub mcp_manager: Option<Arc<McpManager>>,
    pub extensions: Extensions,
}

/// Built-in tool names used in policy and delegation filters.
pub mod tool_names {
    pub const READ: &str = "Read";
    pub const WRITE: &str = "Write";
    pub const EDIT: &str = "Edit";
    pub const APPLY_PATCH: &str = "ApplyPatch";
    pub const GLOB: &str = "Glob";
    pub const GREP: &str = "Grep";
    pub const CODE_SEARCH: &str = "CodeSearch";
    pub const CODEBASE_FIND_CODE: &str = "find_code";
    pub const CODEBASE_SEARCH_TEXT: &str = "search_text";
    pub const CODEBASE_TRACE_SYMBOL: &str = "trace_symbol";
    pub const CODEBASE_OPEN_SYMBOL: &str = "open_symbol";
    pub const LSP: &str = "LSP";
    pub const TOOL_SEARCH: &str = "ToolSearch";
    pub const SKILL: &str = "Skill";
    pub const NOTEBOOK_EDIT: &str = "NotebookEdit";
    pub const BASH: &str = "Bash";
    pub const POWERSHELL: &str = "PowerShell";
    pub const WEB_FETCH: &str = "WebFetch";
    pub const WEB_SEARCH: &str = "WebSearch";
    pub const EXA_SEARCH: &str = "ExaSearch";
    pub const ENTER_PLAN_MODE: &str = "EnterPlanMode";
    pub const EXIT_PLAN_MODE: &str = "ExitPlanMode";
    pub const TODO_WRITE: &str = "TodoWrite";
    pub const SUBMIT_PLAN: &str = "SubmitPlan";
    pub const CRON_CREATE: &str = "CronCreate";
    pub const CRON_LIST: &str = "CronList";
    pub const CRON_DELETE: &str = "CronDelete";
    pub const SLEEP: &str = "Sleep";
    pub const REMOTE_TRIGGER: &str = "RemoteTrigger";
    pub const SEND_MESSAGE: &str = "SendMessage";
    pub const ASK_USER: &str = "AskUserQuestion";
    pub const SYNTHETIC_OUTPUT: &str = "SyntheticOutput";
    pub const CONFIG: &str = "Config";
    pub const TASK_CREATE: &str = "TaskCreate";
    pub const TASK_GET: &str = "TaskGet";
    pub const TASK_UPDATE: &str = "TaskUpdate";
    pub const TASK_LIST: &str = "TaskList";
    pub const TASK_STOP: &str = "TaskStop";
    pub const TASK_OUTPUT: &str = "TaskOutput";
    pub const ENTER_WORKTREE: &str = "EnterWorktree";
    pub const EXIT_WORKTREE: &str = "ExitWorktree";
    pub const SEND_VM_MESSAGE: &str = "SendVmMessage";
    pub const RECV_VM_MESSAGE: &str = "RecvVmMessage";
    pub const SHARED_STATE_GET: &str = "SharedStateGet";
    pub const SHARED_STATE_SET: &str = "SharedStateSet";
    pub const SANDBOX_SNAPSHOT: &str = "SandboxSnapshot";

    pub const DIRECT_USER_MESSAGE_TOOLS: &[&str] = &[SEND_MESSAGE, ASK_USER, SYNTHETIC_OUTPUT];
    pub const BROAD_CODE_DISCOVERY_TOOLS: &[&str] = &[GREP, GLOB, CODE_SEARCH];
    pub const CODEBASE_TOOLS: &[&str] = &[
        CODEBASE_FIND_CODE,
        CODEBASE_TRACE_SYMBOL,
        CODEBASE_OPEN_SYMBOL,
        CODEBASE_SEARCH_TEXT,
    ];
    pub const CLASSIC_CODEBASE_FALLBACK_TOOLS: &[&str] =
        &[BASH, POWERSHELL, READ, GREP, GLOB, CODE_SEARCH];

    #[must_use]
    pub fn is_broad_code_discovery_tool(name: &str) -> bool {
        BROAD_CODE_DISCOVERY_TOOLS.contains(&name)
    }

    #[must_use]
    pub fn is_codebase_tool(name: &str) -> bool {
        CODEBASE_TOOLS.contains(&name)
    }

    #[must_use]
    pub fn is_classic_codebase_fallback_tool(name: &str) -> bool {
        CLASSIC_CODEBASE_FALLBACK_TOOLS.contains(&name)
    }
}

/// Type-map for injecting custom data into the tool context.
#[derive(Clone, Default)]
pub struct Extensions {
    data: Arc<dashmap::DashMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>>,
}

impl Extensions {
    pub fn insert<T: Send + Sync + 'static>(&self, val: T) {
        self.data.insert(std::any::TypeId::of::<T>(), Arc::new(val));
    }

    #[must_use]
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.data
            .get(&std::any::TypeId::of::<T>())
            .and_then(|v| Arc::clone(v.value()).downcast::<T>().ok())
    }
}

/// Tracks cumulative token usage and cost.
pub struct CostTracker {
    usage: parking_lot::Mutex<Usage>,
}

impl CostTracker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            usage: parking_lot::Mutex::new(Usage::default()),
        }
    }

    pub fn add(&self, usage: &Usage) {
        self.usage.lock().merge(usage);
    }

    /// Add usage with cost estimation based on model pricing.
    pub fn add_with_model(&self, usage: &Usage, model: &str) {
        let mut u = usage.clone();
        if u.cost_usd.is_none() || u.cost_usd == Some(0.0) {
            u.cost_usd = estimate_cost(model, u.input_tokens, u.output_tokens)
                .map(|estimate| estimate.total_usd);
        }
        self.usage.lock().merge(&u);
    }

    pub fn current(&self) -> Usage {
        self.usage.lock().clone()
    }
}

impl Default for CostTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Static pricing metadata for a known model ID.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPricing {
    /// Canonical model ID this pricing applies to.
    pub model: &'static str,
    /// Input-token price in USD per one million tokens.
    pub input_per_million: f64,
    /// Output-token price in USD per one million tokens.
    pub output_per_million: f64,
    /// Human-readable pricing provenance.
    pub source: &'static str,
}

impl ModelPricing {
    /// Estimates the USD cost for the given token counts.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "cost estimates are approximate telemetry derived from token counts"
    )]
    pub fn estimate(self, input_tokens: u64, output_tokens: u64) -> CostEstimate {
        let input_usd = (input_tokens as f64 / 1_000_000.0) * self.input_per_million;
        let output_usd = (output_tokens as f64 / 1_000_000.0) * self.output_per_million;
        CostEstimate {
            pricing: self,
            input_usd,
            output_usd,
            total_usd: input_usd + output_usd,
        }
    }
}

/// USD cost estimate with pricing provenance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostEstimate {
    /// Pricing metadata used for the estimate.
    pub pricing: ModelPricing,
    /// Estimated input-token cost in USD.
    pub input_usd: f64,
    /// Estimated output-token cost in USD.
    pub output_usd: f64,
    /// Estimated total cost in USD.
    pub total_usd: f64,
}

const STATIC_MODEL_PRICING_SOURCE: &str = "cersei static model pricing";

const fn static_model_pricing(
    model: &'static str,
    input_per_million: f64,
    output_per_million: f64,
) -> ModelPricing {
    ModelPricing {
        model,
        input_per_million,
        output_per_million,
        source: STATIC_MODEL_PRICING_SOURCE,
    }
}

const MODEL_PRICING: &[ModelPricing] = &[
    static_model_pricing("gpt-5.3-chat-latest", 2.0, 10.0),
    static_model_pricing("gpt-5.3-chat", 2.0, 10.0),
    static_model_pricing("gpt-5-chat", 2.0, 10.0),
    static_model_pricing("gpt-5", 2.0, 10.0),
    static_model_pricing("gpt-4o", 2.50, 10.0),
    static_model_pricing("gpt-4-turbo", 10.0, 30.0),
    static_model_pricing("o1", 15.0, 60.0),
    static_model_pricing("o3", 10.0, 40.0),
    static_model_pricing("o3-pro", 10.0, 40.0),
    static_model_pricing("claude-opus-4-6", 15.0, 75.0),
    static_model_pricing("claude-sonnet-4-6", 3.0, 15.0),
    static_model_pricing("claude-sonnet-4.5", 3.0, 15.0),
    static_model_pricing("claude-haiku-4-5", 0.25, 1.25),
    static_model_pricing("gemini-3.1-pro-preview", 1.25, 5.0),
    static_model_pricing("gemini-3.0-flash", 0.075, 0.30),
    static_model_pricing("gemini-2.0-flash", 0.075, 0.30),
    static_model_pricing("gemini-2.0-pro", 1.25, 5.0),
    static_model_pricing("gemini-1.5-pro", 1.25, 5.0),
    static_model_pricing("gemini-1.5-flash", 0.075, 0.30),
    static_model_pricing("deepseek-chat", 0.27, 1.10),
    static_model_pricing("deepseek-coder", 0.27, 1.10),
    static_model_pricing("mistral-large-latest", 2.0, 6.0),
];

/// Looks up static pricing for a known model ID.
#[must_use]
pub fn pricing_for_model(model: &str) -> Option<ModelPricing> {
    let model = canonical_pricing_model_id(model);
    MODEL_PRICING
        .iter()
        .copied()
        .find(|pricing| pricing.model == model)
}

fn canonical_pricing_model_id(model: &str) -> &str {
    let Some((provider, model_id)) = model.split_once('/') else {
        return model;
    };
    match provider {
        "anthropic" | "deepseek" | "google" | "mistral" | "openai" => model_id,
        _ => model,
    }
}

/// Estimates USD cost for known model IDs.
///
/// Returns `None` when the model is unknown instead of applying a default rate.
#[must_use]
pub fn estimate_cost(model: &str, input_tokens: u64, output_tokens: u64) -> Option<CostEstimate> {
    pricing_for_model(model).map(|pricing| pricing.estimate(input_tokens, output_tokens))
}

// ─── Runtime state ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct ShellState {
    pub cwd: Option<PathBuf>,
    pub env_vars: HashMap<String, String>,
}

/// Owned state shared by tools in one agent runtime.
#[derive(Clone, Default)]
pub struct ToolRuntimeState {
    codebase_modes: Arc<dashmap::DashMap<String, bool>>,
    planning: PlanningRuntimeState,
    inboxes: Arc<dashmap::DashMap<String, Vec<send_message::InboxMessage>>>,
    triggers: Arc<dashmap::DashMap<String, Vec<remote_trigger::TriggerEvent>>>,
    crons: Arc<dashmap::DashMap<String, cron::CronEntry>>,
    shell_state: Arc<dashmap::DashMap<String, Arc<parking_lot::Mutex<ShellState>>>>,
    snapshots:
        Arc<dashmap::DashMap<String, Arc<parking_lot::Mutex<file_snapshot::SnapshotManager>>>>,
}

#[derive(Clone, Default)]
struct PlanningRuntimeState {
    todos: Arc<dashmap::DashMap<String, Vec<todo_write::TodoItem>>>,
    plan_modes: Arc<dashmap::DashMap<String, bool>>,
}

impl ToolRuntimeState {
    /// Creates empty tool runtime state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets Codebase Mode state for a session.
    pub fn set_codebase_mode(&self, session_id: &str, active: bool) {
        if active {
            self.codebase_modes.insert(session_id.to_string(), true);
        } else {
            self.codebase_modes.remove(session_id);
        }
    }

    /// Returns whether Codebase Mode is active for a session.
    #[must_use]
    pub fn is_codebase_mode(&self, session_id: &str) -> bool {
        self.codebase_modes
            .get(session_id)
            .is_some_and(|active| *active)
    }

    /// Replaces the todo list for a session.
    pub fn set_todos(&self, session_id: &str, todos: Vec<todo_write::TodoItem>) {
        self.planning.todos.insert(session_id.to_string(), todos);
    }

    /// Returns the todo list for a session.
    #[must_use]
    pub fn get_todos(&self, session_id: &str) -> Vec<todo_write::TodoItem> {
        self.planning
            .todos
            .get(session_id)
            .map(|todos| todos.clone())
            .unwrap_or_default()
    }

    /// Clears todos for a session.
    pub fn clear_todos(&self, session_id: &str) {
        self.planning.todos.remove(session_id);
    }

    /// Adds an inbox message for a session.
    pub fn push_inbox(&self, session_id: &str, message: send_message::InboxMessage) {
        self.inboxes
            .entry(session_id.to_string())
            .or_default()
            .push(message);
    }

    /// Drains all inbox messages for a session.
    #[must_use]
    pub fn drain_inbox(&self, session_id: &str) -> Vec<send_message::InboxMessage> {
        self.inboxes
            .remove(session_id)
            .map(|(_, messages)| messages)
            .unwrap_or_default()
    }

    /// Returns pending inbox messages without consuming them.
    #[must_use]
    pub fn peek_inbox(&self, session_id: &str) -> Vec<send_message::InboxMessage> {
        self.inboxes
            .get(session_id)
            .map(|messages| messages.clone())
            .unwrap_or_default()
    }

    /// Adds a trigger event for a session.
    pub fn push_trigger(&self, session_id: &str, event: remote_trigger::TriggerEvent) {
        self.triggers
            .entry(session_id.to_string())
            .or_default()
            .push(event);
    }

    /// Drains trigger events for a session.
    #[must_use]
    pub fn drain_triggers(&self, session_id: &str) -> Vec<remote_trigger::TriggerEvent> {
        self.triggers
            .remove(session_id)
            .map(|(_, events)| events)
            .unwrap_or_default()
    }

    /// Sets plan-mode state for a session.
    pub fn set_plan_mode(&self, session_id: &str, active: bool) {
        if active {
            self.planning
                .plan_modes
                .insert(session_id.to_string(), true);
        } else {
            self.planning.plan_modes.remove(session_id);
        }
    }

    /// Returns whether plan mode is active for a session.
    #[must_use]
    pub fn is_plan_mode(&self, session_id: &str) -> bool {
        self.planning
            .plan_modes
            .get(session_id)
            .is_some_and(|active| *active)
    }

    /// Inserts a cron entry.
    pub fn insert_cron(&self, entry: cron::CronEntry) {
        self.crons.insert(entry.id.clone(), entry);
    }

    /// Lists all cron entries in this runtime.
    #[must_use]
    pub fn list_crons(&self) -> Vec<cron::CronEntry> {
        self.crons
            .iter()
            .map(|entry| entry.value().clone())
            .collect()
    }

    /// Removes a cron entry.
    #[must_use]
    pub fn remove_cron(&self, id: &str) -> Option<cron::CronEntry> {
        self.crons.remove(id).map(|(_, entry)| entry)
    }

    /// Clears all cron entries.
    pub fn clear_crons(&self) {
        self.crons.clear();
    }

    /// Returns shell state for a session.
    #[must_use]
    pub fn session_shell_state(&self, session_id: &str) -> Arc<parking_lot::Mutex<ShellState>> {
        self.shell_state
            .entry(session_id.to_string())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(ShellState::default())))
            .clone()
    }

    /// Clears shell state for a session.
    pub fn clear_session_shell_state(&self, session_id: &str) {
        self.shell_state.remove(session_id);
    }

    /// Returns snapshot state for a session.
    #[must_use]
    pub fn session_snapshots(
        &self,
        session_id: &str,
    ) -> Arc<parking_lot::Mutex<file_snapshot::SnapshotManager>> {
        self.snapshots
            .entry(session_id.to_string())
            .or_insert_with(|| {
                Arc::new(parking_lot::Mutex::new(
                    file_snapshot::SnapshotManager::new(),
                ))
            })
            .clone()
    }
}

// ─── Built-in tool sets ──────────────────────────────────────────────────────

/// All built-in tools (34 tools).
#[must_use]
pub fn all() -> Vec<Box<dyn Tool>> {
    let mut tools: Vec<Box<dyn Tool>> = Vec::new();
    tools.extend(filesystem());
    tools.extend(shell());
    tools.extend(web());
    tools.extend(planning());
    tools.extend(scheduling());
    tools.extend(orchestration());
    tools.push(Box::new(ask_user::AskUserQuestionTool));
    tools.push(Box::new(synthetic_output::SyntheticOutputTool));
    tools.push(Box::new(config_tool::ConfigTool));
    tools
}

/// All coding-oriented tools (filesystem + shell + web).
#[must_use]
pub fn coding() -> Vec<Box<dyn Tool>> {
    let mut tools: Vec<Box<dyn Tool>> = Vec::new();
    tools.extend(filesystem());
    tools.extend(shell());
    tools.extend(web());
    tools
}

/// File system tools: `Read`, `Write`, `Edit`, `Glob`, `Grep`, `NotebookEdit`.
#[must_use]
pub fn filesystem() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(file_read::FileReadTool),
        Box::new(file_write::FileWriteTool),
        Box::new(file_edit::FileEditTool),
        Box::new(apply_patch::ApplyPatchTool),
        Box::new(glob_tool::GlobTool),
        Box::new(grep_tool::GrepTool),
        Box::new(code_search::CodeSearchTool::new()),
        Box::new(notebook_edit::NotebookEditTool),
    ]
}

/// Shell tools: `Bash`, `PowerShell`.
#[must_use]
pub fn shell() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(bash::BashTool),
        Box::new(powershell::PowerShellTool),
    ]
}

/// Web tools: `WebFetch`, `WebSearch`, `ExaSearch`.
#[must_use]
pub fn web() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(web_fetch::WebFetchTool),
        Box::new(web_search::WebSearchTool),
        Box::new(exa_search::ExaSearchTool),
    ]
}

/// Planning tools: `EnterPlanMode`, `ExitPlanMode`, `TodoWrite`, `SubmitPlan`.
#[must_use]
pub fn planning() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(plan_mode::EnterPlanModeTool),
        Box::new(plan_mode::ExitPlanModeTool),
        Box::new(todo_write::TodoWriteTool),
        Box::new(submit_plan::SubmitPlanTool),
    ]
}

/// Scheduling tools: cron create/list/delete, `Sleep`, `RemoteTrigger`.
#[must_use]
pub fn scheduling() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(cron::CronCreateTool),
        Box::new(cron::CronListTool),
        Box::new(cron::CronDeleteTool),
        Box::new(sleep::SleepTool),
        Box::new(remote_trigger::RemoteTriggerTool),
    ]
}

/// Orchestration tools: `SendMessage`, task tools, worktree tools.
#[must_use]
pub fn orchestration() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(send_message::SendMessageTool),
        Box::new(tasks::TaskCreateTool),
        Box::new(tasks::TaskGetTool),
        Box::new(tasks::TaskUpdateTool),
        Box::new(tasks::TaskListTool),
        Box::new(tasks::TaskStopTool),
        Box::new(tasks::TaskOutputTool),
        Box::new(worktree::EnterWorktreeTool),
        Box::new(worktree::ExitWorktreeTool),
    ]
}

/// No tools (for pure chat agents).
#[must_use]
pub fn none() -> Vec<Box<dyn Tool>> {
    vec![]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_cost_uses_exact_static_pricing() {
        let estimate = estimate_cost("claude-sonnet-4-6", 1_000_000, 2_000_000).unwrap();

        assert_eq!(estimate.pricing.model, "claude-sonnet-4-6");
        assert!((estimate.input_usd - 3.0).abs() < f64::EPSILON);
        assert!((estimate.output_usd - 30.0).abs() < f64::EPSILON);
        assert!((estimate.total_usd - 33.0).abs() < f64::EPSILON);
    }

    #[test]
    fn pricing_lookup_accepts_first_party_provider_prefix() {
        let estimate = estimate_cost("openai/gpt-4o", 1_000_000, 1_000_000).unwrap();

        assert_eq!(estimate.pricing.model, "gpt-4o");
        assert!((estimate.total_usd - 12.5).abs() < f64::EPSILON);
    }

    #[test]
    fn estimate_cost_unknown_model_is_none() {
        assert!(estimate_cost("custom-provider/my-model", 1_000, 1_000).is_none());
        assert!(estimate_cost("llama3.1", 1_000, 1_000).is_none());
    }

    #[test]
    fn cost_tracker_does_not_invent_unknown_model_cost() {
        let tracker = CostTracker::new();
        tracker.add_with_model(
            &Usage {
                input_tokens: 1_000,
                output_tokens: 1_000,
                total_tokens: 2_000,
                cost_usd: None,
                provider_usage: serde_json::Value::Null,
            },
            "unknown-model",
        );

        assert_eq!(tracker.current().cost_usd, None);
    }
}
