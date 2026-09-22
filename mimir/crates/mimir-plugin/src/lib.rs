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

mod operation_runtime;
mod service_registry;
pub mod session_control;

mod state;

mod tui;

mod usage;

#[cfg(test)]
mod carrier_tests;

pub use agent_runtime::{
    AgentCapacitySnapshot, AgentRun, AgentRunBrief, AgentRunCallContext, AgentRunContinuation,
    AgentRunObservation, AgentRunOutcome, AgentRunRequest, AgentRunStatus, AgentRunUsage,
};

pub use carrier::{
    AGENT_RUNTIME_SERVICE, AgentInterceptionRegistration, AgentInterceptionService,
    AgentProfileRegistration, AgentRuntimeService, CarrierDiagnostic, CarrierStage,
    GuestAgentBackgroundHint, GuestAgentInterceptorCallback, GuestAgentIsolation,
    GuestAgentProfile, GuestAgentRequirements, GuestComponent, GuestHumanCommandCallback,
    GuestInterceptor, GuestMemoryLimit, GuestModelStream, GuestModelStreamNext, GuestObservation,
    GuestObservationSource, GuestProvider, GuestProviderCallback, GuestProviderExecution,
    GuestToolExecutionNext, HUMAN_COMMANDS_SERVICE, HumanCommandArgument, HumanCommandAvailability,
    HumanCommandDescriptor, HumanCommandInvocation, HumanCommandRegistration, HumanCommandsService,
    InstanceFactory, MountedPlugin, PROVIDER_CATALOG_SERVICE, PluginRuntime, ProviderCallContext,
    ProviderCatalogService, ProviderContributionRegistration, SessionObservationRegistration,
    SessionObservationService, TOOL_CATALOG_SERVICE, ToolCatalogDescriptor, ToolCatalogMutation,
    ToolCatalogRegistration, ToolCatalogService, agent_types, human_command_handler,
    human_commands, provider_catalog, provider_handler, session_observation, tool_catalog,
};

/// Shared value contracts, exported from their single WIT owners.
pub use carrier::bindings::mimir::{
    input::types as input_types, json::types as json_types,
    presentation::types as presentation_types,
};

pub use foundation::{
    DiagnosticSeverity, FoundationDiagnostic, FoundationHost, OperationSnapshot,
    PROMPT_CONTEXT_SERVICE,
};
pub use host_system::{HOST_SYSTEM_RECOVERY_LIMITATIONS, HOST_SYSTEM_SERVICE, HostSystemService};

pub use mcp_runtime::{
    MCP_RUNTIME_MAX_CONCURRENT_OPERATIONS, MCP_RUNTIME_MAX_OWNED_OPERATIONS, MCP_RUNTIME_SERVICE,
    MCP_RUNTIME_STREAM_CAPACITY, McpCallContext, McpCapabilities, McpProgress, McpRequest,
    McpResponse, McpRuntimeService, McpServerDescriptor, McpTerminal,
};

pub use model_runtime::{
    MODEL_RUNTIME_MAX_CONCURRENT_INFERENCES, MODEL_RUNTIME_SERVICE, MODEL_RUNTIME_STREAM_CAPACITY,
    ModelCallContext, ModelCapabilities, ModelDescriptor, ModelEventStream, ModelRuntimeService,
    ModelTerminal,
};
pub use state::{
    PLUGIN_STATE_KEY_BYTES, PLUGIN_STATE_NAMESPACE_BYTES, PLUGIN_STATE_VALUE_BYTES,
    PluginStateLimit, PluginStateService, StateCursor, StateEntry, StateError, StateMutation,
    StateMutationResult, StateScope,
};

pub use tui::{
    ActivityDay, CompletionCandidate, CompletionHandler, CompletionRequest, ComposerDraft,
    ComposerEdit, ComposerRegistration, ContributionGeneration, ControlEvent, Emphasis,
    FocusTarget, HostFocus, HostFrame, HostInputState, HostRegion, HostSlot, HostSlotHeights,
    InputDisposition, InputHandlerId, InputKey, InputModifiers, InputOutcome, LayoutClass,
    MAX_COMPLETION_CANDIDATES, MAX_COMPLETION_TEXT_BYTES, MAX_SCENE_HEIGHT, MAX_SCENE_WIDTH,
    PanelRole, PointerAction, PreparedContent, PreparedHostFrame, PreparedRow, PreparedScene,
    PreparedSurface, Question, QuestionAnswer, QuestionChoice, QuestionHandle, ResponsiveScenes,
    SceneBlock, SceneBounds, SceneCallback, SceneControl, SceneItem, SceneLine, SceneRect,
    SceneSnapshot, SceneSpan, Shortcut, SurfaceContribution, SurfaceFocus, SurfaceKind,
    SurfaceRefresh, TUI_BROKER_SERVICE, TabPosition, Tone, TuiBrokerError, TuiBrokerService,
    TuiDiagnostic, TuiInput, TuiInputHandler, TuiInputTarget, TuiOwner, TuiRegistration,
    ViewExtent, activity_calendar_lines, split_viewport, tab_positions,
};

pub use usage::{
    USAGE_QUERY_SERVICE, UsageDay, UsageModel, UsageQueryRequest, UsageQueryResponse,
    UsageQueryService, UsageScope, UsageTotals,
};

mod package;
pub use package::{
    CatalogScan, Diagnostic, DiagnosticStage, Frontend, INSTALL_RECEIPT_FILE_NAME, InstallReceipt,
    MANIFEST_FILE_NAME, Package, PackageCheck, PluginLifetime, RemoveConfirmation,
    SUPPORTED_MANIFEST_VERSION, valid_plugin_id,
};

pub use carrier::{ToolCallContext, ToolInvocation};
