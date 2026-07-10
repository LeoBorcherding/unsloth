//! # Cersei
//!
//! Internal Mimir runtime crates for coding-agent sessions.
//!
//! Cersei provides Mimir's `Agent` runtime, combining LLM providers, tools,
//! memory, permissions, and hooks into a session engine used by the TUI and
//! headless runner.

// Re-export sub-crates
pub use cersei_agent::effort::EffortLevel;
pub use cersei_agent::events::{
    self as events, AgentStream, ContextCompactionOutcome, ContextCompactionStart, SessionEvent,
    WarningState,
};
pub use cersei_agent::{
    AcceptedPlanContext, Agent, AgentBuilder, AgentOutput, LineRange, ParseLineRangeError,
    PlanArtifactRef, PromptIntent, RunInput, RunReference, RunReferenceKind, RunSkill,
    RunSubagentMention, SessionMode, TaskIntent, ToolCallRecord, TreeNavigationRequest,
    TreeSummaryMode, TurnLimit, persisted_usage_from_messages,
};
pub use cersei_agent::{contract, turn_mode};
pub use cersei_mcp as mcp;
pub use cersei_memory as memory;
pub use cersei_memory::SessionLeafTarget;
pub use cersei_provider as provider;
pub use cersei_tools as tools;
pub use cersei_types as types;
pub use cersei_types::{
    ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown,
};
