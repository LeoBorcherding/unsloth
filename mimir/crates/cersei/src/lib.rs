//! # Cersei
//!
//! Internal Mimir runtime crates for coding-agent sessions.
//!
//! Cersei provides Mimir's `Agent` runtime, combining LLM providers, tools,
//! memory, permissions, and hooks into a session engine used by the TUI and
//! headless runner.
//!
//! ## Quick Start
//!
//! ```rust,ignore
//! use cersei::prelude::*;
//!
//! let output = Agent::builder()
//!     .provider(AnthropicMessages::from_env()?)
//!     .tools(cersei::tools::coding())
//!     .run_with(RunInput::new("Fix the failing tests"))
//!     .await?;
//!
//! println!("{}", output.text());
//! ```

// Re-export sub-crates
pub use cersei_agent::effort::EffortLevel;
pub use cersei_agent::events::{
    self as events, AgentStream, ContextCompactionOutcome, ContextCompactionStart, SessionEvent,
    WarningState,
};
pub use cersei_agent::reporters;
pub use cersei_agent::{
    AcceptedPlanContext, Agent, AgentBuilder, AgentOutput, LineRange,
    ParseLineRangeError, PlanRunIntent, Reporter, RunInput, RunReference, RunReferenceKind,
    RunSkill, SessionMode, ToolCallRecord, TreeNavigationRequest, TreeSummaryMode,
    persisted_usage_from_messages,
};
pub use cersei_agent::{contract, plan_mode, turn_mode};
pub use cersei_hooks as hooks;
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

// Convenience re-exports for common providers
pub use cersei_provider::{
    AnthropicMessages, GoogleGenerativeAi, OpenAiChatCompletions, OpenAiResponses,
};

/// The prelude — import this for the most common types.
pub mod prelude {
    // Core agent
    pub use crate::{
        Agent, AgentBuilder, AgentOutput, RunInput, SessionMode,
        ToolCallRecord,
    };
    pub use crate::{
        AgentStream, ContextCompactionOutcome, ContextCompactionReason, ContextCompactionStart,
        ContextCompactionStatus, ContextCompactionStrategy, Reporter, SessionEvent,
    };

    // Providers
    pub use crate::provider::{Auth, CompletionRequest, Provider, ProviderOptions};
    pub use crate::{
        AnthropicMessages, GoogleGenerativeAi, OpenAiChatCompletions, OpenAiResponses,
    };

    // Types
    pub use cersei_types::{
        CerseiError, ContentBlock, ContextTokenBreakdown, Message, MessageContent, MessageMetadata,
        PlanDeliveryStage, PlanProposal, PlanTab, Result, Role, StopReason, StreamEvent,
        ToolDefinition, Usage,
    };

    // Tools
    pub use cersei_tools::permissions::{
        AllowAll, AllowReadOnly, DenyAll, InteractivePolicy, PathAccess, PermissionDecision,
        PermissionPolicy, PermissionRequest, PermissionTarget, RuleBased,
    };
    pub use cersei_tools::tasks::{TaskId, TaskStore};
    pub use cersei_tools::{
        PermissionLevel, Tool, ToolCategory, ToolContext, ToolExecute, ToolResult,
    };

    // Memory
    pub use cersei_memory::{
        Memory, MemoryStack, ProjectedCompaction, ProjectedMessage, ProjectedSessionEntry,
        SessionCompaction, SessionCompactionDetails, SessionCompactionRef, SessionEntry,
        SessionHeader, SessionLeafTarget, SessionTranscript,
    };

    // Hooks
    pub use cersei_hooks::{Hook, HookAction, HookContext, HookEvent};

    // Derive macro
    pub use cersei_tools_derive::Tool;

    // Re-export for derive macro usage
    pub use async_trait::async_trait;
    pub use schemars;
    pub use serde;
    pub use serde_json;
}
