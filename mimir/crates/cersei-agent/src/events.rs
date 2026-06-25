//! Session events: the runtime event enum, `AgentStream`, and control messages.

use cersei_tools::{ToolOutputProfile, ToolPresentation};
use cersei_types::{
    CerseiError, ContextCompactionReason, ContextCompactionStatus, ContextCompactionStrategy,
    ContextTokenBreakdown, PlanProposal, StopReason, Usage,
};
use std::time::Duration;
use tokio::sync::mpsc;

use crate::{
    AgentOutput,
    turn_mode::{BuildSubmode, ClassificationSource, TurnMode},
};

// ─── Session events ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "SessionEvent is a public event API; boxing ToolEvent would churn every emitter and consumer."
)]
pub enum SessionEvent {
    Stream(StreamEvent),
    Tool(ToolEvent),
    Plan(PlanEvent),
    Turn(TurnEvent),
    Context(ContextEvent),
    Usage(UsageEvent),
    Lifecycle(LifecycleEvent),
    Run(RunEvent),
}

impl SessionEvent {
    #[must_use]
    pub fn category(&self) -> &'static str {
        match self {
            Self::Stream(_) => "stream",
            Self::Tool(_) => "tool",
            Self::Plan(_) => "plan",
            Self::Turn(_) => "turn",
            Self::Context(_) => "context",
            Self::Usage(_) => "usage",
            Self::Lifecycle(_) => "lifecycle",
            Self::Run(_) => "run",
        }
    }

    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Stream(event) => event.kind(),
            Self::Tool(event) => event.kind(),
            Self::Plan(event) => event.kind(),
            Self::Turn(event) => event.kind(),
            Self::Context(event) => event.kind(),
            Self::Usage(event) => event.kind(),
            Self::Lifecycle(event) => event.kind(),
            Self::Run(event) => event.kind(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextDelta(String),
    ThinkingDelta(String),
}

impl StreamEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::TextDelta(_) => "text_delta",
            Self::ThinkingDelta(_) => "thinking_delta",
        }
    }
}

#[derive(Debug, Clone)]
pub enum ToolEvent {
    Started {
        name: String,
        id: String,
        input: serde_json::Value,
        presentation: ToolPresentation,
    },
    Finished {
        name: String,
        id: String,
        result: String,
        is_error: bool,
        details: serde_json::Value,
        output_profile: ToolOutputProfile,
        presentation: ToolPresentation,
        duration: Duration,
    },
    ResultCompacted(ToolResultCompaction),
}

impl ToolEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Started { .. } => "tool_started",
            Self::Finished { .. } => "tool_finished",
            Self::ResultCompacted(_) => "tool_result_compacted",
        }
    }
}

#[derive(Debug, Clone)]
pub enum PlanEvent {
    Submitted {
        id: String,
        session_id: String,
        plan: PlanProposal,
    },
    Updated {
        id: String,
        session_id: String,
        plan: PlanProposal,
    },
    ModeNudged(PlanModeNudgeEvent),
}

impl PlanEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Submitted { .. } => "plan_submitted",
            Self::Updated { .. } => "plan_updated",
            Self::ModeNudged(_) => "plan_mode_nudged",
        }
    }
}

#[derive(Debug, Clone)]
pub enum TurnEvent {
    ModeClassified {
        mode: TurnMode,
        source: ClassificationSource,
        provider: Option<String>,
        model: Option<String>,
        fallback_reason: Option<String>,
    },
    ModeEscalated {
        from: BuildSubmode,
        to: BuildSubmode,
        reason: String,
    },
    Started {
        turn: u32,
    },
    Completed {
        turn: u32,
        stop_reason: StopReason,
        usage: Usage,
    },
    ModelRequestStarted {
        turn: u32,
        message_count: usize,
        token_estimate: u64,
        system_prompt_tokens: u64,
        tool_definitions_tokens: u64,
        conversation_history_tokens: u64,
        tool_results_tokens: u64,
        attachments_tokens: u64,
        request_local_guidance: Vec<String>,
    },
    ModelResponseStarted {
        turn: u32,
        model: String,
    },
}

impl TurnEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ModeClassified { .. } => "mode_classified",
            Self::ModeEscalated { .. } => "mode_escalated",
            Self::Started { .. } => "turn_started",
            Self::Completed { .. } => "turn_completed",
            Self::ModelRequestStarted { .. } => "model_request_started",
            Self::ModelResponseStarted { .. } => "model_response_started",
        }
    }
}

#[derive(Debug, Clone)]
pub enum ContextEvent {
    Snapshot(ContextSnapshot),
    CompactionStarted(ContextCompactionStart),
    CompactionCompleted(ContextCompactionOutcome),
    TokenWarning { pct_used: f64, state: WarningState },
}

impl ContextEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Snapshot(_) => "context_snapshot",
            Self::CompactionStarted(_) => "context_compaction_started",
            Self::CompactionCompleted(_) => "context_compaction_completed",
            Self::TokenWarning { .. } => "token_warning",
        }
    }
}

#[derive(Debug, Clone)]
pub enum LifecycleEvent {
    Loaded {
        session_id: String,
        message_count: usize,
    },
    Saved {
        session_id: String,
    },
}

impl LifecycleEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Loaded { .. } => "session_loaded",
            Self::Saved { .. } => "session_saved",
        }
    }
}

#[derive(Debug, Clone)]
pub enum UsageEvent {
    Cumulative {
        turn_cost: f64,
        cumulative_cost: f64,
        input_tokens: u64,
        output_tokens: u64,
        reasoning_tokens: u64,
    },
}

impl UsageEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Cumulative { .. } => "cumulative_usage",
        }
    }
}

#[derive(Debug, Clone)]
pub enum RunEvent {
    Status(String),
    Error(String),
    Complete(Box<AgentOutput>),
}

impl RunEvent {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Status(_) => "status",
            Self::Error(_) => "error",
            Self::Complete(_) => "complete",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResultCompaction {
    pub stage: ToolResultCompactionStage,
    pub tool_call_id: Option<String>,
    pub tool_name: String,
    pub original_bytes: u64,
    pub compacted_bytes: u64,
    pub strategy: String,
    pub profile_kind: String,
    pub artifact_path: Option<String>,
    pub artifact_strategy: Option<String>,
}

impl ToolResultCompaction {
    #[must_use]
    pub fn new(
        stage: ToolResultCompactionStage,
        tool_name: &str,
        original_bytes: usize,
        compacted_bytes: usize,
        strategy: &str,
        profile_kind: &str,
    ) -> Self {
        Self {
            stage,
            tool_call_id: None,
            tool_name: tool_name.to_string(),
            original_bytes: usize_to_u64(original_bytes),
            compacted_bytes: usize_to_u64(compacted_bytes),
            strategy: strategy.to_string(),
            profile_kind: profile_kind.to_string(),
            artifact_path: None,
            artifact_strategy: None,
        }
    }

    #[must_use]
    pub fn with_tool_call_id(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
        self
    }

    #[must_use]
    pub fn with_artifact(mut self, path: impl Into<String>, strategy: impl Into<String>) -> Self {
        self.artifact_path = Some(path.into());
        self.artifact_strategy = Some(strategy.into());
        self
    }

    #[must_use]
    pub fn saved_bytes(&self) -> usize {
        let saved = self.original_bytes.saturating_sub(self.compacted_bytes);
        usize::try_from(saved).unwrap_or(usize::MAX)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolResultCompactionStage {
    PreContextCap,
    Budget,
}

impl ToolResultCompactionStage {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PreContextCap => "pre_context_cap",
            Self::Budget => "budget",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanModeNudgeEvent {
    pub kind: PlanModeNudgeKind,
    pub count: u32,
    pub max: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanModeNudgeKind {
    SubmitPlan,
    PartialRefresh,
    FullRefresh,
}

impl PlanModeNudgeKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SubmitPlan => "submit_plan",
            Self::PartialRefresh => "partial_refresh",
            Self::FullRefresh => "full_refresh",
        }
    }
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

#[derive(Debug, Clone, Default)]
pub struct ContextSnapshot {
    pub turn: u32,
    pub message_count: usize,
    pub token_estimate: u64,
    pub system_prompt_tokens: u64,
    pub tool_definitions_tokens: u64,
    pub conversation_history_tokens: u64,
    pub tool_results_tokens: u64,
    pub attachments_tokens: u64,
    pub input_token_estimate: u64,
    pub output_token_estimate: u64,
    pub context_window: u64,
    pub tool_result_chars: usize,
    pub tool_result_budget: usize,
    pub compression_level: String,
    pub tool_results_by_tool: Vec<ToolResultStats>,
}

/// Describes a context compaction beginning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextCompactionStart {
    pub turn: u32,
    pub tokens_before: u64,
    pub messages_before: usize,
    pub context_window: u64,
    pub target_tokens_after: u64,
}

/// Describes the final context compaction outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextCompactionOutcome {
    pub turn: u32,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub input_token_estimate: u64,
    pub output_token_estimate: u64,
    pub messages_before: usize,
    pub messages_after: usize,
    pub context_window: u64,
    pub target_tokens_after: u64,
    pub kept_message_count: usize,
    pub kept_token_estimate: u64,
    pub status: ContextCompactionStatus,
    pub reason: Option<ContextCompactionReason>,
    pub strategy: Option<ContextCompactionStrategy>,
    pub before_breakdown: ContextTokenBreakdown,
    pub after_breakdown: ContextTokenBreakdown,
    pub summary: String,
}

#[derive(Debug, Clone, Default)]
pub struct ToolResultStats {
    pub tool_name: String,
    pub count: usize,
    pub chars: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum WarningState {
    Normal,
    Warning,
    Critical,
}

// ─── Agent stream ────────────────────────────────────────────────────────────

/// Returned by `agent.run_stream()`. Provides async event iteration and control.
pub struct AgentStream {
    rx: mpsc::Receiver<SessionEvent>,
    control_tx: mpsc::Sender<AgentControl>,
}

impl AgentStream {
    pub(crate) fn new(
        rx: mpsc::Receiver<SessionEvent>,
        control_tx: mpsc::Sender<AgentControl>,
    ) -> Self {
        Self { rx, control_tx }
    }

    /// Send a cancellation signal.
    pub fn cancel(&self) {
        let _ = self.control_tx.try_send(AgentControl::Cancel);
    }

    /// Receive the next event.
    pub async fn next(&mut self) -> Option<SessionEvent> {
        self.rx.recv().await
    }

    /// Collect all events and return the final output.
    ///
    /// # Errors
    ///
    /// Returns an error if the stream emits an error event or ends before a
    /// completion event arrives.
    pub async fn collect(mut self) -> cersei_types::Result<AgentOutput> {
        while let Some(event) = self.rx.recv().await {
            match event {
                SessionEvent::Run(RunEvent::Complete(output)) => return Ok(*output),
                SessionEvent::Run(RunEvent::Error(e)) => {
                    return Err(CerseiError::Other(anyhow::anyhow!(e)));
                }
                _ => {}
            }
        }
        Err(CerseiError::Cancelled)
    }

    /// Collect only text deltas into a single string.
    ///
    /// # Errors
    ///
    /// Returns an error if the stream emits an error event.
    pub async fn collect_text(mut self) -> cersei_types::Result<String> {
        let mut text = String::new();
        while let Some(event) = self.rx.recv().await {
            match event {
                SessionEvent::Stream(StreamEvent::TextDelta(t)) => text.push_str(&t),
                SessionEvent::Run(RunEvent::Complete(_)) => return Ok(text),
                SessionEvent::Run(RunEvent::Error(e)) => {
                    return Err(CerseiError::Other(anyhow::anyhow!(e)));
                }
                _ => {}
            }
        }
        Ok(text)
    }
}

// ─── Control messages ────────────────────────────────────────────────────────

#[derive(Debug)]
pub(crate) enum AgentControl {
    Cancel,
}
