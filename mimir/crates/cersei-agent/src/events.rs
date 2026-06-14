//! Session events: the runtime event enum, `AgentStream`, and control messages.

use cersei_tools::ToolPresentation;
use cersei_types::{CerseiError, PlanProposal, StopReason, Usage};
use std::time::Duration;
use tokio::sync::mpsc;

use crate::AgentOutput;

// ─── Session events ──────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub enum SessionEvent {
    // Streaming content
    TextDelta(String),
    ThinkingDelta(String),

    // Tool lifecycle
    ToolStarted {
        name: String,
        id: String,
        input: serde_json::Value,
        presentation: ToolPresentation,
    },
    ToolFinished {
        name: String,
        id: String,
        result: String,
        is_error: bool,
        details: serde_json::Value,
        presentation: ToolPresentation,
        duration: Duration,
    },
    ToolResultCompacted(ToolResultCompaction),
    // Plan lifecycle
    PlanSubmitted {
        id: String,
        session_id: String,
        plan: PlanProposal,
    },
    PlanUpdated {
        id: String,
        session_id: String,
        plan: PlanProposal,
    },
    PlanModeNudged(PlanModeNudgeEvent),

    // Turn lifecycle
    TurnStart {
        turn: u32,
    },
    TurnComplete {
        turn: u32,
        stop_reason: StopReason,
        usage: Usage,
    },
    ModelRequestStart {
        turn: u32,
        message_count: usize,
        token_estimate: u64,
    },
    ModelResponseStart {
        turn: u32,
        model: String,
    },

    // Context management
    ContextSnapshot(ContextSnapshot),
    ContextCompactionStarted(ContextCompactionStart),
    ContextCompactionFinished(ContextCompactionResult),
    TokenWarning {
        pct_used: f64,
        state: WarningState,
    },

    // Session lifecycle
    SessionLoaded {
        session_id: String,
        message_count: usize,
    },
    SessionSaved {
        session_id: String,
    },

    // Cost tracking (realtime)
    CumulativeUsage {
        turn_cost: f64,
        cumulative_cost: f64,
        input_tokens: u64,
        output_tokens: u64,
    },

    // Terminal
    Status(String),
    Error(String),
    Complete(AgentOutput),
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
        }
    }

    #[must_use]
    pub fn with_tool_call_id(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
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
}

impl PlanModeNudgeKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SubmitPlan => "submit_plan",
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
}

/// Describes a completed context compaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextCompactionResult {
    pub turn: u32,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub messages_before: usize,
    pub messages_after: usize,
    pub strategy: ContextCompactionStrategy,
    pub summary: String,
}

/// Identifies how context was compacted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextCompactionStrategy {
    LlmSummary,
    FallbackSnip,
}

impl ContextCompactionStrategy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LlmSummary => "llm_summary",
            Self::FallbackSnip => "fallback_snip",
        }
    }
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
                SessionEvent::Complete(output) => return Ok(output),
                SessionEvent::Error(e) => return Err(CerseiError::Other(anyhow::anyhow!(e))),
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
                SessionEvent::TextDelta(t) => text.push_str(&t),
                SessionEvent::Complete(_) => return Ok(text),
                SessionEvent::Error(e) => return Err(CerseiError::Other(anyhow::anyhow!(e))),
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
