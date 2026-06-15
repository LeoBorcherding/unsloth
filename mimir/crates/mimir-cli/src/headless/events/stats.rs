use cersei::events::{
    ContextEvent, PlanEvent, RunEvent, SessionEvent, ToolEvent, ToolResultCompactionStage,
    TurnEvent,
};
use cersei::tools::ToolDisplayKind;

use super::util::evidence_anchor_count;

#[derive(Debug, Default)]
pub(super) struct RunStats {
    observed_turns: Option<u32>,
    max_token_estimate: u64,
    observed_tool_result_bytes: u64,
    original_tool_result_bytes: u64,
    compacted_tool_result_bytes: u64,
    compaction_count: u64,
    plan_nudge_count: u64,
    tool_error_count: u64,
    codebase_tool_usage_count: u64,
    fallback_classic_tool_usage_count: u64,
    evidence_anchor_count: u64,
    largest_tool_result: Option<LargestToolResult>,
    final_output_length: usize,
}

impl RunStats {
    pub(super) fn record_event(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::Tool(ToolEvent::Finished {
                name,
                result,
                is_error,
                details,
                presentation,
                ..
            }) => {
                let bytes = result.len();
                self.observed_tool_result_bytes = self
                    .observed_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.original_tool_result_bytes = self
                    .original_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.compacted_tool_result_bytes = self
                    .compacted_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.record_largest_tool_result(name, bytes);
                if *is_error {
                    self.tool_error_count = self.tool_error_count.saturating_add(1);
                }
                self.record_tool_family(presentation.display_kind);
                self.evidence_anchor_count = self
                    .evidence_anchor_count
                    .saturating_add(evidence_anchor_count(details));
            }
            SessionEvent::Tool(ToolEvent::ResultCompacted(compaction)) => {
                self.compaction_count = self.compaction_count.saturating_add(1);
                let saved = compaction
                    .original_bytes
                    .saturating_sub(compaction.compacted_bytes);
                match compaction.stage {
                    ToolResultCompactionStage::PreContextCap => {
                        self.original_tool_result_bytes =
                            self.original_tool_result_bytes.saturating_add(saved);
                    }
                    ToolResultCompactionStage::Budget => {
                        self.compacted_tool_result_bytes =
                            self.compacted_tool_result_bytes.saturating_sub(saved);
                    }
                }
            }
            SessionEvent::Plan(PlanEvent::ModeNudged(_)) => {
                self.plan_nudge_count = self.plan_nudge_count.saturating_add(1);
            }
            SessionEvent::Turn(TurnEvent::ModelRequestStarted { token_estimate, .. }) => {
                self.max_token_estimate = self.max_token_estimate.max(*token_estimate);
                self.record_turn(event_turn(event));
            }
            SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => {
                self.max_token_estimate = self.max_token_estimate.max(snapshot.token_estimate);
                self.record_turn(Some(snapshot.turn));
            }
            SessionEvent::Context(ContextEvent::CompactionStarted(start)) => {
                self.max_token_estimate = self.max_token_estimate.max(start.tokens_before);
                self.record_turn(Some(start.turn));
            }
            SessionEvent::Context(ContextEvent::CompactionFinished(result)) => {
                self.max_token_estimate = self.max_token_estimate.max(result.tokens_before);
                self.record_turn(Some(result.turn));
            }
            SessionEvent::Run(RunEvent::Complete(output)) => {
                self.final_output_length = output.text().len();
                self.record_turn(Some(output.turns));
            }
            SessionEvent::Stream(_)
            | SessionEvent::Tool(ToolEvent::Started { .. })
            | SessionEvent::Plan(PlanEvent::Submitted { .. } | PlanEvent::Updated { .. })
            | SessionEvent::Turn(
                TurnEvent::Started { .. }
                | TurnEvent::Completed { .. }
                | TurnEvent::ModelResponseStarted { .. },
            )
            | SessionEvent::Context(ContextEvent::TokenWarning { .. })
            | SessionEvent::Usage(_)
            | SessionEvent::Lifecycle(_)
            | SessionEvent::Run(RunEvent::Status(_) | RunEvent::Error(_)) => {
                self.record_turn(event_turn(event));
            }
        }
    }

    fn record_tool_family(&mut self, display_kind: ToolDisplayKind) {
        match display_kind {
            ToolDisplayKind::Codebase => {
                self.codebase_tool_usage_count = self.codebase_tool_usage_count.saturating_add(1);
            }
            ToolDisplayKind::Shell
            | ToolDisplayKind::FileOpen
            | ToolDisplayKind::FileContentSearch
            | ToolDisplayKind::FilePathSearch => {
                self.fallback_classic_tool_usage_count =
                    self.fallback_classic_tool_usage_count.saturating_add(1);
            }
            ToolDisplayKind::Generic
            | ToolDisplayKind::Web
            | ToolDisplayKind::FileChange
            | ToolDisplayKind::Todo
            | ToolDisplayKind::Plan
            | ToolDisplayKind::UserRequest => {}
        }
    }

    pub(super) fn finish(&self, final_text: &str) -> RunStatsSummary {
        RunStatsSummary {
            max_token_estimate: self.max_token_estimate,
            observed_tool_result_bytes: self.observed_tool_result_bytes,
            original_tool_result_bytes: self.original_tool_result_bytes,
            compacted_tool_result_bytes: self.compacted_tool_result_bytes,
            compaction_count: self.compaction_count,
            plan_nudge_count: self.plan_nudge_count,
            tool_error_count: self.tool_error_count,
            codebase_tool_usage_count: self.codebase_tool_usage_count,
            fallback_classic_tool_usage_count: self.fallback_classic_tool_usage_count,
            evidence_anchor_count: self.evidence_anchor_count,
            largest_tool_result: self.largest_tool_result.clone(),
            final_output_length: self.final_output_length.max(final_text.len()),
            observed_turns: self.observed_turns,
        }
    }

    fn record_turn(&mut self, turn: Option<u32>) {
        if let Some(turn) = turn {
            self.observed_turns = Some(self.observed_turns.map_or(turn, |last| last.max(turn)));
        }
    }

    fn record_largest_tool_result(&mut self, name: &str, bytes: usize) {
        let bytes = usize_to_u64(bytes);
        if self
            .largest_tool_result
            .as_ref()
            .is_some_and(|largest| largest.bytes >= bytes)
        {
            return;
        }

        self.largest_tool_result = Some(LargestToolResult {
            name: name.to_string(),
            bytes,
        });
    }
}

#[derive(Debug, Clone)]
pub(super) struct LargestToolResult {
    pub(super) name: String,
    pub(super) bytes: u64,
}

#[derive(Debug)]
pub(super) struct RunStatsSummary {
    pub(super) observed_turns: Option<u32>,
    pub(super) max_token_estimate: u64,
    pub(super) observed_tool_result_bytes: u64,
    pub(super) original_tool_result_bytes: u64,
    pub(super) compacted_tool_result_bytes: u64,
    pub(super) compaction_count: u64,
    pub(super) plan_nudge_count: u64,
    pub(super) tool_error_count: u64,
    pub(super) codebase_tool_usage_count: u64,
    pub(super) fallback_classic_tool_usage_count: u64,
    pub(super) evidence_anchor_count: u64,
    pub(super) largest_tool_result: Option<LargestToolResult>,
    pub(super) final_output_length: usize,
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn event_turn(event: &SessionEvent) -> Option<u32> {
    match event {
        SessionEvent::Turn(
            TurnEvent::Started { turn }
            | TurnEvent::Completed { turn, .. }
            | TurnEvent::ModelRequestStarted { turn, .. }
            | TurnEvent::ModelResponseStarted { turn, .. },
        ) => Some(*turn),
        SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => Some(snapshot.turn),
        SessionEvent::Context(ContextEvent::CompactionStarted(start)) => Some(start.turn),
        SessionEvent::Context(ContextEvent::CompactionFinished(result)) => Some(result.turn),
        SessionEvent::Run(RunEvent::Complete(output)) => Some(output.turns),
        SessionEvent::Stream(_)
        | SessionEvent::Tool(_)
        | SessionEvent::Plan(_)
        | SessionEvent::Context(ContextEvent::TokenWarning { .. })
        | SessionEvent::Usage(_)
        | SessionEvent::Lifecycle(_)
        | SessionEvent::Run(RunEvent::Status(_) | RunEvent::Error(_)) => None,
    }
}
