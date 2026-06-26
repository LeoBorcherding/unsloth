use std::path::PathBuf;

use cersei_agent::{
    AgentOutput, SessionMode,
    events::{PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent, TurnEvent, UsageEvent},
};
use cersei_types::{PlanProposal, Usage};
use color_eyre::eyre::Result;

use crate::{plan::PlanStore, session::SessionConfig};

use super::{stats::RunStats, util::millis_u64};

#[derive(Debug, Default)]
pub(in crate::headless) struct RunState {
    pub(super) text: String,
    pub(super) output: Option<AgentOutput>,
    pub(super) usage: Option<Usage>,
    pub(super) error: Option<String>,
    pub(super) plan: Option<PlanProposal>,
    pub(super) plan_path: Option<PathBuf>,
    pub(super) tools: Vec<ToolSummary>,
    pub(super) stats: RunStats,
    mode: Option<SessionMode>,
}

impl RunState {
    pub(in crate::headless) fn new() -> Self {
        Self {
            text: String::new(),
            output: None,
            usage: None,
            error: None,
            plan: None,
            plan_path: None,
            tools: Vec::new(),
            stats: RunStats::default(),
            mode: None,
        }
    }

    pub(in crate::headless) fn record_event(
        &mut self,
        event: &SessionEvent,
        session: &SessionConfig,
        plan_store: &PlanStore,
        mode: SessionMode,
    ) -> Result<()> {
        if self.mode.is_none() {
            self.mode = Some(mode);
        }
        self.stats.record_event(event);
        match event {
            SessionEvent::Stream(StreamEvent::TextDelta(text)) => self.text.push_str(text),
            SessionEvent::Tool(ToolEvent::Finished {
                name,
                is_error,
                duration,
                result,
                ..
            }) => self.tools.push(ToolSummary {
                name: name.clone(),
                is_error: *is_error,
                duration_ms: millis_u64(duration.as_millis()),
                result_bytes: result.len(),
            }),
            SessionEvent::Plan(
                PlanEvent::Submitted {
                    session_id, plan, ..
                }
                | PlanEvent::Updated {
                    session_id, plan, ..
                },
            ) if self.mode == Some(SessionMode::Plan) && session_id == &session.id => {
                let document = plan_store.save_submitted(&session.id, plan)?;
                self.plan = Some(plan.clone());
                self.plan_path = Some(document.path);
            }
            SessionEvent::Turn(TurnEvent::ModeSelected { selected_mode, .. }) => {
                self.mode = Some(selected_mode.session_mode());
            }
            SessionEvent::Turn(TurnEvent::ModeSwitched { to, .. }) => {
                self.mode = Some(to.session_mode());
            }
            SessionEvent::Turn(TurnEvent::Completed { usage, .. }) => {
                self.usage.get_or_insert_with(|| usage.clone());
            }
            SessionEvent::Usage(UsageEvent::Cumulative {
                cumulative_cost,
                input_tokens,
                output_tokens,
                reasoning_tokens,
                cache_read_tokens,
                cache_write_tokens,
                cache_prompt_tokens,
                ..
            }) => {
                self.usage = Some(Usage {
                    input_tokens: *input_tokens,
                    output_tokens: *output_tokens,
                    reasoning_tokens: *reasoning_tokens,
                    total_tokens: input_tokens.saturating_add(*output_tokens),
                    cost_usd: Some(*cumulative_cost),
                    provider_usage: serde_json::json!({
                        "cache_read_tokens": cache_read_tokens,
                        "cache_write_tokens": cache_write_tokens,
                        "cache_prompt_tokens": cache_prompt_tokens,
                    }),
                });
            }
            SessionEvent::Run(RunEvent::Error(message)) => self.error = Some(message.clone()),
            SessionEvent::Run(RunEvent::Complete(output)) => {
                self.usage = Some(output.usage.clone());
                self.output = Some(output.as_ref().clone());
            }
            _ => {}
        }
        Ok(())
    }

    pub(in crate::headless) fn final_text(&self) -> String {
        self.output
            .as_ref()
            .map_or_else(|| self.text.clone(), |output| output.text().to_string())
    }

    pub(in crate::headless) fn streamed_text(&self) -> &str {
        self.text.as_str()
    }

    pub(in crate::headless) fn mode(&self) -> Option<SessionMode> {
        self.mode
    }

    pub(in crate::headless) fn plan_path(&self) -> Option<&PathBuf> {
        self.plan_path.as_ref()
    }

    pub(in crate::headless) fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub(in crate::headless) fn is_complete(&self) -> bool {
        self.output.is_some()
    }
}

#[derive(Debug)]
pub(super) struct ToolSummary {
    pub(super) name: String,
    pub(super) is_error: bool,
    pub(super) duration_ms: u64,
    pub(super) result_bytes: usize,
}
