use std::{collections::HashMap, path::PathBuf};

use agent_client_protocol::schema::v1::{
    ContentBlock, ContentChunk, Cost, SessionUpdate, TextContent, UsageUpdate,
};
use cersei_agent::events::{
    ContextEvent, PlanEvent, SessionEvent, StreamEvent, ToolEvent, UsageEvent,
};

use super::{plans, tools};

/// Stateful, protocol-only event mapper. It emits complete snapshots and never hidden thinking.
pub(crate) struct EventTranslator {
    cwd: PathBuf,
    context_used: u64,
    context_size: u64,
    cumulative_cost: Option<f64>,

    tool_progress: HashMap<String, String>,
}

impl EventTranslator {
    pub(crate) fn new(cwd: impl Into<PathBuf>, context_size: u64) -> Self {
        Self {
            cwd: cwd.into(),
            context_used: 0,
            context_size,
            cumulative_cost: None,

            tool_progress: HashMap::new(),
        }
    }

    pub(crate) fn translate(&mut self, event: &SessionEvent) -> Vec<SessionUpdate> {
        match event {
            SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) if !text.is_empty() => {
                vec![SessionUpdate::AgentMessageChunk(text_chunk(text))]
            }
            SessionEvent::Stream(_) => Vec::new(),
            SessionEvent::Tool(ToolEvent::Started {
                name,
                id,
                input,
                presentation,
            }) => {
                if self.tool_progress.contains_key(id) {
                    return Vec::new();
                }
                self.tool_progress.insert(id.clone(), String::new());
                let mut updates = vec![SessionUpdate::ToolCall(tools::started_tool(
                    &self.cwd,
                    name,
                    id,
                    input,
                    presentation,
                ))];
                if name == "update_status"
                    && let Some(plan) = plans::status_snapshot(input)
                {
                    updates.push(SessionUpdate::Plan(plan));
                }
                updates
            }
            SessionEvent::Tool(ToolEvent::Progress { id, text }) if !text.is_empty() => {
                let Some(progress) = self.tool_progress.get_mut(id) else {
                    return Vec::new();
                };
                append_bounded(progress, text);
                vec![SessionUpdate::ToolCallUpdate(tools::progress_update(
                    id, progress,
                ))]
            }
            SessionEvent::Tool(ToolEvent::OutputDelta(delta)) if !delta.bytes.is_empty() => {
                let Some(progress) = self.tool_progress.get_mut(&delta.tool_call_id) else {
                    return Vec::new();
                };
                append_bounded(progress, &String::from_utf8_lossy(&delta.bytes));
                vec![SessionUpdate::ToolCallUpdate(tools::progress_update(
                    &delta.tool_call_id,
                    progress,
                ))]
            }

            SessionEvent::Tool(ToolEvent::Finished(tool)) => {
                self.tool_progress.remove(&tool.id);
                vec![SessionUpdate::ToolCallUpdate(tools::finished_tool(
                    &self.cwd, tool,
                ))]
            }
            SessionEvent::Tool(
                ToolEvent::OutputDelta(_)
                | ToolEvent::Progress { .. }
                | ToolEvent::ResultCompacted(_),
            ) => Vec::new(),
            SessionEvent::Plan(PlanEvent::Submitted { plan, .. }) => {
                let mut updates = vec![SessionUpdate::Plan(plans::proposal_snapshot(plan))];
                updates.extend(
                    plans::proposal_message_chunks(plan)
                        .into_iter()
                        .map(|text| SessionUpdate::AgentMessageChunk(text_chunk(text))),
                );
                updates
            }
            SessionEvent::Plan(PlanEvent::Updated { plan, .. }) => {
                vec![SessionUpdate::Plan(plans::proposal_snapshot(plan))]
            }
            SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => {
                self.context_used = snapshot.usage.used_prompt_tokens;
                if snapshot.context_window > 0 {
                    self.context_size = snapshot.context_window;
                }
                self.usage()
            }
            SessionEvent::Context(ContextEvent::Projection {
                usage,
                context_window,
                ..
            }) => {
                self.context_used = usage.used_prompt_tokens;
                if *context_window > 0 {
                    self.context_size = *context_window;
                }
                self.usage()
            }
            SessionEvent::Usage(UsageEvent::Cumulative {
                cumulative_cost, ..
            }) => {
                self.cumulative_cost = cumulative_cost.is_finite().then_some(*cumulative_cost);
                self.usage()
            }
            SessionEvent::Context(_)
            | SessionEvent::Turn(_)
            | SessionEvent::Tree(_)
            | SessionEvent::Lifecycle(_)
            | SessionEvent::Run(_) => Vec::new(),
        }
    }

    fn usage(&self) -> Vec<SessionUpdate> {
        if self.context_size == 0 {
            return Vec::new();
        }
        let mut update =
            UsageUpdate::new(self.context_used.min(self.context_size), self.context_size);
        if let Some(cost) = self.cumulative_cost {
            update = update.cost(Cost::new(cost, "USD"));
        }
        vec![SessionUpdate::UsageUpdate(update)]
    }
}

fn append_bounded(progress: &mut String, delta: &str) {
    const MAX_PROGRESS: usize = 64 * 1024;
    if progress.len() >= MAX_PROGRESS {
        return;
    }
    let available = MAX_PROGRESS.saturating_sub(progress.len());
    let mut end = delta.len().min(available);
    while !delta.is_char_boundary(end) {
        end -= 1;
    }
    progress.push_str(&delta[..end]);
}

fn text_chunk(text: impl Into<String>) -> ContentChunk {
    ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
}

#[cfg(test)]
mod tests {
    use super::*;

    use cersei_agent::events::ContextSnapshot;
    use cersei_types::{PlanDeliveryStage, PlanProposal, PlanTab};
    use std::path::Path;

    #[test]
    fn usage_uses_latest_context_and_cumulative_usd() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 200_000);
        translator.translate(&SessionEvent::Usage(UsageEvent::Cumulative {
            turn_cost: 1.0,
            cumulative_cost: 2.5,
            input_tokens: 1,
            output_tokens: 2,
            reasoning_tokens: 0,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            cache_prompt_tokens: 0,
        }));
        let updates = translator.translate(&SessionEvent::Context(ContextEvent::Snapshot(
            ContextSnapshot {
                usage: cersei_agent::context_analyzer::PromptTokenUsage {
                    used_prompt_tokens: 12_345,
                    ..Default::default()
                },
                context_window: 200_000,
                ..ContextSnapshot::default()
            },
        )));
        assert!(
            matches!(&updates[0], SessionUpdate::UsageUpdate(update) if update.used == 12_345 && update.cost.as_ref().is_some_and(|cost| cost.currency == "USD"))
        );
    }

    #[test]
    fn hidden_thinking_never_maps_to_acp_thought_chunks() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let updates = translator.translate(&SessionEvent::Stream(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "secret".into(),
            kind: cersei_types::ThinkingKind::Hidden,
        }));
        assert!(updates.is_empty());
    }

    #[test]
    fn submitted_plan_is_emitted_in_order_across_bounded_message_chunks() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let body = format!("{}tail", "é".repeat(9_000));
        let plan = PlanProposal {
            name: "large-plan".into(),
            tabs: vec![PlanTab {
                title: "Design".into(),
                body: body.clone(),
            }],
            delivery_steps: vec![PlanDeliveryStage {
                title: "Ship".into(),
                body: "all content".into(),
            }],
        };

        let updates = translator.translate(&SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-call".into(),
            session_id: "session".into(),
            plan,
        }));
        assert!(matches!(updates.first(), Some(SessionUpdate::Plan(_))));
        let chunks = updates
            .iter()
            .filter_map(|update| {
                let SessionUpdate::AgentMessageChunk(chunk) = update else {
                    return None;
                };
                let ContentBlock::Text(text) = &chunk.content else {
                    return None;
                };
                Some(text.text.as_str())
            })
            .collect::<Vec<_>>();
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| chunk.len() <= 16 * 1024));
        assert_eq!(
            chunks.concat(),
            format!(
                "# large-plan\n\n## Design\n{body}\n\n## Delivery\n\n1. **Ship**\nall content\n"
            )
        );
    }

    #[test]
    fn output_chunks_preserve_exact_boundaries() {
        let mut output = String::new();
        append_bounded(&mut output, "hel");
        append_bounded(&mut output, "lo");
        assert_eq!(output, "hello");
    }
}
