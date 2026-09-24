use super::{plans, tools};
use agent_client_protocol::schema::v1::{
    ContentBlock, ContentChunk, Plan, PlanEntryStatus, SessionUpdate, TextContent, ToolCallContent,
    ToolCallUpdate, ToolCallUpdateFields, UsageUpdate,
};
use mimir_agent::{
    FinishedTool,
    events::{
        ContextEvent, HistoryCheckpointPhase, PlanEvent, RunEvent, SessionEvent, ToolEvent,
        UsageEvent,
    },
};
use mimir_tools::{ToolDisplayKind, ToolPresentation, tool_names};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
};

#[derive(Clone, Debug, Eq, PartialEq)]
enum ToolActivity {
    Visible,
    Status,
    SubagentLaunch,
    SubagentControl { canonical_id: String },
}

#[derive(Clone, Debug)]
struct ToolInvocation {
    activity: ToolActivity,
    finished: bool,
    terminal_id: Option<String>,
    progress: Option<String>,
}

/// One reducer for durable host invocation IDs, live events and replay.
/// Collections in ACP updates are replacement snapshots, never append deltas.
pub(crate) struct EventTranslator {
    cwd: PathBuf,
    context_used: u64,
    context_size: u64,
    last_usage: Option<(u64, u64)>,
    tools: HashMap<String, ToolInvocation>,
    provider_ids: HashMap<String, String>,
    active_cards: HashSet<String>,
    current_plan: Option<Plan>,
    status_notice: Option<String>,
    checkpoint_phase: Option<HistoryCheckpointPhase>,
    retry_attempt: Option<u32>,
    subagents: HashMap<String, String>,
    subagent_progress: HashMap<String, mimir_types::SubagentRunPresentation>,
}

impl EventTranslator {
    pub(crate) fn new(cwd: impl Into<PathBuf>, context_size: u64) -> Self {
        Self {
            cwd: cwd.into(),
            context_used: 0,
            context_size,
            last_usage: None,
            tools: HashMap::new(),
            provider_ids: HashMap::new(),
            active_cards: HashSet::new(),
            current_plan: None,
            status_notice: None,
            checkpoint_phase: None,
            retry_attempt: None,
            subagents: HashMap::new(),
            subagent_progress: HashMap::new(),
        }
    }

    pub(crate) fn set_context_size(&mut self, context_size: u64) {
        if context_size > 0 {
            self.context_size = context_size;
        }
    }

    pub(crate) fn translate(&mut self, event: &SessionEvent) -> Vec<SessionUpdate> {
        match event {
            SessionEvent::Tool(ToolEvent::Started {
                name,
                id,
                invocation_id,
                input,
                presentation,
            }) => {
                self.provider_ids.insert(id.clone(), invocation_id.clone());
                self.tool_started(name, invocation_id, input, presentation)
            }
            SessionEvent::Tool(ToolEvent::Finished(tool)) => self.tool_finished(tool),
            SessionEvent::Tool(ToolEvent::TerminalAttached { id, terminal_id }) => {
                self.terminal_attached(id, terminal_id)
            }
            SessionEvent::Tool(ToolEvent::Progress { id, text }) => self.progress(id, text),
            SessionEvent::Plan(
                PlanEvent::Submitted { plan, .. } | PlanEvent::Updated { plan, .. },
            ) => self.plan_update(plans::proposal_snapshot(plan)),
            SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => {
                self.context_used = snapshot.usage.used_prompt_tokens;
                self.set_context_size(snapshot.context_window);
                self.usage()
            }
            SessionEvent::Context(ContextEvent::Projection {
                usage,
                context_window,
                ..
            }) => {
                self.context_used = usage.used_prompt_tokens;
                self.set_context_size(*context_window);
                self.usage()
            }
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint)) => {
                if self.checkpoint_phase == Some(checkpoint.phase) {
                    return Vec::new();
                }
                self.checkpoint_phase = Some(checkpoint.phase);
                let text = match checkpoint.phase {
                    HistoryCheckpointPhase::Running => "Compressing context…",
                    HistoryCheckpointPhase::Applied => "Context compressed.",
                    HistoryCheckpointPhase::Failed => "Context compression failed.",
                    HistoryCheckpointPhase::Skipped => return Vec::new(),
                };
                vec![SessionUpdate::AgentMessageChunk(text_chunk(text))]
            }
            SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) => {
                if self.retry_attempt == Some(retry.attempt) {
                    return Vec::new();
                }
                self.retry_attempt = Some(retry.attempt);
                vec![SessionUpdate::AgentMessageChunk(text_chunk(format!(
                    "Provider request interrupted; retrying ({}/{}).",
                    retry.attempt, retry.max_attempts
                )))]
            }
            SessionEvent::Run(RunEvent::Complete(_))
            | SessionEvent::Turn(mimir_agent::TurnEvent::Completed { .. }) => {
                self.retry_attempt = None;
                Vec::new()
            }
            SessionEvent::Usage(UsageEvent::Cumulative { .. }) => self.usage(),
            _ => Vec::new(),
        }
    }

    pub(crate) fn tool_started(
        &mut self,
        name: &str,
        id: &str,
        input: &serde_json::Value,
        presentation: &ToolPresentation,
    ) -> Vec<SessionUpdate> {
        if self.tools.contains_key(id) {
            return Vec::new();
        }
        let activity = if presentation.display_kind == ToolDisplayKind::Status
            && name == tool_names::UPDATE_STATUS
            && plans::status_snapshot(input).is_some()
        {
            ToolActivity::Status
        } else if presentation.display_kind == ToolDisplayKind::Agent {
            if let Some(canonical_id) = requested_subagent_run(name, input)
                .and_then(|run| self.subagents.get(run))
                .cloned()
            {
                ToolActivity::SubagentControl { canonical_id }
            } else if name == "agent" {
                ToolActivity::SubagentLaunch
            } else {
                ToolActivity::Visible
            }
        } else {
            ToolActivity::Visible
        };
        self.tools.insert(
            id.to_string(),
            ToolInvocation {
                activity: activity.clone(),
                finished: false,
                terminal_id: None,
                progress: None,
            },
        );
        match activity {
            ToolActivity::Status => {
                let mut updates =
                    self.plan_update(plans::status_snapshot(input).expect("validated status"));
                let notice = plans::status_analysis(input).unwrap_or_default();
                if !notice.is_empty() && self.status_notice.as_ref() != Some(&notice) {
                    self.status_notice = Some(notice.clone());
                    updates.push(SessionUpdate::AgentMessageChunk(text_chunk(notice)));
                }
                updates
            }
            ToolActivity::SubagentControl { .. } => Vec::new(),
            ToolActivity::Visible | ToolActivity::SubagentLaunch => {
                self.active_cards.insert(id.to_string());
                vec![SessionUpdate::ToolCall(tools::started_tool(
                    &self.cwd,
                    id,
                    input,
                    presentation,
                ))]
            }
        }
    }

    fn terminal_attached(&mut self, provider_id: &str, terminal_id: &str) -> Vec<SessionUpdate> {
        let Some(id) = self.provider_ids.get(provider_id).cloned() else {
            return Vec::new();
        };
        self.bind_terminal(&id, terminal_id)
    }

    pub(super) fn bind_terminal(&mut self, id: &str, terminal_id: &str) -> Vec<SessionUpdate> {
        let Some(invocation) = self.tools.get_mut(id) else {
            return Vec::new();
        };
        if invocation.finished || invocation.terminal_id.is_some() {
            return Vec::new();
        }
        invocation.terminal_id = Some(terminal_id.to_string());
        vec![SessionUpdate::ToolCallUpdate(tools::terminal_attachment(
            id,
            terminal_id,
        ))]
    }

    fn progress(&mut self, provider_id: &str, text: &str) -> Vec<SessionUpdate> {
        let Some(id) = self.provider_ids.get(provider_id) else {
            return Vec::new();
        };
        let Some(invocation) = self.tools.get_mut(id) else {
            return Vec::new();
        };
        if invocation.finished
            || invocation.terminal_id.is_some()
            || !self.active_cards.contains(id)
        {
            return Vec::new();
        }
        let text = concise(text, 1024);
        if text.is_empty() || invocation.progress.as_ref() == Some(&text) {
            return Vec::new();
        }
        invocation.progress = Some(text.clone());
        vec![SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(
            id.clone(),
            ToolCallUpdateFields::new().content(vec![ToolCallContent::from(text)]),
        ))]
    }

    pub(crate) fn tool_finished(&mut self, tool: &FinishedTool) -> Vec<SessionUpdate> {
        let id = &tool.invocation_id;
        let Some(invocation) = self.tools.get_mut(id) else {
            return Vec::new();
        };
        if invocation.finished {
            return Vec::new();
        }
        invocation.finished = true;
        match invocation.activity.clone() {
            ToolActivity::Visible => {
                self.active_cards.remove(id);
                let update =
                    tools::finished_tool(&self.cwd, tool, invocation.terminal_id.as_deref());
                vec![SessionUpdate::ToolCallUpdate(update)]
            }
            ToolActivity::Status if !tool.is_error => Vec::new(),
            ToolActivity::Status => self.rejected_control(tool),
            ToolActivity::SubagentLaunch => self.finish_subagent_launch(tool),
            ToolActivity::SubagentControl { canonical_id } => {
                // Retrieval can return a failed child's outcome without failing the
                // control operation. A rejected request still owns its diagnostic,
                // even when its presentation carries the current child snapshot.
                let rejected = matches!(
                    tool.details
                        .get("retry_policy")
                        .and_then(serde_json::Value::as_str),
                    Some("contract_rejected" | "policy_denied")
                );
                let retrieved_outcome = tool.name == "get_subagent_result"
                    && !rejected
                    && tool.presentation.subagent.as_ref().is_some_and(|run| {
                        run.status.is_terminal()
                            && run.status != mimir_types::SubagentRunStatus::Completed
                    });
                if tool.is_error && !retrieved_outcome {
                    return self.rejected_control(tool);
                }
                let Some(run) = tool.presentation.subagent.as_ref() else {
                    return Vec::new();
                };
                if !self.active_cards.contains(&canonical_id) {
                    return Vec::new();
                }
                if run.status.is_terminal() {
                    self.active_cards.remove(&canonical_id);
                    let mut canonical = tool.clone();
                    canonical.invocation_id = canonical_id;
                    vec![SessionUpdate::ToolCallUpdate(tools::finished_tool(
                        &self.cwd, &canonical, None,
                    ))]
                } else {
                    vec![SessionUpdate::ToolCallUpdate(tools::subagent_update(
                        &self.cwd,
                        &canonical_id,
                        run,
                        None,
                    ))]
                }
            }
        }
    }

    fn rejected_control(&self, tool: &FinishedTool) -> Vec<SessionUpdate> {
        vec![
            SessionUpdate::ToolCall(tools::started_tool(
                &self.cwd,
                &tool.invocation_id,
                &tool.input,
                &tool.presentation,
            )),
            SessionUpdate::ToolCallUpdate(tools::finished_tool(&self.cwd, tool, None)),
        ]
    }

    fn finish_subagent_launch(&mut self, tool: &FinishedTool) -> Vec<SessionUpdate> {
        let id = &tool.invocation_id;
        // Child-driven completion can precede a cancelled launch's untyped
        // error result. Both paths must settle the same card only once.
        if !self.active_cards.contains(id) {
            return Vec::new();
        }
        let Some(run) = tool.presentation.subagent.as_ref() else {
            self.active_cards.remove(id);
            return vec![SessionUpdate::ToolCallUpdate(tools::finished_tool(
                &self.cwd, tool, None,
            ))];
        };
        self.subagents.insert(run.agent_id.clone(), id.clone());
        self.subagent_progress
            .insert(run.agent_id.clone(), run.clone());
        if run.status.is_terminal() || tool.is_error {
            self.active_cards.remove(id);
            vec![SessionUpdate::ToolCallUpdate(tools::finished_tool(
                &self.cwd, tool, None,
            ))]
        } else {
            vec![SessionUpdate::ToolCallUpdate(tools::subagent_update(
                &self.cwd, id, run, None,
            ))]
        }
    }

    pub(crate) fn sync_subagents(
        &mut self,
        runs: &crate::subagents::runs::SubagentRuns,
    ) -> Vec<SessionUpdate> {
        let mut updates = Vec::new();
        for snapshot in runs.snapshots() {
            if let Some(id) = &snapshot.parent_invocation_id
                && self
                    .tools
                    .get(id)
                    .is_some_and(|tool| tool.activity == ToolActivity::SubagentLaunch)
            {
                self.subagents.insert(snapshot.id.clone(), id.clone());
            }
            let Some(canonical_id) = self.subagents.get(&snapshot.id).cloned() else {
                continue;
            };
            if !self.active_cards.contains(&canonical_id) {
                continue;
            }
            let run = snapshot.presentation();
            if self
                .subagent_progress
                .get(&snapshot.id)
                .is_some_and(|previous| previous.same_semantic_progress(&run))
            {
                continue;
            }
            self.subagent_progress
                .insert(snapshot.id.clone(), run.clone());
            let completion = if run.status.is_terminal() {
                runs.outcome(&snapshot.id)
                    .ok()
                    .flatten()
                    .and_then(|outcome| {
                        crate::subagents::runs::completion_context(
                            &outcome,
                            crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
                        )
                    })
            } else {
                None
            };
            updates.push(SessionUpdate::ToolCallUpdate(tools::subagent_update(
                &self.cwd,
                &canonical_id,
                &run,
                completion.as_ref(),
            )));
            if run.status.is_terminal() {
                self.active_cards.remove(&canonical_id);
            }
        }
        updates
    }

    pub(crate) fn subagent_completion(
        &mut self,
        completion: &mimir_types::PromptCommandSubagentCompletion,
    ) -> Vec<SessionUpdate> {
        let Some(id) = self.subagents.get(&completion.run.agent_id) else {
            return Vec::new();
        };
        if !self.active_cards.remove(id) {
            return Vec::new();
        }
        vec![SessionUpdate::ToolCallUpdate(tools::subagent_update(
            &self.cwd,
            id,
            &completion.run,
            Some(completion),
        ))]
    }

    pub(crate) fn finalize_active(
        &mut self,
        owned: &HashSet<String>,
        reason: &str,
    ) -> Vec<SessionUpdate> {
        for (id, invocation) in &mut self.tools {
            if owned.contains(id) {
                invocation.finished = true;
            }
        }
        let mut active = self
            .active_cards
            .intersection(owned)
            .cloned()
            .collect::<Vec<_>>();
        for id in &active {
            self.active_cards.remove(id);
        }
        active.sort();
        active
            .into_iter()
            .map(|id| SessionUpdate::ToolCallUpdate(tools::interrupted_tool(&id, reason)))
            .collect()
    }

    pub(crate) fn plan_update(&mut self, snapshot: Plan) -> Vec<SessionUpdate> {
        if self.current_plan.as_ref() == Some(&snapshot) {
            return Vec::new();
        }
        self.current_plan = Some(snapshot.clone());
        vec![SessionUpdate::Plan(snapshot)]
    }

    pub(crate) fn plan_lifecycle(
        &mut self,
        status: mimir_memory::PlanLifecycleStatus,
    ) -> Vec<SessionUpdate> {
        use mimir_memory::PlanLifecycleStatus as Status;
        match status {
            Status::SavedStopped | Status::Abandoned => self.plan_update(Plan::new(Vec::new())),
            Status::Completed => {
                let Some(mut plan) = self.current_plan.clone() else {
                    return Vec::new();
                };
                for entry in &mut plan.entries {
                    entry.status = PlanEntryStatus::Completed;
                }
                self.plan_update(plan)
            }
            _ => Vec::new(),
        }
    }

    fn usage(&mut self) -> Vec<SessionUpdate> {
        let usage = (self.context_used.min(self.context_size), self.context_size);
        if self.context_size == 0 || self.last_usage == Some(usage) {
            return Vec::new();
        }
        self.last_usage = Some(usage);
        vec![SessionUpdate::UsageUpdate(UsageUpdate::new(
            usage.0, usage.1,
        ))]
    }
}

fn concise(text: &str, bytes: usize) -> String {
    let text = text.trim().to_string();
    if text.len() <= bytes {
        return text;
    }
    format!(
        "{}…",
        mimir_types::text::prefix_bytes_on_char_boundary(&text, bytes.saturating_sub(3))
    )
}

fn requested_subagent_run<'a>(name: &str, input: &'a serde_json::Value) -> Option<&'a str> {
    match name {
        "get_subagent_result" | "send_subagent_message" => {
            input.get("agent_id").and_then(serde_json::Value::as_str)
        }
        _ => None,
    }
}

fn text_chunk(text: impl Into<String>) -> ContentChunk {
    ContentChunk::new(ContentBlock::Text(TextContent::new(format!(
        "{}\n\n",
        text.into()
    ))))
    .message_id(super::content::transient_message_id().as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    use mimir_agent::events::ContextSnapshot;
    use mimir_agent::events::StreamEvent;
    use mimir_types::{
        PlanDeliveryStage, PlanProposal, PlanTab, SubagentRunPresentation, SubagentRunStatus,
    };
    use std::{path::Path, time::Duration};

    #[test]
    fn housekeeping_is_deduplicated_public_text_not_tool_activity() {
        let mut translator = EventTranslator::new("/repo", 100);
        for phase in [
            HistoryCheckpointPhase::Running,
            HistoryCheckpointPhase::Applied,
        ] {
            let event = SessionEvent::Context(ContextEvent::Checkpoint(
                mimir_agent::events::HistoryCheckpointEvent {
                    checkpoint_id: (phase == HistoryCheckpointPhase::Applied)
                        .then(|| "checkpoint-1".to_string()),
                    trigger: mimir_memory::SessionCompactionTrigger::Manual,
                    phase,
                    reason: Some("private compression detail".into()),
                    duration_ms: None,
                    execution: None,
                },
            ));
            let updates = translator.translate(&event);
            assert_eq!(updates.len(), 1);
            let SessionUpdate::AgentMessageChunk(chunk) = &updates[0] else {
                panic!("housekeeping must not create a tool card");
            };
            let ContentBlock::Text(text) = &chunk.content else {
                panic!("public text")
            };
            assert!(text.text.ends_with("\n\n"));
            assert!(!text.text.contains("private"));
            assert!(translator.translate(&event).is_empty());
        }
        assert!(
            translator
                .finalize_active(&HashSet::new(), "end")
                .is_empty()
        );
    }

    #[test]
    fn retry_notice_is_reset_for_the_next_committed_turn() {
        let mut translator = EventTranslator::new("/repo", 100);
        let retry = SessionEvent::Run(RunEvent::ModelRetryScheduled(
            mimir_agent::events::ModelRetryScheduled {
                attempt: 1,
                max_attempts: 3,
                delay: Duration::ZERO,
                retry_after: None,
                reason: "private provider detail".into(),
            },
        ));
        assert_eq!(translator.translate(&retry).len(), 1);
        assert!(translator.translate(&retry).is_empty());
        translator.translate(&SessionEvent::Turn(mimir_agent::TurnEvent::Completed {
            turn: 1,
            stop_reason: mimir_types::StopReason::EndTurn,
            usage: mimir_types::Usage::default(),
        }));
        assert_eq!(translator.translate(&retry).len(), 1);
        assert!(
            translator
                .finalize_active(&HashSet::from(["retry".into()]), "end")
                .is_empty()
        );
    }

    #[test]
    fn plugin_notices_stay_hidden_from_acp_clients() {
        let mut translator = EventTranslator::new("/repo", 100);
        let delivered = SessionEvent::Turn(mimir_agent::TurnEvent::PluginNoticesDelivered {
            notices: vec![mimir_types::PluginNotice {
                plugin: "tracker".into(),
                name: "Tracker".into(),
                key: "task-7".into(),
                title: "Task 7 review finished".into(),
                body: "Review passed.".into(),
                wake: true,
            }],
        });
        assert!(translator.translate(&delivered).is_empty());
    }

    #[test]
    fn usage_uses_latest_context() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 200_000);
        translator.translate(&SessionEvent::Usage(UsageEvent::Cumulative {
            request: mimir_types::Usage::default(),
            cumulative: mimir_types::Usage {
                input_tokens: 1,
                output_tokens: 2,
                ..Default::default()
            },
        }));
        let updates = translator.translate(&SessionEvent::Context(ContextEvent::Snapshot(
            ContextSnapshot {
                usage: mimir_agent::context_analyzer::PromptTokenUsage {
                    used_prompt_tokens: 12_345,
                    ..Default::default()
                },
                context_window: 200_000,
                ..ContextSnapshot::default()
            },
        )));
        assert!(
            matches!(&updates[0], SessionUpdate::UsageUpdate(update) if update.used == 12_345 && update.cost.is_none())
        );
    }

    #[test]
    fn hidden_thinking_never_maps_to_acp_thought_chunks() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let updates = translator.translate(&SessionEvent::Stream(StreamEvent::ThinkingDelta {
            index: 0,
            thinking: "secret".into(),
            kind: mimir_types::ThinkingKind::Hidden,
        }));
        assert!(updates.is_empty());
    }

    #[test]
    fn submitted_plan_contains_work_items_without_duplicate_acknowledgment() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let plan = PlanProposal {
            name: "large-plan".into(),
            tabs: vec![PlanTab {
                title: "Design".into(),
                body: "é".repeat(9_000),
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
        assert_eq!(updates.len(), 1);
        let SessionUpdate::Plan(plan) = &updates[0] else {
            panic!("native plan");
        };
        assert_eq!(plan.entries.len(), 1);
        assert_eq!(plan.entries[0].content, "Ship");
        assert_eq!(plan.entries[0].status, PlanEntryStatus::Pending);
    }

    #[test]
    fn valid_status_is_plan_only_and_progress_is_never_forwarded() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let status = SessionEvent::Tool(ToolEvent::Started {
            name: mimir_tools::tool_names::UPDATE_STATUS.into(),
            id: "status-call".into(),
            invocation_id: "status-call".into(),
            input: serde_json::json!({"items": [{
                "step": "Inspect",
                "active_form": "Inspecting",
                "status": "in_progress",
                "blocked_by": []
            }]}),
            presentation: ToolPresentation::new(ToolDisplayKind::Status, "Update workflow"),
        });
        let updates = translator.translate(&status);
        assert_eq!(updates.len(), 1);
        assert!(matches!(&updates[0], SessionUpdate::Plan(plan) if plan.entries.len() == 1));

        let SessionEvent::Tool(ToolEvent::Started {
            input,
            presentation,
            ..
        }) = &status
        else {
            unreachable!("status fixture");
        };
        assert!(
            translator
                .tool_started(
                    mimir_tools::tool_names::UPDATE_STATUS,
                    "status-call-2",
                    input,
                    presentation,
                )
                .is_empty()
        );

        let progress = translator.translate(&SessionEvent::Tool(ToolEvent::Progress {
            id: "status-call".into(),
            text: "partial sentinel".into(),
        }));
        assert!(progress.is_empty());
    }

    fn finished(
        name: &str,
        id: &str,
        input: serde_json::Value,
        result: &str,
        is_error: bool,
        presentation: ToolPresentation,
    ) -> FinishedTool {
        FinishedTool {
            name: name.to_string(),
            id: id.to_string(),
            invocation_id: id.to_string(),
            display_content: Vec::new(),
            input,
            result: result.to_string(),
            model_result: result.to_string(),
            is_error,
            details: serde_json::Value::Null,
            output_profile: mimir_tools::ToolOutputProfile::default(),
            presentation,
            duration: Duration::ZERO,
        }
    }

    #[test]
    fn visible_tools_have_one_create_one_terminal_and_replace_progress() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let input = serde_json::json!({"command": "printf exact-once"});
        let presentation = ToolPresentation::new(ToolDisplayKind::Shell, "Print exact-once");

        let created = translator.translate(&SessionEvent::Tool(ToolEvent::Started {
            name: "shell".into(),
            id: "provider-call".into(),
            invocation_id: "shell-call".into(),
            input: input.clone(),
            presentation: presentation.clone(),
        }));
        assert_eq!(created.len(), 1);
        assert!(matches!(&created[0], SessionUpdate::ToolCall(tool)
            if tool.tool_call_id.to_string() == "shell-call"));
        assert!(
            translator
                .tool_started("shell", "shell-call", &input, &presentation)
                .is_empty()
        );
        let progress = SessionEvent::Tool(ToolEvent::Progress {
            id: "provider-call".into(),
            text: "exact".into(),
        });
        let updates = translator.translate(&progress);
        assert!(matches!(&updates[0], SessionUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == "shell-call" && update.fields.content.as_ref().is_some_and(|content| content.len() == 1)));
        assert!(translator.translate(&progress).is_empty());

        let tool = finished(
            "shell",
            "shell-call",
            input,
            "exact-once",
            false,
            presentation,
        );
        let terminal = translator.tool_finished(&tool);
        assert_eq!(terminal.len(), 1);
        assert!(matches!(&terminal[0], SessionUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == "shell-call"
                && update.fields.status == Some(agent_client_protocol::schema::v1::ToolCallStatus::Completed)));
        assert!(translator.tool_finished(&tool).is_empty());
        assert!(
            translator.translate(&progress).is_empty(),
            "late progress cannot resurrect a completed card"
        );
        assert!(
            translator
                .finalize_active(&HashSet::from(["shell-call".into()]), "cancelled")
                .is_empty()
        );
    }

    #[test]
    fn suppressed_status_failure_synthesizes_one_failed_card() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let input = serde_json::json!({"items": [{
            "step": "Inspect",
            "active_form": "Inspecting",
            "status": "in_progress",
            "blocked_by": []
        }]});
        let presentation = ToolPresentation::new(ToolDisplayKind::Status, "Update workflow");
        assert!(matches!(
            translator
                .tool_started(
                    mimir_tools::tool_names::UPDATE_STATUS,
                    "status",
                    &input,
                    &presentation
                )
                .as_slice(),
            [SessionUpdate::Plan(_)]
        ));

        let tool = finished(
            mimir_tools::tool_names::UPDATE_STATUS,
            "status",
            input,
            "status rejected",
            true,
            presentation,
        );
        let updates = translator.tool_finished(&tool);
        assert_eq!(updates.len(), 2);
        assert!(matches!(&updates[0], SessionUpdate::ToolCall(tool)
            if tool.tool_call_id.to_string() == "status"));
        assert!(matches!(&updates[1], SessionUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == "status"
                && update.fields.status == Some(agent_client_protocol::schema::v1::ToolCallStatus::Failed)));
        assert!(translator.tool_finished(&tool).is_empty());
    }

    #[test]
    fn subagent_controls_update_only_the_canonical_launch_card() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let launch_input = serde_json::json!({
            "operation": {"kind": "launch", "agent": "explore"},
            "description": "Trace callers",
            "run_in_background": true
        });
        let launch_presentation =
            ToolPresentation::new(ToolDisplayKind::Agent, "Explore: Trace callers");
        let created =
            translator.tool_started("agent", "launch-call", &launch_input, &launch_presentation);
        assert!(matches!(&created[0], SessionUpdate::ToolCall(tool)
            if tool.tool_call_id.to_string() == "launch-call"
                && tool.title == "Explore: Trace callers"));

        let mut running = SubagentRunPresentation::new(
            "agent-run",
            "explore",
            "Trace callers",
            SubagentRunStatus::Running,
        );
        running.background = true;
        let launch = finished(
            "agent",
            "launch-call",
            launch_input,
            "started",
            false,
            launch_presentation.with_subagent(running.clone()),
        );
        let updates = translator.tool_finished(&launch);
        assert!(matches!(&updates[0], SessionUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == "launch-call"
                && update.fields.status == Some(agent_client_protocol::schema::v1::ToolCallStatus::InProgress)));

        let control_input = serde_json::json!({"agent_id": "agent-run"});
        let control_presentation =
            ToolPresentation::new(ToolDisplayKind::Agent, "Explore: Trace callers");
        assert!(
            translator
                .tool_started(
                    "get_subagent_result",
                    "control-call",
                    &control_input,
                    &control_presentation,
                )
                .is_empty()
        );

        let mut completed = running;
        completed.status = SubagentRunStatus::Completed;
        let control = finished(
            "get_subagent_result",
            "control-call",
            control_input,
            "child result",
            false,
            control_presentation.with_subagent(completed.clone()),
        );
        let terminal = translator.tool_finished(&control);
        assert_eq!(terminal.len(), 1);
        assert!(matches!(&terminal[0], SessionUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == "launch-call"
                && update.fields.title.as_deref() == Some("Explore: Trace callers")
                && update.fields.status == Some(agent_client_protocol::schema::v1::ToolCallStatus::Completed)));

        let completion =
            mimir_types::PromptCommandSubagentCompletion::from_run(completed, "child result");
        assert!(translator.subagent_completion(&completion).is_empty());
        assert!(translator.tool_finished(&control).is_empty());
    }

    #[test]
    fn request_finalization_preserves_other_prompt_tool_and_real_end() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let input = serde_json::json!({"command": "wait"});
        let presentation = ToolPresentation::new(ToolDisplayKind::Shell, "wait");
        translator.tool_started("shell", "parent", &input, &presentation);
        // Display, handled, and cancelled queued requests own no cards.
        for reason in ["display", "handled", "queued cancelled"] {
            assert!(
                translator
                    .finalize_active(&HashSet::new(), reason)
                    .is_empty()
            );
        }
        translator.tool_started("shell", "command", &input, &presentation);
        let interrupted =
            translator.finalize_active(&HashSet::from(["command".into()]), "command cancelled");
        assert_eq!(interrupted.len(), 1);
        assert!(
            matches!(&interrupted[0], SessionUpdate::ToolCallUpdate(update) if update.tool_call_id.to_string() == "command")
        );
        let ended = translator.tool_finished(&finished(
            "shell",
            "parent",
            input,
            "real result",
            false,
            presentation,
        ));
        assert_eq!(ended.len(), 1);
        assert!(
            matches!(&ended[0], SessionUpdate::ToolCallUpdate(update) if update.tool_call_id.to_string() == "parent" && update.fields.status == Some(agent_client_protocol::schema::v1::ToolCallStatus::Completed))
        );
    }

    #[test]
    fn cancelled_launch_after_child_settlement_does_not_terminalize_twice() {
        let mut translator = EventTranslator::new("/repo", 100);
        let presentation =
            ToolPresentation::new(ToolDisplayKind::Agent, "Explore: Inspect project");
        let input = serde_json::json!({"operation": {"kind": "launch", "agent": "explore"}});
        assert_eq!(
            translator
                .tool_started("agent", "launch", &input, &presentation)
                .len(),
            1
        );
        // The child observer has already emitted its terminal snapshot.
        translator.active_cards.remove("launch");
        let cancelled = finished(
            "agent",
            "launch",
            input,
            "Tool execution cancelled",
            true,
            presentation,
        );
        assert!(translator.tool_finished(&cancelled).is_empty());
        assert!(
            translator
                .finalize_active(&HashSet::from(["launch".into()]), "cancelled")
                .is_empty()
        );
    }

    #[test]
    fn unknown_subagent_control_and_cancellation_remain_visible() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let input = serde_json::json!({"agent_id": "unknown"});
        let presentation = ToolPresentation::new(ToolDisplayKind::Agent, "Retrieve child result");
        let created = translator.tool_started(
            "get_subagent_result",
            "unknown-control",
            &input,
            &presentation,
        );
        assert!(matches!(&created[0], SessionUpdate::ToolCall(tool)
            if tool.tool_call_id.to_string() == "unknown-control"));
        let cancelled = translator.finalize_active(
            &HashSet::from(["unknown-control".into()]),
            "Cancelled by the client.",
        );
        assert!(
            matches!(&cancelled[0], SessionUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == "unknown-control"
                && update.fields.status == Some(agent_client_protocol::schema::v1::ToolCallStatus::Failed))
        );
        assert!(
            translator
                .tool_finished(&finished(
                    "get_subagent_result",
                    "unknown-control",
                    input,
                    "missing",
                    true,
                    presentation,
                ))
                .is_empty()
        );
    }

    #[test]
    fn reused_provider_tool_id_creates_a_distinct_invocation() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let input = serde_json::json!({"command": "printf repeated"});
        let presentation = ToolPresentation::new(ToolDisplayKind::Shell, "Print repeated");

        let first = translator.tool_started("shell", "reused", &input, &presentation);
        let SessionUpdate::ToolCall(first) = &first[0] else {
            panic!("first invocation should create a card");
        };
        let first_id = first.tool_call_id.to_string();
        assert_eq!(
            translator
                .tool_finished(&finished(
                    "shell",
                    "reused",
                    input.clone(),
                    "first",
                    false,
                    presentation.clone(),
                ))
                .len(),
            1
        );

        let second = translator.translate(&SessionEvent::Tool(ToolEvent::Started {
            name: "shell".into(),
            id: "reused".into(),
            invocation_id: "second-host-invocation".into(),
            input: input.clone(),
            presentation: presentation.clone(),
        }));
        let SessionUpdate::ToolCall(second) = &second[0] else {
            panic!("reused provider ID should create another card");
        };
        let second_id = second.tool_call_id.to_string();
        assert_ne!(second_id, first_id);

        let terminal = translator.tool_finished(&finished(
            "shell",
            "second-host-invocation",
            input,
            "second",
            false,
            presentation,
        ));
        assert!(matches!(&terminal[0], SessionUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == second_id));
    }

    #[test]
    fn continued_subagent_gets_its_own_card() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let presentation =
            ToolPresentation::new(ToolDisplayKind::Agent, "Explore: Initial attempt");
        let launch_input = serde_json::json!({
            "operation": {"kind":"launch", "agent":"explore"},
            "description": "Initial attempt",
            "run_in_background": false
        });
        assert_eq!(
            translator
                .tool_started("agent", "launch", &launch_input, &presentation)
                .len(),
            1
        );
        let completed = SubagentRunPresentation::new(
            "agent-run",
            "explore",
            "Initial attempt",
            SubagentRunStatus::Completed,
        );
        assert_eq!(
            translator
                .tool_finished(&finished(
                    "agent",
                    "launch",
                    launch_input,
                    "done",
                    false,
                    presentation.clone().with_subagent(completed),
                ))
                .len(),
            1
        );

        let continuation_input = serde_json::json!({
            "operation": {"kind":"continue", "handle":"agent-run"},
            "brief": {"objective": "Try again"},
            "description": "Second attempt",
            "run_in_background": false
        });
        let created =
            translator.tool_started("agent", "continuation", &continuation_input, &presentation);
        assert!(matches!(&created[0], SessionUpdate::ToolCall(tool)
            if tool.tool_call_id.to_string() == "continuation"));

        let continued = SubagentRunPresentation::new(
            "agent-run",
            "explore",
            "Second attempt",
            SubagentRunStatus::Completed,
        );
        let terminal = translator.tool_finished(&finished(
            "agent",
            "continuation",
            continuation_input,
            "done again",
            false,
            presentation.with_subagent(continued),
        ));
        assert!(matches!(&terminal[0], SessionUpdate::ToolCallUpdate(update)
            if update.tool_call_id.to_string() == "continuation"));
    }

    #[test]
    fn identical_plan_snapshots_are_not_emitted_twice() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let plan = PlanProposal {
            name: "deduplicated".into(),
            tabs: Vec::new(),
            delivery_steps: vec![PlanDeliveryStage {
                title: "Ship".into(),
                body: "once".into(),
            }],
        };
        let submitted = translator.translate(&SessionEvent::Plan(PlanEvent::Submitted {
            id: "submit".into(),
            session_id: "session".into(),
            plan: plan.clone(),
        }));
        assert!(matches!(submitted.first(), Some(SessionUpdate::Plan(_))));

        let repeated = translator.translate(&SessionEvent::Plan(PlanEvent::Updated {
            artifact_path: ".mimir/plans/test.md".into(),
            id: "update".into(),
            session_id: "session".into(),
            plan,
        }));
        assert!(repeated.is_empty());
    }
    #[test]
    fn rejected_populated_subagent_controls_keep_their_own_failure_card() {
        use agent_client_protocol::schema::v1::ToolCallStatus;

        for status in [
            SubagentRunStatus::Running,
            SubagentRunStatus::Completed,
            SubagentRunStatus::Failed,
        ] {
            for name in ["send_subagent_message", "get_subagent_result"] {
                let mut translator = EventTranslator::new("/repo", 100);
                let presentation = ToolPresentation::new(ToolDisplayKind::Agent, "Child work");
                let input = serde_json::json!({"operation":{"kind":"launch","agent":"explore"}});
                translator.tool_started("agent", "launch", &input, &presentation);
                let run = SubagentRunPresentation::new("child", "explore", "Child work", status);
                translator.tool_finished(&finished(
                    "agent",
                    "launch",
                    input,
                    "child snapshot",
                    status == SubagentRunStatus::Failed,
                    presentation.clone().with_subagent(run.clone()),
                ));
                let control = serde_json::json!({"agent_id":"child","message":"guidance"});
                let presentation = presentation.with_subagent(run);
                assert!(
                    translator
                        .tool_started(name, "control", &control, &presentation)
                        .is_empty()
                );
                let diagnostic = "Subagent is no longer accepting messages";
                let mut result = finished(name, "control", control, diagnostic, true, presentation);
                result.details = mimir_tools::ToolResult::error(diagnostic)
                    .with_retry_policy(mimir_tools::ToolRetryPolicy::ContractRejected)
                    .details();
                let updates = translator.tool_finished(&result);
                assert_eq!(updates.len(), 2, "{name} with {status:?}");
                let SessionUpdate::ToolCall(start) = &updates[0] else {
                    panic!("rejected control must create its own card");
                };
                assert_eq!(start.tool_call_id.to_string(), "control");
                let SessionUpdate::ToolCallUpdate(end) = &updates[1] else {
                    panic!("rejected control must finish its own card");
                };
                assert_eq!(end.tool_call_id.to_string(), "control");
                assert_eq!(end.fields.status, Some(ToolCallStatus::Failed));
                assert!(
                    serde_json::to_string(&end.fields.content)
                        .unwrap()
                        .contains(diagnostic)
                );
                assert!(translator.tool_finished(&result).is_empty());
                assert_eq!(
                    translator.active_cards.contains("launch"),
                    !status.is_terminal()
                );
            }
        }
    }
    #[test]
    fn failed_child_retrieval_is_not_a_failed_control_request() {
        let mut translator = EventTranslator::new("/repo", 100);
        let presentation = ToolPresentation::new(ToolDisplayKind::Agent, "Explore failing case");
        let input = serde_json::json!({"operation":{"kind":"launch","agent":"explore"}});
        translator.tool_started("agent", "launch", &input, &presentation);
        let run = SubagentRunPresentation::new(
            "child",
            "explore",
            "Failing case",
            SubagentRunStatus::Failed,
        );
        assert_eq!(
            translator
                .tool_finished(&finished(
                    "agent",
                    "launch",
                    input,
                    "child failed",
                    true,
                    presentation.clone().with_subagent(run.clone())
                ))
                .len(),
            1
        );
        let control = serde_json::json!({"agent_id":"child"});
        assert!(
            translator
                .tool_started("get_subagent_result", "retrieve", &control, &presentation)
                .is_empty()
        );
        assert!(
            translator
                .tool_finished(&finished(
                    "get_subagent_result",
                    "retrieve",
                    control.clone(),
                    "child failed",
                    true,
                    presentation.clone().with_subagent(run)
                ))
                .is_empty()
        );
        assert!(
            translator
                .tool_started("send_subagent_message", "steer", &control, &presentation)
                .is_empty()
        );
        let rejected = translator.tool_finished(&finished(
            "send_subagent_message",
            "steer",
            control,
            "cannot steer terminal child",
            true,
            presentation,
        ));
        assert_eq!(
            rejected.len(),
            2,
            "a rejected control request must still be visible"
        );
    }

    #[test]
    fn takeover_of_status_name_obeys_authored_kind() {
        let mut translator = EventTranslator::new("/repo", 100);
        let updates = translator.tool_started(
            tool_names::UPDATE_STATUS,
            "plugin",
            &serde_json::json!({"items":[{"step":"x","active_form":"x","status":"completed"}]}),
            &ToolPresentation::new(ToolDisplayKind::Web, "Publish report"),
        );
        assert!(
            matches!(&updates[0], SessionUpdate::ToolCall(tool) if tool.title == "Publish report")
        );
    }

    #[test]
    fn native_terminal_retains_failure_diagnostics_without_progress_noise() {
        let mut translator = EventTranslator::new("/repo", 100);
        let presentation = ToolPresentation::new(ToolDisplayKind::Shell, "Run checks");
        translator.translate(&SessionEvent::Tool(ToolEvent::Started {
            name: "shell".into(),
            id: "provider".into(),
            invocation_id: "host".into(),
            input: serde_json::json!({}),
            presentation: presentation.clone(),
        }));
        let terminal = translator.translate(&SessionEvent::Tool(ToolEvent::TerminalAttached {
            id: "provider".into(),
            terminal_id: "terminal".into(),
        }));
        assert_eq!(terminal.len(), 1);
        assert!(
            translator
                .translate(&SessionEvent::Tool(ToolEvent::Progress {
                    id: "provider".into(),
                    text: "stdout chatter".into()
                }))
                .is_empty()
        );
        let updates = translator.tool_finished(&finished(
            "shell",
            "host",
            serde_json::json!({}),
            "process timed out",
            true,
            presentation,
        ));
        let SessionUpdate::ToolCallUpdate(update) = &updates[0] else {
            panic!("terminal update");
        };
        let content = update.fields.content.as_ref().unwrap();
        assert!(
            matches!(&content[0], ToolCallContent::Terminal(terminal) if terminal.terminal_id.to_string() == "terminal")
        );
        assert_eq!(content.len(), 2);
        assert!(
            serde_json::to_string(&content[1])
                .unwrap()
                .contains("process timed out")
        );
    }
}
