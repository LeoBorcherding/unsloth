use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
};

use agent_client_protocol::schema::v1::{
    ContentBlock, ContentChunk, Plan, SessionUpdate, TextContent, UsageUpdate,
};
use mimir_agent::{
    FinishedTool,
    events::{ContextEvent, PlanEvent, SessionEvent, StreamEvent, ToolEvent, UsageEvent},
};
use mimir_tools::{ToolPresentation, tool_names};

use super::{plans, tools};

#[derive(Clone, Debug, Eq, PartialEq)]
enum ToolActivity {
    Visible,
    Status,
    Submit,
    SubagentLaunch,
    SubagentControl { canonical_id: String },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ToolInvocation {
    acp_id: String,
    activity: ToolActivity,
    finished: bool,

    terminal_id: Option<String>,
}

/// Session-scoped stable-v1 activity reducer.
///
/// It owns logical IDs across prompt turns, emits complete replacement state,
/// and never forwards runtime progress as ACP tool content.
pub(crate) struct EventTranslator {
    cwd: PathBuf,
    context_used: u64,
    context_size: u64,
    tools: HashMap<String, ToolInvocation>,
    active_cards: HashSet<String>,
    next_tool_id: u64,
    current_plan: Option<Plan>,

    shell_commands: HashMap<u32, String>,

    subagents: HashMap<String, String>,
    subagent_progress: HashMap<String, mimir_types::SubagentRunPresentation>,
}

impl EventTranslator {
    pub(crate) fn new(cwd: impl Into<PathBuf>, context_size: u64) -> Self {
        Self {
            cwd: cwd.into(),
            context_used: 0,
            context_size,
            tools: HashMap::new(),
            active_cards: HashSet::new(),
            next_tool_id: 0,
            current_plan: None,

            shell_commands: HashMap::new(),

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
            SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) if !text.is_empty() => {
                vec![SessionUpdate::AgentMessageChunk(text_chunk(text))]
            }
            SessionEvent::Tool(ToolEvent::Started {
                name,
                id,
                input,
                presentation,
            }) => self.tool_started(name, id, input, presentation),
            SessionEvent::Tool(ToolEvent::Finished(tool)) => self.tool_finished(tool),
            SessionEvent::Tool(ToolEvent::TerminalAttached { id, terminal_id }) => {
                self.terminal_attached(id, terminal_id)
            }
            SessionEvent::Plan(PlanEvent::Submitted { plan, .. }) => {
                let snapshot = plans::proposal_snapshot(plan);
                let mut updates = self.plan_update(snapshot);
                updates.push(SessionUpdate::AgentMessageChunk(text_chunk(
                    plans::proposal_acknowledgment(plan),
                )));
                updates
            }
            SessionEvent::Plan(PlanEvent::Updated { plan, .. }) => {
                let snapshot = plans::proposal_snapshot(plan);
                self.plan_update(snapshot)
            }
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
            SessionEvent::Usage(UsageEvent::Cumulative { .. }) => self.usage(),
            SessionEvent::Stream(_)
            | SessionEvent::Tool(
                ToolEvent::UserRequestReady { .. }
                | ToolEvent::ApprovalRequested { .. }
                | ToolEvent::ApprovalSettled { .. }
                | ToolEvent::OutputDelta(_)
                | ToolEvent::Progress { .. }
                | ToolEvent::CompletionStatus { .. }
                | ToolEvent::ResultCompacted(_),
            )
            | SessionEvent::Context(_)
            | SessionEvent::Turn(_)
            | SessionEvent::Tree(_)
            | SessionEvent::Lifecycle(_)
            | SessionEvent::Cache(_)
            | SessionEvent::Run(_) => Vec::new(),
        }
    }

    pub(crate) fn tool_started(
        &mut self,
        name: &str,
        id: &str,
        input: &serde_json::Value,
        presentation: &ToolPresentation,
    ) -> Vec<SessionUpdate> {
        if self.tools.get(id).is_some_and(|tool| !tool.finished) {
            return Vec::new();
        }

        let acp_id = self.next_acp_tool_id(id);
        if name == tool_names::UPDATE_STATUS
            && let Some(plan) = plans::status_snapshot(input)
        {
            self.tools.insert(
                id.to_string(),
                ToolInvocation {
                    acp_id,
                    activity: ToolActivity::Status,
                    finished: false,

                    terminal_id: None,
                },
            );
            return self.plan_update(plan);
        }
        if name == tool_names::SUBMIT {
            self.tools.insert(
                id.to_string(),
                ToolInvocation {
                    acp_id,
                    activity: ToolActivity::Submit,
                    finished: false,

                    terminal_id: None,
                },
            );
            return Vec::new();
        }
        if let Some(run_id) = requested_subagent_run(name, input)
            && let Some(canonical_id) = self.subagents.get(run_id).cloned()
            && self.active_cards.contains(&canonical_id)
        {
            self.tools.insert(
                id.to_string(),
                ToolInvocation {
                    acp_id,
                    activity: ToolActivity::SubagentControl { canonical_id },
                    finished: false,

                    terminal_id: None,
                },
            );
            return Vec::new();
        }

        let activity = if name == "agent" {
            ToolActivity::SubagentLaunch
        } else {
            ToolActivity::Visible
        };
        self.active_cards.insert(acp_id.clone());
        self.tools.insert(
            id.to_string(),
            ToolInvocation {
                acp_id: acp_id.clone(),
                activity,
                finished: false,

                terminal_id: None,
            },
        );
        let mut display_input = input.clone();
        if name == tool_names::SHELL
            && display_input.get("command").is_none()
            && let Some(session_id) = display_input
                .get("session_id")
                .and_then(serde_json::Value::as_u64)
            && let Ok(session_id) = u32::try_from(session_id)
            && let Some(command) = self.shell_commands.get(&session_id)
            && let Some(object) = display_input.as_object_mut()
        {
            object.insert("command".into(), command.clone().into());
        }
        vec![SessionUpdate::ToolCall(tools::started_tool(
            &self.cwd,
            name,
            &acp_id,
            &display_input,
            presentation,
        ))]
    }

    fn terminal_attached(&mut self, id: &str, terminal_id: &str) -> Vec<SessionUpdate> {
        let Some(invocation) = self.tools.get_mut(id) else {
            return Vec::new();
        };
        if invocation.finished || invocation.terminal_id.is_some() {
            return Vec::new();
        }
        invocation.terminal_id = Some(terminal_id.to_string());
        vec![SessionUpdate::ToolCallUpdate(tools::terminal_attachment(
            &invocation.acp_id,
            terminal_id,
        ))]
    }

    pub(crate) fn tool_finished(&mut self, tool: &FinishedTool) -> Vec<SessionUpdate> {
        let Some(invocation) = self.tools.get_mut(&tool.id) else {
            return Vec::new();
        };
        if invocation.finished {
            return Vec::new();
        }
        invocation.finished = true;
        let activity = invocation.activity.clone();
        let acp_id = invocation.acp_id.clone();

        match activity {
            ToolActivity::Visible => {
                self.active_cards.remove(&acp_id);
                if tool.name == tool_names::SHELL
                    && let Some(metadata) =
                        mimir_tools::ShellExecutionMetadata::from_details(&tool.details)
                    && let Some(session_id) = metadata.session_id
                {
                    self.shell_commands
                        .insert(session_id, metadata.command.clone());
                }
                let terminal_id = invocation.terminal_id.clone();
                let mut finished = tool.clone();
                finished.id = acp_id;
                let mut update = tools::finished_tool(&self.cwd, &finished);
                if let Some(terminal_id) = terminal_id {
                    update.fields.content = Some(vec![
                        agent_client_protocol::schema::v1::ToolCallContent::Terminal(
                            agent_client_protocol::schema::v1::Terminal::new(terminal_id),
                        ),
                    ]);
                }
                vec![SessionUpdate::ToolCallUpdate(update)]
            }
            ToolActivity::Status | ToolActivity::Submit if !tool.is_error => Vec::new(),
            ToolActivity::Status | ToolActivity::Submit => {
                let mut finished = tool.clone();
                finished.id = acp_id;
                vec![
                    SessionUpdate::ToolCall(tools::started_tool(
                        &self.cwd,
                        &finished.name,
                        &finished.id,
                        &finished.input,
                        &finished.presentation,
                    )),
                    SessionUpdate::ToolCallUpdate(tools::finished_tool(&self.cwd, &finished)),
                ]
            }
            ToolActivity::SubagentLaunch => self.finish_subagent_launch(tool, &acp_id),
            ToolActivity::SubagentControl { canonical_id } => {
                if tool.is_error {
                    let mut finished = tool.clone();
                    finished.id = acp_id;
                    return vec![
                        SessionUpdate::ToolCall(tools::started_tool(
                            &self.cwd,
                            &finished.name,
                            &finished.id,
                            &finished.input,
                            &finished.presentation,
                        )),
                        SessionUpdate::ToolCallUpdate(tools::finished_tool(&self.cwd, &finished)),
                    ];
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
                    canonical.id = canonical_id;
                    vec![SessionUpdate::ToolCallUpdate(tools::finished_tool(
                        &self.cwd, &canonical,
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

    fn finish_subagent_launch(
        &mut self,
        tool: &FinishedTool,
        canonical_id: &str,
    ) -> Vec<SessionUpdate> {
        let Some(run) = tool.presentation.subagent.as_ref() else {
            self.active_cards.remove(canonical_id);
            let mut finished = tool.clone();
            finished.id = canonical_id.to_string();
            return vec![SessionUpdate::ToolCallUpdate(tools::finished_tool(
                &self.cwd, &finished,
            ))];
        };
        self.subagents
            .insert(run.agent_id.clone(), canonical_id.to_string());
        self.subagent_progress
            .insert(run.agent_id.clone(), run.clone());
        if run.status.is_terminal() || tool.is_error {
            self.active_cards.remove(canonical_id);
            let mut finished = tool.clone();
            finished.id = canonical_id.to_string();
            return vec![SessionUpdate::ToolCallUpdate(tools::finished_tool(
                &self.cwd, &finished,
            ))];
        }
        vec![SessionUpdate::ToolCallUpdate(tools::subagent_update(
            &self.cwd,
            canonical_id,
            run,
            None,
        ))]
    }

    pub(crate) fn sync_subagents(
        &mut self,
        runs: &crate::subagents::runs::SubagentRuns,
    ) -> Vec<SessionUpdate> {
        let mut updates = Vec::new();
        for snapshot in runs.snapshots() {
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
        let Some(canonical_id) = self.subagents.get(&completion.run.agent_id).cloned() else {
            return Vec::new();
        };
        if !self.active_cards.remove(&canonical_id) {
            return Vec::new();
        }
        vec![SessionUpdate::ToolCallUpdate(tools::subagent_update(
            &self.cwd,
            &canonical_id,
            &completion.run,
            Some(completion),
        ))]
    }

    pub(crate) fn finalize_active(&mut self, reason: &str) -> Vec<SessionUpdate> {
        for invocation in self.tools.values_mut() {
            invocation.finished = true;
        }
        let mut active = self.active_cards.drain().collect::<Vec<_>>();
        active.sort();
        active
            .into_iter()
            .map(|id| SessionUpdate::ToolCallUpdate(tools::interrupted_tool(&id, reason)))
            .collect()
    }

    fn plan_update(&mut self, snapshot: Plan) -> Vec<SessionUpdate> {
        if self.current_plan.as_ref() == Some(&snapshot) {
            return Vec::new();
        }
        self.current_plan = Some(snapshot.clone());
        vec![SessionUpdate::Plan(snapshot)]
    }

    fn next_acp_tool_id(&mut self, provider_id: &str) -> String {
        if !provider_id.is_empty()
            && !provider_id.starts_with("mimir-tool-")
            && !self.tools.contains_key(provider_id)
        {
            return provider_id.to_string();
        }
        self.next_tool_id = self
            .next_tool_id
            .checked_add(1)
            .expect("ACP tool ID sequence exhausted");
        format!("mimir-tool-{}", self.next_tool_id)
    }

    fn usage(&self) -> Vec<SessionUpdate> {
        if self.context_size == 0 {
            return Vec::new();
        }
        vec![SessionUpdate::UsageUpdate(UsageUpdate::new(
            self.context_used.min(self.context_size),
            self.context_size,
        ))]
    }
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
    ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
}

#[cfg(test)]
mod tests {
    use super::*;

    use mimir_agent::events::ContextSnapshot;
    use mimir_types::{
        PlanDeliveryStage, PlanProposal, PlanTab, SubagentRunPresentation, SubagentRunStatus,
    };
    use std::{path::Path, time::Duration};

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
    fn submitted_plan_uses_native_plan_and_one_concise_acknowledgment() {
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
        assert_eq!(updates.len(), 2);
        assert!(matches!(updates.first(), Some(SessionUpdate::Plan(_))));
        assert!(matches!(
            &updates[1],
            SessionUpdate::AgentMessageChunk(chunk)
                if matches!(&chunk.content, ContentBlock::Text(text)
                    if text.text == "Plan “large-plan” is ready (1 step).")
        ));
    }

    #[test]
    fn valid_status_is_plan_only_and_progress_is_never_forwarded() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let status = SessionEvent::Tool(ToolEvent::Started {
            name: mimir_tools::tool_names::UPDATE_STATUS.into(),
            id: "status-call".into(),
            input: serde_json::json!({"items": [{
                "step": "Inspect",
                "active_form": "Inspecting",
                "status": "in_progress",
                "blocked_by": []
            }]}),
            presentation: mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::Status),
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
    fn visible_tools_have_one_create_one_terminal_and_no_progress_content() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let input = serde_json::json!({"command": "printf exact-once"});
        let presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Shell);

        let created = translator.tool_started("shell", "shell-call", &input, &presentation);
        assert_eq!(created.len(), 1);
        assert!(matches!(&created[0], SessionUpdate::ToolCall(tool)
            if tool.tool_call_id.to_string() == "shell-call"));
        assert!(
            translator
                .tool_started("shell", "shell-call", &input, &presentation)
                .is_empty()
        );
        assert!(
            translator
                .translate(&SessionEvent::Tool(ToolEvent::Progress {
                    id: "shell-call".into(),
                    text: "exact".into(),
                }))
                .is_empty()
        );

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
        assert!(translator.finalize_active("cancelled").is_empty());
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
        let presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Status);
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
        let launch_presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Agent);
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

        let control_input = serde_json::json!({"agent_id": "agent-run", "wait": true});
        let control_presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Agent);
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
    fn unknown_subagent_control_and_cancellation_remain_visible() {
        let mut translator = EventTranslator::new(Path::new("/repo"), 100);
        let input = serde_json::json!({"agent_id": "unknown", "wait": false});
        let presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Agent);
        let created = translator.tool_started(
            "get_subagent_result",
            "unknown-control",
            &input,
            &presentation,
        );
        assert!(matches!(&created[0], SessionUpdate::ToolCall(tool)
            if tool.tool_call_id.to_string() == "unknown-control"));
        let cancelled = translator.finalize_active("Cancelled by the client.");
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
        let presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Shell);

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

        let second = translator.tool_started("shell", "reused", &input, &presentation);
        let SessionUpdate::ToolCall(second) = &second[0] else {
            panic!("reused provider ID should create another card");
        };
        let second_id = second.tool_call_id.to_string();
        assert_ne!(second_id, first_id);

        let terminal = translator.tool_finished(&finished(
            "shell",
            "reused",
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
        let presentation = ToolPresentation::new(mimir_tools::ToolDisplayKind::Agent);
        let launch_input = serde_json::json!({
            "agent": "explore",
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
            "handle": "agent-run",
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
}
