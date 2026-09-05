use std::collections::HashMap;

use mimir_tools::ToolContext;
use mimir_types::Message;
use tokio_util::sync::CancellationToken;

use crate::Agent;

use super::context::ContextLedger;
pub(super) struct ToolExecutionState {
    pub(super) tool_ctx: ToolContext,
    pub(super) context_ledger: ContextLedger,

    pub(super) tool_snapshot: mimir_tools::ToolCatalogSnapshot,

    pending_prompt_context: Option<mimir_tools::prompt_context::PromptContextSnapshot>,
    pub(super) tool_error_counts: HashMap<String, u32>,
    pub(super) plan_submitted: bool,
    pub(super) terminal_tool_seen: bool,
}

impl ToolExecutionState {
    pub(super) fn new(agent: &Agent, cancel_token: CancellationToken) -> Self {
        let working_dir = agent.runtime.working_dir.clone();
        let messages = agent.conversation.messages.lock();
        let plan_submitted = has_prior_plan_submission(&messages)
            || agent.runtime.tool_runtime.plan_file().is_some();
        let context_ledger = ContextLedger::from_messages(&messages, &working_dir);
        drop(messages);

        Self {
            tool_ctx: {
                let extensions = agent.runtime.tool_extensions.fork();
                extensions.insert(mimir_tools::view_image::ImageInputSupport::new(
                    crate::images::model_accepts_images(agent),
                ));

                extensions.insert(agent.prompt_context.snapshot());
                if let Some(sink) = &agent.runtime.subagent_report_sink {
                    extensions.insert(sink.clone());

                    if let Some(role) = agent.runtime.subagent_report_role {
                        extensions.insert(mimir_tools::subagent_report::SubagentReportRole(role));
                    }
                }
                ToolContext {
                    working_dir,
                    session_id: agent
                        .conversation
                        .session_id
                        .clone()
                        .expect("agent session id is assigned during build"),
                    cancel_token,
                    tool_call_id: None,

                    invocation_deadline: None,
                    session_mode: mimir_types::SessionMode::Build,
                    tool_runtime: agent.runtime.tool_runtime.clone(),
                    extensions,
                }
            },
            context_ledger,

            tool_snapshot: agent.tools.snapshot(),

            pending_prompt_context: None,
            tool_error_counts: HashMap::new(),
            plan_submitted,
            terminal_tool_seen: false,
        }
    }

    pub(super) fn pin_first_request_prompt_context(
        &mut self,
        snapshot: mimir_tools::prompt_context::PromptContextSnapshot,
    ) {
        self.tool_ctx.extensions.insert(snapshot.clone());
        self.pending_prompt_context = Some(snapshot);
    }

    pub(super) fn prompt_context_for_request(
        &mut self,
        agent: &Agent,
    ) -> mimir_tools::prompt_context::PromptContextSnapshot {
        let snapshot = self
            .pending_prompt_context
            .take()
            .unwrap_or_else(|| agent.prompt_context.snapshot());
        self.tool_ctx.extensions.insert(snapshot.clone());
        snapshot
    }
}

fn has_prior_plan_submission(messages: &[Message]) -> bool {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .any(|result| {
            result.tool_name == mimir_tools::tool_names::SUBMIT
                && !result.is_error
                && mimir_tools::submit::proposal_from_details(&result.details).is_some()
        })
}
