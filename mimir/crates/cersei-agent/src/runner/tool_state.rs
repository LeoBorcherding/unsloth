use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};

use cersei_tools::{ToolContext, ToolOutputProfile};
use cersei_types::Message;
use tokio_util::sync::CancellationToken;

use crate::Agent;

use super::tool_result_guards::{model_visible_read_matches_profile, tool_path_key};

pub(super) struct ToolExecutionState {
    pub(super) tool_ctx: ToolContext,
    pub(super) files_read: HashSet<String>,
    pub(super) tool_error_counts: HashMap<String, u32>,
    pub(super) plan_submitted: bool,
}

impl ToolExecutionState {
    pub(super) fn new(agent: &Agent, cancel_token: CancellationToken) -> Self {
        let working_dir = agent.runtime.working_dir.clone();
        let messages = agent.conversation.messages.lock();
        let plan_submitted = has_prior_plan_submission(&messages);
        let files_read = files_read_from_history(&messages, &working_dir);
        drop(messages);

        Self {
            tool_ctx: ToolContext {
                working_dir,
                session_id: agent
                    .conversation
                    .session_id
                    .clone()
                    .expect("agent session id is assigned during build"),
                permission_scope_id: agent.runtime.permission_scope_id.clone(),
                cancel_token,
                permissions: Arc::clone(&agent.runtime.permission_policy),
                permission_grants: agent.runtime.permission_grants.clone(),
                task_store: agent.runtime.task_store.clone(),
                tool_runtime: agent.runtime.tool_runtime.clone(),
                mcp_manager: agent.integrations.mcp_manager.clone(),
                extensions: cersei_tools::Extensions::default(),
            },
            files_read,
            tool_error_counts: HashMap::new(),
            plan_submitted,
        }
    }
}

fn has_prior_plan_submission(messages: &[Message]) -> bool {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .any(|result| {
            result.tool_name == cersei_tools::tool_names::SUBMIT_PLAN
                && !result.is_error
                && cersei_tools::submit_plan::proposal_from_details(&result.details).is_some()
        })
}

fn files_read_from_history(messages: &[Message], working_dir: &Path) -> HashSet<String> {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .filter(|result| !result.is_error)
        .filter(|result| {
            result
                .tool_name
                .eq_ignore_ascii_case(cersei_tools::tool_names::READ_FILE)
        })
        .flat_map(|result| {
            let visible_text = result.display_content_text();
            match ToolOutputProfile::from_details(&result.details) {
                Some(ToolOutputProfile::FileRead(profile))
                    if model_visible_read_matches_profile(&profile, &visible_text) =>
                {
                    profile
                        .files
                        .into_iter()
                        .filter(|file| file.include_anchors)
                        .map(|file| file.path)
                        .collect::<Vec<_>>()
                }
                Some(
                    ToolOutputProfile::Generic
                    | ToolOutputProfile::FileRead(_)
                    | ToolOutputProfile::FileChange(_)
                    | ToolOutputProfile::Retrieval(_),
                )
                | None => Vec::new(),
            }
        })
        .map(|path| tool_path_key(&path, working_dir))
        .collect()
}
