use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};

use cersei_tools::ToolContext;
use cersei_types::{ContentBlock, Message, PlanProposal};
use tokio_util::sync::CancellationToken;

use crate::Agent;

use super::tool_result_guards::tool_path_key;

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
                && plan_from_tool_details(&result.details).is_some()
        })
}

fn plan_from_tool_details(details: &serde_json::Value) -> Option<PlanProposal> {
    let plan = serde_json::from_value::<PlanProposal>(details.get("plan")?.clone())
        .ok()?
        .normalized();
    plan.is_reviewable().then_some(plan)
}

fn files_read_from_history(messages: &[Message], working_dir: &Path) -> HashSet<String> {
    let read_calls = read_tool_calls_by_id(messages);
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .filter(|result| !result.is_error)
        .filter(|result| is_file_open_tool(&result.tool_name))
        .filter_map(|result| read_calls.get(&result.tool_call_id))
        .map(|path| tool_path_key(path, working_dir))
        .collect()
}

fn read_tool_calls_by_id(messages: &[Message]) -> HashMap<String, String> {
    let mut calls = HashMap::new();
    for message in messages {
        for block in message.get_tool_call_blocks() {
            let ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } = block
            else {
                continue;
            };
            if is_file_open_tool(name)
                && let Some(path) = arguments
                    .get("file_path")
                    .and_then(serde_json::Value::as_str)
            {
                calls.insert(id.clone(), path.to_owned());
            }
        }
    }
    calls
}

fn is_file_open_tool(name: &str) -> bool {
    name.eq_ignore_ascii_case(cersei_tools::tool_names::OPEN)
        || name.eq_ignore_ascii_case(cersei_tools::tool_names::OPEN_ENTIRE_FILE)
}
