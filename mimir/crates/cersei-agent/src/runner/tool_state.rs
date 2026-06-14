use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use cersei_tools::ToolContext;
use cersei_types::{Message, PlanProposal};
use tokio_util::sync::CancellationToken;

use crate::Agent;

pub(super) struct ToolExecutionState {
    pub(super) tool_ctx: ToolContext,
    pub(super) files_read: HashSet<String>,
    pub(super) tool_error_counts: HashMap<String, u32>,
    pub(super) plan_submitted: bool,
}

impl ToolExecutionState {
    pub(super) fn new(agent: &Agent, cancel_token: CancellationToken) -> Self {
        let plan_submitted = has_prior_plan_submission(&agent.conversation.messages.lock());
        Self {
            tool_ctx: ToolContext {
                working_dir: agent.runtime.working_dir.clone(),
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
                cost_tracker: Arc::clone(&agent.runtime.cost_tracker),
                mcp_manager: agent.integrations.mcp_manager.clone(),
                extensions: cersei_tools::Extensions::default(),
            },
            files_read: HashSet::new(),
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
