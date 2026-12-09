//! Compact status of one open conversation, composed from its lifecycle view.
use mimir_plugin_sdk::public_rows::prefix;
use mimir_plugin_sdk::raw::{presentation::SubagentRunStatus, session_control as api};
use serde_json::{Value, json};

const MAX_TEXT: usize = 512;

/// The state and children one lifecycle view has delivered.
#[derive(Default)]
pub struct Watched {
    state: Option<api::ViewState>,
    children: Vec<api::ViewChild>,
}

fn handle(child: &api::ViewChild) -> &str {
    match child {
        api::ViewChild::Child(info) => &info.handle,
        api::ViewChild::Oversized(header) => &header.handle,
    }
}

impl Watched {
    /// Applies one item; returns whether the summary may have changed.
    pub fn apply(&mut self, item: &api::ViewItem) -> bool {
        match item {
            api::ViewItem::Start(start) | api::ViewItem::Reset(start) => {
                self.state = Some(start.state.clone());
                self.children.clone_from(&start.children);
            }
            api::ViewItem::State(state) => self.state = Some(state.clone()),
            api::ViewItem::Child(child) => {
                match self
                    .children
                    .iter_mut()
                    .find(|known| handle(known) == handle(child))
                {
                    Some(known) => known.clone_from(child),
                    None => self.children.push(child.clone()),
                }
            }
            _ => return false,
        }
        true
    }

    /// `None` until the view's first capture arrives.
    pub fn summary(&self, is_approval: impl Fn(&str) -> bool) -> Option<Value> {
        let state = self.state.as_ref()?;
        let text = |value: &str| prefix(value, MAX_TEXT).0.to_string();
        let todos = state.todos.as_ref().map(|list| {
            let completed = list
                .items
                .iter()
                .filter(|item| item.status == api::TodoStatus::Completed)
                .count();
            let in_progress = list
                .items
                .iter()
                .find(|item| item.status == api::TodoStatus::InProgress)
                .map(|item| text(&item.active_form));
            json!({"completed":completed,"total":list.items.len(),"in_progress":in_progress})
        });
        let children: Vec<_> = self
            .children
            .iter()
            .filter_map(|child| match child {
                api::ViewChild::Child(info) if active(info.status) => Some(json!({
                    "handle":info.handle,"attempt":info.attempt,"status":info.status,
                    "label":text(&info.description),"profile":text(&info.profile),
                    "activity":info.activity.as_deref().map(text),
                })),
                api::ViewChild::Oversized(header) if active(header.status) => Some(json!({
                    "handle":header.handle,"attempt":header.attempt,"status":header.status,
                    "label":null,"profile":null,"activity":null,
                })),
                _ => None,
            })
            .collect();
        Some(json!({
            "conversation_id":state.info.id,
            "cwd":state.info.cwd,
            "updated_at":state.info.updated_at,
            "running":state.active_request.is_some()
                || state.requests.iter().any(|request| request.status == api::RequestStatus::Queued),
            "waiting":waiting(state, is_approval),
            "todos":todos,
            "goal_phase":state.goal.as_ref().map(|goal| goal.phase),
            "children":children,
        }))
    }
}

const fn active(status: SubagentRunStatus) -> bool {
    matches!(
        status,
        SubagentRunStatus::Queued | SubagentRunStatus::Running
    )
}

/// Why the conversation waits on the person, and who asks. Every reason comes
/// from the main agent today; re-point the request part here when view state
/// carries a list of pending user requests with their sources.
fn waiting(state: &api::ViewState, is_approval: impl Fn(&str) -> bool) -> Vec<Value> {
    let mut reasons = Vec::new();
    if let Some(request) = &state.user_request {
        let kind = if is_approval(&request.id) {
            "approval"
        } else {
            "question"
        };
        reasons.push(json!({"kind":kind,"from":"main","request_id":request.id}));
    }
    if state
        .plan
        .as_ref()
        .is_some_and(|plan| plan.status == api::PlanStatus::ReviewPending)
    {
        reasons.push(json!({"kind":"plan_review","from":"main"}));
    }
    if let Some(goal) = state
        .goal
        .as_ref()
        .filter(|goal| goal.phase == api::GoalPhase::Blocked)
    {
        let reason = goal
            .reason
            .as_deref()
            .map(|reason| prefix(reason, MAX_TEXT).0);
        reasons.push(json!({"kind":"goal_blocked","from":"main","reason":reason}));
    }
    reasons
}

#[cfg(test)]
mod tests;
