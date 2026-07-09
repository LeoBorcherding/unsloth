//! `update_status` tool: structured task status management.

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayLabels, ToolPresentation,
    ToolResult, ToolRuntimeState,
};
use async_trait::async_trait;
use cersei_types::Message;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One model-supplied status item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusItem {
    pub step: String,
    pub status: StatusItemStatus,
}

/// Status item state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusItemStatus {
    Pending,
    InProgress,
    Completed,
    Cancelled,

    Failed,
}

impl StatusItemStatus {
    /// Returns whether no further work is expected for this item.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }
}

/// Complete status snapshot stored for a session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub analysis: Option<String>,
    pub items: Vec<StatusItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_step: Option<String>,
}

/// Returns the model-facing status policy used in the agent contract.
#[must_use]
pub fn prompt_policy_text() -> &'static str {
    "- Use the `update_status` tool as the single transient work-status surface for non-trivial multi-step Build/implementation work when the selected mode allows status updates.\n\
         - Send a complete current snapshot on each call: concise analysis, all relevant items with step/status, and an optional next_step. Do not maintain a second todo list in plan/spec files unless that file is itself the requested deliverable.\n\
         - Use `update_status` after enough context has been gathered to expose the current work outline/status; update it when the active step, blocker, failure, or verification result changes.\n\
         - Do not perform an extra status update when the task is completed; answer directly in the final assistant response.\n\
         - Do not use `update_status` for few-step tasks. If a quick mode evolves into multi-step work, use `update_status` to inform the User.\n\
         - Keep updates concise: critical findings, decisions, blockers, verified outcomes, structured items, and next step.\n\
         - At most one item may be in_progress."
}

/// Renders the current status snapshot for prompt context.
#[must_use]
pub fn render_prompt_snapshot(snapshot: &StatusSnapshot) -> String {
    let mut text = String::new();
    if let Some(analysis) = &snapshot.analysis {
        text.push_str("Current analysis: ");
        text.push_str(analysis);
    }
    if !snapshot.items.is_empty() {
        text.push_str("\nCurrent items:");
        for item in &snapshot.items {
            text.push_str("\n- [");
            text.push_str(match item.status {
                StatusItemStatus::Pending => "Pending",
                StatusItemStatus::InProgress => "InProgress",
                StatusItemStatus::Completed => "Completed",
                StatusItemStatus::Cancelled => "Cancelled",
                StatusItemStatus::Failed => "Failed",
            });
            text.push_str("] ");
            text.push_str(&item.step);
        }
    }
    if let Some(next_step) = &snapshot.next_step {
        text.push_str("\nNext step: ");
        text.push_str(next_step);
    }
    text
}

/// Get the current status snapshot for a session.
#[must_use]
pub fn get_status(state: &ToolRuntimeState, session_id: &str) -> Option<StatusSnapshot> {
    state.get_status_update(session_id)
}

/// Clear status for a session.
pub fn clear_status(state: &ToolRuntimeState, session_id: &str) {
    state.clear_status_update(session_id);
}

/// Rebuild the latest status snapshot from session messages.
#[must_use]
pub fn latest_status_from_messages(messages: &[Message]) -> Option<StatusSnapshot> {
    let mut latest = None;

    for message in messages {
        let Some(tool_result) = message.as_tool_result() else {
            continue;
        };
        if tool_result.tool_name == crate::tool_names::SUBMIT
            && !tool_result.is_error
            && crate::submit::proposal_from_details(&tool_result.details).is_some()
        {
            latest = None;
            continue;
        }

        if tool_result.tool_name != crate::tool_names::UPDATE_STATUS {
            continue;
        }

        if let Some(snapshot) = status_from_details(&tool_result.details) {
            latest = Some(snapshot);
        }
    }

    latest
}

pub struct StatusUpdateTool;

#[async_trait]
impl Tool for StatusUpdateTool {
    fn name(&self) -> &str {
        crate::tool_names::UPDATE_STATUS
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Status
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Updated status")
                .error("Status update failed"),
        )
    }

    fn description(&self) -> &str {
        r"Maintain a concise structured work-status snapshot for the current session.

Use this as the single transient progress surface for non-trivial, multi-step work.
Send the complete current status on each call: analysis, items with step/status, and
next_step. Keep analysis limited to critical findings, decisions, blockers, and verified
outcomes; do not use it as a transcript or Plan Mode proposal. Keep exactly one item
in_progress when work is actively underway; use pending, completed, failed, or cancelled
for the rest."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "analysis": {
                    "type": "string",
                    "description": "Concise critical findings, decisions, blockers, or verified outcomes. Do not write a transcript."
                },
                "items": {
                    "type": "array",
                    "description": "The complete current status list. At most one item may be in_progress.",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "step": { "type": "string", "description": "Concrete task step." },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "failed", "cancelled"],
                                "description": "Current state for this step. Use failed for blocked or unsuccessful terminal work; use cancelled for intentionally abandoned work."
                            }
                        },
                        "required": ["step", "status"]
                    }
                },
                "next_step": {
                    "type": "string",
                    "description": "Immediate next action in one short sentence, if useful."
                }
            },
            "required": ["items"]
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Update the current structured work status.",
            "Send the complete current work-status snapshot for non-trivial multi-step work: optional concise analysis, items with step/status, and optional next_step. Analysis should contain only critical findings, decisions, blockers, and verified outcomes, not a transcript or Plan Mode proposal. Keep at most one item in_progress; use failed for unsuccessful terminal work and cancelled for intentionally abandoned work.",
            &[
                r#"{"analysis":"Mapped the affected files.","items":[{"step":"Patch contract","status":"in_progress"},{"step":"Run focused tests","status":"pending"}],"next_step":"Edit the contract module."}"#,
            ],
            "If validation fails, resend the full items array with non-empty step values and at most one in_progress item.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let mut snapshot = match serde_json::from_value::<StatusSnapshot>(input) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                let current = ctx.tool_runtime.get_status_update(&ctx.session_id);
                return ToolResult::error(format!("Invalid input: {error}"))
                    .with_metadata(status_details(current.as_ref(), Some(&error.to_string())));
            }
        };

        normalize_status(&mut snapshot);
        let current = ctx.tool_runtime.get_status_update(&ctx.session_id);
        if let Err(error) = validate_status(&snapshot) {
            return ToolResult::error(error.clone())
                .with_metadata(status_details(current.as_ref(), Some(&error)));
        }

        ctx.tool_runtime
            .set_status_update(&ctx.session_id, snapshot.clone());

        ToolResult::success(status_summary(&snapshot))
            .with_metadata(status_details(Some(&snapshot), None))
    }
}

fn normalize_status(snapshot: &mut StatusSnapshot) {
    snapshot.analysis = snapshot
        .analysis
        .as_deref()
        .map(str::trim)
        .filter(|analysis| !analysis.is_empty())
        .map(ToOwned::to_owned);
    snapshot.next_step = snapshot
        .next_step
        .as_deref()
        .map(str::trim)
        .filter(|next_step| !next_step.is_empty())
        .map(ToOwned::to_owned);
    for item in &mut snapshot.items {
        item.step = item.step.trim().to_string();
    }
}

fn validate_status(snapshot: &StatusSnapshot) -> std::result::Result<(), String> {
    for item in &snapshot.items {
        if item.step.is_empty() {
            return Err("update_status items require non-empty step".to_string());
        }
    }

    let active = snapshot
        .items
        .iter()
        .filter(|item| item.status == StatusItemStatus::InProgress)
        .count();
    if active > 1 {
        return Err("update_status accepts at most one in_progress item".to_string());
    }

    Ok(())
}

fn status_summary(snapshot: &StatusSnapshot) -> String {
    let summary = snapshot
        .items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let marker = match item.status {
                StatusItemStatus::Completed => "[x]",
                StatusItemStatus::InProgress => "[>]",
                StatusItemStatus::Pending => "[ ]",
                StatusItemStatus::Cancelled => "[-]",
                StatusItemStatus::Failed => "[!]",
            };
            format!("{}. {marker} {}", index + 1, item.step)
        })
        .collect::<Vec<_>>();
    let mut text = format!(
        "Status updated ({} items):\n{}",
        snapshot.items.len(),
        summary.join("\n")
    );
    if let Some(next_step) = &snapshot.next_step {
        text.push_str("\nNext step: ");
        text.push_str(next_step);
    }
    text
}

fn status_details(snapshot: Option<&StatusSnapshot>, error: Option<&str>) -> Value {
    let empty = StatusSnapshot::default();
    let snapshot = snapshot.unwrap_or(&empty);
    let completed = snapshot
        .items
        .iter()
        .filter(|item| item.status == StatusItemStatus::Completed)
        .count();
    let cancelled = snapshot
        .items
        .iter()
        .filter(|item| item.status == StatusItemStatus::Cancelled)
        .count();
    let failed = snapshot
        .items
        .iter()
        .filter(|item| item.status == StatusItemStatus::Failed)
        .count();

    let mut details = serde_json::json!({
        "tool": crate::tool_names::UPDATE_STATUS,
        "analysis": snapshot.analysis.clone(),
        "items": snapshot.items.clone(),
        "next_step": snapshot.next_step.clone(),
        "completed": completed,
        "cancelled": cancelled,

        "failed": failed,
        "total": snapshot.items.len(),
    });
    if let Some(error) = error {
        details["error"] = Value::String(error.to_string());
    }
    details
}

fn status_from_details(details: &Value) -> Option<StatusSnapshot> {
    Some(StatusSnapshot {
        analysis: details
            .get("analysis")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        items: serde_json::from_value(details.get("items")?.clone()).ok()?,
        next_step: details
            .get("next_step")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_types::{ContentBlock, ToolResultContent};

    fn test_ctx() -> ToolContext {
        crate::test_support::tool_context_with_session(std::env::temp_dir(), "status-test")
    }

    #[test]
    fn update_status_needs_no_user_permission() {
        let tool = StatusUpdateTool;

        assert_eq!(tool.permission_level(), PermissionLevel::None);
    }

    #[test]
    fn update_status_contract_discourages_transcript_updates() {
        let tool = StatusUpdateTool;
        let schema = tool.input_schema();
        let contract = tool.contract();
        let description = tool.description().replace('\n', " ");

        assert!(
            description.contains("critical findings, decisions, blockers, and verified outcomes")
        );
        assert!(
            schema["properties"]["analysis"]["description"]
                .as_str()
                .expect("analysis description should be a string")
                .contains("Do not write a transcript")
        );
        assert!(description.contains("single transient progress surface"));
        assert!(description.contains("Plan Mode proposal"));
        assert_eq!(
            schema["properties"]["items"]["items"]["properties"]["status"]["enum"][3],
            "failed"
        );
        assert!(
            contract
                .usage
                .contains("critical findings, decisions, blockers, and verified outcomes")
        );
    }

    #[tokio::test]
    async fn update_status_stores_structured_snapshot() {
        let ctx = test_ctx();
        clear_status(&ctx.tool_runtime, "status-test");
        let tool = StatusUpdateTool;
        let result = tool
            .execute(
                serde_json::json!({
                    "analysis": "Mapped relevant files.",
                    "items": [
                        {"step": "Build feature", "status": "in_progress"},
                        {"step": "Write tests", "status": "pending"}
                    ],
                    "next_step": "Patch the implementation."
                }),
                &ctx,
            )
            .await;
        assert!(!result.is_error);
        assert!(result.content.contains("2 items"));
        let metadata = result
            .metadata
            .expect("status result should include metadata");
        assert_eq!(metadata["tool"], crate::tool_names::UPDATE_STATUS);
        assert_eq!(metadata["completed"], 0);
        assert_eq!(metadata["total"], 2);
        assert_eq!(metadata["analysis"], "Mapped relevant files.");

        let status = get_status(&ctx.tool_runtime, "status-test").expect("status should be stored");
        assert_eq!(status.items.len(), 2);
        assert_eq!(status.items[0].status, StatusItemStatus::InProgress);
        assert_eq!(status.items[1].status, StatusItemStatus::Pending);
    }

    #[tokio::test]
    async fn rejects_multiple_active_items() {
        let tool = StatusUpdateTool;
        let ctx = ToolContext {
            session_id: "status-test-many-active".into(),
            ..test_ctx()
        };
        clear_status(&ctx.tool_runtime, "status-test-many-active");

        let result = tool
            .execute(
                serde_json::json!({
                    "items": [
                        {"step": "Inspect code", "status": "in_progress"},
                        {"step": "Run tests", "status": "in_progress"}
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("at most one in_progress"));
    }

    #[tokio::test]
    async fn accepts_terminal_or_empty_status() {
        let tool = StatusUpdateTool;
        let ctx = ToolContext {
            session_id: "status-test-complete".into(),
            ..test_ctx()
        };
        clear_status(&ctx.tool_runtime, "status-test-complete");

        let completed = tool
            .execute(
                serde_json::json!({
                    "items": [
                        {"step": "Inspect code", "status": "completed"},
                        {"step": "Run tests", "status": "failed"},
                        {"step": "Skip optional docs", "status": "cancelled"}
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(!completed.is_error);
        assert_eq!(
            get_status(&ctx.tool_runtime, "status-test-complete")
                .expect("status should exist")
                .items
                .len(),
            3
        );

        let empty = tool.execute(serde_json::json!({ "items": [] }), &ctx).await;
        assert!(!empty.is_error);
        assert!(
            get_status(&ctx.tool_runtime, "status-test-complete")
                .expect("status should exist")
                .items
                .is_empty()
        );
    }

    #[test]
    fn latest_status_from_messages_uses_tool_result_details() {
        let messages = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "status-1".to_string(),
                name: crate::tool_names::UPDATE_STATUS.to_string(),
                arguments: serde_json::json!({
                    "items": [
                        {"step": "Old", "status": "pending"}
                    ]
                }),
                provider_data: Value::Null,
            }]),
            Message::tool_result_with_details(
                "status-1",
                crate::tool_names::UPDATE_STATUS,
                ToolResultContent::Text("ok".to_string()),
                false,
                serde_json::json!({
                    "tool": crate::tool_names::UPDATE_STATUS,
                    "analysis": "Done",
                    "items": [
                        {"step": "New", "status": "completed"}
                    ],
                    "completed": 1,
                    "total": 1
                }),
            ),
        ];

        let status = latest_status_from_messages(&messages).expect("status should be rebuilt");

        assert_eq!(status.analysis.as_deref(), Some("Done"));
        assert_eq!(status.items.len(), 1);
        assert_eq!(status.items[0].step, "New");
        assert_eq!(status.items[0].status, StatusItemStatus::Completed);
    }

    #[test]
    fn latest_status_from_messages_clears_after_structured_submit() {
        let messages = vec![
            Message::tool_result_with_details(
                "status-1",
                crate::tool_names::UPDATE_STATUS,
                ToolResultContent::Text("ok".to_string()),
                false,
                serde_json::json!({
                    "tool": crate::tool_names::UPDATE_STATUS,
                    "items": [
                        {"step": "Draft plan", "status": "in_progress"}
                    ],
                    "total": 1
                }),
            ),
            Message::tool_result_with_details(
                "plan-1",
                crate::tool_names::SUBMIT,
                ToolResultContent::Text("Plan submitted".to_string()),
                false,
                serde_json::json!({
                    "tool": crate::tool_names::SUBMIT,
                    "plan": {
                        "name": "structured-plan",
                        "tabs": [
                            {
                                "title": "Requirements",
                                "body": "Review the structured submitted plan."
                            }
                        ],
                        "delivery_steps": [
                            {
                                "title": "Submit",
                                "body": "End the active work status list."
                            }
                        ]
                    },
                    "proposal_tabs": 1,
                    "delivery_stages": 1
                }),
            ),
        ];

        assert!(latest_status_from_messages(&messages).is_none());
    }

    #[test]
    fn latest_status_from_messages_requires_tool_result_details() {
        let messages = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "status-1".to_string(),
                name: crate::tool_names::UPDATE_STATUS.to_string(),
                arguments: serde_json::json!({
                    "items": [
                        {"step": "Map repository", "status": "completed"}
                    ]
                }),
                provider_data: Value::Null,
            }]),
            Message::tool_result(
                "status-1",
                crate::tool_names::UPDATE_STATUS,
                "Status updated",
                false,
            ),
        ];

        assert!(latest_status_from_messages(&messages).is_none());
    }
}
