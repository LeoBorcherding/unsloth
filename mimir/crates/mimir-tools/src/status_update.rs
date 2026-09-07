//! `update_status` tool: structured task status management.

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayLabels, ToolPresentation,
    ToolResult, ToolRuntimeState,
};
use async_trait::async_trait;
use mimir_types::Message;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Details key for the status snapshot retained at a structural checkpoint.
pub const STATUS_SNAPSHOT_DETAILS_KEY: &str = "status_snapshot";

const STATUS_BOUNDARY_DETAILS_KEY: &str = "status_boundary";

/// One model-supplied status item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusItem {
    pub step: String,
    pub active_form: String,
    pub status: StatusItemStatus,
    #[serde(default)]
    pub blocked_by: Vec<usize>,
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

/// Get the current status snapshot.
#[must_use]
pub fn get_status(state: &ToolRuntimeState) -> Option<StatusSnapshot> {
    state.get_status_update()
}

/// Clear the current status snapshot.
pub fn clear_status(state: &ToolRuntimeState) {
    state.clear_status_update();
}

/// Mark an existing user message as the start of work after a terminal snapshot.
pub fn mark_status_boundary(message: &mut Message) {
    let Message::User(user) = message else {
        return;
    };
    if !user.details.is_object() {
        user.details = serde_json::json!({});
    }
    user.details[STATUS_BOUNDARY_DETAILS_KEY] = Value::Bool(true);
}

/// Rebuild the latest status snapshot from session messages.
#[must_use]
pub fn latest_status_from_messages(messages: &[Message]) -> Option<StatusSnapshot> {
    let mut latest = None;

    for message in messages {
        if let Message::User(user) = message
            && let Some(snapshot) = user.details.get(STATUS_SNAPSHOT_DETAILS_KEY)
        {
            latest = serde_json::from_value::<Option<StatusSnapshot>>(snapshot.clone())
                .ok()
                .flatten();
        }
        if matches!(message, Message::User(user) if user.details[STATUS_BOUNDARY_DETAILS_KEY].as_bool() == Some(true))
        {
            latest = None;
            continue;
        }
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

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .success("Updated status")
                .error("Status update failed"),
        )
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
                    "description": "Complete status snapshot of the user-visible workflow, not a subagent ledger. One in_progress item is normal for direct work; use multiple only for workstreams actually running concurrently. Pending means queued or blocked.",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "step": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Concrete task step in stable source order."
                            },
                            "active_form": {
                                "type": "string",
                                "minLength": 1,
                                "description": "Concise present-progress text shown while this task is active."
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "failed", "cancelled"],
                                "description": "Current state for this step. Use failed for unsuccessful terminal work and cancelled for intentionally abandoned work; use blocked_by for task dependencies."
                            },
                            "blocked_by": {
                                "type": "array",
                                "description": "Optional; omitted means no blockers. Unique 1-based status-item indexes that currently block this pending task; these are not subagent handles. Reference only unresolved nonterminal items and never this item itself.",
                                "items": { "type": "integer", "minimum": 1 },
                                "uniqueItems": true
                            }
                        },
                        "required": ["step", "active_form", "status"]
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
        crate::compact_contract(
            self,
            "Publish the complete status snapshot of the user-visible workflow for non-trivial work. Keep stable order and concise findings; one active item is normal, and multiple are only for actually concurrent workstreams. Pending items may use status indexes in blocked_by; do not mirror subagent handles or every tool call.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let snapshot = match validated_snapshot(input) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                let current = ctx.tool_runtime.get_status_update();
                return ToolResult::error(error.clone())
                    .with_metadata(status_details(current.as_ref(), Some(&error)));
            }
        };

        ctx.tool_runtime.set_status_update(snapshot.clone());

        ToolResult::success(status_summary(&snapshot))
            .with_metadata(status_details(Some(&snapshot), None))
    }
}

/// Parses, normalizes, and validates one complete model-supplied status snapshot.
///
/// Frontends use the same boundary as the tool so an invalid update is never
/// presented as accepted before execution reports its error.
pub fn validated_snapshot(input: Value) -> std::result::Result<StatusSnapshot, String> {
    let mut snapshot = serde_json::from_value::<StatusSnapshot>(input)
        .map_err(|error| format!("Invalid input: {error}"))?;
    normalize_status(&mut snapshot);
    validate_status(&snapshot)?;
    Ok(snapshot)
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
        item.active_form = item.active_form.trim().to_string();
    }
}

fn validate_status(snapshot: &StatusSnapshot) -> std::result::Result<(), String> {
    for (index, item) in snapshot.items.iter().enumerate() {
        let item_number = index + 1;
        if item.step.is_empty() {
            return Err("update_status items require non-empty step".to_string());
        }
        if item.active_form.is_empty() {
            return Err("update_status items require non-empty active_form".to_string());
        }

        let mut seen = std::collections::HashSet::new();
        for &blocker in &item.blocked_by {
            if !(1..=snapshot.items.len()).contains(&blocker) {
                return Err(format!(
                    "update_status item {item_number} blocked_by index {blocker} is outside 1..={}",
                    snapshot.items.len()
                ));
            }
            if blocker == item_number {
                return Err(format!(
                    "update_status item {item_number} cannot be blocked by itself"
                ));
            }
            if !seen.insert(blocker) {
                return Err(format!(
                    "update_status item {item_number} has duplicate blocked_by index {blocker}"
                ));
            }
        }
        if !item.blocked_by.is_empty() && item.status != StatusItemStatus::Pending {
            return Err(format!(
                "update_status item {item_number} may use blocked_by only while pending"
            ));
        }
        for &blocker in &item.blocked_by {
            if snapshot.items[blocker - 1].status.is_terminal() {
                return Err(format!(
                    "update_status item {item_number} blocker {blocker} is already terminal"
                ));
            }
        }
    }

    let mut remaining_blockers = snapshot
        .items
        .iter()
        .map(|item| item.blocked_by.len())
        .collect::<Vec<_>>();
    let mut dependents = vec![Vec::new(); snapshot.items.len()];
    for (item_index, item) in snapshot.items.iter().enumerate() {
        for &blocker in &item.blocked_by {
            dependents[blocker - 1].push(item_index);
        }
    }
    let mut ready = remaining_blockers
        .iter()
        .enumerate()
        .filter_map(|(index, &count)| (count == 0).then_some(index))
        .collect::<Vec<_>>();
    let mut visited = 0usize;
    while let Some(index) = ready.pop() {
        visited += 1;
        for &dependent in &dependents[index] {
            remaining_blockers[dependent] -= 1;
            if remaining_blockers[dependent] == 0 {
                ready.push(dependent);
            }
        }
    }
    if visited != snapshot.items.len() {
        return Err("update_status blocked_by contains a dependency cycle".to_string());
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
            let label = if item.status == StatusItemStatus::InProgress {
                &item.active_form
            } else {
                &item.step
            };
            let blockers = if item.blocked_by.is_empty() {
                String::new()
            } else {
                format!(
                    " (blocked by {})",
                    item.blocked_by
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            format!("{}. {marker} {label}{blockers}", index + 1)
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
    use mimir_types::{ContentBlock, ToolResultContent};

    fn test_ctx() -> ToolContext {
        crate::test_support::tool_context_with_session(std::env::temp_dir(), "status-test")
    }

    fn item(step: &str, active_form: &str, status: &str, blocked_by: &[usize]) -> Value {
        serde_json::json!({
            "step": step,
            "active_form": active_form,
            "status": status,
            "blocked_by": blocked_by,
        })
    }

    #[test]
    fn update_status_needs_no_user_permission() {
        assert_eq!(StatusUpdateTool.permission_level(), PermissionLevel::None);
    }

    #[test]
    fn update_status_schema_and_contract_require_enriched_items() {
        let tool = StatusUpdateTool;
        let schema = tool.input_schema();
        let contract = tool.contract();
        let item_schema = &schema["properties"]["items"]["items"];

        assert_eq!(
            item_schema["required"],
            serde_json::json!(["step", "active_form", "status"])
        );
        assert_eq!(item_schema["properties"]["active_form"]["minLength"], 1);
        assert_eq!(
            item_schema["properties"]["blocked_by"]["items"]["minimum"],
            1
        );
        assert_eq!(item_schema["properties"]["blocked_by"]["uniqueItems"], true);

        let status_description = item_schema["properties"]["status"]["description"]
            .as_str()
            .expect("status description should be a string");
        assert!(status_description.contains("failed for unsuccessful terminal work"));
        assert!(status_description.contains("use blocked_by for task dependencies"));
        assert!(!status_description.contains("failed for blocked"));
        assert!(
            contract
                .summary
                .contains("complete status snapshot of the user-visible workflow")
        );
        assert!(contract.summary.contains("one active item is normal"));
        assert!(
            contract
                .summary
                .contains("multiple are only for actually concurrent")
        );
        assert!(contract.summary.contains("status indexes in blocked_by"));
        assert!(contract.summary.contains("do not mirror subagent handles"));
        assert!(contract.usage.is_empty());
        assert!(contract.examples.is_empty());
        assert!(contract.recovery.is_empty());
        assert!(
            schema["properties"]["analysis"]["description"]
                .as_str()
                .expect("analysis description should be a string")
                .contains("Do not write a transcript")
        );
    }

    #[tokio::test]
    async fn update_status_stores_and_round_trips_enriched_snapshot() {
        let ctx = test_ctx();
        clear_status(&ctx.tool_runtime);
        let result = StatusUpdateTool
            .execute(
                serde_json::json!({
                    "analysis": "Mapped relevant files.",
                    "items": [
                        item("Build feature", "Building the feature", "in_progress", &[]),
                        item("Write tests", "Writing focused tests", "pending", &[1])
                    ],
                    "next_step": "Patch the implementation."
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("1. [>] Building the feature"));
        assert!(result.content.contains("2. [ ] Write tests (blocked by 1)"));
        let metadata = result
            .metadata
            .expect("status result should include metadata");
        assert_eq!(metadata["tool"], crate::tool_names::UPDATE_STATUS);
        assert_eq!(metadata["completed"], 0);
        assert_eq!(metadata["total"], 2);
        assert_eq!(metadata["items"][0]["active_form"], "Building the feature");
        assert_eq!(metadata["items"][1]["blocked_by"], serde_json::json!([1]));

        let stored = get_status(&ctx.tool_runtime).expect("status should be stored");
        assert_eq!(status_from_details(&metadata), Some(stored.clone()));
        let encoded = serde_json::to_value(&stored).expect("snapshot should serialize");
        let decoded: StatusSnapshot =
            serde_json::from_value(encoded).expect("snapshot should deserialize");
        assert_eq!(decoded, stored);
    }

    #[tokio::test]
    async fn update_status_normalizes_step_and_active_form() {
        let ctx = test_ctx();
        clear_status(&ctx.tool_runtime);
        let result = StatusUpdateTool
            .execute(
                serde_json::json!({
                    "analysis": "  concise finding  ",
                    "items": [item(
                        "  Patch contract  ",
                        "  Patching the contract  ",
                        "in_progress",
                        &[]
                    )],
                    "next_step": "  Run tests  "
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        let stored = get_status(&ctx.tool_runtime).expect("status should be stored");
        assert_eq!(stored.analysis.as_deref(), Some("concise finding"));
        assert_eq!(stored.items[0].step, "Patch contract");
        assert_eq!(stored.items[0].active_form, "Patching the contract");
        assert_eq!(stored.next_step.as_deref(), Some("Run tests"));
    }

    #[tokio::test]
    async fn omitted_dependencies_mean_no_blockers_in_schema_and_runtime() {
        let validator = jsonschema::validator_for(&StatusUpdateTool.input_schema()).unwrap();
        let ctx = test_ctx();
        for status in ["pending", "in_progress", "completed", "failed", "cancelled"] {
            let mut input = serde_json::json!({"items": [{
                "step": "Check contract", "active_form": "Checking contract", "status": status
            }]});
            assert!(
                validator.is_valid(&input),
                "{status}: omitted dependencies should be valid"
            );
            let result = StatusUpdateTool.execute(input.clone(), &ctx).await;
            assert!(!result.is_error, "{}", result.content);
            let stored = get_status(&ctx.tool_runtime).unwrap();
            assert!(stored.items[0].blocked_by.is_empty());
            input["items"][0]["blocked_by"] = serde_json::json!([]);
            assert_eq!(validated_snapshot(input.clone()).unwrap(), stored);
            input["items"][0]["blocked_by"] = Value::Null;
            assert!(!validator.is_valid(&input));
            assert!(validated_snapshot(input).is_err());
        }
    }

    #[tokio::test]
    async fn update_status_rejects_empty_active_form() {
        let ctx = test_ctx();
        clear_status(&ctx.tool_runtime);
        let result = StatusUpdateTool
            .execute(
                serde_json::json!({
                    "items": [item("Patch contract", "   ", "in_progress", &[])]
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("non-empty active_form"));
        assert!(get_status(&ctx.tool_runtime).is_none());
    }

    #[tokio::test]
    async fn update_status_rejects_invalid_blocker_indexes() {
        for (blocked_by, expected) in [
            (vec![2], "blocked_by index 2 is outside 1..=1"),
            (vec![1], "item 1 cannot be blocked by itself"),
        ] {
            let ctx = test_ctx();
            clear_status(&ctx.tool_runtime);
            let result = StatusUpdateTool
                .execute(
                    serde_json::json!({
                        "items": [item(
                            "Patch contract",
                            "Patching the contract",
                            "pending",
                            &blocked_by
                        )]
                    }),
                    &ctx,
                )
                .await;

            assert!(result.is_error);
            assert!(result.content.contains(expected), "{}", result.content);
            assert!(get_status(&ctx.tool_runtime).is_none());
        }

        let ctx = test_ctx();
        clear_status(&ctx.tool_runtime);
        let result = StatusUpdateTool
            .execute(
                serde_json::json!({
                    "items": [
                        item("Inspect code", "Inspecting code", "completed", &[]),
                        item("Patch contract", "Patching the contract", "pending", &[1, 1])
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(result.is_error);
        assert!(
            result
                .content
                .contains("item 2 has duplicate blocked_by index 1"),
            "{}",
            result.content
        );
        assert!(get_status(&ctx.tool_runtime).is_none());
    }

    #[tokio::test]
    async fn accepts_multiple_active_items_for_concurrent_work() {
        let ctx = test_ctx();
        clear_status(&ctx.tool_runtime);
        let result = StatusUpdateTool
            .execute(
                serde_json::json!({
                    "items": [
                        item("Inspect code", "Inspecting code", "in_progress", &[]),
                        item("Run tests", "Running tests", "in_progress", &[])
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("1. [>] Inspecting code"));
        assert!(result.content.contains("2. [>] Running tests"));
    }

    #[tokio::test]
    async fn rejects_stale_cycles_and_blockers_on_nonpending_items() {
        for (items, expected) in [
            (
                vec![
                    item("Inspect", "Inspecting", "pending", &[]),
                    item("Build", "Building", "in_progress", &[1]),
                ],
                "may use blocked_by only while pending",
            ),
            (
                vec![
                    item("Inspect", "Inspecting", "completed", &[]),
                    item("Build", "Building", "pending", &[1]),
                ],
                "blocker 1 is already terminal",
            ),
            (
                vec![
                    item("Inspect", "Inspecting", "pending", &[2]),
                    item("Build", "Building", "pending", &[1]),
                ],
                "blocked_by contains a dependency cycle",
            ),
        ] {
            let ctx = test_ctx();
            clear_status(&ctx.tool_runtime);
            let result = StatusUpdateTool
                .execute(serde_json::json!({ "items": items }), &ctx)
                .await;
            assert!(result.is_error);
            assert!(result.content.contains(expected), "{}", result.content);
        }
    }

    #[tokio::test]
    async fn accepts_terminal_or_empty_status() {
        let ctx = test_ctx();
        clear_status(&ctx.tool_runtime);
        let completed = StatusUpdateTool
            .execute(
                serde_json::json!({
                    "items": [
                        item("Inspect code", "Inspecting code", "completed", &[]),
                        item("Run tests", "Running tests", "failed", &[]),
                        item("Skip optional docs", "Skipping optional docs", "cancelled", &[])
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(!completed.is_error, "{}", completed.content);
        assert_eq!(
            get_status(&ctx.tool_runtime)
                .expect("status should exist")
                .items
                .len(),
            3
        );

        let empty = StatusUpdateTool
            .execute(serde_json::json!({ "items": [] }), &ctx)
            .await;
        assert!(!empty.is_error);
        assert!(
            get_status(&ctx.tool_runtime)
                .expect("status should exist")
                .items
                .is_empty()
        );
    }

    #[test]
    fn checkpoint_status_replays_in_order_and_can_clear_previous_work() {
        let snapshot = StatusSnapshot {
            items: vec![StatusItem {
                step: "Verify CLI".into(),
                active_form: "Verifying CLI".into(),
                status: StatusItemStatus::InProgress,
                blocked_by: vec![],
            }],
            next_step: Some("Exercise mixed inputs".into()),
            ..Default::default()
        };
        let checkpoint = Message::user_with_details(
            "checkpoint",
            serde_json::json!({
                "history_checkpoint": true,
                STATUS_SNAPSHOT_DETAILS_KEY: snapshot,
            }),
        );
        let mut messages = vec![checkpoint.clone(), checkpoint];
        assert_eq!(
            latest_status_from_messages(&messages),
            Some(snapshot.clone())
        );
        let completed = StatusSnapshot {
            items: vec![StatusItem {
                status: StatusItemStatus::Completed,
                ..snapshot.items[0].clone()
            }],
            ..Default::default()
        };
        messages.push(Message::tool_result_with_details(
            "status-tail",
            crate::tool_names::UPDATE_STATUS,
            ToolResultContent::Text("updated".into()),
            false,
            serde_json::json!({"tool": crate::tool_names::UPDATE_STATUS, "items": completed.items}),
        ));
        assert_eq!(latest_status_from_messages(&messages), Some(completed));
        messages.push(Message::user_with_details(
            "checkpoint",
            serde_json::json!({
                "history_checkpoint": true,
                STATUS_SNAPSHOT_DETAILS_KEY: null,
            }),
        ));
        assert!(latest_status_from_messages(&messages).is_none());
    }

    #[test]
    fn latest_status_from_messages_restores_enriched_tool_result_details() {
        let messages = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "status-1".to_string(),
                name: crate::tool_names::UPDATE_STATUS.to_string(),
                arguments: serde_json::json!({
                    "items": [item("Old", "Working on old task", "pending", &[])]
                }),
                provider_metadata: mimir_types::ProviderMetadata::default(),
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
                    "items": [item("New", "Finishing new task", "completed", &[])],
                    "completed": 1,
                    "total": 1
                }),
            ),
        ];

        let status = latest_status_from_messages(&messages).expect("status should be rebuilt");
        assert_eq!(status.analysis.as_deref(), Some("Done"));
        assert_eq!(status.items.len(), 1);
        assert_eq!(status.items[0].step, "New");
        assert_eq!(status.items[0].active_form, "Finishing new task");
        assert_eq!(status.items[0].status, StatusItemStatus::Completed);
        assert!(status.items[0].blocked_by.is_empty());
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
                    "items": [item(
                        "Draft plan",
                        "Drafting the plan",
                        "in_progress",
                        &[]
                    )],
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
                        "tabs": [{
                            "title": "Requirements",
                            "body": "Review the structured submitted plan."
                        }],
                        "delivery_steps": [{
                            "title": "Submit",
                            "body": "End the active work status list."
                        }]
                    },
                    "proposal_tabs": 1,
                    "delivery_stages": 1
                }),
            ),
        ];

        assert!(latest_status_from_messages(&messages).is_none());
    }

    #[test]
    fn latest_status_from_messages_clears_at_a_persisted_status_boundary() {
        let mut boundary = Message::user("start the next build task");
        mark_status_boundary(&mut boundary);
        let messages = vec![
            Message::tool_result_with_details(
                "status-1",
                crate::tool_names::UPDATE_STATUS,
                ToolResultContent::Text("ok".to_string()),
                false,
                serde_json::json!({
                    "tool": crate::tool_names::UPDATE_STATUS,
                    "items": [item("Old task", "Finishing old task", "completed", &[])],
                    "completed": 1,
                    "total": 1
                }),
            ),
            boundary,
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
                    "items": [item(
                        "Map repository",
                        "Mapping the repository",
                        "completed",
                        &[]
                    )]
                }),
                provider_metadata: mimir_types::ProviderMetadata::default(),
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
