//! `TodoWrite` tool: structured task list management.

use crate::{
    PermissionLevel, Tool, ToolContext, ToolDisplayLabels, ToolPresentation, ToolResult,
    ToolRuntimeState,
};
use async_trait::async_trait;
use cersei_types::Message;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    pub content: String,
    pub status: TodoStatus,
    #[serde(rename = "activeForm")]
    pub active_form: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
    Cancelled,
}

impl TodoStatus {
    /// Returns whether no further work is expected for this item.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled)
    }
}

/// Get the current todo list for a session.
#[must_use]
pub fn get_todos(state: &ToolRuntimeState, session_id: &str) -> Vec<TodoItem> {
    state.get_todos(session_id)
}

/// Clear todos for a session.
pub fn clear_todos(state: &ToolRuntimeState, session_id: &str) {
    state.clear_todos(session_id);
}

/// Rebuild the latest todo snapshot from session messages.
#[must_use]
pub fn latest_todos_from_messages(messages: &[Message]) -> Vec<TodoItem> {
    let mut latest = Vec::new();

    for message in messages {
        let Some(tool_result) = message.as_tool_result() else {
            continue;
        };
        if tool_result.tool_name != crate::tool_names::TODO_WRITE {
            continue;
        }

        if let Some(todos) = todos_from_details(&tool_result.details) {
            latest = todos;
        }
    }

    latest
}

pub struct TodoWriteTool;

#[async_trait]
impl Tool for TodoWriteTool {
    fn name(&self) -> &str {
        crate::tool_names::TODO_WRITE
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Todo
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(self.display_kind()).with_labels(
            ToolDisplayLabels::new()
                .running("Updating todos")
                .success("Updated todos")
                .error("Todo update failed"),
        )
    }

    #[allow(clippy::unnecessary_literal_bound)]
    fn description(&self) -> &str {
        r"Create and maintain a structured task list for the current session.

Use this for non-trivial, multi-step work. Send the complete current list on each call.
Keep statuses useful as work changes: pending for not started, in_progress for active work,
completed for finished work, and cancelled for obsolete work. It is fine to merge, split,
rename, or drop stale items when the real scope changes."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "todos": {
                    "type": "array",
                    "description": "The complete current todo list. Revise the list freely when scope changes; prefer statuses that reflect the real current work.",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "content": { "type": "string", "description": "Specific actionable task description in imperative form." },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "cancelled"],
                                "description": "Use pending for not started, in_progress for active work, completed for finished work, and cancelled for obsolete work."
                            },
                            "activeForm": { "type": "string", "description": "Present continuous form shown while active, e.g. 'Running tests'." }
                        },
                        "required": ["content", "status", "activeForm"]
                    }
                }
            },
            "required": ["todos"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            todos: Vec<TodoItem>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => {
                let todos = ctx.tool_runtime.get_todos(&ctx.session_id);
                return ToolResult::error(format!("Invalid input: {e}"))
                    .with_metadata(todo_details(&todos, Some(&e.to_string())));
            }
        };

        let mut todos = input.todos;
        normalize_todos(&mut todos);
        let current = ctx.tool_runtime.get_todos(&ctx.session_id);
        if let Err(error) = validate_todos(&todos) {
            return ToolResult::error(error.clone())
                .with_metadata(todo_details(&current, Some(&error)));
        }

        ctx.tool_runtime.set_todos(&ctx.session_id, todos.clone());

        let summary: Vec<String> = todos
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let icon = match t.status {
                    TodoStatus::Completed => "[x]",
                    TodoStatus::InProgress => "[>]",
                    TodoStatus::Pending => "[ ]",
                    TodoStatus::Cancelled => "[-]",
                };
                format!("{}. {} {}", i + 1, icon, t.content)
            })
            .collect();

        ToolResult::success(format!(
            "Todos updated ({} items):\n{}",
            todos.len(),
            summary.join("\n")
        ))
        .with_metadata(todo_details(&todos, None))
    }
}

fn normalize_todos(todos: &mut [TodoItem]) {
    for todo in todos {
        todo.content = todo.content.trim().to_string();
        todo.active_form = todo.active_form.trim().to_string();
    }
}

fn validate_todos(todos: &[TodoItem]) -> std::result::Result<(), String> {
    for todo in todos {
        if todo.content.is_empty() {
            return Err("TodoWrite items require non-empty content".to_string());
        }
        if todo.active_form.is_empty() {
            return Err("TodoWrite items require non-empty activeForm".to_string());
        }
    }

    Ok(())
}

fn todo_details(todos: &[TodoItem], error: Option<&str>) -> Value {
    let completed = todos
        .iter()
        .filter(|todo| todo.status == TodoStatus::Completed)
        .count();
    let cancelled = todos
        .iter()
        .filter(|todo| todo.status == TodoStatus::Cancelled)
        .count();
    let mut details = serde_json::json!({
        "tool": crate::tool_names::TODO_WRITE,
        "todos": todos,
        "completed": completed,
        "cancelled": cancelled,
        "total": todos.len(),
    });
    if let Some(error) = error {
        details["error"] = Value::String(error.to_string());
    }
    details
}

fn todos_from_details(details: &Value) -> Option<Vec<TodoItem>> {
    serde_json::from_value(details.get("todos")?.clone()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei_types::{ContentBlock, ToolResultContent};

    fn test_ctx() -> ToolContext {
        crate::test_support::tool_context_with_session(std::env::temp_dir(), "todo-test")
    }

    #[test]
    fn todo_write_needs_no_user_permission() {
        let tool = TodoWriteTool;

        assert_eq!(tool.permission_level(), PermissionLevel::None);
    }

    #[tokio::test]
    async fn test_todo_create_and_read() {
        let ctx = test_ctx();
        clear_todos(&ctx.tool_runtime, "todo-test");
        let tool = TodoWriteTool;
        let result = tool
            .execute(
                serde_json::json!({
                    "todos": [
                        {"content": "Build feature", "status": "in_progress", "activeForm": "Building feature"},
                        {"content": "Write tests", "status": "pending", "activeForm": "Writing tests"}
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(!result.is_error);
        assert!(result.content.contains("2 items"));
        let metadata = result
            .metadata
            .expect("todo result should include metadata");
        assert_eq!(metadata["tool"], crate::tool_names::TODO_WRITE);
        assert_eq!(metadata["completed"], 0);
        assert_eq!(metadata["total"], 2);
        assert_eq!(
            metadata["todos"][0]["activeForm"],
            serde_json::json!("Building feature")
        );

        let todos = get_todos(&ctx.tool_runtime, "todo-test");
        assert_eq!(todos.len(), 2);
        assert_eq!(todos[0].status, TodoStatus::InProgress);
        assert_eq!(todos[1].status, TodoStatus::Pending);
    }

    #[tokio::test]
    async fn test_todo_update() {
        let tool = TodoWriteTool;
        let ctx = ToolContext {
            session_id: "todo-test2".into(),
            ..test_ctx()
        };
        clear_todos(&ctx.tool_runtime, "todo-test2");

        // Create
        tool.execute(
            serde_json::json!({
                "todos": [{"content": "Task A", "status": "in_progress", "activeForm": "Doing A"}]
            }),
            &ctx,
        )
        .await;

        // Update to completed
        tool.execute(
            serde_json::json!({
                "todos": [{"content": "Task A", "status": "completed", "activeForm": "Doing A"}]
            }),
            &ctx,
        )
        .await;

        let todos = get_todos(&ctx.tool_runtime, "todo-test2");
        assert_eq!(todos[0].status, TodoStatus::Completed);
    }

    #[tokio::test]
    async fn accepts_pending_todos_without_active_item() {
        let tool = TodoWriteTool;
        let ctx = ToolContext {
            session_id: "todo-test-no-active".into(),
            ..test_ctx()
        };
        clear_todos(&ctx.tool_runtime, "todo-test-no-active");

        let result = tool
            .execute(
                serde_json::json!({
                    "todos": [
                        {"content": "Inspect code", "status": "pending", "activeForm": "Inspecting code"},
                        {"content": "Run tests", "status": "pending", "activeForm": "Running tests"}
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        let todos = get_todos(&ctx.tool_runtime, "todo-test-no-active");
        assert_eq!(todos.len(), 2);
        assert_eq!(todos[0].status, TodoStatus::Pending);
    }

    #[tokio::test]
    async fn accepts_multiple_active_todos_as_bookkeeping() {
        let tool = TodoWriteTool;
        let ctx = ToolContext {
            session_id: "todo-test-many-active".into(),
            ..test_ctx()
        };
        clear_todos(&ctx.tool_runtime, "todo-test-many-active");

        let result = tool
            .execute(
                serde_json::json!({
                    "todos": [
                        {"content": "Inspect code", "status": "in_progress", "activeForm": "Inspecting code"},
                        {"content": "Run tests", "status": "in_progress", "activeForm": "Running tests"}
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        let todos = get_todos(&ctx.tool_runtime, "todo-test-many-active");
        assert_eq!(todos.len(), 2);
        assert!(
            todos
                .iter()
                .all(|todo| todo.status == TodoStatus::InProgress)
        );
    }

    #[tokio::test]
    async fn accepts_all_completed_or_empty_todos() {
        let tool = TodoWriteTool;
        let ctx = ToolContext {
            session_id: "todo-test-complete".into(),
            ..test_ctx()
        };
        clear_todos(&ctx.tool_runtime, "todo-test-complete");

        let completed = tool
            .execute(
                serde_json::json!({
                    "todos": [
                        {"content": "Inspect code", "status": "completed", "activeForm": "Inspecting code"},
                        {"content": "Run tests", "status": "completed", "activeForm": "Running tests"}
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(!completed.is_error);
        assert_eq!(get_todos(&ctx.tool_runtime, "todo-test-complete").len(), 2);

        let empty = tool.execute(serde_json::json!({ "todos": [] }), &ctx).await;
        assert!(!empty.is_error);
        assert!(get_todos(&ctx.tool_runtime, "todo-test-complete").is_empty());
    }

    #[tokio::test]
    async fn accepts_cancelled_as_terminal_todo() {
        let tool = TodoWriteTool;
        let ctx = ToolContext {
            session_id: "todo-test-cancelled".into(),
            ..test_ctx()
        };
        clear_todos(&ctx.tool_runtime, "todo-test-cancelled");

        let result = tool
            .execute(
                serde_json::json!({
                    "todos": [
                        {"content": "Inspect code", "status": "cancelled", "activeForm": "Inspecting code"},
                        {"content": "Run tests", "status": "completed", "activeForm": "Running tests"}
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        let metadata = result
            .metadata
            .expect("todo result should include metadata");
        assert_eq!(metadata["completed"], 1);
        assert_eq!(metadata["cancelled"], 1);
        let todos = get_todos(&ctx.tool_runtime, "todo-test-cancelled");
        assert_eq!(todos[0].status, TodoStatus::Cancelled);
    }

    #[tokio::test]
    async fn accepts_replacing_unfinished_todos_when_scope_changes() {
        let tool = TodoWriteTool;
        let ctx = ToolContext {
            session_id: "todo-test-continuity".into(),
            ..test_ctx()
        };
        clear_todos(&ctx.tool_runtime, "todo-test-continuity");

        let initial = tool
            .execute(
                serde_json::json!({
                    "todos": [
                        {"content": "Explore codebase", "status": "in_progress", "activeForm": "Exploring codebase"},
                        {"content": "Draft plan", "status": "pending", "activeForm": "Drafting plan"}
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(!initial.is_error);

        let updated = tool
            .execute(
                serde_json::json!({
                    "todos": [
                        {"content": "Draft plan", "status": "in_progress", "activeForm": "Drafting plan"}
                    ]
                }),
                &ctx,
            )
            .await;

        assert!(!updated.is_error);
        let todos = get_todos(&ctx.tool_runtime, "todo-test-continuity");
        assert_eq!(todos.len(), 1);
        assert_eq!(todos[0].content, "Draft plan");
    }

    #[test]
    fn latest_todos_from_messages_uses_tool_result_details() {
        let messages = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "todo-1".to_string(),
                name: crate::tool_names::TODO_WRITE.to_string(),
                arguments: serde_json::json!({
                    "todos": [
                        {"content": "Old", "status": "pending", "activeForm": "Doing old"}
                    ]
                }),
                provider_data: Value::Null,
            }]),
            Message::tool_result_with_details(
                "todo-1",
                crate::tool_names::TODO_WRITE,
                ToolResultContent::Text("ok".to_string()),
                false,
                serde_json::json!({
                    "tool": crate::tool_names::TODO_WRITE,
                    "todos": [
                        {"content": "New", "status": "completed", "activeForm": "Doing new"}
                    ],
                    "completed": 1,
                    "total": 1
                }),
            ),
        ];

        let todos = latest_todos_from_messages(&messages);

        assert_eq!(todos.len(), 1);
        assert_eq!(todos[0].content, "New");
        assert_eq!(todos[0].status, TodoStatus::Completed);
    }

    #[test]
    fn latest_todos_from_messages_requires_tool_result_details() {
        let messages = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "todo-1".to_string(),
                name: crate::tool_names::TODO_WRITE.to_string(),
                arguments: serde_json::json!({
                    "todos": [
                        {"content": "Map repository", "status": "completed", "activeForm": "Mapping repository"}
                    ]
                }),
                provider_data: Value::Null,
            }]),
            Message::tool_result(
                "todo-1",
                crate::tool_names::TODO_WRITE,
                "Todos updated",
                false,
            ),
        ];

        let todos = latest_todos_from_messages(&messages);

        assert!(todos.is_empty());
    }
}
