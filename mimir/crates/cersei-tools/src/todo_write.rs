//! TodoWrite tool: structured task list management.

use super::*;
use cersei_types::Message;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    pub content: String,
    pub status: TodoStatus,
    #[serde(rename = "activeForm")]
    pub active_form: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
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
    fn description(&self) -> &str {
        "Create and manage a structured task list. Tracks progress with pending/in_progress/completed states."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "description": "The complete updated todo list",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": { "type": "string", "description": "Task description (imperative form)" },
                            "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] },
                            "activeForm": { "type": "string", "description": "Present continuous form (e.g., 'Running tests')" }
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

        ctx.tool_runtime
            .set_todos(&ctx.session_id, input.todos.clone());

        let summary: Vec<String> = input
            .todos
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let icon = match t.status {
                    TodoStatus::Completed => "[x]",
                    TodoStatus::InProgress => "[>]",
                    TodoStatus::Pending => "[ ]",
                };
                format!("{}. {} {}", i + 1, icon, t.content)
            })
            .collect();

        ToolResult::success(format!(
            "Todos updated ({} items):\n{}",
            input.todos.len(),
            summary.join("\n")
        ))
        .with_metadata(todo_details(&input.todos, None))
    }
}

fn todo_details(todos: &[TodoItem], error: Option<&str>) -> Value {
    let completed = todos
        .iter()
        .filter(|todo| todo.status == TodoStatus::Completed)
        .count();
    let mut details = serde_json::json!({
        "tool": crate::tool_names::TODO_WRITE,
        "todos": todos,
        "completed": completed,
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
    use crate::permissions::AllowAll;
    use cersei_types::{ContentBlock, ToolResultContent};

    fn test_ctx() -> ToolContext {
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "todo-test".into(),
            permission_scope_id: "test-scope".into(),
            permission_grants: crate::permissions::PermissionGrantStore::new(),
            task_store: crate::tasks::TaskStore::new(),
            tool_runtime: crate::ToolRuntimeState::new(),
            permissions: Arc::new(AllowAll),
            cost_tracker: Arc::new(CostTracker::new()),
            mcp_manager: None,
            extensions: Extensions::default(),
        }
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
                "todos": [{"content": "Task A", "status": "pending", "activeForm": "Doing A"}]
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
