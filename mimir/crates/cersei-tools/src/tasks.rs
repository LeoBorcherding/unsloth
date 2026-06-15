//! Task system: create, track, update, and manage background tasks.
//!
//! Tasks represent long-running sub-agent work that runs asynchronously.
//! The coordinator can create tasks, check their status, and retrieve output.

use crate::{PermissionLevel, Tool, ToolCategory, ToolContext, ToolResult};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::{Display, Formatter};
use std::sync::Arc;

// ─── Task registry ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct TaskId(String);

impl TaskId {
    /// Creates a new full UUID task identifier.
    #[must_use]
    pub fn new() -> Self {
        Self(uuid::Uuid::new_v4().to_string())
    }

    /// Parses a task identifier from a string.
    ///
    /// # Errors
    ///
    /// Returns an error when `id` is not a UUID.
    pub fn parse(id: impl Into<String>) -> std::result::Result<Self, uuid::Error> {
        let id = id.into();
        uuid::Uuid::parse_str(&id)?;
        Ok(Self(id))
    }

    /// Returns the string form of the identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for TaskId {
    fn default() -> Self {
        Self::new()
    }
}

impl Display for TaskId {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for TaskId {
    type Error = uuid::Error;

    fn try_from(value: String) -> std::result::Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl From<TaskId> for String {
    fn from(value: TaskId) -> Self {
        value.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEntry {
    pub id: TaskId,
    pub description: String,
    pub status: TaskStatus,
    pub output: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub session_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Pending,
    Running,
    Completed,
    Failed,
    Stopped,
}

#[derive(Clone, Default)]
pub struct TaskStore {
    tasks: Arc<dashmap::DashMap<TaskId, TaskEntry>>,
}

impl TaskStore {
    /// Creates an empty task store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a task for `session_id`.
    #[must_use]
    pub fn create(&self, session_id: &str, description: String) -> TaskEntry {
        let id = TaskId::new();
        let now = chrono::Utc::now().to_rfc3339();
        let task = TaskEntry {
            id: id.clone(),
            description,
            status: TaskStatus::Pending,
            output: None,
            created_at: now.clone(),
            updated_at: now,
            session_id: session_id.to_string(),
        };
        self.tasks.insert(id, task.clone());
        task
    }

    /// Gets a task visible to `session_id`.
    #[must_use]
    pub fn get(&self, session_id: &str, id: &TaskId) -> Option<TaskEntry> {
        self.tasks
            .get(id)
            .filter(|task| task.session_id == session_id)
            .map(|task| task.clone())
    }

    /// Lists tasks visible to `session_id`.
    #[must_use]
    pub fn list(&self, session_id: &str) -> Vec<TaskEntry> {
        self.tasks
            .iter()
            .filter(|entry| entry.session_id == session_id)
            .map(|entry| entry.value().clone())
            .collect()
    }

    /// Updates a task visible to `session_id`.
    #[must_use]
    pub fn update(
        &self,
        session_id: &str,
        id: &TaskId,
        status: Option<TaskStatus>,
        output: Option<String>,
    ) -> Option<TaskEntry> {
        let mut entry = self.tasks.get_mut(id)?;
        if entry.session_id != session_id {
            return None;
        }
        if let Some(status) = status {
            entry.status = status;
        }
        if let Some(output) = output {
            entry.output = Some(output);
        }
        entry.updated_at = chrono::Utc::now().to_rfc3339();
        Some(entry.clone())
    }

    /// Stops a task visible to `session_id`.
    #[must_use]
    pub fn stop(&self, session_id: &str, id: &TaskId) -> Option<TaskEntry> {
        self.update(session_id, id, Some(TaskStatus::Stopped), None)
    }

    /// Clears all tasks in this store.
    pub fn clear(&self) {
        self.tasks.clear();
    }
}

#[must_use]
pub fn get_task(store: &TaskStore, session_id: &str, id: &TaskId) -> Option<TaskEntry> {
    store.get(session_id, id)
}

#[must_use]
pub fn list_tasks(store: &TaskStore, session_id: &str) -> Vec<TaskEntry> {
    store.list(session_id)
}

// ─── TaskCreate ──────────────────────────────────────────────────────────────

pub struct TaskCreateTool;

#[async_trait]
impl Tool for TaskCreateTool {
    fn name(&self) -> &str {
        crate::tool_names::TASK_CREATE
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Create a new task for tracking sub-agent work."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Orchestration
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "description": { "type": "string", "description": "What this task does" },
                "prompt": { "type": "string", "description": "The prompt for the sub-agent (optional)" }
            },
            "required": ["description"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            description: String,
            #[expect(
                dead_code,
                reason = "Prompt is accepted for forward-compatible task runners"
            )]
            prompt: Option<String>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let task = ctx
            .task_store
            .create(&ctx.session_id, input.description.clone());
        ToolResult::success(format!("Task '{}' created: {}", task.id, input.description))
    }
}

// ─── TaskGet ─────────────────────────────────────────────────────────────────

pub struct TaskGetTool;

#[async_trait]
impl Tool for TaskGetTool {
    fn name(&self) -> &str {
        crate::tool_names::TASK_GET
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Get the status and output of a task by ID."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Orchestration
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": { "type": "string", "description": "Task ID" }
            },
            "required": ["id"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            id: TaskId,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        match ctx.task_store.get(&ctx.session_id, &input.id) {
            Some(task) => {
                let output = task.output.as_deref().unwrap_or("(no output yet)");
                ToolResult::success(format!(
                    "Task [{}] {:?}\n  {}\n  Output: {output}",
                    task.id, task.status, task.description
                ))
            }
            None => ToolResult::error(format!("Task '{}' not found", input.id)),
        }
    }
}

// ─── TaskUpdate ──────────────────────────────────────────────────────────────

pub struct TaskUpdateTool;

#[async_trait]
impl Tool for TaskUpdateTool {
    fn name(&self) -> &str {
        crate::tool_names::TASK_UPDATE
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Update a task's status and/or output."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Orchestration
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": { "type": "string", "description": "Task ID" },
                "status": { "type": "string", "enum": ["pending", "running", "completed", "failed", "stopped"] },
                "output": { "type": "string", "description": "Task output/result text" }
            },
            "required": ["id"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            id: TaskId,
            status: Option<TaskStatus>,
            output: Option<String>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        match ctx
            .task_store
            .update(&ctx.session_id, &input.id, input.status, input.output)
        {
            Some(_entry) => ToolResult::success(format!("Task '{}' updated", input.id)),
            None => ToolResult::error(format!("Task '{}' not found", input.id)),
        }
    }
}

// ─── TaskList ────────────────────────────────────────────────────────────────

pub struct TaskListTool;

#[async_trait]
impl Tool for TaskListTool {
    fn name(&self) -> &str {
        crate::tool_names::TASK_LIST
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "List all tasks with their status."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Orchestration
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({"type": "object", "properties": {}, "required": []})
    }

    async fn execute(&self, _input: Value, ctx: &ToolContext) -> ToolResult {
        let tasks = ctx.task_store.list(&ctx.session_id);
        if tasks.is_empty() {
            return ToolResult::success("No tasks.");
        }
        let lines: Vec<String> = tasks
            .iter()
            .map(|t| {
                let status = format!("{:?}", t.status);
                format!("- [{}] {} — {}", t.id, status, t.description)
            })
            .collect();
        ToolResult::success(lines.join("\n"))
    }
}

// ─── TaskStop ────────────────────────────────────────────────────────────────

pub struct TaskStopTool;

#[async_trait]
impl Tool for TaskStopTool {
    fn name(&self) -> &str {
        crate::tool_names::TASK_STOP
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Stop/cancel a running task."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::Execute
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Orchestration
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": { "type": "string", "description": "Task ID to stop" }
            },
            "required": ["id"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            id: TaskId,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        match ctx.task_store.stop(&ctx.session_id, &input.id) {
            Some(_entry) => ToolResult::success(format!("Task '{}' stopped", input.id)),
            None => ToolResult::error(format!("Task '{}' not found", input.id)),
        }
    }
}

// ─── TaskOutput ──────────────────────────────────────────────────────────────

pub struct TaskOutputTool;

#[async_trait]
impl Tool for TaskOutputTool {
    fn name(&self) -> &str {
        crate::tool_names::TASK_OUTPUT
    }

    fn display_kind(&self) -> crate::ToolDisplayKind {
        crate::ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Get the full output of a completed task."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Orchestration
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "id": { "type": "string", "description": "Task ID" }
            },
            "required": ["id"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            id: TaskId,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        match ctx.task_store.get(&ctx.session_id, &input.id) {
            Some(task) => match &task.output {
                Some(output) => ToolResult::success(output.clone()),
                None => ToolResult::success("(no output yet)"),
            },
            None => ToolResult::error(format!("Task '{}' not found", input.id)),
        }
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx() -> ToolContext {
        crate::test_support::tool_context_with_session(std::env::temp_dir(), "task-test")
    }

    #[tokio::test]
    async fn test_task_full_lifecycle() {
        let ctx = ToolContext {
            session_id: format!("task-lifecycle-{}", uuid::Uuid::new_v4()),
            permission_scope_id: "scope-task-lifecycle".into(),
            ..test_ctx()
        };

        // Create
        let create = TaskCreateTool;
        let r = create
            .execute(serde_json::json!({"description": "Run tests"}), &ctx)
            .await;
        assert!(!r.is_error);
        // Extract ID from "Task 'XXXXXXXX' created: ..."
        let id = r.content.split('\'').nth(1).unwrap().to_string();
        let task_id = TaskId::parse(id.clone()).unwrap();
        assert_eq!(
            task_id.as_str().len(),
            uuid::Uuid::new_v4().to_string().len()
        );

        // List
        let list = TaskListTool;
        let r = list.execute(serde_json::json!({}), &ctx).await;
        assert!(r.content.contains("Run tests"));

        // Update to running
        let update = TaskUpdateTool;
        update
            .execute(serde_json::json!({"id": &id, "status": "running"}), &ctx)
            .await;
        assert_eq!(
            get_task(&ctx.task_store, &ctx.session_id, &task_id)
                .unwrap()
                .status,
            TaskStatus::Running
        );

        // Update with output
        update
            .execute(
                serde_json::json!({
                    "id": &id,
                    "status": "completed",
                    "output": "All 42 tests passed"
                }),
                &ctx,
            )
            .await;
        let task = get_task(&ctx.task_store, &ctx.session_id, &task_id).unwrap();
        assert_eq!(task.status, TaskStatus::Completed);
        assert_eq!(task.output.as_deref(), Some("All 42 tests passed"));

        // Get output
        let output = TaskOutputTool;
        let r = output.execute(serde_json::json!({"id": &id}), &ctx).await;
        assert!(r.content.contains("42 tests passed"));

        // Get status
        let get = TaskGetTool;
        let r = get.execute(serde_json::json!({"id": &id}), &ctx).await;
        assert!(r.content.contains("Completed"));
    }

    #[tokio::test]
    async fn test_task_stop() {
        let ctx = ToolContext {
            session_id: format!("stop-{}", uuid::Uuid::new_v4()),
            permission_scope_id: "scope-stop".into(),
            ..test_ctx()
        };

        let create = TaskCreateTool;
        let r = create
            .execute(serde_json::json!({"description": "Long task"}), &ctx)
            .await;
        let id = r.content.split('\'').nth(1).unwrap().to_string();
        let task_id = TaskId::parse(id.clone()).unwrap();

        let stop = TaskStopTool;
        stop.execute(serde_json::json!({"id": &id}), &ctx).await;
        assert_eq!(
            get_task(&ctx.task_store, &ctx.session_id, &task_id)
                .unwrap()
                .status,
            TaskStatus::Stopped
        );
    }

    #[tokio::test]
    async fn task_store_is_session_isolated() {
        let ctx_a = ToolContext {
            session_id: "session-a".into(),
            permission_scope_id: "scope".into(),
            ..test_ctx()
        };
        let ctx_b = ToolContext {
            session_id: "session-b".into(),
            permission_scope_id: "scope".into(),
            task_store: ctx_a.task_store.clone(),
            ..test_ctx()
        };

        let create = TaskCreateTool;
        let r = create
            .execute(serde_json::json!({"description": "private"}), &ctx_a)
            .await;
        let id = r.content.split('\'').nth(1).unwrap().to_string();

        let get = TaskGetTool;
        let r = get.execute(serde_json::json!({"id": &id}), &ctx_b).await;
        assert!(r.is_error);
        assert!(ctx_b.task_store.list(&ctx_b.session_id).is_empty());
    }
}
