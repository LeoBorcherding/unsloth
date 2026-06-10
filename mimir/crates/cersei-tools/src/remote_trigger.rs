//! RemoteTrigger tool: fire cross-session events.

use super::*;
use serde::Deserialize;

#[derive(Debug, Clone, serde::Serialize)]
pub struct TriggerEvent {
    pub source_session: String,
    pub target_session: String,
    pub event_type: String,
    pub payload: serde_json::Value,
    pub timestamp: String,
}

/// Drain pending trigger events for a session.
pub fn drain_triggers(state: &ToolRuntimeState, session_id: &str) -> Vec<TriggerEvent> {
    state.drain_triggers(session_id)
}

pub struct RemoteTriggerTool;

#[async_trait]
impl Tool for RemoteTriggerTool {
    fn name(&self) -> &str {
        crate::tool_names::REMOTE_TRIGGER
    }
    fn description(&self) -> &str {
        "Send an event to another session or agent."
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
                "target_session": { "type": "string", "description": "Target session ID" },
                "event_type": { "type": "string", "description": "Event type identifier" },
                "payload": { "description": "Event payload (any JSON)" }
            },
            "required": ["target_session", "event_type"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            target_session: String,
            event_type: String,
            payload: Option<Value>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        let event = TriggerEvent {
            source_session: ctx.session_id.clone(),
            target_session: input.target_session.clone(),
            event_type: input.event_type.clone(),
            payload: input.payload.unwrap_or(Value::Null),
            timestamp: chrono::Utc::now().to_rfc3339(),
        };

        ctx.tool_runtime.push_trigger(&input.target_session, event);

        ToolResult::success(format!(
            "Trigger '{}' sent to session '{}'",
            input.event_type, input.target_session
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permissions::AllowAll;
    use std::sync::Arc;

    fn test_ctx() -> ToolContext {
        ToolContext {
            working_dir: std::env::temp_dir(),
            session_id: "sender".into(),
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
    async fn test_trigger_send_receive() {
        let tool = RemoteTriggerTool;
        let ctx = test_ctx();
        let result = tool
            .execute(
                serde_json::json!({
                    "target_session": "receiver",
                    "event_type": "tests_complete",
                    "payload": {"passed": 42}
                }),
                &ctx,
            )
            .await;

        assert!(!result.is_error);
        assert!(result.content.contains("sent"));

        let events = drain_triggers(&ctx.tool_runtime, "receiver");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_type, "tests_complete");
        assert_eq!(events[0].source_session, "sender");
    }
}
