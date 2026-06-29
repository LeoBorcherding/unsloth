//! `send_message` tool: inter-agent message passing.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolCategory, ToolContext, ToolDisplayKind, ToolResult, ToolRuntimeState,
};

#[derive(Debug, Clone, serde::Serialize)]
pub struct InboxMessage {
    pub from: String,
    pub content: String,
    pub timestamp: String,
}

/// Drain all pending messages for a session.
#[must_use]
pub fn drain_inbox(state: &ToolRuntimeState, session_id: &str) -> Vec<InboxMessage> {
    state.drain_inbox(session_id)
}

/// Peek at pending messages without consuming them.
#[must_use]
pub fn peek_inbox(state: &ToolRuntimeState, session_id: &str) -> Vec<InboxMessage> {
    state.peek_inbox(session_id)
}

pub struct SendMessageTool;

#[async_trait]
impl Tool for SendMessageTool {
    fn name(&self) -> &str {
        crate::tool_names::SEND_MESSAGE
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Send a message to another agent or session by ID."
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
                "to": { "type": "string", "description": "Target session/agent ID" },
                "content": { "type": "string", "description": "Message content" }
            },
            "required": ["to", "content"]
        })
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        struct Input {
            to: String,
            content: String,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        let msg = InboxMessage {
            from: ctx.session_id.clone(),
            content: input.content.clone(),
            timestamp: chrono::Utc::now().to_rfc3339(),
        };

        ctx.tool_runtime.push_inbox(&input.to, msg);

        ToolResult::success(format!("Message sent to '{}'", input.to))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_send_and_receive() {
        let tool = SendMessageTool;
        let ctx = crate::test_support::tool_context_with_session(std::env::temp_dir(), "agent-a");
        tool.execute(
            serde_json::json!({"to": "agent-b", "content": "Hello B!"}),
            &ctx,
        )
        .await;

        let msgs = peek_inbox(&ctx.tool_runtime, "agent-b");
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].from, "agent-a");
        assert_eq!(msgs[0].content, "Hello B!");

        let drained = drain_inbox(&ctx.tool_runtime, "agent-b");
        assert_eq!(drained.len(), 1);
        assert!(peek_inbox(&ctx.tool_runtime, "agent-b").is_empty());
    }
}
