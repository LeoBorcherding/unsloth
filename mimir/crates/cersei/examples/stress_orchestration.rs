//! # Phase 3 Stress Test — Sub-Agent Orchestration
//!
//! Tests coordinator mode, task system,
//! and message passing between agents.
//!
//! ```bash
//! cargo run --example phase3_stress_test --release
//! ```

#![allow(
    clippy::too_many_lines,
    clippy::unnecessary_literal_bound,
    clippy::wildcard_imports
)]

use cersei::prelude::*;
use cersei::provider::{CompletionStream, ProviderCapabilities};
use cersei::tools::Extensions;
use cersei::tools::permissions::PermissionGrantStore;
use std::sync::Arc;
use tokio::sync::mpsc;

// ── Echo provider for testing ────────────────────────────────────────────────

struct EchoProvider;

#[async_trait]
impl Provider for EchoProvider {
    fn name(&self) -> &str {
        "echo"
    }
    fn context_window(&self, _: &str) -> u64 {
        4096
    }
    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: false,
            ..Default::default()
        }
    }
    async fn complete(
        &self,
        req: cersei::provider::CompletionRequest,
    ) -> cersei_types::Result<CompletionStream> {
        let prompt = req
            .messages
            .last()
            .and_then(|m| m.get_text())
            .unwrap_or("")
            .to_string();
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let _ = tx
                .send(StreamEvent::MessageStart {
                    id: "1".into(),
                    model: "echo".into(),
                })
                .await;
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index: 0,
                    block_type: "text".into(),
                    id: None,
                    name: None,
                    provider_data: serde_json::Value::Null,
                })
                .await;
            let _ = tx
                .send(StreamEvent::TextDelta {
                    index: 0,
                    text: format!("[Echo] {}", &prompt[..prompt.len().min(100)]),
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
            let _ = tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    usage: Some(Usage {
                        input_tokens: 10,
                        output_tokens: 5,
                        ..Default::default()
                    }),
                })
                .await;
            let _ = tx.send(StreamEvent::MessageStop).await;
        });
        Ok(CompletionStream::new(rx))
    }
}

fn main() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async { run().await });
}

async fn run() {
    let mut passed = 0u32;
    let mut failed = 0u32;

    macro_rules! check {
        ($name:expr, $cond:expr) => {
            if $cond {
                passed += 1;
                println!("  \x1b[32m✓\x1b[0m {}", $name);
            } else {
                failed += 1;
                println!("  \x1b[31m✗\x1b[0m {}", $name);
            }
        };
    }

    println!("\n╔══════════════════════════════════════════════════╗");
    println!("║  Phase 3 — Sub-Agent Orchestration Stress Test   ║");
    println!("╚══════════════════════════════════════════════════╝\n");

    let ctx = ToolContext {
        working_dir: std::env::temp_dir(),
        session_id: "phase3".into(),
        permission_scope_id: "example-scope".into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        permission_grants: PermissionGrantStore::new(),
        task_store: TaskStore::new(),
        tool_runtime: cersei_tools::ToolRuntimeState::new(),
        permissions: Arc::new(AllowAll),
        mcp_manager: None,
        extensions: Extensions::default(),
    };

    // ── 2. Coordinator Mode ──────────────────────────────────────────────
    println!("  2. Coordinator Mode");
    println!("  ───────────────────");
    {
        use cersei_agent::coordinator::*;

        // Tool filtering
        let all_tools = cersei::tools::all();
        let all_count = all_tools.len();

        let worker_tools = filter_tools_for_mode(cersei::tools::all(), AgentMode::Worker);
        let coord_tools = filter_tools_for_mode(cersei::tools::all(), AgentMode::Coordinator);

        check!("Workers have fewer tools", worker_tools.len() < all_count);
        check!(
            "Coordinator keeps all tools",
            coord_tools.len() == all_count
        );

        // Workers can't use send_message
        let has_send = worker_tools
            .iter()
            .any(|t| t.name() == cersei::tools::tool_names::SEND_MESSAGE);
        check!("Workers can't send_message", !has_send);

        // Workers can't use stop_task
        let has_stop = worker_tools
            .iter()
            .any(|t| t.name() == cersei::tools::tool_names::TASK_STOP);
        check!("Workers can't stop_task", !has_stop);

        // Workers still have core tools
        let has_bash = worker_tools
            .iter()
            .any(|t| t.name() == cersei::tools::tool_names::BASH);
        let has_read = worker_tools
            .iter()
            .any(|t| t.name() == cersei::tools::tool_names::READ);
        check!("Workers have bash", has_bash);
        check!("Workers have read_file", has_read);

        // Coordinator prompt
        let prompt = coordinator_system_prompt();
        check!(
            "Coordinator prompt mentions orchestrator",
            prompt.contains("orchestrator")
        );

        // Context listing
        let ctx_text = coordinator_context(&all_tools);
        check!(
            "Context lists available tools",
            ctx_text.contains(cersei::tools::tool_names::READ)
                && ctx_text.contains(cersei::tools::tool_names::BASH)
        );
        println!();
    }

    // ── 3. Task System ───────────────────────────────────────────────────
    println!("  3. Task System (6 tools)");
    println!("  ────────────────────────");
    {
        ctx.task_store.clear();

        // Create
        let create = cersei_tools::tasks::TaskCreateTool;
        let r = create
            .execute(serde_json::json!({"description": "Deploy staging"}), &ctx)
            .await;
        check!("TaskCreate succeeds", !r.is_error);
        let id = r.content.split('\'').nth(1).unwrap().to_string();

        // List
        let list = cersei_tools::tasks::TaskListTool;
        let r = list.execute(serde_json::json!({}), &ctx).await;
        check!("TaskList shows task", r.content.contains("Deploy staging"));

        // Update to running
        let update = cersei_tools::tasks::TaskUpdateTool;
        update
            .execute(serde_json::json!({"id": &id, "status": "running"}), &ctx)
            .await;
        let task_id = TaskId::parse(id.clone()).unwrap();
        let task = ctx.task_store.get(&ctx.session_id, &task_id).unwrap();
        check!(
            "TaskUpdate sets running",
            task.status == cersei_tools::tasks::TaskStatus::Running
        );

        // Complete with output
        update
            .execute(
                serde_json::json!({
                    "id": &id, "status": "completed", "output": "Deployed to staging-v42"
                }),
                &ctx,
            )
            .await;
        let task = ctx.task_store.get(&ctx.session_id, &task_id).unwrap();
        check!(
            "Task completed with output",
            task.status == cersei_tools::tasks::TaskStatus::Completed
        );

        // Get output
        let output = cersei_tools::tasks::TaskOutputTool;
        let r = output.execute(serde_json::json!({"id": &id}), &ctx).await;
        check!(
            "TaskOutput returns result",
            r.content.contains("staging-v42")
        );

        // Get status
        let get = cersei_tools::tasks::TaskGetTool;
        let r = get.execute(serde_json::json!({"id": &id}), &ctx).await;
        check!("TaskGet shows completed", r.content.contains("Completed"));

        // Create second task and stop it
        create
            .execute(serde_json::json!({"description": "Run migrations"}), &ctx)
            .await;
        let tasks = ctx.task_store.list(&ctx.session_id);
        let second_id = tasks
            .iter()
            .find(|t| t.description == "Run migrations")
            .unwrap()
            .id
            .clone();
        let stop = cersei_tools::tasks::TaskStopTool;
        stop.execute(serde_json::json!({"id": &second_id}), &ctx)
            .await;
        let task = ctx.task_store.get(&ctx.session_id, &second_id).unwrap();
        check!(
            "TaskStop stops task",
            task.status == cersei_tools::tasks::TaskStatus::Stopped
        );
        println!();
    }

    // ── 4. Message Passing ───────────────────────────────────────────────
    println!("  4. Inter-Agent Message Passing");
    println!("  ──────────────────────────────");
    {
        let send = cersei_tools::send_message::SendMessageTool;

        // Agent A sends to Agent B
        let ctx_a = ToolContext {
            session_id: "agent-alpha".into(),
            ..ctx.clone()
        };
        send.execute(
            serde_json::json!({"to": "agent-beta", "content": "Found 3 bugs"}),
            &ctx_a,
        )
        .await;
        send.execute(
            serde_json::json!({"to": "agent-beta", "content": "All fixed now"}),
            &ctx_a,
        )
        .await;

        // Agent B receives
        let msgs = cersei_tools::send_message::peek_inbox(&ctx.tool_runtime, "agent-beta");
        check!("2 messages queued", msgs.len() == 2);
        check!(
            "Messages from alpha",
            msgs.iter().all(|m| m.from == "agent-alpha")
        );

        // Drain
        let drained = cersei_tools::send_message::drain_inbox(&ctx.tool_runtime, "agent-beta");
        check!("Drain returns all messages", drained.len() == 2);
        check!(
            "Inbox empty after drain",
            cersei_tools::send_message::peek_inbox(&ctx.tool_runtime, "agent-beta").is_empty()
        );

        // Cross-session triggers
        let trigger = cersei_tools::remote_trigger::RemoteTriggerTool;
        trigger
            .execute(
                serde_json::json!({
                    "target_session": "deploy-agent",
                    "event_type": "tests_passed",
                    "payload": {"suite": "integration", "passed": 99}
                }),
                &ctx_a,
            )
            .await;
        let events =
            cersei_tools::remote_trigger::drain_triggers(&ctx.tool_runtime, "deploy-agent");
        check!("Trigger delivered", events.len() == 1);
        check!("Trigger has payload", events[0].payload["passed"] == 99);
        println!();
    }

    // ── Summary ──────────────────────────────────────────────────────────
    println!("╔══════════════════════════════════════════════════╗");
    if failed == 0 {
        println!("║  \x1b[32mALL {passed} CHECKS PASSED\x1b[0m                              ║");
    } else {
        println!(
            "║  \x1b[31m{passed} PASSED, {failed} FAILED\x1b[0m                               ║"
        );
    }
    println!("╚══════════════════════════════════════════════════╝\n");
    if failed > 0 {
        std::process::exit(1);
    }
}
