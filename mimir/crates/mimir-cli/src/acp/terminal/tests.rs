use super::*;
use agent_client_protocol::{
    Agent, Responder,
    schema::v1::{
        CreateTerminalResponse, ReleaseTerminalResponse, TerminalExitStatus, TerminalOutputResponse,
    },
};
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};
use tokio_util::sync::CancellationToken;

fn context(invocation_id: &str) -> ToolContext {
    ToolContext {
        working_dir: std::env::current_dir().unwrap(),
        session_id: "terminal-test".into(),
        cancel_token: CancellationToken::new(),
        tool_call_id: Some("reused-provider-id".into()),
        invocation_id: Some(invocation_id.into()),
        invocation_deadline: None,
        session_mode: mimir_types::SessionMode::Build,
        tool_runtime: mimir_tools::ToolRuntimeState::default(),
        extensions: mimir_tools::Extensions::default(),
    }
}

fn launch(program: &str) -> ShellProcessLaunch {
    ShellProcessLaunch {
        program: program.into(),
        args: Vec::new(),
        cwd: std::env::current_dir().unwrap(),
        env: Vec::new(),
        output_byte_limit: 1024,
    }
}

#[tokio::test]
async fn launch_handles_preserve_ownership_across_replacement_and_detach() {
    let released = Arc::new(Mutex::new(Vec::new()));
    let releases = released.clone();
    let client = Client
        .builder()
        .on_receive_request(
            async |request: CreateTerminalRequest,
                   responder: Responder<CreateTerminalResponse>,
                   _: ConnectionTo<Agent>| {
                responder.respond(CreateTerminalResponse::new(request.command))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: TerminalOutputRequest,
                   responder: Responder<TerminalOutputResponse>,
                   _: ConnectionTo<Agent>| {
                responder.respond(
                    TerminalOutputResponse::new(format!("{} output", request.terminal_id), false)
                        .exit_status(TerminalExitStatus::default().exit_code(0)),
                )
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: ReleaseTerminalRequest,
                        responder: Responder<ReleaseTerminalResponse>,
                        _: ConnectionTo<Agent>| {
                releases
                    .lock()
                    .unwrap()
                    .push(request.terminal_id.to_string());
                responder.respond(ReleaseTerminalResponse::new())
            },
            agent_client_protocol::on_receive_request!(),
        );
    let run = Agent
        .builder()
        .connect_with(client, async move |connection| {
            let terminal =
                AcpTerminalRuntime::new(connection.clone(), SessionId::new("terminal-test"));
            let old = terminal
                .start(launch("old"), &context("old"))
                .await
                .unwrap();
            let successor = terminal
                .start(launch("successor"), &context("successor"))
                .await
                .unwrap();
            assert_eq!(old.output().await.unwrap().output, "old output");
            assert_eq!(successor.output().await.unwrap().output, "successor output");
            assert_eq!(terminal.bindings().await.len(), 2);
            terminal.finish_tool("old").await;
            assert!(
                released.lock().unwrap().is_empty(),
                "publication must not infer retention ending"
            );
            let bindings = terminal.bindings().await;
            assert_eq!(bindings.len(), 1);
            assert_eq!(bindings[0].invocation_id, "successor");
            assert_eq!(bindings[0].terminal_id, "successor");

            // A replacement adapter and attachment closure do not redirect or retire old handles.
            let replacement = AcpTerminalRuntime::new(connection, SessionId::new("replacement"));
            let replacement_handle = replacement
                .start(launch("replacement"), &context("replacement"))
                .await
                .unwrap();
            assert_eq!(
                replacement_handle.output().await.unwrap().output,
                "replacement output"
            );
            assert!(
                terminal.shutdown().await.is_err(),
                "retained launches keep teardown retry ownership"
            );
            assert!(old.output().await.unwrap().output.is_empty());
            assert!(successor.output().await.unwrap().output.is_empty());
            old.retire();
            terminal.cleanup_retired().await.unwrap();
            assert_eq!(*released.lock().unwrap(), ["old"]);
            assert!(
                old.output().await.is_err(),
                "retired handles must not reach a successor"
            );
            terminal.finish_tool("old").await;
            assert!(successor.output().await.unwrap().output.is_empty());
            successor.retire();
            terminal.shutdown().await.unwrap();
            replacement_handle.retire();
            replacement.shutdown().await.unwrap();
            assert_eq!(
                *released.lock().unwrap(),
                ["old", "successor", "replacement"]
            );
            Ok(())
        });
    tokio::time::timeout(Duration::from_secs(10), run)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn retired_launch_waits_for_final_publication() {
    let released = Arc::new(Mutex::new(Vec::new()));
    let releases = released.clone();
    let client = Client
        .builder()
        .on_receive_request(
            async |request: CreateTerminalRequest,
                   responder: Responder<CreateTerminalResponse>,
                   _: ConnectionTo<Agent>| {
                responder.respond(CreateTerminalResponse::new(request.command))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |_: TerminalOutputRequest,
                   responder: Responder<TerminalOutputResponse>,
                   _: ConnectionTo<Agent>| {
                responder.respond(
                    TerminalOutputResponse::new("done", false)
                        .exit_status(TerminalExitStatus::default().exit_code(0)),
                )
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: ReleaseTerminalRequest,
                        responder: Responder<ReleaseTerminalResponse>,
                        _: ConnectionTo<Agent>| {
                releases
                    .lock()
                    .unwrap()
                    .push(request.terminal_id.to_string());
                responder.respond(ReleaseTerminalResponse::new())
            },
            agent_client_protocol::on_receive_request!(),
        );
    let run = Agent
        .builder()
        .connect_with(client, async move |connection| {
            let terminal = AcpTerminalRuntime::new(connection, SessionId::new("terminal-test"));
            let old = terminal
                .start(launch("old"), &context("old"))
                .await
                .unwrap();
            old.output().await.unwrap();
            old.retire();
            terminal.cleanup_retired().await.unwrap();
            assert!(released.lock().unwrap().is_empty());
            assert_eq!(
                terminal.bindings().await.len(),
                1,
                "retired launches must remain recoverable"
            );
            terminal.finish_tool("successor").await;
            assert!(released.lock().unwrap().is_empty());
            terminal.finish_tool("old").await;
            terminal.finish_tool("old").await;
            terminal.shutdown().await.unwrap();
            assert_eq!(*released.lock().unwrap(), ["old"]);
            Ok(())
        });
    tokio::time::timeout(Duration::from_secs(10), run)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn held_operation_drains_before_release_and_failed_release_is_retryable() {
    let entered = CancellationToken::new();
    let unblock = CancellationToken::new();
    let output_entered = entered.clone();
    let output_unblock = unblock.clone();
    let attempts = Arc::new(AtomicUsize::new(0));
    let release_attempts = attempts.clone();
    let client = Client
        .builder()
        .on_receive_request(
            async |request: CreateTerminalRequest,
                   responder: Responder<CreateTerminalResponse>,
                   _: ConnectionTo<Agent>| {
                responder.respond(CreateTerminalResponse::new(request.command))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: TerminalOutputRequest,
                        responder: Responder<TerminalOutputResponse>,
                        _: ConnectionTo<Agent>| {
                assert_eq!(request.terminal_id.to_string(), "old");
                output_entered.cancel();
                output_unblock.cancelled().await;
                responder.respond(
                    TerminalOutputResponse::new("old output", false)
                        .exit_status(TerminalExitStatus::default().exit_code(0)),
                )
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: ReleaseTerminalRequest,
                        responder: Responder<ReleaseTerminalResponse>,
                        _: ConnectionTo<Agent>| {
                assert_eq!(request.terminal_id.to_string(), "old");
                if release_attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                    responder.respond_with_result(Err(crate::acp::error::internal("retry release")))
                } else {
                    responder.respond(ReleaseTerminalResponse::new())
                }
            },
            agent_client_protocol::on_receive_request!(),
        );
    let run = Agent
        .builder()
        .connect_with(client, async move |connection| {
            let terminal = AcpTerminalRuntime::new(connection, SessionId::new("terminal-test"));
            let old = terminal
                .start(launch("old"), &context("old"))
                .await
                .unwrap();
            let held = old.clone();
            let output = tokio::spawn(async move { held.output().await });
            entered.cancelled().await;
            old.retire();
            terminal.finish_tool("old").await;
            terminal.cleanup_retired().await.unwrap();
            assert_eq!(attempts.load(Ordering::SeqCst), 0);
            assert_eq!(terminal.0.entries.lock().unwrap().len(), 1);
            unblock.cancel();
            assert_eq!(output.await.unwrap().unwrap().output, "old output");
            assert!(terminal.cleanup_retired().await.is_err());
            assert_eq!(attempts.load(Ordering::SeqCst), 1);
            assert_eq!(terminal.0.entries.lock().unwrap().len(), 1);
            terminal.shutdown().await.unwrap();
            terminal.shutdown().await.unwrap();
            assert_eq!(attempts.load(Ordering::SeqCst), 2);
            assert!(terminal.0.entries.lock().unwrap().is_empty());
            Ok(())
        });
    tokio::time::timeout(Duration::from_secs(10), run)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn completed_capacity_eviction_releases_real_runtime_retention_once() {
    use agent_client_protocol::schema::v1::{
        WaitForTerminalExitRequest, WaitForTerminalExitResponse,
    };
    use mimir_tools::Tool;
    let created = Arc::new(AtomicUsize::new(0));
    let released = Arc::new(Mutex::new(Vec::new()));
    let releases = released.clone();
    let client = Client
        .builder()
        .on_receive_request(
            async move |_: CreateTerminalRequest,
                        responder: Responder<CreateTerminalResponse>,
                        _: ConnectionTo<Agent>| {
                let index = created.fetch_add(1, Ordering::SeqCst);
                responder.respond(CreateTerminalResponse::new(format!("terminal-{index}")))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |_: TerminalOutputRequest,
                   responder: Responder<TerminalOutputResponse>,
                   _: ConnectionTo<Agent>| {
                responder.respond(
                    TerminalOutputResponse::new("x".repeat(128 * 1024), false)
                        .exit_status(TerminalExitStatus::default().exit_code(0)),
                )
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |_: WaitForTerminalExitRequest,
                   responder: Responder<WaitForTerminalExitResponse>,
                   _: ConnectionTo<Agent>| {
                responder.respond(WaitForTerminalExitResponse::new(
                    TerminalExitStatus::default().exit_code(0),
                ))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |request: ReleaseTerminalRequest,
                        responder: Responder<ReleaseTerminalResponse>,
                        _: ConnectionTo<Agent>| {
                releases
                    .lock()
                    .unwrap()
                    .push(request.terminal_id.to_string());
                responder.respond(ReleaseTerminalResponse::new())
            },
            agent_client_protocol::on_receive_request!(),
        );
    let run = Agent
        .builder()
        .connect_with(client, async move |connection| {
            let terminal = AcpTerminalRuntime::new(connection, SessionId::new("capacity-test"));
            let mut ctx = context("launch-0");
            ctx.session_id = "capacity-test".into();
            ctx.extensions.extend(&terminal.extensions());
            for index in 0..33 {
                let invocation = format!("launch-{index}");
                ctx.invocation_id = Some(invocation.clone());
                let result = mimir_tools::shell::ShellTool
                    .execute(
                        serde_json::json!({"command":"retained output", "yield_time_ms":1000}),
                        &ctx,
                    )
                    .await;
                assert!(!result.is_error, "{}", result.content);
                assert!(
                    result.metadata.as_ref().unwrap()["sessionId"].is_number(),
                    "unread output must retain completed launches"
                );
                terminal.finish_tool(&invocation).await;
                if index < 32 {
                    assert!(released.lock().unwrap().is_empty());
                }
            }
            assert_eq!(ctx.tool_runtime.retained_terminal_snapshots(64).len(), 32);
            assert_eq!(*released.lock().unwrap(), ["terminal-0"]);
            ctx.tool_runtime.clear_shell_state();
            terminal.cleanup_retired().await.unwrap();
            terminal.shutdown().await.unwrap();
            let releases = released.lock().unwrap();
            assert_eq!(releases.len(), 33);
            assert_eq!(
                releases
                    .iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len(),
                33
            );
            Ok(())
        });
    tokio::time::timeout(Duration::from_secs(10), run)
        .await
        .unwrap()
        .unwrap();
}
