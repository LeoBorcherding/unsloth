use super::*;
use agent_client_protocol::{
    Agent, Responder,
    schema::v1::{
        CreateTerminalResponse, ReleaseTerminalResponse, TerminalExitStatus, TerminalOutputResponse,
    },
};
use std::time::Duration;

fn context(invocation_id: &str) -> ToolContext {
    ToolContext {
        working_dir: std::env::current_dir().unwrap(),
        session_id: "terminal-test".into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: Some("reused-provider-id".into()),
        invocation_id: Some(invocation_id.into()),
        invocation_deadline: None,
        session_mode: mimir_types::SessionMode::Build,
        tool_runtime: mimir_tools::ToolRuntimeState::default(),
        extensions: mimir_tools::Extensions::default(),
    }
}

async fn delayed_finish(retained: bool) {
    let released = Arc::new(Mutex::new(Vec::new()));
    let releases = released.clone();
    let client = Client
        .builder()
        .on_receive_request(
            async |request: CreateTerminalRequest,
                   responder: Responder<CreateTerminalResponse>,
                   _connection: ConnectionTo<Agent>| {
                responder.respond(CreateTerminalResponse::new(request.command))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: TerminalOutputRequest,
                   responder: Responder<TerminalOutputResponse>,
                   _connection: ConnectionTo<Agent>| {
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
                        _connection: ConnectionTo<Agent>| {
                releases.lock().await.push(request.terminal_id.to_string());
                responder.respond(ReleaseTerminalResponse::new())
            },
            agent_client_protocol::on_receive_request!(),
        );
    let run = Agent
        .builder()
        .connect_with(client, async move |connection| {
            let terminal = AcpTerminalRuntime::new(connection, SessionId::new("terminal-test"));
            for (session_id, invocation) in [(1, "old"), (2, "successor")] {
                terminal
                    .start(
                        ShellProcessLaunch {
                            session_id,
                            program: invocation.into(),
                            args: Vec::new(),
                            cwd: std::env::current_dir().unwrap(),
                            env: Vec::new(),
                            output_byte_limit: 1024,
                        },
                        &context(invocation),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    terminal.output(session_id).await.unwrap().output,
                    format!("{invocation} output")
                );
            }
            // Projection of the old Finished is delayed until the successor has attached.
            // Both attachments must remain recoverable despite the reused provider ID.
            assert_eq!(terminal.bindings().await.len(), 2);
            terminal.finish_tool("old", retained).await;
            let bindings = terminal.bindings().await;
            assert_eq!(bindings.len(), 1);
            assert_eq!(bindings[0].invocation_id, "successor");
            assert_eq!(bindings[0].terminal_id, "successor");
            assert!(
                terminal.output(2).await.unwrap().output.is_empty(),
                "successor output cursor must survive old cleanup"
            );
            assert_eq!(terminal.0.entries.lock().await.contains_key(&1), retained);
            assert_eq!(
                *released.lock().await,
                if retained {
                    Vec::<String>::new()
                } else {
                    vec!["old".into()]
                }
            );
            // Repeated late completion cannot retire the successor either.
            terminal.finish_tool("old", retained).await;
            assert_eq!(terminal.bindings().await.len(), 1);
            terminal.finish_tool("successor", false).await;
            assert!(terminal.bindings().await.is_empty());
            terminal.shutdown().await;
            let mut actual = released.lock().await.clone();
            actual.sort();
            assert_eq!(actual, ["old", "successor"]);
            Ok(())
        });
    tokio::time::timeout(Duration::from_secs(10), run)
        .await
        .expect("terminal RPC deadlocked")
        .unwrap();
}

#[tokio::test]
async fn delayed_finished_releases_only_its_invocation() {
    delayed_finish(false).await;
}

#[tokio::test]
async fn delayed_retained_finished_preserves_successor_binding() {
    delayed_finish(true).await;
}
