use super::*;
use crate::acp::terminal::AcpTerminalRuntime;
use agent_client_protocol::{
    Responder,
    schema::v1::{
        CreateTerminalRequest, CreateTerminalResponse, ReleaseTerminalRequest,
        ReleaseTerminalResponse, TerminalExitStatus, TerminalOutputRequest, TerminalOutputResponse,
        ToolCallStatus, WaitForTerminalExitRequest, WaitForTerminalExitResponse,
    },
};
use mimir_tools::{Tool, ToolContext, ToolResult, ToolRuntimeState};
use std::sync::atomic::{AtomicUsize, Ordering};

#[tokio::test]
async fn evicted_finished_releases_terminal_after_recovered_card() {
    recovered_terminal(false).await;
}

#[tokio::test]
async fn evicted_retained_finished_keeps_terminal_until_shutdown() {
    recovered_terminal(true).await;
}

async fn recovered_terminal(retained: bool) {
    let seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let notifications = seen.clone();
    let releases = seen.clone();
    let peer = Client
        .builder()
        .on_receive_notification(
            async move |notification: SessionNotification, _: ConnectionTo<Agent>| {
                match notification.update {
                    AcpUpdate::ToolCallUpdate(update)
                        if update.fields.status == Some(ToolCallStatus::Completed) =>
                    {
                        notifications.lock().unwrap().push("completed".into())
                    }
                    _ => {}
                }
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            async |_: CreateTerminalRequest,
                   responder: Responder<CreateTerminalResponse>,
                   _: ConnectionTo<Agent>| {
                responder.respond(CreateTerminalResponse::new("terminal"))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |_: TerminalOutputRequest,
                        responder: Responder<TerminalOutputResponse>,
                        _: ConnectionTo<Agent>| {
                responder.respond(
                    TerminalOutputResponse::new(
                        if retained {
                            "shell output\n".repeat(100_000)
                        } else {
                            "shell output".into()
                        },
                        false,
                    )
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
                assert_eq!(request.terminal_id.to_string(), "terminal");
                releases.lock().unwrap().push("release".into());
                responder.respond(ReleaseTerminalResponse::new())
            },
            agent_client_protocol::on_receive_request!(),
        );
    let run = Agent.builder().connect_with(peer, async move |connection| {
        let temp = tempfile::tempdir().unwrap();
        let id = SessionId::new("terminal-recovery");
        let terminal = AcpTerminalRuntime::new(connection.clone(), id.clone());
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "terminal-recovery");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let runtime = RuntimeHost::new(crate::config::ConfigStore::from_agent_dir(&config.agent_dir), SessionFrontend::Acp);
        let mut host = SessionHost::for_test(config.clone());
        let catalog = mimir_tools::ToolCatalog::new();
        let tool_state = Arc::new(Mutex::new(None));
        let _registration = catalog.add(mimir_tools::ToolOwner::new("test"), Arc::new(TerminalTool { terminal: terminal.clone(), state: tool_state.clone() })).unwrap();
        host.session.attach_agent(Arc::new(mimir_agent::Agent::builder()
            .provider(TerminalProvider(AtomicUsize::new(0)))
            .tool_catalog(catalog.view())
            .session_id(&config.id).shared_memory(host.memory.clone()).build().unwrap()));
        let memory = host.memory.clone();
        let controller = Arc::new(SessionController::new(runtime, host, Arc::new(Mutex::new(CancellationToken::new()))));
        let mut first = None;
        for index in 0..100 {
            let mut receipt = controller.submit(RunInput::new(format!("request-{index} {}", "context ".repeat(100))), crate::runtime::controller::InputDelivery::FollowUp).await.unwrap();
            receipt.completion.outcome().await.unwrap().unwrap_or_else(|error| panic!("request-{index} failed: {error:?}"));
            if first.is_none() {
                let state = receipt.completion.snapshot();
                let batch = controller.updates_through(state.start.unwrap().sequence, state.end.unwrap().sequence);
                assert!(batch.entries.iter().any(|(_, update)| matches!(update, SessionUpdate::Event { event, .. } if matches!(event.as_ref(), SessionEvent::Tool(ToolEvent::Finished(_))))));
                first = Some(receipt);
            }
        }
        if retained {
            assert!(memory.load_transcript(&config.id).await.unwrap().entries.iter().any(|entry| entry.compaction().is_some()), "retained history must checkpoint without losing terminal ownership");
        }
        let first = first.unwrap();
        let state = first.completion.snapshot();
        let batch = controller.updates_through(state.start.unwrap().sequence, state.end.unwrap().sequence);
        assert!(batch.reconcile);
        assert!(batch.entries.is_empty(), "Finished must actually be evicted");
        assert_eq!(terminal.bindings().await.len(), 1);
        let client = SessionClient {
            controller: controller.clone(), attachment: Mutex::new(None),
            delivery: tokio::sync::Mutex::new(Delivery::new(temp.path().into(), 32768)),
            interests: Arc::new(Mutex::new(HashMap::from([(first.id, first.completion)]))),
            observer_stop: CancellationToken::new(), observer_done: Mutex::new(None),
            terminal: Some(terminal.clone()), projection_gate: None,
            form: None,
        };
        Delivery::drain(&client, &connection, &id).await?;
        assert!(terminal.bindings().await.is_empty(), "recovered Finished must retire its attachment binding");
        let tool_state = tool_state.lock().unwrap().clone().unwrap();
        assert_eq!(!tool_state.retained_terminal_snapshots(32).is_empty(), retained);
        Delivery::drain(&client, &connection, &id).await?;
        if retained {
            assert!(!seen.lock().unwrap().iter().any(|event| event == "release"));
        } else {
            assert_eq!(*seen.lock().unwrap(), ["completed", "release"]);
        }
        tool_state.clear_shell_state();
        terminal.shutdown().await.unwrap();
        assert_eq!(*seen.lock().unwrap(), ["completed", "release"]);
        controller.shutdown().await.unwrap();
        Ok(())
    });
    tokio::time::timeout(Duration::from_secs(30), run)
        .await
        .unwrap()
        .unwrap();
}

struct TerminalTool {
    terminal: AcpTerminalRuntime,
    state: Arc<Mutex<Option<ToolRuntimeState>>>,
}

#[async_trait::async_trait]
impl Tool for TerminalTool {
    fn name(&self) -> &'static str {
        "terminal_test"
    }
    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({"type":"object"})
    }
    async fn execute(&self, _: serde_json::Value, ctx: &ToolContext) -> ToolResult {
        *self.state.lock().unwrap() = Some(ctx.tool_runtime.clone());
        let ctx = ToolContext {
            extensions: ctx.extensions.fork(),
            ..ctx.clone()
        };
        ctx.extensions.extend(&self.terminal.extensions());
        // Real native registration/removal, not retention fabricated from result JSON.
        mimir_tools::shell::ShellTool
            .execute(
                serde_json::json!({"command":"printf 'shell output'", "yield_time_ms":1000}),
                &ctx,
            )
            .await
    }
}

struct TerminalProvider(AtomicUsize);

#[async_trait::async_trait]
impl mimir_provider::Provider for TerminalProvider {
    fn name(&self) -> &'static str {
        "terminal-recovery"
    }
    fn context_window(&self, _: &str) -> u64 {
        32768
    }
    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }
    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        use mimir_types::StreamEvent;
        let index = self.0.fetch_add(1, Ordering::SeqCst);
        let tool = index == 0;
        let (sender, receiver) = tokio::sync::mpsc::channel(8);
        for event in [
            StreamEvent::MessageStart {
                id: format!("message-{index}"),
                model: "model".into(),
            },
            StreamEvent::ContentBlockStart {
                index: 0,
                block_type: if tool { "tool_use" } else { "text" }.into(),
                id: tool.then(|| "provider-id".into()),
                name: tool.then(|| "terminal_test".into()),
                provider_data: serde_json::Value::Null,
            },
            if tool {
                StreamEvent::InputJsonDelta {
                    index: 0,
                    partial_json: "{}".into(),
                }
            } else {
                StreamEvent::TextDelta {
                    index: 0,
                    text: "answer".into(),
                }
            },
            StreamEvent::ContentBlockStop { index: 0 },
            StreamEvent::MessageDelta {
                stop_reason: Some(if tool {
                    mimir_types::StopReason::ToolUse
                } else {
                    mimir_types::StopReason::EndTurn
                }),
                usage: Some(mimir_types::Usage::default()),
            },
            StreamEvent::MessageStop,
        ] {
            sender.send(event).await.unwrap();
        }
        Ok(mimir_provider::CompletionStream::new(receiver))
    }
}
