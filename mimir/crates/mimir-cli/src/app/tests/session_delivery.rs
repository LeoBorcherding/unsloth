use super::super::*;
use super::support::*;
use crate::runtime::controller::InputDelivery;
use crate::state::ToolStatus;
use tokio::sync::{Mutex, broadcast::error::TryRecvError, mpsc};

mod recovery;

struct ControlledStream(
    Mutex<std::collections::VecDeque<mpsc::Receiver<mimir_types::StreamEvent>>>,
);

#[async_trait::async_trait]
impl mimir_provider::Provider for ControlledStream {
    fn name(&self) -> &'static str {
        "controlled-delivery"
    }
    fn context_window(&self, _: &str) -> u64 {
        128_000
    }
    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities {
            streaming: true,
            ..Default::default()
        }
    }
    async fn complete(
        &self,
        _: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        Ok(mimir_provider::CompletionStream::new(
            self.0
                .lock()
                .await
                .pop_front()
                .expect("one controlled request"),
        ))
    }
}

fn attach_streams<const N: usize>(app: &mut App) -> [mpsc::Sender<mimir_types::StreamEvent>; N] {
    let mut streams = std::collections::VecDeque::new();
    let senders = std::array::from_fn(|_| {
        let (sender, receiver) = mpsc::channel(1024);
        streams.push_back(receiver);
        sender
    });
    let agent = mimir_agent::Agent::builder()
        .provider(ControlledStream(Mutex::new(streams)))
        .shared_memory(Arc::new(app.memory.clone()))
        .session_id(app.session.config.id.clone())
        .observation_broker(
            app.controller().host_for_test().observation_broker(),
            app.session.config.id.clone(),
            None,
        )
        .working_dir(app.session.config.cwd.clone())
        .build()
        .unwrap();
    app.controller().attach_test_agent(Arc::new(agent));
    app.session = app.controller().presentation().as_ref().clone();
    senders
}

async fn start_text(sender: &mpsc::Sender<mimir_types::StreamEvent>) {
    sender
        .send(mimir_types::StreamEvent::MessageStart {
            id: "controlled".into(),
            model: "test".into(),
        })
        .await
        .unwrap();
    sender
        .send(mimir_types::StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".into(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        })
        .await
        .unwrap();
}

async fn finish_text(sender: &mpsc::Sender<mimir_types::StreamEvent>) {
    for event in [
        mimir_types::StreamEvent::ContentBlockStop { index: 0 },
        mimir_types::StreamEvent::MessageDelta {
            stop_reason: Some(StopReason::EndTurn),
            usage: Some(Usage::default()),
        },
        mimir_types::StreamEvent::MessageStop,
    ] {
        sender.send(event).await.unwrap();
    }
}

async fn drain_available(app: &mut App) {
    loop {
        match app.updates.try_recv() {
            Ok(update) => app.apply_session_update(Ok(update)).await,
            Err(TryRecvError::Lagged(count)) => {
                app.apply_session_update(Err(tokio::sync::broadcast::error::RecvError::Lagged(
                    count,
                )))
                .await;
            }
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Closed) => panic!("live controller closed its delivery"),
        }
    }
}

#[tokio::test]
async fn lagged_completed_response_is_restored_once_without_replaying_its_tail() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let [sender] = attach_streams(&mut app);
    let mut receipt = app
        .controller()
        .submit(
            mimir_agent::RunInput::new("lagged request"),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    start_text(&sender).await;
    for _ in 0..400 {
        sender
            .send(mimir_types::StreamEvent::TextDelta {
                index: 0,
                text: "piece.".into(),
            })
            .await
            .unwrap();
    }
    finish_text(&sender).await;
    drop(sender);
    tokio::time::timeout(Duration::from_secs(5), receipt.completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let lag = app.updates.recv().await;
    assert!(
        matches!(
            lag,
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_))
        ),
        "must exercise actual broadcast lag"
    );
    app.apply_session_update(lag).await;
    assert_eq!(app.state.transcript.turns.len(), 2);
    assert_eq!(
        app.state.transcript.turns[1].text_content(),
        "piece.".repeat(400)
    );
    assert!(app.state.transcript.progressing_parts().is_empty());
    drain_available(&mut app).await;
    assert_eq!(
        app.state.transcript.turns.len(),
        2,
        "retained tail must not become another answer"
    );
    assert_eq!(
        app.state.transcript.turns[1].text_content(),
        "piece.".repeat(400)
    );
    assert!(app.state.transcript.progressing_parts().is_empty());
    assert!(!app.state.view.is_streaming);
    app.config_store.shutdown().await.unwrap();
}

#[tokio::test]
async fn lagged_busy_response_recovers_the_missing_prefix_at_completion() {
    use crate::runtime::controller::SessionUpdate;
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let [sender] = attach_streams(&mut app);
    let mut barrier = app.controller().subscribe();
    let mut receipt = app
        .controller()
        .submit(
            mimir_agent::RunInput::new("busy lag request"),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    start_text(&sender).await;
    for _ in 0..400 {
        sender
            .send(mimir_types::StreamEvent::TextDelta {
                index: 0,
                text: "prefix.".into(),
            })
            .await
            .unwrap();
    }
    sender
        .send(mimir_types::StreamEvent::TextDelta {
            index: 0,
            text: "gate".into(),
        })
        .await
        .unwrap();
    // A second observer acknowledges delivery; it never drains the App receiver.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match barrier.recv().await {
                Ok((_, SessionUpdate::Event { event, .. })) if matches!(event.as_ref(), SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) if text == "gate") => break,
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {},
                Err(error) => panic!("barrier closed: {error}"),
            }
        }
    }).await.unwrap();
    assert!(app.controller().is_busy());
    let lag = app.updates.recv().await;
    assert!(matches!(
        lag,
        Err(tokio::sync::broadcast::error::RecvError::Lagged(_))
    ));
    app.apply_session_update(lag).await;
    assert!(
        app.state.view.is_streaming,
        "recovery must not report the gated run as finished"
    );
    sender
        .send(mimir_types::StreamEvent::TextDelta {
            index: 0,
            text: "tail".into(),
        })
        .await
        .unwrap();
    finish_text(&sender).await;
    drop(sender);
    tokio::time::timeout(Duration::from_secs(5), receipt.completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    drain_available(&mut app).await;
    assert_eq!(app.state.transcript.turns.len(), 2);
    assert_eq!(
        app.state.transcript.turns[1].text_content(),
        format!("{}gatetail", "prefix.".repeat(400))
    );
    assert!(app.state.transcript.progressing_parts().is_empty());
    assert!(!app.state.view.is_streaming);
    app.config_store.shutdown().await.unwrap();
}

#[tokio::test]
async fn attaching_live_session_keeps_updates_emitted_after_history_preparation() {
    let mut source = App::new_with_events(EventHandler::new_for_test());
    let [sender] = attach_streams(&mut source);
    let runtime = source.config_store.clone();
    let mut receipt = source
        .controller()
        .submit(
            mimir_agent::RunInput::new("live attachment request"),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    start_text(&sender).await;
    let mut viewer_config = source.session.config.clone();
    viewer_config.id = mimir_memory::new_session_id();
    let host = crate::runtime::SessionHost::for_test(viewer_config);
    let mut viewer = App::new_with_host(
        EventHandler::new_for_test(),
        host,
        runtime.clone(),
        Vec::new(),
    );
    viewer.open_session_in_background(
        source.session.config.clone(),
        true,
        None,
        "Viewer target".into(),
    );
    // Holding the completed preparation event is a deterministic attachment gate:
    // history is prepared, but finish_transition has not installed its receiver.
    let Event::App(transition @ AppEvent::TransitionFinished { .. }) =
        tokio::time::timeout(Duration::from_secs(5), viewer.events.next())
            .await
            .unwrap()
            .unwrap()
    else {
        panic!("expected prepared attachment");
    };
    assert_ne!(viewer.session.config.id, source.session.config.id);
    sender
        .send(mimir_types::StreamEvent::TextDelta {
            index: 0,
            text: "published during attachment".into(),
        })
        .await
        .unwrap();
    finish_text(&sender).await;
    drop(sender);
    tokio::time::timeout(Duration::from_secs(5), receipt.completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    viewer.handle_app_event(transition).await.unwrap();
    drain_available(&mut viewer).await;
    assert_eq!(viewer.session.config.id, source.session.config.id);
    assert_eq!(viewer.state.transcript.turns.len(), 2);
    assert_eq!(
        viewer.state.transcript.turns[0].text_content(),
        "live attachment request"
    );
    assert_eq!(
        viewer.state.transcript.turns[1].text_content(),
        "published during attachment"
    );
    assert!(viewer.state.transcript.progressing_parts().is_empty());
    assert!(!viewer.state.view.is_streaming);
    runtime.shutdown().await.unwrap();
}

async fn apply_until_started(app: &mut App) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let update = app.updates.recv().await.unwrap();
            let started = matches!(
                &update.1,
                crate::runtime::controller::SessionUpdate::Started(_)
            );
            app.apply_session_update(Ok(update)).await;
            if started {
                break;
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn lag_recovery_pins_completed_request_before_a_live_queued_successor() {
    use crate::runtime::controller::SessionUpdate;
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let [first, second] = attach_streams(&mut app);
    let mut barrier = app.controller().subscribe();
    let mut a = app
        .controller()
        .submit(
            mimir_agent::RunInput::new("first request"),
            InputDelivery::Start,
        )
        .await
        .unwrap();
    // Preserve the optimistic A echo but deliberately miss its InputAccepted.
    apply_until_started(&mut app).await;
    assert!(app.pending_turn_input_echo.is_some());
    let mut b = app
        .controller()
        .submit(
            mimir_agent::RunInput::new("second request"),
            InputDelivery::FollowUp,
        )
        .await
        .unwrap();
    start_text(&first).await;
    for _ in 0..400 {
        first
            .send(mimir_types::StreamEvent::TextDelta {
                index: 0,
                text: "first.".into(),
            })
            .await
            .unwrap();
    }
    finish_text(&first).await;
    drop(first);
    tokio::time::timeout(Duration::from_secs(5), a.completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    start_text(&second).await;
    second
        .send(mimir_types::StreamEvent::TextDelta {
            index: 0,
            text: "second-prefix".into(),
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match barrier.recv().await {
                Ok((_, SessionUpdate::Event { event, .. })) if matches!(event.as_ref(), SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) if text == "second-prefix") => break,
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {},
                Err(error) => panic!("barrier closed: {error}"),
            }
        }
    }).await.unwrap();
    let lag = app.updates.recv().await;
    assert!(matches!(
        lag,
        Err(tokio::sync::broadcast::error::RecvError::Lagged(_))
    ));
    app.apply_session_update(lag).await;
    assert_eq!(
        app.state.transcript.turns.len(),
        2,
        "the immutable cut must not include the queued successor's user entry"
    );
    assert_eq!(
        app.state.transcript.turns[1].text_content(),
        "first.".repeat(400)
    );
    assert!(app.state.view.is_streaming, "successor is still running");
    drain_available(&mut app).await;
    assert_eq!(app.state.transcript.turns.len(), 3);
    assert_eq!(
        app.state.transcript.turns[2].text_content(),
        "second request"
    );
    assert!(
        matches!(app.state.transcript.progressing_parts(), [TurnPart::Text(text)] if text.content() == "second-prefix")
    );
    finish_text(&second).await;
    drop(second);
    tokio::time::timeout(Duration::from_secs(5), b.completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    drain_available(&mut app).await;
    assert_eq!(app.state.transcript.turns.len(), 4);
    assert_eq!(
        app.state.transcript.turns[3].text_content(),
        "second-prefix"
    );
    assert!(app.state.transcript.progressing_parts().is_empty());
    app.config_store.shutdown().await.unwrap();
}

#[derive(Default)]
struct DeliveryTool {
    entered: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

impl DeliveryTool {
    fn register(owner: &str) -> (mimir_tools::ToolCatalog, Arc<Self>) {
        let tool = Arc::new(Self::default());
        let catalog = mimir_tools::ToolCatalog::new();
        catalog
            .add(mimir_tools::ToolOwner::new(owner), tool.clone())
            .unwrap();
        (catalog, tool)
    }
}

#[async_trait::async_trait]
impl mimir_tools::Tool for DeliveryTool {
    fn name(&self) -> &'static str {
        "delivery_tool"
    }
    fn input_schema(&self) -> serde_json::Value {
        json!({"type": "object", "properties": {}})
    }
    async fn execute(
        &self,
        _: serde_json::Value,
        _: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        self.entered.notify_one();
        self.release.notified().await;
        mimir_tools::ToolResult::success("independent result")
    }
}

#[tokio::test]
async fn independent_tool_snapshot_is_live_even_while_async_observers_are_blocked() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let broker = app.controller().host_for_test().observation_broker();
    let (catalog, tool) = DeliveryTool::register("delivery-test");
    let paused = Arc::new(tokio::sync::Notify::new());
    let resume = Arc::new(tokio::sync::Notify::new());
    let paused_observer = paused.clone();
    let resume_observer = resume.clone();
    let observer = broker.observe(mimir_agent::ObservationOwner::native("delivery-test-gate"), move |observation| {
        let paused = paused_observer.clone();
        let resume = resume_observer.clone();
        async move {
            if matches!(observation.event, SessionEvent::Run(mimir_agent::RunEvent::Status(ref text)) if text == "pause") {
                paused.notify_one();
                resume.notified().await;
            }
            Ok(())
        }
    });
    let agent = Arc::new(
        mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool_catalog(catalog.view())
            .shared_memory(Arc::new(app.memory.clone()))
            .session_id(app.session.config.id.clone())
            .observation_broker(broker.clone(), "independent-delivery", None)
            .working_dir(app.session.config.cwd.clone())
            .build()
            .unwrap(),
    );
    agent
        .event_emitter()
        .emit(SessionEvent::Run(mimir_agent::RunEvent::Status(
            "pause".into(),
        )));
    tokio::time::timeout(Duration::from_secs(5), paused.notified())
        .await
        .unwrap();
    let worker = tokio::spawn(async move {
        agent
            .execute_tool_once("delivery_tool", json!({}))
            .await
            .unwrap()
    });
    tokio::time::timeout(Duration::from_secs(5), tool.entered.notified())
        .await
        .unwrap();
    let (projection, receiver) = app.controller().delivery_snapshot().await.unwrap();
    app.updates = receiver;
    app.apply_session_projection(&projection);
    app.state
        .transcript
        .restore_live_invocations(app.updates.live_invocations());
    let tools = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter_map(|part| {
            if let TurnPart::Tool(tool) = part {
                Some(tool)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].status, ToolStatus::Running);
    let invocation = tools[0].invocation_id.clone();
    tool.release.notify_one();
    // Native publication is synchronous at acceptance; plugin-observer progress
    // cannot create a persistence-to-presentation hole.
    let result = tokio::time::timeout(Duration::from_secs(5), worker)
        .await
        .unwrap()
        .unwrap();
    drain_available(&mut app).await;
    let tools = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| &turn.parts)
        .filter_map(|part| {
            if let TurnPart::Tool(tool) = part {
                Some(tool)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].invocation_id, invocation);
    assert_eq!(tools[0].status, ToolStatus::Done);
    assert_eq!(result.result, "independent result");
    assert!(app.state.transcript.progressing_parts().is_empty());
    resume.notify_one();
    broker.drain().await;
    observer.retire().await;
    app.config_store.shutdown().await.unwrap();
}
