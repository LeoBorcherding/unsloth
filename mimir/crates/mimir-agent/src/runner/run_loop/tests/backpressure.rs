#[tokio::test(start_paused = true)]
async fn provider_setup_stall_stops_at_hard_deadline() {
    let agent = Agent::builder()
        .provider(PendingProvider::default())
        .build()
        .expect("agent should build");
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(10),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    let selection = agent
        .model_selection(&crate::runner::resolved_model(&agent))
        .expect("test model must resolve");

    let result = request::open_stream(
        &agent,
        (empty_completion_request(), &selection),
        &mut control_rx,
        &run_cancel,
        &graceful_cancel,
        &execution,
        execution.grant(),
    )
    .await;

    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Boundary {
            boundary: crate::execution::ExecutionBoundary::HardDeadline,
            response: None,
        })
    ));

    assert_eq!(execution.snapshot().model_calls, 1);
}

#[tokio::test(start_paused = true)]
async fn unbounded_provider_setup_stall_is_terminal() {
    let agent = Agent::builder()
        .provider(PendingProvider::default())
        .build()
        .expect("agent should build");
    let execution = ExecutionController::new(None);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let started = tokio::time::Instant::now();

    let selection = agent
        .model_selection(&crate::runner::resolved_model(&agent))
        .expect("test model must resolve");

    let result = request::open_stream(
        &agent,
        (empty_completion_request(), &selection),
        &mut control_rx,
        &run_cancel,
        &graceful_cancel,
        &execution,
        None,
    )
    .await;

    let Err(request::ModelAttemptError::Failed {
        error,
        semantic_output,
    }) = result
    else {
        panic!("provider setup should stop after the progress timeout");
    };
    assert!(!semantic_output);
    assert!(
        error
            .to_string()
            .contains("provider setup made no progress")
    );
    assert_eq!(started.elapsed(), request::MODEL_PROGRESS_TIMEOUT);
    assert_eq!(execution.snapshot().model_calls, 1);
}

#[tokio::test(start_paused = true)]
async fn provider_pings_do_not_extend_model_progress_timeout() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (events, _registration) = capture_observations(&agent, "provider-pings");
    let (stream_tx, stream_rx) = mpsc::channel(4);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let ping_task = tokio::spawn(async move {
        for _ in 0..2 {
            tokio::time::sleep(Duration::from_mins(1)).await;
            stream_tx
                .send(StreamEvent::Ping)
                .await
                .expect("stream remains open before timeout");
        }
        pending::<()>().await;
    });

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,

            tool_snapshot: &agent.tools.snapshot(),
            control_rx: &mut control_rx,
            turn: 7,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
            provider_id: "test-provider",

            usage_source: mimir_memory::UsageSource::Main,
        },
    )
    .await;

    agent.observation_broker().drain().await;

    ping_task.abort();
    let Err(request::ModelAttemptError::Failed {
        error,
        semantic_output,
    }) = result
    else {
        panic!("provider pings must not count as model progress");
    };
    assert!(!semantic_output);
    assert!(
        error
            .to_string()
            .contains("response stream made no progress")
    );
    assert!(
        events.lock().unwrap().is_empty(),
        "pings must not announce a model response"
    );
}

#[tokio::test(start_paused = true)]
async fn non_output_provider_frames_do_not_extend_model_progress_timeout() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (stream_tx, stream_rx) = mpsc::channel(4);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let frame_task = tokio::spawn(async move {
        stream_tx
            .send(StreamEvent::MessageStart {
                id: "message-1".to_string(),
                model: "test-model".to_string(),
            })
            .await
            .expect("stream remains open before timeout");
        for _ in 0..2 {
            tokio::time::sleep(Duration::from_mins(4)).await;
            stream_tx
                .send(StreamEvent::MessageDelta {
                    stop_reason: None,
                    usage: Some(Usage::default()),
                })
                .await
                .expect("stream remains open before timeout");
        }
        pending::<()>().await;
    });
    let started = tokio::time::Instant::now();

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,

            tool_snapshot: &agent.tools.snapshot(),
            control_rx: &mut control_rx,
            turn: 7,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
            provider_id: "test-provider",

            usage_source: mimir_memory::UsageSource::Main,
        },
    )
    .await;

    frame_task.abort();
    let Err(request::ModelAttemptError::Failed {
        error,
        semantic_output,
    }) = result
    else {
        panic!("non-output frames must not count as model progress");
    };
    assert!(!semantic_output);
    assert!(
        error
            .to_string()
            .contains("response stream made no progress")
    );
    assert_eq!(started.elapsed(), request::MODEL_PROGRESS_TIMEOUT);
}

#[tokio::test]
async fn non_streaming_run_drains_large_event_burst() {
    let agent = Agent::builder()
        .provider(BurstStreamProvider)
        .build()
        .expect("agent should build");

    let output = tokio::time::timeout(
        Duration::from_secs(1),
        run_agent(&agent, RunInput::new("stream many deltas")),
    )
    .await
    .expect("non-streaming event delivery must not fill its internal channel")
    .expect("burst response should complete");

    assert_eq!(output.text().len(), 600);
}

#[tokio::test]
async fn streaming_backpressure_preserves_all_deltas_and_completion() {
    let agent = Arc::new(
        Agent::builder()
            .provider(BurstStreamProvider)
            .build()
            .expect("agent should build"),
    );
    let mut stream = agent.run_stream(RunInput::new("stream without a reader"));

    for _ in 0..1_000 {
        tokio::task::yield_now().await;
    }

    let mut text = String::new();
    let output = loop {
        match next_stream_event(&mut stream, "no-drop terminal event").await {
            SessionEvent::Stream(crate::events::StreamEvent::TextDelta { text: delta, .. }) => {
                text.push_str(&delta);
            }
            SessionEvent::Run(RunEvent::Complete(output)) => break output,
            SessionEvent::Run(RunEvent::Error { message: error, .. }) => {
                panic!("observation backpressure must not fail the run: {error}")
            }
            _ => {}
        }
    };

    assert_eq!(text.len(), 600);
    assert_eq!(output.text().len(), 600);
}

#[tokio::test]
async fn required_events_use_the_no_drop_broker() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&observed);
    let _registration = agent.observation_broker().observe(
        crate::ObservationOwner::native("required-event-test"),
        move |observation| {
            let sink = Arc::clone(&sink);
            async move {
                sink.lock().unwrap().push(observation.event.kind());
                Ok(())
            }
        },
    );
    let event_tx = agent.event_emitter();

    context_events::emit_required_agent_event(
        &agent,
        &event_tx,
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-1".to_string(),
            plan: expected_plan_proposal(),
        }),
    )
    .await
    .expect("broker acceptance is infallible");
    agent.observation_broker().drain().await;

    assert_eq!(&*observed.lock().unwrap(), &["plan_submitted"]);
}

#[tokio::test]
async fn stream_processing_publishes_without_a_frontend_adapter() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let kinds = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = Arc::clone(&kinds);
    let _registration = agent.observation_broker().observe(
        crate::ObservationOwner::native("stream-capacity-test"),
        move |observation| {
            let sink = Arc::clone(&sink);
            async move {
                sink.lock().unwrap().push(observation.event.kind());
                Ok(())
            }
        },
    );
    let event_tx = agent.event_emitter();
    let (stream_tx, stream_rx) = mpsc::channel(8);
    for event in [
        StreamEvent::MessageStart {
            id: "message-1".to_string(),
            model: "test-model".to_string(),
        },
        StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::TextDelta {
            index: 0,
            text: "complete".to_string(),
        },
        StreamEvent::ContentBlockStop { index: 0 },
        StreamEvent::MessageDelta {
            stop_reason: Some(StopReason::EndTurn),
            usage: None,
        },
        StreamEvent::MessageStop,
    ] {
        stream_tx
            .send(event)
            .await
            .expect("provider event should send");
    }
    drop(stream_tx);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    let response = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,
            tool_snapshot: &agent.tools.snapshot(),
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
            provider_id: "test-provider",
            usage_source: mimir_memory::UsageSource::Main,
        },
    )
    .await
    .expect("frontend capacity is not an execution boundary");
    agent.observation_broker().drain().await;

    assert_eq!(response.message.display_text(), "complete");
    assert!(kinds.lock().unwrap().contains(&"text_delta"));
}

#[tokio::test(start_paused = true)]
async fn stream_forwarding_stops_at_deadline() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (stream_tx, stream_rx) = mpsc::channel(2);
    stream_tx
        .send(StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        })
        .await
        .expect("provider event should send");
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let grant = crate::execution::RunnerGrant {
        deadline: tokio::time::Instant::now() + Duration::from_secs(5),
    };

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: Some(grant),
            event_tx: &event_tx,

            tool_snapshot: &agent.tools.snapshot(),
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
            provider_id: "test-provider",

            usage_source: mimir_memory::UsageSource::Main,
        },
    )
    .await;

    assert_eq!(tokio::time::Instant::now(), grant.deadline);
    assert!(matches!(
        result,
        Err(request::ModelAttemptError::Boundary {
            boundary: crate::execution::ExecutionBoundary::HardDeadline,
            ..
        })
    ));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn stream_collection_forwards_block_events_in_order() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = std::sync::Arc::clone(&observed);
    let _observation = agent.observation_broker().observe(
        crate::ObservationOwner::native("stream-block-order"),
        move |observation| {
            let sink = std::sync::Arc::clone(&sink);
            async move {
                sink.lock().unwrap().push(observation.event);
                Ok(())
            }
        },
    );
    let (stream_tx, stream_rx) = mpsc::channel(16);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();

    for event in [
        StreamEvent::MessageStart {
            id: "message-1".to_string(),
            model: "test-model".to_string(),
        },
        StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::TextDelta {
            index: 0,
            text: "hello".to_string(),
        },
        StreamEvent::ContentBlockStop { index: 0 },
        StreamEvent::ContentBlockStart {
            index: 1,
            block_type: "thinking".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::ThinkingDelta {
            index: 1,
            thinking: "reason".to_string(),
            kind: ThinkingKind::Hidden,
        },
        StreamEvent::ContentBlockStop { index: 1 },
        StreamEvent::ContentBlockStart {
            index: 2,
            block_type: "tool_use".to_string(),
            id: Some("tool-call-1".to_string()),
            name: Some("lookup".to_string()),
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::InputJsonDelta {
            index: 2,
            partial_json: "{\"query\":\"value\"}".to_string(),
        },
        StreamEvent::ContentBlockStop { index: 2 },
        StreamEvent::MessageDelta {
            stop_reason: Some(StopReason::ToolUse),
            usage: None,
        },
        StreamEvent::MessageStop,
    ] {
        stream_tx
            .send(event)
            .await
            .expect("provider event should send");
    }
    drop(stream_tx);

    request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: None,
            event_tx: &event_tx,

            tool_snapshot: &agent.tools.snapshot(),
            control_rx: &mut control_rx,
            turn: 9,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
            provider_id: "test-provider",

            usage_source: mimir_memory::UsageSource::Main,
        },
    )
    .await
    .expect("stream should collect");

    agent.observation_broker().drain().await;

    let mut response_starts = Vec::new();
    let mut forwarded = Vec::new();
    for event in observed.lock().unwrap().iter() {
        match event {
            SessionEvent::Turn(TurnEvent::ModelResponseStarted { turn, model }) => {
                response_starts.push((*turn, model.clone()));
            }
            SessionEvent::Stream(event) => forwarded.push(event.clone()),
            _ => {}
        }
    }

    assert_eq!(response_starts, vec![(9, "test-model".to_string())]);
    assert_eq!(forwarded.len(), 9);
    assert!(matches!(
        &forwarded[0],
        crate::events::StreamEvent::ContentBlockStart { index: 0, block_type, .. }
            if block_type == "text"
    ));
    assert!(matches!(
        &forwarded[1],
        crate::events::StreamEvent::TextDelta { index: 0, text } if text == "hello"
    ));
    assert!(matches!(
        &forwarded[2],
        crate::events::StreamEvent::ContentBlockStop { index: 0 }
    ));
    assert!(matches!(
        &forwarded[3],
        crate::events::StreamEvent::ContentBlockStart { index: 1, block_type, .. }
            if block_type == "thinking"
    ));
    assert!(matches!(
        &forwarded[4],
        crate::events::StreamEvent::ThinkingDelta {
            index: 1,
            thinking,
            kind: ThinkingKind::Hidden,
        } if thinking == "reason"
    ));
    assert!(matches!(
        &forwarded[5],
        crate::events::StreamEvent::ContentBlockStop { index: 1 }
    ));
    assert!(matches!(
        &forwarded[6],
        crate::events::StreamEvent::ContentBlockStart {
            index: 2,
            block_type,
            id: Some(id),
            name: Some(name),
            presentation: Some(presentation),
            ..
        } if block_type == "tool_use"
            && id == "tool-call-1"
            && name == "lookup"
            && presentation.display_kind == mimir_tools::ToolDisplayKind::Generic
    ));
    assert!(matches!(
        &forwarded[7],
        crate::events::StreamEvent::InputJsonDelta {
            index: 2,
            partial_json,
        } if partial_json == "{\"query\":\"value\"}"
    ));
    assert!(matches!(
        &forwarded[8],
        crate::events::StreamEvent::ContentBlockStop { index: 2 }
    ));
}
