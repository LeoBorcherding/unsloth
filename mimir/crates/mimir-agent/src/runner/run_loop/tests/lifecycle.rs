#[tokio::test]
async fn dangling_started_run_is_reconciled_as_interrupted_without_wall_clock_math() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "interrupted-run",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::RunLifecycle(
                test_run_lifecycle("old-run", mimir_memory::RunLifecycleStatus::Started),
            )],
        )
        .await
        .expect("started run should append");
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory.clone())
        .session_id("interrupted-run")
        .model("model")
        .build()
        .expect("agent should build");

    reconcile_interrupted_run(&agent)
        .await
        .expect("reconciliation should succeed");
    let projection = memory
        .project_session("interrupted-run", mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("reconciled run should project");
    let lifecycle = projection
        .run_lifecycle
        .as_ref()
        .expect("run should remain projected");
    assert_eq!(
        lifecycle.status,
        mimir_memory::RunLifecycleStatus::Interrupted
    );

    assert_eq!(
        lifecycle.terminal_cause,
        Some(crate::ExecutionTerminalCause::ParentCancelled)
    );
    assert_eq!(lifecycle.consumed_ms, 0);
    assert_eq!(lifecycle.model_calls, 0);
}

#[tokio::test]
async fn restored_auxiliary_usage_is_not_persisted_again_alongside_the_next_main_turn() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut prior = test_run_lifecycle("prior-run", mimir_memory::RunLifecycleStatus::Completed);
    prior.auxiliary_usage = Usage {
        input_tokens: 30,
        output_tokens: 2,
        total_tokens: 32,
        ..Default::default()
    };
    memory
        .append_entries(
            "restored-usage",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::RunLifecycle(prior)],
        )
        .await
        .expect("prior usage should append");
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("restored-usage")
            .build()
            .expect("agent should build"),
    );

    let _events = collect_stream_events(agent, "continue").await;
    let projection = memory
        .project_session("restored-usage", mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("usage should project");

    assert_eq!(projection.usage.input_tokens, 40);
    assert_eq!(projection.usage.output_tokens, 7);
}

#[test]
fn prompt_command_terminal_status_matches_run_result() {
    let output = AgentOutput {
        message: Message::assistant("done"),
        usage: Usage::default(),
        stop_reason: StopReason::EndTurn,
        turns: 1,
        tool_calls: Vec::new(),
        execution: crate::ExecutionController::new(None)
            .finish(crate::ExecutionTerminalCause::Completed),

        goal_completion: None,
    };
    assert_eq!(
        prompt_command_terminal_status(&Ok(output.clone())),
        PromptCommandStatus::Completed
    );

    let mut cancelled = output;
    cancelled.stop_reason = StopReason::Cancelled;
    assert_eq!(
        prompt_command_terminal_status(&Ok(cancelled)),
        PromptCommandStatus::Cancelled
    );
    assert_eq!(
        prompt_command_terminal_status(&Err(MimirError::Cancelled)),
        PromptCommandStatus::Cancelled
    );
    assert_eq!(
        prompt_command_terminal_status(&Err(MimirError::Tool("failed".to_string()))),
        PromptCommandStatus::Errored
    );
}

#[tokio::test]
async fn run_emits_factual_execution_lifecycle_in_order() {
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hello").await;
    let execution_events = events
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Run(RunEvent::ExecutionStarted(snapshot)) => {
                assert!(snapshot.remaining_ms.is_none());
                Some("started")
            }
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) => {
                assert_eq!(
                    summary.terminal_cause,
                    crate::ExecutionTerminalCause::Completed
                );
                Some("finished")
            }
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(execution_events, ["started", "finished"]);
    let finished = events
        .iter()
        .position(|event| matches!(event, SessionEvent::Run(RunEvent::ExecutionFinished(_))))
        .expect("execution finish event should be emitted");
    let complete = events
        .iter()
        .position(|event| matches!(event, SessionEvent::Run(RunEvent::Complete(_))))
        .expect("run completion event should be emitted");
    assert!(finished < complete);
}

#[tokio::test(start_paused = true)]
async fn stalled_optional_history_preparation_does_not_hold_terminal_result() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("stalled-post-run-preparation")
            .build()
            .expect("agent should build"),
    );
    let (release, blocked) = tokio::sync::oneshot::channel();
    agent
        .runtime
        .history_compression
        .hold_post_run_preparation(blocked);

    let mut stream = agent.run_stream(RunInput::new("hello"));
    loop {
        match stream.next().await {
            Some(SessionEvent::Run(RunEvent::ExecutionFinished(_))) => break,
            Some(_) => {}
            None => panic!("stream ended before durable run completion"),
        }
    }
    let projection = memory
        .project_session(
            "stalled-post-run-preparation",
            mimir_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("completed run should remain durable while preparation is blocked");
    assert_eq!(
        projection.run_lifecycle.as_ref().map(|run| run.status),
        Some(mimir_memory::RunLifecycleStatus::Completed)
    );

    let output = tokio::time::timeout(Duration::from_secs(6), async {
        loop {
            match stream.next().await {
                Some(SessionEvent::Run(RunEvent::Complete(output))) => break output,
                Some(_) => {}
                None => panic!("stream ended without a terminal result"),
            }
        }
    })
    .await
    .expect("best-effort preparation must not hold the terminal result");
    assert_eq!(output.stop_reason, StopReason::EndTurn);
    drop(release);
}

#[tokio::test]
async fn typed_file_change_preserves_one_deadline_and_updates_next_request_context() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let provider = CreateThenEndProvider::default();
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(mimir_tools::file_write::WriteFileTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build"),
    );
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let events = collect_stream_events_input(
        agent,
        RunInput::new("create the file").with_execution_window(window),
    )
    .await;
    assert_eq!(
        events
            .iter()
            .filter_map(|event| match event {
                SessionEvent::Run(RunEvent::ExecutionStarted(_)) => Some("started"),
                SessionEvent::Run(RunEvent::ExecutionFinished(_)) => Some("finished"),
                _ => None,
            })
            .collect::<Vec<_>>(),
        ["started", "finished"]
    );
    let requests = captured.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        Some(crate::runner::retained_context::text(&requests[1]))
            .is_some_and(|context| {
                // The file change is in the tool result, not repeated here.
                context.contains("remaining")
                    && !context.contains("changed 1 file(s)")
                    && !context.contains("phase ")
            })
    );
}

#[tokio::test]
async fn usage_events_report_session_total() {
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .model("claude-sonnet-4-6")
            .session_id("usage-session")
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hello").await;
    let Some((request, total)) = events.iter().find_map(|event| {
        if let SessionEvent::Usage(UsageEvent::Cumulative {
            request,
            cumulative,
            ..
        }) = event
        {
            Some((request.clone(), cumulative.clone()))
        } else {
            None
        }
    }) else {
        panic!("cumulative usage event should be emitted");
    };

    assert_eq!(total.input_tokens, 10);
    assert_eq!(total.output_tokens, 5);
    assert_eq!(total.reasoning_tokens, 0);
    assert_eq!(request.input_tokens, 10);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn lifecycle_interception_uses_effective_values_in_boundary_order() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let interception = crate::AgentInterception::default();

    let input_records = Arc::clone(&records);
    let input_registration = interception.intercept_turn_input(
        crate::InterceptionOwner::native("lifecycle-input"),
        crate::InterceptionPlacement::Normal,
        move |input| {
            let records = Arc::clone(&input_records);
            async move {
                records.lock().unwrap().push("input");
                Ok(crate::TurnInputOutcome::Continue(
                    input.with_visible_text("rewritten input"),
                ))
            }
        },
    );
    let request_records = Arc::clone(&records);
    let request_registration = interception.intercept_model_request(
        crate::InterceptionOwner::native("lifecycle-request"),
        crate::InterceptionPlacement::Normal,
        move |mut request| {
            let records = Arc::clone(&request_records);
            async move {
                assert!(request.messages.iter().any(|message| {
                    matches!(message, Message::User(_))
                        && message.display_text().contains("rewritten input")
                }));
                request.model = "capture/effective-model".to_string();
                request.options.reasoning_effort =
                    Some(mimir_provider::registry::ReasoningEffort::High);
                records.lock().unwrap().push("request");
                Ok(crate::ModelRequestOutcome::Continue(request))
            }
        },
    );
    let stream_records = Arc::clone(&records);
    let stream_registration = interception.intercept_model_response_stream(
        crate::InterceptionOwner::native("lifecycle-stream"),
        crate::InterceptionPlacement::Normal,
        move |invocation| {
            let records = Arc::clone(&stream_records);
            async move {
                let mut source = invocation.into_next().run().await?;
                let (sender, receiver) = tokio::sync::mpsc::channel(64);
                tokio::spawn(async move {
                    while let Some(event) = source.recv().await {
                        if matches!(event, mimir_types::StreamEvent::MessageStart { .. }) {
                            records.lock().unwrap().push("stream");
                        }
                        if sender.send(event).await.is_err() {
                            return;
                        }
                    }
                });
                Ok::<_, crate::ModelStreamError>(mimir_provider::CompletionStream::new(receiver))
            }
        },
    );
    let stopping_records = Arc::clone(&records);
    let stopping_registration = interception.intercept_turn_stopping(
        crate::InterceptionOwner::native("lifecycle-stopping"),
        crate::InterceptionPlacement::Normal,
        move |stopping| {
            let records = Arc::clone(&stopping_records);
            async move {
                assert_eq!(stopping.turn, 1);
                assert_eq!(stopping.stop_reason, StopReason::EndTurn);
                assert!(stopping.proposed_stop);
                records.lock().unwrap().push("stop");
                Ok(crate::TurnStoppingOutcome::Continue)
            }
        },
    );
    let _registrations = [
        input_registration,
        request_registration,
        stream_registration,
        stopping_registration,
    ];

    let provider = Arc::new(CapturingProvider::new([StopReason::EndTurn]));
    let capabilities = mimir_provider::ProviderCapabilities {
        streaming: true,
        tool_use: true,
        thinking: true,
        ..Default::default()
    };
    let models = ["configured-model", "effective-model"]
        .into_iter()
        .map(|id| mimir_provider::catalog::ModelDescriptor {
            id: id.to_string(),
            name: None,
            context_window: Some(TEST_CONTEXT_WINDOW),
            max_output_tokens: None,
            capabilities,
            thinking_level_map: None,
            thinking_toggle: false,
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        })
        .collect::<Vec<_>>();
    let catalog = mimir_provider::catalog::ModelProviderCatalog::new();
    let factory = Arc::new(mimir_provider::catalog::NativeProviderFactory::from_models(
        models
            .iter()
            .cloned()
            .map(|model| {
                (
                    model,
                    Arc::clone(&provider) as Arc<dyn mimir_provider::Provider>,
                )
            })
            .collect(),
    ));
    let _registration = catalog
        .register_models("test", "capture", factory, models)
        .expect("fixture models should register");
    let agent = Agent::builder()
        .model_catalog(catalog)
        .model("capture/configured-model")
        .reasoning_effort(mimir_provider::registry::ReasoningEffort::Low)
        .agent_interception(interception)
        .build()
        .expect("agent should build");

    let agent = Arc::new(agent);
    let events = collect_stream_events(Arc::clone(&agent), "original input").await;
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::Turn(TurnEvent::ModelRequestStarted {
            model,
            reasoning_effort: Some(mimir_provider::registry::ReasoningEffort::High),
            ..
        }) if model == "capture/effective-model"
    )));

    assert_eq!(
        *records.lock().unwrap(),
        ["input", "request", "stream", "stop"]
    );

    let messages = agent.messages();
    let Message::Assistant(response) = messages.last().expect("assistant response should persist")
    else {
        panic!("last persisted message should be the assistant response");
    };
    assert_eq!(response.model.as_deref(), Some("effective-model"));
}

async fn assert_pending_lifecycle_interception_cancels(
    agent: Agent,
    entered: Arc<tokio::sync::Notify>,
    cancel: tokio_util::sync::CancellationToken,
    registration: crate::InterceptionRegistration,
) {
    let agent = Arc::new(agent);
    let running = tokio::spawn({
        let agent = Arc::clone(&agent);
        async move { run_agent(&agent, RunInput::new("cancel pending callback")).await }
    });

    tokio::time::timeout(Duration::from_secs(1), entered.notified())
        .await
        .expect("interception callback should be entered");
    cancel.cancel();
    let error = tokio::time::timeout(Duration::from_secs(1), running)
        .await
        .expect("cancellation should interrupt the callback")
        .expect("run task should join")
        .expect_err("cancelled interception should fail the run");
    assert!(matches!(error, MimirError::Cancelled), "{error}");
    tokio::time::timeout(Duration::from_secs(1), registration.retire())
        .await
        .expect("cancelled callback should release its pinned generation");
}

#[tokio::test]
async fn pending_turn_input_interception_is_cancellable_and_drains() {
    let interception = crate::AgentInterception::default();
    let entered = Arc::new(tokio::sync::Notify::new());
    let callback_entered = Arc::clone(&entered);
    let registration = interception.intercept_turn_input(
        crate::InterceptionOwner::native("pending-input"),
        crate::InterceptionPlacement::Normal,
        move |_input| {
            let entered = Arc::clone(&callback_entered);
            async move {
                entered.notify_one();
                pending().await
            }
        },
    );
    let cancel = tokio_util::sync::CancellationToken::new();
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .cancel_token(cancel.clone())
        .agent_interception(interception)
        .build()
        .expect("agent should build");

    assert_pending_lifecycle_interception_cancels(agent, entered, cancel, registration).await;
}

#[tokio::test]
async fn pending_model_request_interception_is_cancellable_and_drains() {
    let interception = crate::AgentInterception::default();
    let entered = Arc::new(tokio::sync::Notify::new());
    let callback_entered = Arc::clone(&entered);
    let registration = interception.intercept_model_request(
        crate::InterceptionOwner::native("pending-request"),
        crate::InterceptionPlacement::Normal,
        move |_request| {
            let entered = Arc::clone(&callback_entered);
            async move {
                entered.notify_one();
                pending().await
            }
        },
    );
    let cancel = tokio_util::sync::CancellationToken::new();
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .cancel_token(cancel.clone())
        .agent_interception(interception)
        .build()
        .expect("agent should build");

    assert_pending_lifecycle_interception_cancels(agent, entered, cancel, registration).await;
}

#[tokio::test]
async fn pending_turn_stopping_interception_is_cancellable_and_drains() {
    let interception = crate::AgentInterception::default();
    let entered = Arc::new(tokio::sync::Notify::new());
    let callback_entered = Arc::clone(&entered);
    let registration = interception.intercept_turn_stopping(
        crate::InterceptionOwner::native("pending-stopping"),
        crate::InterceptionPlacement::Normal,
        move |_stopping| {
            let entered = Arc::clone(&callback_entered);
            async move {
                entered.notify_one();
                pending().await
            }
        },
    );
    let cancel = tokio_util::sync::CancellationToken::new();
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .cancel_token(cancel.clone())
        .agent_interception(interception)
        .build()
        .expect("agent should build");

    assert_pending_lifecycle_interception_cancels(agent, entered, cancel, registration).await;
}

#[tokio::test]
async fn pending_turn_input_interception_respects_the_execution_deadline() {
    let interception = crate::AgentInterception::default();
    let entered = Arc::new(AtomicUsize::new(0));
    let callback_entered = Arc::clone(&entered);
    let registration = interception.intercept_turn_input(
        crate::InterceptionOwner::native("deadline-input"),
        crate::InterceptionPlacement::Normal,
        move |_input| {
            let entered = Arc::clone(&callback_entered);
            async move {
                entered.fetch_add(1, Ordering::SeqCst);
                pending().await
            }
        },
    );
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .agent_interception(interception)
        .build()
        .expect("agent should build");
    let input = RunInput::new("deadline pending callback").with_execution_window(
        crate::ExecutionWindow::new(
            Duration::from_millis(10),
            crate::ExecutionBudgetSource::ConfiguredRoot,
        ),
    );

    let error = tokio::time::timeout(Duration::from_secs(1), run_agent(&agent, input))
        .await
        .expect("deadline should interrupt the callback")
        .expect_err("deadline-bounded interception should fail the run");
    assert!(matches!(error, MimirError::Cancelled), "{error}");
    tokio::time::timeout(Duration::from_secs(1), registration.retire())
        .await
        .expect("deadline should release the pinned generation");
    assert_eq!(entered.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn turn_input_rejection_short_circuits_later_interceptors() {
    let later_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let interception = crate::AgentInterception::default();
    let reject = interception.intercept_turn_input(
        crate::InterceptionOwner::native("reject-input"),
        crate::InterceptionPlacement::Normal,
        |_| async { Ok(crate::TurnInputOutcome::Reject("blocked".to_string())) },
    );
    let calls = Arc::clone(&later_calls);
    let later = interception.intercept_turn_input(
        crate::InterceptionOwner::native("later-input"),
        crate::InterceptionPlacement::Normal,
        move |input| {
            let calls = Arc::clone(&calls);
            async move {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(crate::TurnInputOutcome::Continue(input))
            }
        },
    );
    let _registrations = [reject, later];
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .agent_interception(interception)
        .build()
        .expect("agent should build");

    let error = run_agent(&agent, RunInput::new("blocked input"))
        .await
        .expect_err("rejected turn input must fail the operation");

    assert!(error.to_string().contains("blocked"), "{error}");
    assert_eq!(later_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test]
async fn simple_chat_smoke_records_context_breakdown_without_tool_activity() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hi").await;

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::Complete(output)) if output.text() == "answer"
        )
    }));
    assert!(!events.iter().any(|event| matches!(
        event,
        SessionEvent::Tool(_) | SessionEvent::Run(RunEvent::Status(_))
    )));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                token_estimate,
                system_prompt_tokens,
                tool_definitions_tokens,
                conversation_history_tokens,
                tool_results_tokens,
                attachments_tokens,
                ..
            }) if *token_estimate
                == *system_prompt_tokens
                    + *tool_definitions_tokens
                    + *conversation_history_tokens
                    + *tool_results_tokens
                    + *attachments_tokens
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Snapshot(snapshot))
                if snapshot.usage.used_prompt_tokens
                    == snapshot.system_prompt_tokens
                        + snapshot.tool_definitions_tokens
                        + snapshot.conversation_history_tokens
                        + snapshot.tool_results_tokens
                        + snapshot.attachments_tokens
        )
    }));
}

#[test]
fn provider_errors_use_provider_failure_terminal_cause() {
    let errors = [
        MimirError::Auth("missing credential".to_string()),
        MimirError::ProviderStatus {
            status: 500,
            message: "failed".to_string(),
        },
        MimirError::ProviderStream {
            failure: ProviderFailure::retryable("stalled", None),
        },
        MimirError::RateLimit { retry_after: None },
        MimirError::ContextOverflow {
            used: 10,
            limit: 5,
            breakdown: mimir_types::ContextTokenBreakdown::default(),
        },
    ];

    assert!(errors.iter().all(|error| {
        terminal_cause_for_error(error) == mimir_types::ExecutionTerminalCause::ProviderFailure
    }));
}
