#[test]
fn local_request_overflow_has_typed_context_diagnostic() {
    let error = local_context_overflow_error(100_000, 100_000);

    assert!(matches!(error, MimirError::ContextOverflow { .. }));
    assert!(error.is_context_limit());
    assert_eq!(
        mimir_types::FailureDiagnostic::from(&error),
        mimir_types::FailureDiagnostic::ContextOverflow
    );
}

#[test]
fn max_tokens_uses_the_shared_retry_policy_for_goals() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([]))
        .build()
        .expect("agent should build");
    let input = RunInput::new("finish");
    let mut ordinary = StreamingRunState::new(
        &agent,
        &input,
        CancellationToken::new(),
        active_code_selection(),
        agent.prompt_context.snapshot(),
    );
    let mut goal = StreamingRunState::new(
        &agent,
        &input,
        CancellationToken::new(),
        active_code_selection(),
        agent.prompt_context.snapshot(),
    );

    for _ in 0..3 {
        assert_eq!(
            handle_max_tokens_stop(&mut ordinary),
            TurnAction::ContinueImmediately
        );
        assert_eq!(
            handle_max_tokens_stop(&mut goal),
            TurnAction::ContinueImmediately
        );
    }
    assert_eq!(handle_max_tokens_stop(&mut ordinary), TurnAction::Break);
    assert_eq!(handle_max_tokens_stop(&mut goal), TurnAction::Break);
}

#[tokio::test]
async fn completed_run_preparation_changes_the_next_provider_request() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider =
        CapturingProvider::with_input_tokens([StopReason::EndTurn, StopReason::EndTurn], 116_000);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("automatic-request-projection")
            .model("model")
            .build()
            .expect("agent should build"),
    );

    let raw_task = format!("{}AUTO_RAW_TAIL", "raw history ".repeat(12_000));
    let first_events = collect_stream_events(Arc::clone(&agent), &raw_task).await;

    let first_request_context = provider
        .requests()
        .first()
        .expect("first request should be captured")
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(first_request_context.contains("AUTO_RAW_TAIL"));
    assert!(matches!(
        first_events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));

    let persisted_anchor = agent
        .messages()
        .into_iter()
        .rev()
        .find_map(|message| match message {
            Message::Assistant(assistant) => assistant.request_token_anchor,
            Message::User(_) | Message::System(_) | Message::ToolResult(_) => None,
        })
        .expect("completed provider response should persist a request anchor");
    assert_eq!(persisted_anchor.confirmed_prompt_tokens, 116_000);
    assert!(persisted_anchor.local_prompt_tokens > persisted_anchor.local_messages_tokens);

    // Preparation starts after completed-run persistence and is synchronized by the next run.
    let second_events = collect_stream_events(Arc::clone(&agent), "automatic next task").await;
    assert_completed_automatic_checkpoint_events(&second_events);

    let requests = provider.requests();
    let request = requests.last().expect("next request should be captured");
    let model_context = request
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(model_context.contains("History processor:"));

    assert!(model_context.contains("## PREVIOUS TASKS"));
    assert!(model_context.contains("\"request\":"));
    assert!(model_context.contains("automatic next task"));
    assert!(!model_context.contains("AUTO_RAW_TAIL"));
    assert!(request.messages.iter().any(|message| {
        message.role() == Role::Assistant && message.display_text() == "answer"
    }));

    assert!(!model_context.contains("Prompt command"));
    assert!(!model_context.contains("fingerprint="));

    let projection = memory
        .project_session(
            "automatic-request-projection",
            mimir_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("automatic projection should load");
    assert_eq!(
        projection
            .latest_compaction
            .as_ref()
            .map(|checkpoint| checkpoint.compaction.trigger),
        Some(mimir_memory::SessionCompactionTrigger::Automatic)
    );

    let transcript = memory
        .load_transcript("automatic-request-projection")
        .await
        .expect("full transcript should load");
    let visible_context = transcript
        .entries
        .iter()
        .filter_map(mimir_memory::SessionEntry::message)
        .map(Message::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(visible_context.contains("AUTO_RAW_TAIL"));
    assert!(visible_context.contains("automatic next task"));
    // Two primary requests plus the rolling summary, including its observed spend.
    assert_eq!(agent.usage().input_tokens, 348_000);
    assert_eq!(agent.usage().output_tokens, 15);
}

#[tokio::test]
async fn before_run_checkpoint_after_interrupted_run_fits_272k() {
    const WINDOW: u64 = 272_000;
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let session_id = "interrupted-resume-272k";
    // A run that died mid-task, recorded under a larger window. Plain turns
    // leave no complete tool round, so only a before-run boundary can shrink it.
    let mut entries = vec![
        mimir_memory::SessionAppendItem::Message(Message::user("migrate the exporter")),
        mimir_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
            "interrupted-run",
            mimir_memory::RunLifecycleStatus::Started,
        )),
    ];
    entries.extend((0..4).map(|index| {
        mimir_memory::SessionAppendItem::Message(Message::assistant(format!(
            "OLD_TURN_{index} {}",
            "progress ".repeat(40_000)
        )))
    }));
    entries.extend(
        ["checked the exporter", "next: rerun the export"]
            .map(|text| mimir_memory::SessionAppendItem::Message(Message::assistant(text))),
    );
    memory
        .append_entries(
            session_id,
            mimir_memory::SessionAppendParent::Active,
            &entries,
        )
        .await
        .expect("interrupted history should persist");
    let projection = memory
        .project_session(session_id, mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("interrupted history should project");
    assert!(
        crate::context_analyzer::analyze_context(None, None, &projection.model_messages)
            .total_tokens
            > WINDOW
    );
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], WINDOW);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id(session_id)
            .model("model")
            .build()
            .expect("agent should build"),
    );
    agent.restore_session_projection(&projection);

    let events = collect_stream_events(Arc::clone(&agent), "continue the migration").await;

    assert_completed_automatic_checkpoint_events(&events);
    let token_estimate = events
        .iter()
        .find_map(|event| match event {
            SessionEvent::Turn(TurnEvent::ModelRequestStarted { token_estimate, .. }) => {
                Some(*token_estimate)
            }
            _ => None,
        })
        .expect("the resumed run should reach the model");
    assert!(token_estimate < WINDOW, "request estimate {token_estimate}");
    let requests = provider.requests();
    let model_context = requests
        .last()
        .expect("the resumed run should call the model")
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(model_context.contains("the latest run stopped before it finished"));
    assert!(model_context.contains("migrate the exporter"));
    assert!(model_context.contains("next: rerun the export"));
    assert!(model_context.contains("continue the migration"));
    assert!(!model_context.contains("OLD_TURN_0"));
}
#[tokio::test]
async fn provider_calibration_prevents_early_compaction_and_preserves_raw_anchor() {
    let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .model("model")
            .build()
            .expect("agent should build"),
    );
    let first_task = format!("{}RAW_ANCHOR_MARKER", "raw history ".repeat(32_000));

    let first_events = collect_stream_events(Arc::clone(&agent), &first_task).await;
    assert!(matches!(
        first_events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));
    let anchor = agent
        .messages()
        .into_iter()
        .rev()
        .find_map(|message| match message {
            Message::Assistant(assistant) => assistant.request_token_anchor,
            Message::User(_) | Message::System(_) | Message::ToolResult(_) => None,
        })
        .expect("first response should retain provider calibration");
    assert_eq!(anchor.confirmed_prompt_tokens, 10);

    assert_eq!(anchor.provider_id.as_deref(), Some("capture"));
    assert_eq!(anchor.model_id.as_deref(), Some("model"));
    assert_eq!(
        anchor.local_accounting.as_deref(),
        Some(crate::context_analyzer::LOCAL_TOKEN_ACCOUNTING)
    );
    assert!(
        anchor.local_prompt_tokens > 90_000,
        "anchor must retain the raw local request estimate: {anchor:?}"
    );

    let second_task = format!("{}SECOND_TURN_MARKER", "tail ".repeat(28_000));
    let second_events = collect_stream_events(Arc::clone(&agent), &second_task).await;
    assert!(matches!(
        second_events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));

    let request_tokens = second_events.iter().find_map(|event| match event {
        SessionEvent::Turn(TurnEvent::ModelRequestStarted { token_estimate, .. }) => {
            Some(*token_estimate)
        }
        _ => None,
    });
    assert!(
        request_tokens.is_some_and(|tokens| tokens < 50_000),
        "emitted request usage must stay provider-calibrated: {request_tokens:?}"
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    let second_context = requests[1]
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(second_context.contains("RAW_ANCHOR_MARKER"));
    assert!(second_context.contains("SECOND_TURN_MARKER"));
    assert!(!second_context.contains("History processor:"));
    let second_anchor = agent
        .messages()
        .into_iter()
        .rev()
        .find_map(|message| match message {
            Message::Assistant(assistant) => assistant.request_token_anchor,
            Message::User(_) | Message::System(_) | Message::ToolResult(_) => None,
        })
        .expect("second response should retain provider calibration");
    assert_eq!(second_anchor.confirmed_prompt_tokens, 10);
    assert!(
        second_anchor.local_prompt_tokens > 120_000,
        "later anchors must remain raw rather than persisting reconciliation: {second_anchor:?}"
    );
}

#[tokio::test]
async fn accepted_plan_intent_is_retained_system_context() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let prompt_context = mimir_tools::prompt_context::PromptContextRegistry::new();
    prompt_context
        .add_section(
            mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
            mimir_tools::prompt_context::PromptSectionSpec {
                local_name: "guidelines".to_string(),
                content: "base".to_string(),
                stability: mimir_tools::prompt_context::PromptStability::Stable,
                layer: mimir_tools::prompt_context::PromptLayer::Project,
                order: 0,
            },
        )
        .unwrap();
    let agent = Agent::builder()
        .provider(provider)
        .prompt_context_registry(prompt_context)
        .build()
        .expect("agent should build");

    run_agent(
        &agent,
        RunInput::accepted_plan_artifact(
            "# Plan\nShip the typed plan protocol",
            crate::AcceptedPlanContext::FreshSession,
            mimir_types::PlanArtifactIdentity::new("typed-plan", "typed-plan", "typed plan"),
        ),
    )
    .await
    .expect("agent should complete");

    let requests = captured.requests();
    let system = crate::runner::retained_context::text(&requests[0]);
    assert!(
        requests[0]
            .instructions
            .stable
            .as_deref()
            .unwrap()
            .contains("base")
    );
    assert!(requests[0].instructions.request_local.is_none());
    assert!(system.contains("implemented in this fresh context"));
    assert!(system.contains("Plan file: "));
    assert!(
        !system.contains("Ship the typed plan protocol"),
        "the handoff checkpoint carries the plan, not expiring guidance"
    );
    assert!(system.contains("You are operating in [CODE] mode."));
    assert!(!system.contains("Selected-mode set"));
    assert!(agent.messages().iter().any(|message| {
        matches!(message, Message::System(_))
            && message
                .model_text()
                .contains("implemented in this fresh context")
    }));
}

#[tokio::test]
async fn end_turn_after_tool_use_does_not_force_depth_retry() {
    let provider = CapturingProvider::new([StopReason::ToolUse, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("what is auto dream feature for?"))
        .await
        .expect("agent should complete");

    assert_eq!(captured.requests().len(), 2);
    assert_eq!(output.turns, 2);
    assert_eq!(output.stop_reason, StopReason::EndTurn);
}

#[tokio::test]
async fn fake_provider_leaked_minimax_control_protocol_is_terminal_error() {
    let raw_protocol =
        "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"shell\">\n]<]minimax[>[</tool_call>";
    let agent = Agent::builder()
        .provider(StaticTextProvider::new(raw_protocol))
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("inspect the workspace"))
        .await
        .expect("malformed provider output should end the run cleanly");

    assert_eq!(output.stop_reason, StopReason::Error);
    assert!(
        output
            .message
            .display_text()
            .contains("malformed MiniMax tool-call protocol")
    );
    assert!(!output.message.display_text().contains(raw_protocol));
}

#[tokio::test]
async fn max_tokens_continuation_is_retained_system_context() {
    let provider = CapturingProvider::new([StopReason::MaxTokens, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("write a long answer"))
        .await
        .expect("agent should complete");

    let requests = captured.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        crate::runner::retained_context::text(&requests[1])
            .contains("Continue from exactly where you stopped.")
    );
    assert!(requests[1].instructions.request_local.is_none());
    assert!(agent.messages().iter().any(|message| {
        matches!(message, Message::System(_))
            && message
                .model_text()
                .contains("Continue from exactly where you stopped.")
    }));
}

#[tokio::test]
async fn model_request_events_include_context_snapshot_and_token_estimate() {
    let provider = CapturingProvider::with_input_tokens([StopReason::EndTurn], 100_000);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hello").await;

    let snapshots = events
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Context(ContextEvent::Snapshot(snapshot)) => Some(snapshot),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(
        snapshots.len() >= 3,
        "user, request, and assistant mutations emit usage"
    );
    assert!(
        snapshots
            .windows(2)
            .all(|pair| { pair[1].usage.used_prompt_tokens >= pair[0].usage.used_prompt_tokens })
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Snapshot(snapshot))
                if snapshot.usage.used_prompt_tokens > 0
                    && snapshot.system_prompt_tokens > 0
                    && snapshot.conversation_history_tokens > 0
                    && snapshot.system_prompt_tokens
                        + snapshot.tool_definitions_tokens
                        + snapshot.conversation_history_tokens
                        + snapshot.tool_results_tokens
                        + snapshot.attachments_tokens
                        == snapshot.usage.used_prompt_tokens
                    && snapshot.message_count > 0
                    && snapshot.context_window > 0
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModelRequestStarted {
                token_estimate,
                system_prompt_tokens,
                conversation_history_tokens,
                message_count,
                ..
            }) if *token_estimate > 0
                && *system_prompt_tokens > 0
                && *conversation_history_tokens > 0
                && *message_count > 0
        )
    }));
}

#[test]
fn request_pressure_uses_input_only_at_the_ninety_percent_threshold() {
    let mut request = CompletionRequest::new("model");
    request.max_tokens = 128_000;
    request.messages = vec![
        Message::user("estimated prefix"),
        Message::assistant_with_metadata(
            MessageContent::Text("prior answer".to_string()),
            MessageMetadata {
                usage: Some(Usage {
                    input_tokens: 200_000,

                    total_tokens: 200_000,
                    ..Usage::default()
                }),
                request_token_anchor: Some(Box::new(mimir_types::RequestTokenAnchor {
                    provider_id: Some("provider".to_string()),
                    model_id: Some("model".to_string()),
                    local_accounting: Some(
                        crate::context_analyzer::LOCAL_TOKEN_ACCOUNTING.to_string(),
                    ),
                    confirmed_prompt_tokens: 200_000,
                    local_prompt_tokens: 1,
                    local_messages_tokens: 1,
                })),

                ..MessageMetadata::default()
            },
        ),
        Message::tool_result("call", "shell", "trailing output ".repeat(100), false),
    ];
    let mut bundle = request::CompletionRequestBundle {
        pending_runtime_context: false,
        message_count: request.messages.len(),
        model: "model".to_string(),

        model_selection: mimir_provider::catalog::CatalogModel {
            id: "provider/model".to_string(),
            provider_id: "provider".to_string(),
            owner: "test".to_string(),
            generation: 1,
            revision: 1,
            model: mimir_provider::catalog::ModelDescriptor {
                id: "model".to_string(),
                name: None,
                context_window: None,
                max_output_tokens: None,
                capabilities: mimir_provider::ProviderCapabilities::default(),
                thinking_level_map: None,
                thinking_toggle: false,
                cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            },
        },
        request,

        tool_snapshot: mimir_tools::ToolCatalogSnapshot::default(),

        prompt_context: mimir_tools::prompt_context::PromptContextSnapshot::default(),
    };
    let analysis = crate::runner::context_events::request_context_analysis(&bundle.request);
    let accounted = request_input_tokens(&bundle, &analysis);

    assert!(accounted > 200_000);
    assert!(accounted > analysis.total_tokens);
    let sixty_percent_window = accounted.saturating_mul(5).div_ceil(3);
    assert!(!request_needs_checkpoint(
        &bundle,
        &analysis,
        sixty_percent_window
    ));

    let ninety_percent_window = accounted.saturating_mul(10) / 9;
    assert!(request_needs_checkpoint(
        &bundle,
        &analysis,
        ninety_percent_window
    ));
    bundle.model_selection.model.id = "switched-model".to_string();
    let switched = request_input_tokens(&bundle, &analysis);
    assert_eq!(switched, analysis.total_tokens);

    let error = fit_request_output_budget_or_error(&mut bundle, switched, switched)
        .expect_err("retry preflight overflow must be typed locally");
    assert!(matches!(error, MimirError::ContextOverflow { .. }));
}

#[tokio::test]
async fn stream_context_overflow_after_output_is_not_replayed() {
    let (result, provider, memory) =
        run_stream_context_overflow(true, "stream-overflow-after-output").await;
    let error = result.expect_err("overflow after semantic output must be terminal");

    assert!(error.is_context_limit());
    assert_eq!(provider.requests().len(), 1);
    assert_eq!(
        compaction_count(&memory, "stream-overflow-after-output").await,
        0
    );
}

#[tokio::test]
async fn request_output_budget_is_clamped_to_remaining_context() {
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 272_000);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .max_tokens(128_000)
        .with_messages(vec![mimir_types::Message::user("x".repeat(600_000))])
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());
    let selection = active_code_selection();

    stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &selection,
        &ExecutionController::new(None),
        &graceful_cancel,
    )
    .await
    .expect("remaining context should be used with a smaller output budget");

    let request = captured
        .requests()
        .into_iter()
        .next()
        .expect("provider should receive one request");
    assert!(request.max_tokens > 0);
    assert!(request.max_tokens < 128_000);
}

#[tokio::test(start_paused = true)]
async fn retryable_stream_error_before_model_progress_retries_model_turn() {
    let provider = RetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let handler_retries = Arc::new(Mutex::new(Vec::new()));
    let recorded_retries = Arc::clone(&handler_retries);
    let broker = crate::SessionObservationBroker::new();
    let _observer = broker.observe(
        crate::ObservationOwner::native("retry-test"),
        move |observation| {
            let recorded_retries = Arc::clone(&recorded_retries);
            async move {
                if let SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) = observation.event {
                    recorded_retries.lock().unwrap().push(retry);
                }
                Ok(())
            }
        },
    );
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .observation_broker(broker, "retry-agent", None)
            .build()
            .expect("agent should build"),
    );

    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let events =
        collect_stream_events_input(agent, RunInput::new("hello").with_execution_window(window))
            .await;

    assert_eq!(captured.requests().len(), 2);

    let requests = captured.requests();
    let first_state = crate::runner::retained_context::text(&requests[0]);
    let retry_state = crate::runner::retained_context::text(&requests[1]);
    assert!(first_state.contains("Time: between 1m and 2m remaining"));
    assert_eq!(first_state, retry_state);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ModelRetryScheduled(retry))
                if retry.attempt == 1 && retry.max_attempts == 3
        )
    }));
    let retries = handler_retries.lock().unwrap();
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0].attempt, 1);
    assert_eq!(retries[0].max_attempts, 3);
    assert_eq!(retries[0].delay, Duration::from_secs(1));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::Complete(output))
                if output.stop_reason == StopReason::EndTurn
        )
    }));
    assert!(
        !events
            .iter()
            .any(|event| { matches!(event, SessionEvent::Run(RunEvent::Error { .. })) })
    );
}

#[tokio::test]
async fn silent_stream_error_exhausts_stream_retries_then_persisted() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = AlwaysRetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let retries = Arc::new(Mutex::new(Vec::new()));
    let recorded_retries = Arc::clone(&retries);
    let broker = crate::SessionObservationBroker::new();
    let _observer = broker.observe(
        crate::ObservationOwner::native("retry-test"),
        move |observation| {
            let recorded_retries = Arc::clone(&recorded_retries);
            async move {
                if let SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) = observation.event {
                    recorded_retries.lock().unwrap().push(retry);
                }
                Ok(())
            }
        },
    );
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("retry-budget-exhausted")
            .observation_broker(broker, "retry-agent", None)
            .build()
            .expect("agent should build"),
    );

    let error = run_agent(&agent, RunInput::new("retry until exhausted"))
        .await
        .expect_err("retry budget should eventually surface provider failure");

    assert!(matches!(error, MimirError::ProviderStream { .. }));
    assert_eq!(captured.requests().len(), 4);
    {
        let retries = retries.lock().unwrap();
        assert_eq!(retries.len(), 3);
        assert!(retries.iter().all(|retry| retry.max_attempts == 3));
        assert_eq!(
            retries
                .iter()
                .map(|retry| retry.attempt)
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
    }

    let transcript = memory
        .load_transcript("retry-budget-exhausted")
        .await
        .expect("raw transcript should load after exhausted retry");
    let stored = transcript
        .entries
        .iter()
        .filter_map(mimir_memory::SessionEntry::message)
        .collect::<Vec<_>>();
    assert_eq!(stored.len(), 3);
    assert_eq!(stored[0].display_text(), "retry until exhausted");
    assert!(matches!(stored[1], Message::System(_)));
    let Message::Assistant(assistant) = stored[2] else {
        panic!("expected final failed assistant message");
    };
    assert_eq!(assistant.stop_reason, Some(StopReason::Error));
    assert!(
        stored[2]
            .display_text()
            .contains("transient provider outage")
    );
}

#[tokio::test]
async fn retryable_stream_error_after_model_progress_resets_and_replays() {
    let temp = tempfile::tempdir().expect("usage journal tempdir");
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));
    let provider = ProgressThenRetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .shared_usage_journal(Arc::clone(&journal))
            .root_session_id("root-session")
            .session_id("retry-session")
            .model("retry-model")
            .build()
            .expect("agent should build"),
    );

    let observed = agent.clone();

    let events = collect_stream_events(agent, "hello").await;

    let usage = observed.usage();
    assert_eq!(usage.input_tokens, 40);
    assert_eq!(usage.output_tokens, 12);
    assert_eq!(usage.cache_read_tokens, 20);
    assert_eq!(usage.total_tokens, 52);
    assert_eq!(captured.requests().len(), 2);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Stream(crate::events::StreamEvent::TextDelta { text, .. }) if text == "partial"
        )
    }));
    assert!(
        events
            .iter()
            .any(|event| { matches!(event, SessionEvent::Run(RunEvent::ModelAttemptReset(_))) })
    );
    assert!(
        events
            .iter()
            .any(|event| { matches!(event, SessionEvent::Run(RunEvent::ModelRetryScheduled(_))) })
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::Complete(output)) if output.text() == "answer"
        )
    }));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, SessionEvent::Run(RunEvent::Error { .. })))
    );

    let records = journal.load().await.expect("usage journal should load");
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].source, mimir_memory::UsageSource::Main);
    assert_eq!(records[1].source, mimir_memory::UsageSource::Retry);
    for record in &records {
        assert_eq!(record.provider, "progress-then-retryable-stream-error");
        assert_eq!(record.model, "retry-model");
        assert_eq!(record.root_session_id, "root-session");
        assert_eq!(record.session_id, "retry-session");
    }
    assert_eq!(records[0].usage.input_tokens, 30);
    assert_eq!(records[0].usage.output_tokens, 7);
    assert_eq!(records[0].usage.cache_read_tokens, 20);
    assert_eq!(records[1].usage.input_tokens, 10);
    assert_eq!(records[1].usage.output_tokens, 5);
    assert_eq!(records[1].usage.cache_read_tokens, 0);
}

#[tokio::test]
async fn default_main_agent_can_exceed_ten_turns() {
    let provider = CapturingProvider::new(
        std::iter::repeat_n(StopReason::ToolUse, 11).chain([StopReason::EndTurn]),
    );
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("keep using tools"))
        .await
        .expect("run should complete");

    assert_eq!(captured.requests().len(), 12);
    assert_eq!(output.turns, 12);
}

#[tokio::test(start_paused = true)]
async fn hard_deadline_preserves_complete_prose_and_reports_deadline() {
    let agent = Agent::builder()
        .provider(DeadlineTextProvider)
        .build()
        .expect("agent should build");
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let output = run_agent(
        &agent,
        RunInput::new("answer before the deadline").with_execution_window(window),
    )
    .await
    .expect("deadline is a completed runner outcome");

    assert_eq!(output.stop_reason, StopReason::Deadline);
    assert_eq!(
        output.execution.terminal_cause,
        crate::ExecutionTerminalCause::Deadline
    );
    assert_eq!(
        output.message.display_text(),
        "complete prose before boundary check"
    );
    assert_eq!(
        output
            .message
            .metadata()
            .and_then(|metadata| metadata.stop_reason),
        Some(StopReason::Deadline)
    );
}

#[tokio::test(start_paused = true)]
async fn silent_model_stream_exhausts_stream_retries_then_terminates() {
    let provider = OpenPendingStreamProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .build()
        .expect("agent should build");
    let started = tokio::time::Instant::now();

    let error = run_agent(&agent, RunInput::new("wait for a silent model"))
        .await
        .expect_err("silent model stream should terminate");

    assert!(
        error
            .to_string()
            .contains("response stream made no progress")
    );
    assert_eq!(
        started.elapsed(),
        request::MODEL_PROGRESS_TIMEOUT
            .saturating_mul(4)
            .saturating_add(Duration::from_secs(7))
    );
    assert_eq!(
        provider.calls(),
        4,
        "silence exhausts the stream retry budget"
    );
}

#[tokio::test(start_paused = true)]
async fn silent_model_stream_retry_can_recover() {
    let provider = SilentThenSuccessProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .build()
        .expect("agent should build");
    let started = tokio::time::Instant::now();

    let output = run_agent(&agent, RunInput::new("retry a silent model"))
        .await
        .expect("one silent attempt should be retried");

    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert_eq!(output.text(), "answer");
    assert_eq!(provider.calls(), 2);
    assert_eq!(
        started.elapsed(),
        request::MODEL_PROGRESS_TIMEOUT.saturating_add(Duration::from_secs(1))
    );
}

#[tokio::test(start_paused = true)]
async fn stream_deadline_preserves_prose_and_discards_incomplete_tool_json() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (stream_tx, stream_rx) = mpsc::channel(16);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    for event in [
        StreamEvent::ContentBlockStart {
            index: 0,
            block_type: "text".to_string(),
            id: None,
            name: None,
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::TextDelta {
            index: 0,
            text: "kept prose".to_string(),
        },
        StreamEvent::ContentBlockStop { index: 0 },
        StreamEvent::ContentBlockStart {
            index: 1,
            block_type: "tool_use".to_string(),
            id: Some("partial-tool".to_string()),
            name: Some("shell".to_string()),
            provider_data: serde_json::Value::Null,
        },
        StreamEvent::InputJsonDelta {
            index: 1,
            partial_json: "{\"command\":".to_string(),
        },
    ] {
        stream_tx.send(event).await.expect("event sends");
    }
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

    let Err(request::ModelAttemptError::Boundary {
        response: Some(response),
        ..
    }) = result
    else {
        panic!("stream should stop at its deadline");
    };
    assert_eq!(response.stop_reason, StopReason::Deadline);
    assert_eq!(response.message.display_text(), "kept prose");
    assert!(super::super::tool_events::tool_use_blocks(&response.message).is_empty());
}
#[tokio::test]
async fn admitted_tool_use_executes_and_continues() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .tool(FastTool)
        .build()
        .expect("agent should build");
    let response = CompletionResponse {
        message: Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
            raw_arguments: None,
            invocation: None,
            id: "boundary-tool".to_string(),
            name: "FastTool".to_string(),
            arguments: serde_json::json!({}),
            provider_data: serde_json::Value::Null,
            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        usage: Usage::default(),
        stop_reason: StopReason::ToolUse,
    };
    let event_tx = agent.event_emitter();
    let execution = ExecutionController::new(None);
    let mut state = StreamingRunState::new(
        &agent,
        &RunInput::new("ordinary tool use"),
        CancellationToken::new(),
        active_code_selection(),
        agent.prompt_context.snapshot(),
    );

    assert_eq!(
        handle_tool_use_stop(&agent, &event_tx, &mut state, 1, &response, &execution)
            .await
            .expect("admitted tool use should execute"),
        TurnAction::ContinueImmediately
    );
    assert_eq!(state.tool_calls.len(), 1);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn streaming_request_executes_its_pinned_generation_after_replacement_and_suppression() {
    let provider = CatalogStreamingProvider::new();
    let catalog = mimir_tools::ToolCatalog::new();
    let original_owner = mimir_tools::ToolOwner::new("original");
    let original = catalog
        .add(
            original_owner,
            Arc::new(CatalogValueTool("original generation")),
        )
        .expect("original catalog contribution should install");

    let prompt_context = mimir_tools::prompt_context::PromptContextRegistry::new();
    let prompt_owner = mimir_tools::prompt_context::PromptOwner::native("mimir.test.live");
    let stable_prompt = prompt_context
        .add_section(
            prompt_owner.clone(),
            mimir_tools::prompt_context::PromptSectionSpec {
                local_name: "stable".to_string(),
                content: "stable prompt generation one".to_string(),
                stability: mimir_tools::prompt_context::PromptStability::Stable,
                layer: mimir_tools::prompt_context::PromptLayer::Project,
                order: 0,
            },
        )
        .expect("stable prompt contribution should install");
    let local_prompt = prompt_context
        .add_section(
            prompt_owner.clone(),
            mimir_tools::prompt_context::PromptSectionSpec {
                local_name: "local".to_string(),
                content: "local prompt generation one".to_string(),
                stability: mimir_tools::prompt_context::PromptStability::RequestLocal,
                layer: mimir_tools::prompt_context::PromptLayer::Project,
                order: 0,
            },
        )
        .expect("local prompt contribution should install");
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .tool_catalog(catalog.view())
            .prompt_context_registry(prompt_context.clone())
            .build()
            .expect("agent should build"),
    );

    let running_agent = Arc::clone(&agent);
    let run =
        tokio::spawn(
            async move { collect_stream_events(running_agent, "use the catalog tool").await },
        );
    tokio::time::timeout(Duration::from_secs(1), provider.started.notified())
        .await
        .expect("provider stream should start");

    catalog
        .takeover(
            mimir_tools::ToolOwner::new("replacement"),
            original.generation(),
            Arc::new(CatalogValueTool("replacement generation")),
        )
        .expect("live generation should replace");
    catalog
        .suppress(mimir_tools::ToolOwner::new("policy"), "CatalogTool", None)
        .unwrap();
    assert!(catalog.view().snapshot().get("CatalogTool").is_none());

    prompt_context
        .replace_section(
            prompt_owner.clone(),
            stable_prompt.generation(),
            mimir_tools::prompt_context::PromptSectionSpec {
                local_name: "stable".to_string(),
                content: "stable prompt generation two".to_string(),
                stability: mimir_tools::prompt_context::PromptStability::Stable,
                layer: mimir_tools::prompt_context::PromptLayer::Project,
                order: 0,
            },
        )
        .expect("stable prompt generation should replace");
    prompt_context
        .replace_section(
            prompt_owner,
            local_prompt.generation(),
            mimir_tools::prompt_context::PromptSectionSpec {
                local_name: "local".to_string(),
                content: "local prompt generation two".to_string(),
                stability: mimir_tools::prompt_context::PromptStability::RequestLocal,
                layer: mimir_tools::prompt_context::PromptLayer::Project,
                order: 0,
            },
        )
        .expect("local prompt generation should replace");

    provider.release.notify_one();
    let events = tokio::time::timeout(Duration::from_secs(2), run)
        .await
        .expect("run should complete")
        .expect("run task should join");

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Tool(ToolEvent::Finished(tool))
                if tool.name == "CatalogTool"
                    && !tool.is_error
                    && tool.result == "original generation"
        )
    }));
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[0]
            .tools
            .iter()
            .any(|tool| tool.name == "CatalogTool")
    );
    assert!(
        !requests[1]
            .tools
            .iter()
            .any(|tool| tool.name == "CatalogTool")
    );

    let first_stable = requests[0]
        .instructions
        .stable
        .as_deref()
        .unwrap_or_default();
    let second_stable = requests[1]
        .instructions
        .stable
        .as_deref()
        .unwrap_or_default();
    assert!(first_stable.contains("stable prompt generation one"));
    assert!(!first_stable.contains("stable prompt generation two"));
    assert!(second_stable.contains("stable prompt generation two"));
    assert!(!second_stable.contains("stable prompt generation one"));
    let first_local = crate::runner::retained_context::text(&requests[0]);
    let second_local = crate::runner::retained_context::text(&requests[1]);
    assert!(first_local.contains("local prompt generation one"));
    assert!(!first_local.contains("local prompt generation two"));
    assert!(second_local.contains("local prompt generation two"));
    assert!(!second_local.contains("local prompt generation one"));
}

#[tokio::test(start_paused = true)]
async fn retry_refusal_reports_hard_deadline_boundary() {
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    tokio::time::advance(Duration::from_secs(95)).await;

    let error = MimirError::Provider("HTTP 503: overloaded".to_string());
    let plan = retry_plan(&error, false, 0, 0).expect("provider error should be retryable");
    let reason = retry_refusal_reason(&execution, &error, plan).expect("retry should be refused");

    assert!(reason.contains("Skipped provider retry 1"));
    assert!(reason.contains("hard deadline"));

    let stream_error = MimirError::ProviderStream {
        failure: ProviderFailure::retryable("stream stalled", None),
    };
    let stream_plan =
        retry_plan(&stream_error, false, 3, 0).expect("stream-attempt budget must be independent");
    assert!(matches!(stream_plan.request, RetryRequest::Unchanged));
    assert!(
        retry_refusal_reason(&execution, &stream_error, stream_plan).is_some(),
        "stream attempts must still honor the execution boundary"
    );
}

#[test]
fn stream_retry_budget_bounds_identical_request_retries() {
    let error = MimirError::ProviderStream {
        failure: ProviderFailure::retryable("error decoding response body", None),
    };
    let plans = (0..3)
        .map(|count| {
            retry_plan(&error, true, 3, count)
                .expect("stream failures retry the same request regardless of assistant state")
        })
        .collect::<Vec<_>>();
    assert!(
        plans
            .iter()
            .all(|plan| matches!(plan.request, RetryRequest::Unchanged))
    );
    assert!(plans.iter().all(|plan| plan.max_retries == 3));
    assert_eq!(plans[0].wait_delay(&error), Duration::from_secs(1));
    assert_eq!(plans[1].wait_delay(&error), Duration::from_secs(2));
    assert_eq!(plans[2].wait_delay(&error), Duration::from_secs(4));
    assert!(
        retry_plan(&error, true, 3, 3).is_none(),
        "exhausted stream retries surface the provider error"
    );
}

#[tokio::test]
async fn concrete_parent_and_child_inferences_share_root_lineage_without_duplicates() {
    let temp = tempfile::tempdir().expect("usage journal tempdir");
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));

    for session_id in ["parent-session", "child-session"] {
        let agent = Agent::builder()
            .provider(StaticTextProvider::new("done"))
            .model("journal-model")
            .shared_memory(Arc::new(mimir_memory::JsonlSessionStore::temporary()))
            .shared_usage_journal(Arc::clone(&journal))
            .root_session_id("parent-session")
            .session_id(session_id)
            .build()
            .expect("agent should build");

        agent
            .run(RunInput::new("respond once"))
            .await
            .expect("model run should complete");
    }

    let records = journal.load().await.expect("usage records should load");
    assert_eq!(records.len(), 2);
    assert_eq!(
        records
            .iter()
            .map(|record| record.session_id.as_str())
            .collect::<Vec<_>>(),
        ["parent-session", "child-session"]
    );
    for record in records {
        assert_eq!(record.root_session_id, "parent-session");
        assert_eq!(record.provider, "static-text");
        assert_eq!(record.model, "journal-model");
        assert_eq!(record.source, mimir_memory::UsageSource::Main);
        assert_eq!(record.usage.input_tokens, 10);
        assert_eq!(record.usage.output_tokens, 5);
    }
}

#[tokio::test]
async fn clean_eof_main_stream_is_retryable_failure_without_usage_fact() {
    let temp = tempfile::tempdir().expect("usage journal tempdir");
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));
    let agent = Agent::builder()
        .provider(CleanEofProvider)
        .model("eof-model")
        .shared_memory(Arc::new(mimir_memory::JsonlSessionStore::temporary()))
        .shared_usage_journal(Arc::clone(&journal))
        .root_session_id("root-session")
        .session_id("eof-session")
        .build()
        .expect("agent should build");

    let error = agent
        .run(RunInput::new("reject a truncated stream"))
        .await
        .expect_err("EOF without a provider terminal event must fail");

    assert!(matches!(error, MimirError::ProviderStream { .. }));
    assert!(error.is_retryable());
    assert!(
        journal
            .load()
            .await
            .expect("usage journal should load")
            .is_empty()
    );
}

#[tokio::test]
async fn assistant_messages_persist_the_cache_decision_and_requested_key() {
    struct CacheDecisionProvider;

    #[async_trait]
    impl Provider for CacheDecisionProvider {
        fn name(&self) -> &'static str {
            "cache-decision"
        }

        fn context_window(&self, _: &str) -> u64 {
            TEST_CONTEXT_WINDOW
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        fn cache_hint_policy(&self) -> mimir_provider::ProviderCacheHintPolicy {
            mimir_provider::ProviderCacheHintPolicy::openai_responses()
        }

        async fn complete(&self, _: CompletionRequest) -> mimir_types::Result<CompletionStream> {
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::spawn(async move {
                let events = [
                    StreamEvent::CacheDecision(mimir_types::CacheDecision {
                        transport: mimir_types::CacheTransport::Websocket,
                        websocket_reused: true,
                        continuation: mimir_types::CacheContinuation::Delta,
                        reset_reason: None,
                    }),
                    StreamEvent::ContentBlockStart {
                        index: 0,
                        block_type: "text".to_string(),
                        id: None,
                        name: None,
                        provider_data: serde_json::Value::Null,
                    },
                    StreamEvent::TextDelta {
                        index: 0,
                        text: "answer".to_string(),
                    },
                    StreamEvent::ContentBlockStop { index: 0 },
                    StreamEvent::MessageDelta {
                        stop_reason: Some(StopReason::EndTurn),
                        usage: Some(Usage {
                            input_tokens: 10,
                            output_tokens: 1,
                            ..Usage::default()
                        }),
                    },
                    StreamEvent::MessageStop,
                ];
                for event in events {
                    let _ = tx.send(event).await;
                }
            });
            Ok(CompletionStream::new(rx))
        }
    }

    let temp = tempfile::tempdir().unwrap();
    let agent = |memory| {
        Agent::builder()
            .provider(CacheDecisionProvider)
            .memory(memory)
            .session_id("cache-diagnostics")
            .model("model")
            .build()
            .unwrap()
    };
    let memory = || mimir_memory::JsonlSessionStore::with_cwd(temp.path(), temp.path());
    collect_stream_events(Arc::new(agent(memory())), "hello").await;

    let reopened = agent(memory());
    crate::runner::history::load_session_history_silent(&reopened)
        .await
        .unwrap();
    let Some(Message::Assistant(answer)) = reopened.messages().pop() else {
        panic!("the answer should be persisted last");
    };
    assert_eq!(
        answer.provider_data["cacheDecision"],
        serde_json::json!({
            "transport": "websocket",
            "websocket_reused": true,
            "continuation": "delta",
            "reset_reason": null,
        })
    );
    assert!(
        answer.provider_data["promptCacheKey"]
            .as_str()
            .is_some_and(|key| key.starts_with("mimir-primary-")),
        "{}",
        answer.provider_data
    );
}
