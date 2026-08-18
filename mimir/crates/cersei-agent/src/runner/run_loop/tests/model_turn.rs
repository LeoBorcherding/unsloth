#[tokio::test(start_paused = true)]
async fn finalization_transitions_remove_status_reminder_guidance() {
    let mut request_kind = ModelRequestKind::Ordinary;
    let mut guidance = vec![RequestGuidance::StatusReminder];
    let mut names = guidance_trace_names(&guidance);

    enter_finalization(&mut request_kind, &mut guidance, &mut names, None);
    assert_eq!(guidance, vec![RequestGuidance::Finalization]);
    assert_eq!(names, vec!["finalization"]);

    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    tokio::time::advance(Duration::from_secs(95)).await;
    assert!(execution.snapshot().work_cutoff_reached);
    request_kind = ModelRequestKind::Ordinary;
    guidance = vec![RequestGuidance::StatusReminder];
    names = guidance_trace_names(&guidance);

    promote_to_finalization(&execution, &mut request_kind, &mut guidance, &mut names);
    assert_eq!(guidance, vec![RequestGuidance::Finalization]);
    assert_eq!(names, vec!["finalization"]);
}
#[test]
fn max_tokens_in_finalization_continues_only_for_goals() {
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
    );
    let mut goal = StreamingRunState::new(
        &agent,
        &input,
        CancellationToken::new(),
        active_code_selection(),
    );

    assert_eq!(
        handle_max_tokens_stop(&mut ordinary, ModelRequestKind::Finalization, false),
        TurnAction::Break
    );
    assert_eq!(
        handle_max_tokens_stop(&mut goal, ModelRequestKind::Finalization, true),
        TurnAction::ContinueImmediately
    );
}



#[tokio::test]
async fn completed_run_preparation_changes_the_next_provider_request() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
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

    let raw_task = format!("{}AUTO_RAW_TAIL", "raw history ".repeat(4_000));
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
            cersei_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("automatic projection should load");
    assert!(projection.projected_entries.iter().any(|entry| {
        matches!(entry, cersei_memory::ProjectedSessionEntry::Compaction(compaction)
            if compaction.compaction.trigger
                == cersei_memory::SessionCompactionTrigger::Automatic)
    }));

    let transcript = memory
        .load_transcript("automatic-request-projection")
        .await
        .expect("full transcript should load");
    let visible_context = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::message)
        .map(Message::display_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(visible_context.contains("AUTO_RAW_TAIL"));
    assert!(visible_context.contains("automatic next task"));
    assert_eq!(agent.usage().input_tokens, 232_000);
    assert_eq!(agent.usage().output_tokens, 10);
}
#[tokio::test]
async fn accepted_plan_intent_is_request_local_system_text() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .system_prompt("base")
        .build()
        .expect("agent should build");

    run_agent(
        &agent,
        RunInput::accepted_plan_artifact(
            "# Plan\nShip the typed plan protocol",
            crate::AcceptedPlanContext::CurrentSession,
            cersei_types::PlanArtifactIdentity::new("typed-plan", "typed-plan", "typed plan"),
        ),
    )
    .await
    .expect("agent should complete");

    let requests = captured.requests();
    let system = requests[0]
        .instructions.request_local
        .as_deref()
        .expect("accepted plan intent should be system text");
    assert!(system.contains("base"));
    assert!(system.contains("The user accepted the saved plan"));
    assert!(system.contains("[CURRENT_SESSION_PLAN]\n# Plan\nShip the typed plan protocol"));
    assert!(system.contains("You are operating in [CODE] mode."));
    assert!(!system.contains("Selected-mode set"));
    assert!(agent.messages().iter().all(|message| {
        !message
            .display_text()
            .contains("# Plan\nShip the typed plan protocol")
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
async fn max_tokens_continuation_is_request_local_system_text() {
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
        requests[1]
            .instructions.request_local
            .as_deref()
            .is_some_and(|system| system.contains("Continue from exactly where you stopped."))
    );
    assert!(agent.messages().iter().all(|message| {
        !message
            .display_text()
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
    assert!(snapshots.len() >= 3, "user, request, and assistant mutations emit usage");
    assert!(snapshots.windows(2).all(|pair| {
        pair[1].usage.used_prompt_tokens >= pair[0].usage.used_prompt_tokens
    }));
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
                request_token_anchor: Some(cersei_types::RequestTokenAnchor {
                    confirmed_prompt_tokens: 200_000,
                    local_prompt_tokens: 1,
                    local_messages_tokens: 1,
                }),

                ..MessageMetadata::default()
            },
        ),
        Message::tool_result("call", "shell", "trailing output ".repeat(100), false),
    ];
    let bundle = request::CompletionRequestBundle {
        message_count: request.messages.len(),
        model: "model".to_string(),
        request,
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
}

#[tokio::test(start_paused = true)]
async fn provider_cutoff_preempts_late_overflow_and_rebuilds_finalization() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = ContextOverflowCheckpointProvider::crossing_cutoff();
    let messages = active_checkpoint_history();
    persist_active_checkpoint_history(&memory, "overflow-checkpoint", &messages).await;
    let agent = Agent::builder()
        .provider(provider.clone())
        .memory(memory.clone())
        .session_id("overflow-checkpoint")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(64);
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());

    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    let (response, request_kind) = stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &active_code_selection(),
        &execution,
        ModelRequestKind::Ordinary,
        &graceful_cancel,
    )
    .await
    .expect("checkpoint rebuild should recover provider overflow");

    assert_eq!(response.stop_reason, StopReason::EndTurn);
    assert_eq!(request_kind, ModelRequestKind::Finalization);
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].tools, requests[1].tools);
    assert_eq!(
        requests[1].options.tool_choice,
        cersei_provider::ToolChoice::None
    );
    assert_eq!(requests[1].max_tokens, FINALIZATION_MAX_TOKENS);
    assert!(
        requests[1]
            .instructions.request_local
            .as_deref()
            .is_some_and(|system| { system.contains("Finalize now in one concise response") })
    );
    assert_eq!(
        requests[1].messages.len(),
        requests[0].messages.len(),
        "the work cutoff must preempt a provider failure that would arrive in reserve"
    );
    assert_eq!(
        memory
            .load_transcript("overflow-checkpoint")
            .await
            .expect("transcript should load")
            .entries
            .iter()
            .filter(|entry| entry.compaction().is_some())
            .count(),
        0
    );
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
        .with_messages(vec![cersei_types::Message::user("x".repeat(600_000))])
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(64);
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
        ModelRequestKind::Ordinary,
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
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .on_event(move |event| {
                if let SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) = event {
                    recorded_retries.lock().unwrap().push(retry.clone());
                }
            })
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
    let first_state = requests[0].instructions.request_local.as_deref().unwrap_or_default();
    let retry_state = requests[1].instructions.request_local.as_deref().unwrap_or_default();
    assert!(first_state.contains("0s elapsed"));
    assert_eq!(first_state, retry_state);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ModelRetryScheduled(retry))
                if retry.attempt == 1 && retry.max_attempts == 1
        )
    }));
    let retries = handler_retries.lock().unwrap();
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0].attempt, 1);
    assert_eq!(retries[0].max_attempts, 1);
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
            .any(|event| { matches!(event, SessionEvent::Run(RunEvent::Error(_))) })
    );
}

#[tokio::test]
async fn silent_stream_error_is_retried_once_then_persisted() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let provider = AlwaysRetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let retries = Arc::new(Mutex::new(Vec::new()));
    let recorded_retries = Arc::clone(&retries);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("retry-budget-exhausted")
            .on_event(move |event| {
                if let SessionEvent::Run(RunEvent::ModelRetryScheduled(retry)) = event {
                    recorded_retries.lock().unwrap().push(retry.clone());
                }
            })
            .build()
            .expect("agent should build"),
    );

    let error = run_agent(&agent, RunInput::new("retry until exhausted"))
        .await
        .expect_err("retry budget should eventually surface provider failure");

    assert!(matches!(error, CerseiError::ProviderStream { .. }));
    assert_eq!(captured.requests().len(), 2);
    {
        let retries = retries.lock().unwrap();
        assert_eq!(retries.len(), 1);
        assert!(retries.iter().all(|retry| retry.max_attempts == 1));
    }

    let transcript = memory
        .load_transcript("retry-budget-exhausted")
        .await
        .expect("raw transcript should load after exhausted retry");
    let stored = transcript
        .entries
        .iter()
        .filter_map(cersei_memory::SessionEntry::message)
        .collect::<Vec<_>>();
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].display_text(), "retry until exhausted");
    let Message::Assistant(assistant) = stored[1] else {
        panic!("expected final failed assistant message");
    };
    assert_eq!(assistant.stop_reason, Some(StopReason::Error));
    assert!(stored[1].display_text().contains("transient provider outage"));
}

#[tokio::test]
async fn retryable_stream_error_after_model_progress_is_not_retried() {
    let provider = ProgressThenRetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(agent, "hello").await;

    assert_eq!(captured.requests().len(), 1);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Stream(crate::events::StreamEvent::TextDelta { text, .. }) if text == "partial"
        )
    }));
    assert!(
        events
            .iter()
            .any(|event| { matches!(event, SessionEvent::Run(RunEvent::Error(_))) })
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, SessionEvent::Run(RunEvent::ModelRetryScheduled(_)))),
        "an emitted partial response must never be replayed"
    );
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
async fn reserve_issues_one_tool_restricted_clamped_finalization_turn() {
    let provider = AdvanceThenFinalizeProvider::default();
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(FastTool)
        .max_tokens(8_192)
        .build()
        .expect("agent should build");
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let output = run_agent(
        &agent,
        RunInput::new("complete the task").with_execution_window(window),
    )
    .await
    .expect("finalization should complete");

    assert!(
        output.tool_calls.is_empty(),
        "the ordinary tool request must not execute after reserve begins"
    );

    let requests = captured.requests();
    assert_eq!(requests.len(), 2, "only one finalization turn is allowed");
    assert!(!requests[0].tools.is_empty());
    assert_eq!(requests[0].tools, requests[1].tools);
    assert_eq!(
        requests[1].options.tool_choice,
        cersei_provider::ToolChoice::None
    );
    assert!(
        !requests[1].messages.iter().any(|message| message
            .as_tool_result()
            .is_some_and(|result| { result.tool_name == "FastTool" })),
        "provider setup that crosses the cutoff must not admit its late tool call"
    );
    assert_eq!(requests[1].max_tokens, FINALIZATION_MAX_TOKENS);
    assert!(
        requests[1]
            .instructions.request_local
            .as_deref()
            .is_some_and(|system| { system.contains("Finalize now in one concise response") })
    );
    assert!(
        requests[1]
            .instructions.request_local
            .as_deref()
            .is_some_and(|context| {
                context.contains("phase reserve") && context.contains("9s remaining")
            })
    );
    assert_eq!(output.turns, 1);
    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert_eq!(output.message.display_text(), "finalized result");
}

#[tokio::test(start_paused = true)]
async fn silent_model_stream_is_retried_once_then_terminates() {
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
            .saturating_mul(2)
            .saturating_add(Duration::from_secs(2))
    );
    assert_eq!(provider.calls(), 2, "silence gets exactly one retry");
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
        request::MODEL_PROGRESS_TIMEOUT.saturating_add(Duration::from_secs(2))
    );
}

#[tokio::test(start_paused = true)]
async fn stream_deadline_preserves_prose_and_discards_incomplete_tool_json() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let (event_tx, _event_rx) = mpsc::channel(16);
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
        boundary: crate::execution::ExecutionBoundary::HardDeadline,
    };

    let result = request::collect_stream_response(
        &agent,
        CompletionStream::new(stream_rx),
        StreamAccumulator::new(),
        request::StreamRequestContext {
            grant: Some(grant),
            event_tx: &event_tx,
            control_rx: &mut control_rx,
            turn: 1,
            run_cancel: &run_cancel,
            graceful_cancel: &graceful_cancel,
            model: "test-model",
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
#[tokio::test(start_paused = true)]
async fn tool_use_boundaries_execute_only_admitted_calls_and_stop_finalization() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .tool(FastTool)
        .build()
        .expect("agent should build");
    let response = || CompletionResponse {
        message: Message::assistant_blocks(vec![cersei_types::ContentBlock::ToolCall {
            id: "boundary-tool".to_string(),
            name: "FastTool".to_string(),
            arguments: serde_json::json!({}),

            provider_data: serde_json::Value::Null,
            provider_metadata: cersei_types::ProviderMetadata::default(),
        }]),
        usage: Usage::default(),
        stop_reason: StopReason::ToolUse,
    };
    let (event_tx, _event_rx) = mpsc::channel(64);

    let ordinary_execution = ExecutionController::new(None);
    let mut ordinary = StreamingRunState::new(
        &agent,
        &RunInput::new("ordinary tool use"),
        CancellationToken::new(),
        active_code_selection(),
    );
    assert_eq!(
        handle_tool_use_stop(
            &agent,
            &event_tx,
            &mut ordinary,
            1,
            &response(),
            ModelRequestKind::Ordinary,
            &ordinary_execution,
        )
        .await
        .expect("ordinary tool use should execute"),
        TurnAction::ContinueImmediately
    );
    assert_eq!(ordinary.tool_calls.len(), 1);

    let mut finalization = StreamingRunState::new(
        &agent,
        &RunInput::new("finalization tool use"),
        CancellationToken::new(),
        active_code_selection(),
    );
    assert_eq!(
        handle_tool_use_stop(
            &agent,
            &event_tx,
            &mut finalization,
            2,
            &response(),
            ModelRequestKind::Finalization,
            &ordinary_execution,
        )
        .await
        .expect("finalization tool use should execute before stopping"),
        TurnAction::Break
    );
    assert_eq!(finalization.tool_calls.len(), 1);

    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let cutoff_execution = ExecutionController::new(Some(&window));
    tokio::time::advance(Duration::from_secs(95)).await;
    assert!(cutoff_execution.snapshot().work_cutoff_reached);
    let mut cutoff = StreamingRunState::new(
        &agent,
        &RunInput::new("late tool use"),
        CancellationToken::new(),
        active_code_selection(),
    );
    assert_eq!(
        handle_tool_use_stop(
            &agent,
            &event_tx,
            &mut cutoff,
            3,
            &response(),
            ModelRequestKind::Ordinary,
            &cutoff_execution,
        )
        .await
        .expect("cutoff tool use should be recorded without execution"),
        TurnAction::ContinueImmediately
    );
    assert!(cutoff.tool_calls.is_empty());
}



#[tokio::test(start_paused = true)]
async fn retry_refusal_reports_finalization_boundary() {
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(100),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));
    tokio::time::advance(Duration::from_secs(84)).await;

    let error = CerseiError::Provider("HTTP 503: overloaded".to_string());
    let plan = retry_plan(&error, false, 0, false).expect("provider error should be retryable");
    let reason = retry_refusal_reason(&execution, ModelRequestKind::Ordinary, &error, plan)
        .expect("retry should be refused");

    assert!(reason.contains("Skipped provider retry 1"));
    assert!(reason.contains("finalization reserve"));

    let silent_error = CerseiError::ProviderStream {
        failure: ProviderFailure::retryable("stream stalled", None),
    };
    let silent_plan = retry_plan(&silent_error, false, 3, false)
        .expect("silent retry budget must be independent");
    assert!(matches!(silent_plan.request, RetryRequest::Unchanged));
    assert!(
        retry_refusal_reason(
            &execution,
            ModelRequestKind::Ordinary,
            &silent_error,
            silent_plan,
        )
        .is_some(),
        "silent retries must still honor the execution boundary"
    );
}
