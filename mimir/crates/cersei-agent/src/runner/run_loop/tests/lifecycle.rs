#[tokio::test]
async fn dangling_started_run_is_reconciled_as_interrupted_without_wall_clock_math() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "interrupted-run",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::RunLifecycle(
                test_run_lifecycle("old-run", cersei_memory::RunLifecycleStatus::Started),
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
        .project_session("interrupted-run", cersei_memory::SessionLeafTarget::Default)
        .await
        .expect("reconciled run should project");
    let lifecycle = projection
        .run_lifecycle
        .as_ref()
        .expect("run should remain projected");
    assert_eq!(
        lifecycle.status,
        cersei_memory::RunLifecycleStatus::Interrupted
    );

    assert_eq!(
        lifecycle.terminal_cause,
        Some(crate::ExecutionTerminalCause::ParentCancelled)
    );
    assert_eq!(
        lifecycle.final_phase,
        Some(crate::ExecutionPhase::Unbounded)
    );
    assert_eq!(lifecycle.consumed_ms, 0);
    assert_eq!(lifecycle.model_calls, 0);
}

#[tokio::test]
async fn restored_auxiliary_usage_is_not_persisted_again_alongside_the_next_main_turn() {
    let memory = cersei_memory::JsonlSessionStore::temporary();
    let mut prior = test_run_lifecycle(
        "prior-run",
        cersei_memory::RunLifecycleStatus::Completed,
    );
    prior.auxiliary_usage = Usage {
        input_tokens: 30,
        output_tokens: 2,
        total_tokens: 32,
        ..Default::default()
    };
    memory
        .append_entries(
            "restored-usage",
            cersei_memory::SessionAppendParent::Active,
            &[cersei_memory::SessionAppendItem::RunLifecycle(prior)],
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
        .project_session(
            "restored-usage",
            cersei_memory::SessionLeafTarget::Default,
        )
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
        prompt_command_terminal_status(&Err(CerseiError::Cancelled)),
        PromptCommandStatus::Cancelled
    );
    assert_eq!(
        prompt_command_terminal_status(&Err(CerseiError::Tool("failed".to_string()))),
        PromptCommandStatus::Errored
    );
}

#[tokio::test]
async fn run_emits_sparse_execution_lifecycle_in_order() {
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
                Some(("started", snapshot.phase))
            }
            SessionEvent::Run(RunEvent::ExecutionPhaseChanged(snapshot)) => {
                Some(("phase", snapshot.phase))
            }
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) => {
                Some(("finished", summary.final_phase))
            }
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(
        execution_events,
        [
            ("started", crate::ExecutionPhase::Unbounded),
            ("finished", crate::ExecutionPhase::Unbounded),
        ]
    );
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

#[tokio::test]
async fn typed_file_change_advances_phase_event_and_next_request_context() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let provider = CreateThenEndProvider::default();
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(cersei_tools::file_create::CreateFileTool)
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
    let execution_events = events
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Run(RunEvent::ExecutionStarted(snapshot)) => {
                Some(("started", snapshot.phase))
            }
            SessionEvent::Run(RunEvent::ExecutionPhaseChanged(snapshot)) => {
                Some(("phase", snapshot.phase))
            }
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) => {
                Some(("finished", summary.final_phase))
            }
            _ => None,
        })
        .collect::<Vec<_>>();

    assert_eq!(
        execution_events,
        [
            ("started", crate::ExecutionPhase::Explore),
            ("phase", crate::ExecutionPhase::Implement),
            ("finished", crate::ExecutionPhase::Implement),
        ]
    );
    let requests = captured.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .instructions.request_local
            .as_deref()
            .is_some_and(|context| {
                context.contains("phase implement")
                    && context.contains("focus on the requested result using established evidence")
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
    let Some((request, total)) =
        events.iter().find_map(|event| {
            if let SessionEvent::Usage(UsageEvent::Cumulative {
                request, cumulative, ..
            }) = event
            {
                Some((request.clone(), cumulative.clone()))
            } else {
                None
            }
        })
    else {
        panic!("cumulative usage event should be emitted");
    };

    assert_eq!(total.input_tokens, 10);
    assert_eq!(total.output_tokens, 5);
    assert_eq!(total.reasoning_tokens, 0);
    assert_eq!(request.input_tokens, 10);
}

#[tokio::test]
async fn lifecycle_hooks_observe_model_turn_order_and_metadata() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let hook = LifecycleRecordingHook {
        events: vec![
            HookEvent::TurnStart,
            HookEvent::BeforeModelRequest,
            HookEvent::AfterModelResponse,
            HookEvent::TurnComplete,
        ],
        records: Arc::clone(&records),
        outcome: HookOutcome::no_op(),
    };
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .model("hook-model")
        .hook(hook)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("agent should complete");

    let records = records
        .lock()
        .expect("lifecycle hook records mutex should not be poisoned")
        .clone();
    let events = records
        .iter()
        .map(|record| record.event)
        .collect::<Vec<_>>();

    assert_eq!(
        events,
        vec![
            HookEvent::TurnStart,
            HookEvent::BeforeModelRequest,
            HookEvent::AfterModelResponse,
            HookEvent::TurnComplete,
        ]
    );
    assert!(records.iter().all(|record| record.turn == 1));
    assert!(records.iter().all(|record| record.message_count > 0));
    assert_eq!(records[1].model.as_deref(), Some("hook-model"));
    assert!(records[1].request_local_guidance.is_empty());
    assert_eq!(records[2].stop_reason, Some(StopReason::EndTurn));
    assert_eq!(records[3].stop_reason, Some(StopReason::EndTurn));
}

#[tokio::test]
async fn observe_only_lifecycle_hooks_do_not_short_circuit_on_action() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let blocking_hook = LifecycleRecordingHook {
        events: vec![HookEvent::TurnStart],
        records: Arc::clone(&records),
        outcome: HookOutcome::deny("ignored"),
    };
    let observing_hook = LifecycleRecordingHook {
        events: vec![HookEvent::TurnStart],
        records: Arc::clone(&records),
        outcome: HookOutcome::no_op(),
    };
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .hook(blocking_hook)
        .hook(observing_hook)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("agent should complete");

    let records = records
        .lock()
        .expect("lifecycle hook records mutex should not be poisoned");

    assert_eq!(records.len(), 2);
    assert!(
        records
            .iter()
            .all(|record| record.event == HookEvent::TurnStart)
    );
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
        CerseiError::Auth("missing credential".to_string()),
        CerseiError::ProviderStatus {
            status: 500,
            message: "failed".to_string(),
        },
        CerseiError::ProviderStream {
            failure: ProviderFailure::retryable("stalled", None),
        },
        CerseiError::RateLimit { retry_after: None },
        CerseiError::ContextOverflow {
            used: 10,
            limit: 5,
            breakdown: cersei_types::ContextTokenBreakdown::default(),
        },
    ];

    assert!(errors.iter().all(|error| {
        terminal_cause_for_error(error) == cersei_types::ExecutionTerminalCause::ProviderFailure
    }));
}
