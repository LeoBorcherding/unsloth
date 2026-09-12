fn prompt_context(
    content: &str,
) -> mimir_tools::prompt_context::PromptContextRegistry {
    let registry = mimir_tools::prompt_context::PromptContextRegistry::new();
    registry
        .add_section(
            mimir_tools::prompt_context::PromptOwner::native("mimir.test"),
            mimir_tools::prompt_context::PromptSectionSpec {
                local_name: "guidelines".to_string(),
                content: content.to_string(),
                stability: mimir_tools::prompt_context::PromptStability::Stable,
                layer: mimir_tools::prompt_context::PromptLayer::Project,
                order: 0,
            },
        )
        .unwrap();
    registry
}


#[tokio::test]
async fn mode_selection_only_session_history_restore_remembers_mode_selection() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let selection = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    );
    memory
        .append_entries(
            "selection-only-session",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::SelectedMode(selection)],
        )
        .await
        .expect("selection should persist");
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory)
        .session_id("selection-only-session")
        .build()
        .expect("agent should build");

    super::super::history::load_session_history_silent(&agent)
        .await
        .expect("history should load");

    assert_eq!(agent.selected_mode(), Some(selection));
    assert_eq!(agent.mode(), SessionMode::Build);
}

#[tokio::test]
async fn default_build_selection_overrides_incompatible_persisted_plan_selection() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "persisted-plan-session",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::SelectedMode(
                selected_mode(
                    crate::turn_mode::TurnMode::Plan,
                    crate::turn_mode::ModeSelectionOrigin::Persisted,
                ),
            )],
        )
        .await
        .expect("selection should persist");
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory)
        .session_id("persisted-plan-session")
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("continue in build mode"))
        .await
        .expect("agent should complete");

    assert_eq!(agent.mode(), SessionMode::Build);
    assert_eq!(agent.selected_mode(), Some(active_code_selection()));
}

#[tokio::test]
#[expect(clippy::too_many_lines, reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together")]
async fn normal_prompt_routes_after_loading_persisted_mode_selection() {

    let temp = tempfile::tempdir().expect("usage journal tempdir");
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let selection = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Chat),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    );
    memory
        .append_entries(
            "persisted-chat-session",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::SelectedMode(selection)],
        )
        .await
        .expect("selection should persist");
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router_provider),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .memory(memory)
            .session_id("persisted-chat-session")

            .root_session_id("root-session")
            .shared_usage_journal(Arc::clone(&journal))
            .model("main-model")
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(Arc::clone(&agent), "continue").await;

    assert_eq!(captured_router.requests().len(), 1);
    let router_request = &captured_router.requests()[0];
    let router_context = router_request.messages[0].display_text();
    assert!(router_context.contains("Current mode: [CHAT]"));
    assert!(
        router_request
            .options
            .cache_affinity
            .prompt_cache_key
            .as_deref()
            .is_some_and(|key| key.starts_with("mimir-classifier-"))
    );
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::Usage(crate::events::UsageEvent::Cumulative { .. })
    )));
    assert!(
        router_request
            .options
            .cache_affinity
            .provider_session_id
            .as_deref()
            .is_some_and(|key| key.starts_with("mimir-classifier-"))
    );
    assert_eq!(captured.requests().len(), 1);
    assert_eq!(
        agent.selected_mode(),
        Some(selected_mode(
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
            crate::turn_mode::ModeSelectionOrigin::Router,
        ))
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) if summary.model_calls == 2
        )
    }));

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if *selected == selected_mode(
                    crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
                    crate::turn_mode::ModeSelectionOrigin::Router,
                )
        )
    }));

    let records = journal.load().await.expect("usage journal should load");
    assert_eq!(records.len(), 2);
    let classifier = records
        .iter()
        .find(|record| record.source == mimir_memory::UsageSource::Classifier)
        .expect("classifier fact should be recorded");
    assert_eq!(classifier.provider, "static-text");
    assert_eq!(classifier.model, "router-model");
    assert_eq!(classifier.root_session_id, "root-session");
    assert_eq!(classifier.session_id, "persisted-chat-session");
    let main = records
        .iter()
        .find(|record| record.source == mimir_memory::UsageSource::Main)
        .expect("main fact should be recorded");
    assert_eq!(main.provider, "capture");
    assert_eq!(main.model, "main-model");
}

#[tokio::test]
async fn hidden_subagent_completion_reuses_enabled_brainstorm_without_side_effects() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let selection = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    );
    persist_test_mode(&memory, "completion-reuse", selection).await;
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .memory(memory.clone())
            .session_id("completion-reuse")
            .brainstorm_mode_enabled(true)
            .build()
            .expect("agent should build"),
    );
    let classifier_calls_before = captured_router.requests().len();

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::subagent_completion_follow_up([completed_subagent()]),
    )
    .await;

    assert_eq!(captured_router.requests().len(), classifier_calls_before);
    assert_eq!(captured.requests().len(), 1);
    assert!(
        captured.requests()[0]
            .instructions.request_local
            .as_deref()
            .is_some_and(|system| system.contains("You are operating in [BRAINSTORM] mode."))
    );
    assert_eq!(agent.selected_mode(), Some(selection));
    assert!(
        events
            .iter()
            .all(|event| { !matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { .. })) })
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ExecutionFinished(summary)) if summary.model_calls == 1
        )
    }));

    let transcript = memory
        .load_transcript("completion-reuse")
        .await
        .expect("transcript should load");
    assert_eq!(
        transcript
            .entries
            .iter()
            .filter(|entry| entry.selected_mode().is_some())
            .count(),
        1
    );
}

#[tokio::test]
async fn visible_continue_still_reroutes_an_active_mode() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .brainstorm_mode_enabled(true)
            .build()
            .expect("agent should build"),
    );
    agent.remember_selected_mode(selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    ));

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::continue_task("Apply the completed subagent findings"),
    )
    .await;

    assert_eq!(captured_router.requests().len(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert!(
        captured.requests()[0]
            .instructions.request_local
            .as_deref()
            .is_some_and(|system| system.contains("You are operating in [CODE] mode."))
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if selected.mode()
                    == crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code)
        )
    }));
}

#[tokio::test]
async fn hidden_subagent_completion_reroutes_when_brainstorm_is_disabled() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );
    agent.remember_selected_mode(selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    ));

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::subagent_completion_follow_up([completed_subagent()]),
    )
    .await;

    assert_eq!(captured_router.requests().len(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if selected.mode()
                    == crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code)
        )
    }));
}

#[tokio::test(start_paused = true)]
async fn mode_router_obeys_hard_deadline_and_counts_admitted_call() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = PendingProvider::default();
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(10),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let events = collect_stream_events_input(
        agent,
        RunInput::new("route within deadline").with_execution_window(window),
    )
    .await;

    assert_eq!(captured_router.calls(), 1);
    assert!(captured.requests().is_empty());
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ExecutionFinished(summary))
                if summary.model_calls == 1
                    && summary.terminal_cause == crate::ExecutionTerminalCause::Deadline
        )
    }));
}

#[tokio::test(start_paused = true)]
async fn classifier_deadline_preserves_observed_usage_once() {
    let temp = tempfile::tempdir().expect("usage journal tempdir");
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router = UsageThenPendingProvider::default();
    let captured_router = router.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .memory(memory.clone())
            .shared_usage_journal(Arc::clone(&journal))
            .root_session_id("root-session")
            .session_id("classifier-deadline")
            .model("main-model")
            .build()
            .expect("agent should build"),
    );
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(10),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::new("route within deadline").with_execution_window(window),
    )
    .await;

    assert_eq!(captured_router.calls(), 1);
    assert!(captured.requests().is_empty());
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(RunEvent::ExecutionFinished(summary))
                if summary.terminal_cause == crate::ExecutionTerminalCause::Deadline
        )
    }));
    let expected = Usage {
        input_tokens: 17,
        output_tokens: 3,
        total_tokens: 20,
        ..Usage::default()
    };
    assert_eq!(agent.auxiliary_usage(), expected);
    assert_eq!(agent.usage(), expected);
    let projection = memory
        .project_session(
            "classifier-deadline",
            mimir_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("session projection should load");
    assert_eq!(projection.usage, expected);
    let records = journal.load().await.expect("usage journal should load");
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].source, mimir_memory::UsageSource::Classifier);
    assert_eq!(records[0].provider, "usage-then-pending");
    assert_eq!(records[0].model, "router-model");
    assert_eq!(records[0].usage, expected);
}

#[test]
fn auto_routed_build_prompt_intents_are_not_request_local_locks() {
    for input in [
        RunInput::new("fresh"),
        RunInput::ask_mode("explain it"),
        RunInput::continue_task("fix it"),
        RunInput::new("new constraint").realtime_follow_up(),
    ] {
        assert!(request_local_mode_selection(&input, SessionMode::Build).is_none());
    }

    let brainstorm = RunInput::new("brainstorm explicitly").with_task_intent(TaskIntent::Mode {
        mode: crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Brainstorm),
    });
    let (selection, origin) = request_local_mode_selection(&brainstorm, SessionMode::Build)
        .expect("explicit Brainstorm should remain explicit");
    assert_eq!(
        selection.single_mode(),
        Some(crate::turn_mode::TurnMode::Build(
            crate::turn_mode::BuildSubmode::Brainstorm
        ))
    );
    assert_eq!(origin, crate::turn_mode::ModeSelectionOrigin::Requested);

    let plan = RunInput::new("draft a plan").with_task_intent(TaskIntent::PlanDraft);
    let (selection, origin) = request_local_mode_selection(&plan, SessionMode::Build)
        .expect("explicit Plan should remain explicit");
    assert_eq!(
        selection.single_mode(),
        Some(crate::turn_mode::TurnMode::Plan)
    );
    assert_eq!(origin, crate::turn_mode::ModeSelectionOrigin::Requested);
}

#[tokio::test]
async fn failed_test_fix_continuation_reroutes_to_code_with_edit_tools() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .checkpoint(
            "failed-test-continuation",
            &[Message::user("run the tests")],
            &[],
        )
        .await
        .expect("history should checkpoint");
    let persisted = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::RunVerify),
        crate::turn_mode::ModeSelectionOrigin::Persisted,
    );
    memory
        .append_entries(
            "failed-test-continuation",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::SelectedMode(persisted)],
        )
        .await
        .expect("selection should persist");
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router_provider),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .tool(mimir_tools::anchor_edit::EditFileTool)
            .memory(memory)
            .session_id("failed-test-continuation")
            .build()
            .expect("agent should build"),
    );
    agent.runtime.tools.tool_runtime.record_runtime_observation(
        mimir_tools::RuntimeObservation::new(
            mimir_tools::RuntimeObservationKind::Shell,
            "shell",
            "shell exited 101: cargo test -p mimir-agent",
        )
        .with_error(true),
    );

    let events =
        collect_stream_events_input(Arc::clone(&agent), RunInput::continue_task("fix it")).await;

    let router_requests = captured_router.requests();
    assert_eq!(router_requests.len(), 1);
    let routing_context = router_requests[0].messages[0].display_text();
    assert!(routing_context.contains("Request kind: continue"));
    assert!(routing_context.contains("Current mode: [RUN_VERIFY]"));
    assert!(routing_context.contains("Latest command outcome: failed"));
    assert!(routing_context.contains("cargo test -p mimir-agent"));
    assert!(
        captured.requests()[0]
            .tools
            .iter()
            .any(|tool| tool.name == mimir_tools::tool_names::EDIT_FILE)
    );
    let selected = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
        crate::turn_mode::ModeSelectionOrigin::Router,
    );
    assert_eq!(agent.selected_mode(), Some(selected));
    assert!(events.iter().any(|event| {
        matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { selected: event_selection, .. }) if *event_selection == selected)
    }));
}

#[tokio::test]
async fn realtime_follow_up_is_routed_from_the_latest_request() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let router_provider = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router_provider),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );

    collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::new("apply this constraint").realtime_follow_up(),
    )
    .await;

    assert_eq!(captured_router.requests().len(), 1);
    assert!(
        captured_router.requests()[0].messages[0]
            .display_text()
            .contains("Request kind: realtime_follow_up")
    );
    assert_eq!(
        agent.selected_mode(),
        Some(selected_mode(
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
            crate::turn_mode::ModeSelectionOrigin::Router,
        ))
    );
}

#[tokio::test]
async fn explanation_only_ask_follow_up_can_route_to_investigate() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = StaticTextProvider::new("MODE: [INVESTIGATE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router_provider),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .build()
            .expect("agent should build"),
    );
    agent.runtime.tools.tool_runtime.record_runtime_observation(
        mimir_tools::RuntimeObservation::new(
            mimir_tools::RuntimeObservationKind::Shell,
            "shell",
            "shell exited 101: cargo test",
        )
        .with_error(true),
    );

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::ask_mode("explain why the test failed"),
    )
    .await;

    let selection = selected_mode(
        crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Investigate),
        crate::turn_mode::ModeSelectionOrigin::Router,
    );
    assert_eq!(captured_router.requests().len(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert_eq!(agent.selected_mode(), Some(selection));
    assert!(events.iter().any(|event| {
        matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. }) if *selected == selection)
    }));
}

#[tokio::test]
async fn default_build_selection_is_reused_for_tool_loop_and_compatible_followup() {
    let provider = FastToolThenEndProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .tool(FastTool)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("go ahead?"))
        .await
        .expect("agent should complete");

    assert_eq!(provider.calls(), 2);
    assert_eq!(output.tool_calls.len(), 1);
    assert_eq!(
        agent
            .selected_mode()
            .expect("selection should be remembered"),
        active_code_selection()
    );

    let followup = run_agent(&agent, RunInput::new("continue"))
        .await
        .expect("agent should complete");

    assert_eq!(provider.calls(), 3);
    assert!(followup.tool_calls.is_empty());
}


#[tokio::test]
async fn rewritten_model_tool_input_is_authoritative_in_memory_storage_and_followup() {
    fn tool_input(messages: &[mimir_types::Message]) -> Option<serde_json::Value> {
        messages.iter().find_map(|message| {
            message.content_blocks().into_iter().find_map(|block| match block {
                mimir_types::ContentBlock::ToolCall {
                    id, arguments, ..
                } if id == "tool-call-1" => Some(arguments),
                _ => None,
            })
        })
    }

    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = FastToolThenEndProvider::default();
    let interception = crate::AgentInterception::default();
    let rewrite = interception.intercept_tool_pre_execution(
        crate::InterceptionOwner::native("model-input-authority"),
        crate::InterceptionPlacement::Normal,
        |mut candidate| async move {
            assert_eq!(candidate.input, serde_json::json!({}));
            candidate.input = serde_json::json!({ "effective": true });
            Ok(crate::ToolPreExecutionOutcome::Continue(candidate))
        },
    );
    let agent = Agent::builder()
        .provider(provider.clone())
        .tool(FastTool)
        .memory(memory.clone())
        .session_id("effective-model-tool-input")
        .agent_interception(interception)
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::new("use the tool"))
        .await
        .expect("agent should complete");
    let effective = serde_json::json!({ "effective": true });

    assert_eq!(output.tool_calls[0].input, effective);
    assert_eq!(tool_input(&agent.messages()), Some(effective.clone()));
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(tool_input(&requests[1].messages), Some(effective.clone()));
    let stored = memory
        .load("effective-model-tool-input")
        .await
        .expect("effective history should load");
    assert_eq!(tool_input(&stored), Some(effective));
    drop(rewrite);
}

#[tokio::test]
async fn routed_run_verify_keeps_write_tools_visible_and_invocable() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let provider = CreateThenEndProvider::default();
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .mode_router(
                Arc::new(StaticTextProvider::new("MODE: [RUN_VERIFY]")),
            "router-model",
            mimir_provider::ProviderOptions::default(),
        )
        .tool(mimir_tools::file_write::WriteFileTool)
        .tool(mimir_tools::anchor_edit::EditFileTool)
        .working_dir(temp.path())
        .build()
        .expect("agent should build");

    let output = run_agent(&agent, RunInput::code_task("run the tests"))
        .await
        .expect("agent should complete");
    let requests = captured.requests();
    let first_tool_names = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<Vec<_>>();

    assert!(first_tool_names.contains(&mimir_tools::tool_names::WRITE_FILE));
    assert!(first_tool_names.contains(&mimir_tools::tool_names::EDIT_FILE));
    assert_eq!(
        agent.selected_mode(),
        Some(selected_mode(
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::RunVerify),
            crate::turn_mode::ModeSelectionOrigin::Router,
        ))
    );
    assert_eq!(output.tool_calls.len(), 1);
    assert!(
        !output.tool_calls[0].is_error,
        "{}",
        output.tool_calls[0].result
    );
    assert!(temp.path().join("forbidden.txt").exists());
}

#[tokio::test]
async fn routed_code_candidates_keep_write_tools_visible() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .mode_router(
                Arc::new(StaticTextProvider::new("MODE: [CODE]")),
            "router-model",
            mimir_provider::ProviderOptions::default(),
        )
        .tool(mimir_tools::file_write::WriteFileTool)
        .tool(mimir_tools::anchor_edit::EditFileTool)
        .build()
        .expect("agent should build");
    let input = RunInput::code_task("implement the change");

    run_agent(&agent, input)
        .await
        .expect("agent should complete");
    let requests = captured.requests();
    let first_tool_names = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<Vec<_>>();

    assert!(first_tool_names.contains(&mimir_tools::tool_names::WRITE_FILE));
    assert!(first_tool_names.contains(&mimir_tools::tool_names::EDIT_FILE));
    assert_eq!(
        agent.selected_mode(),
        Some(selected_mode(
            crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
            crate::turn_mode::ModeSelectionOrigin::Router,
        ))
    );
}

#[tokio::test]
async fn router_selects_code_task_tools_for_fresh_build_request() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = StaticTextProvider::new("MODE: [CODE]");
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(mimir_tools::status_update::StatusUpdateTool)
            .mode_router(
                Arc::new(router_provider),
                "router-model",
                mimir_provider::ProviderOptions {
                    thinking_budget: Some(1_234),
                    reasoning_effort: Some(mimir_provider::registry::ReasoningEffort::Medium),
                    ..mimir_provider::ProviderOptions::default()
                },
            )
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(Arc::clone(&agent), "implement the feature").await;
    let requests = captured.requests();
    let router_requests = captured_router.requests();

    assert_eq!(router_requests.len(), 1);
    assert_eq!(requests.len(), 1);
    assert_eq!(router_requests[0].options.thinking_budget, Some(1_234));
    assert_eq!(
        router_requests[0].options.reasoning_effort,
        Some(mimir_provider::registry::ReasoningEffort::Medium)
    );
    let router_user_message = router_requests[0].messages[0].display_text();
    assert!(router_user_message.contains("## CURRENT USER REQUEST\nimplement the feature"));
    assert!(router_user_message.contains("Current mode: none"));
    assert!(!router_user_message.contains("## RECENT TASK TRANSCRIPT"));
    let first_tools = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<Vec<_>>();
    assert!(first_tools.contains(&mimir_tools::tool_names::UPDATE_STATUS));
    assert!(
        requests[0]
            .instructions.request_local
            .as_deref()
            .is_some_and(|system| { system.contains("You are operating in [CODE] mode.") })
    );
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if *selected == selected_mode(
                    crate::turn_mode::TurnMode::Build(crate::turn_mode::BuildSubmode::Code),
                    crate::turn_mode::ModeSelectionOrigin::Router,
                )
        )
    }));
}

#[tokio::test]
async fn router_failure_records_observed_usage_before_defaulting() {
    let temp = tempfile::tempdir().expect("usage journal tempdir");
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let router_provider = ProgressThenRetryableStreamErrorProvider::default();
    let captured_router = router_provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .mode_router(
                Arc::new(router_provider),
                "router-model",
                mimir_provider::ProviderOptions::default(),
            )
            .shared_usage_journal(Arc::clone(&journal))
            .root_session_id("root-session")
            .session_id("router-failure-session")
            .model("main-model")
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(Arc::clone(&agent), "implement the feature").await;

    assert_eq!(captured_router.requests().len(), 1);
    assert_eq!(captured.requests().len(), 1);
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Run(crate::events::RunEvent::Status(status))
                if status.contains("Mode router failed; using default mode selection")
        )
    }));
    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. })
                if *selected == active_code_selection()
        )
    }));

    let usage = agent.usage();
    assert_eq!(usage.input_tokens, 40);
    assert_eq!(usage.output_tokens, 12);
    assert_eq!(usage.cache_read_tokens, 20);
    assert_eq!(usage.total_tokens, 52);
    let records = journal.load().await.expect("usage journal should load");
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].source, mimir_memory::UsageSource::Classifier);
    assert_eq!(records[0].usage.input_tokens, 30);
    assert_eq!(records[0].usage.output_tokens, 7);
    assert_eq!(records[1].source, mimir_memory::UsageSource::Main);
}

#[tokio::test]
async fn matching_acceptance_pack_is_injected_only_into_request_guidance() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .prompt_context_registry(prompt_context(
            "project instructions remain authoritative",
        ))
        .build()
        .expect("agent should build");

    run_agent(
        &agent,
        RunInput::code_task("Fix the responsive React checkout page and inspect it in a browser"),
    )
    .await
    .expect("agent should complete");

    let request = &captured.requests()[0];
    let request_local = request.instructions.request_local.as_deref().expect("request local");
    assert!(request_local.contains("<request_local_guidance>"));
    assert!(request_local.contains("[frontend_visual_verification]"));
    assert!(
        request_local.contains("Explicit user requirements and project instructions have higher priority")
    );
    assert!(
        !request
            .instructions
            .stable
            .as_deref()
            .unwrap_or_default()
            .contains("[frontend_visual_verification]")
    );
    assert!(agent.messages().iter().all(|message| {
        !message
            .display_text()
            .contains("[frontend_visual_verification]")
    }));
}

#[tokio::test]
async fn role_prompt_is_separate_from_project_guidelines() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .prompt_context_registry(prompt_context("project instructions"))
        .role_prompt("specialist instructions")
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("agent should complete");

    let requests = captured.requests();
    let system = requests[0]
        .instructions.stable
        .as_deref()
        .expect("system prompt should be present");

    let role = system
        .find("### YOUR ROLE\nspecialist instructions")
        .expect("role block should render");
    let guidelines = system
        .find("### USER GUIDELINES")
        .expect("project guidelines should render");
    assert!(role < guidelines);
    assert!(system[guidelines..].contains("project instructions"));
    assert!(!system[guidelines..].contains("specialist instructions"));
}

#[tokio::test]
async fn plan_mode_instructions_are_request_local_system_text() {
    let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .prompt_context_registry(prompt_context("base instructions"))
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("hello"))
        .await
        .expect("default-mode run should complete");
    agent.set_mode(crate::SessionMode::Plan);
    run_agent(&agent, RunInput::new("plan this"))
        .await
        .expect("plan-mode run should complete");

    let requests = captured.requests();
    assert!(requests.len() >= 2);
    assert!(
        !requests[0]
            .instructions.stable
            .as_deref()
            .is_some_and(|system| system.contains("Planning only"))
    );
    let plan_request = requests.last().expect("plan request should be captured");
    assert!(plan_request.instructions.stable.as_deref().is_some_and(
        |system| system.contains("## Mode Contract")
            && system.contains("You are operating in [PLAN] mode.")
            && system.contains("## EVIDENCE-LED INVESTIGATION")
            && system.contains("Call `submit` with `name`, `proposal`, and `delivery_plan`")
            && system.contains("There are no mandatory question rounds")
            && !system.contains("submit_plan")
    ));
    assert!(
        agent
            .messages()
            .iter()
            .all(|message| { !message.display_text().contains("## Mode Contract") })
    );
}

#[tokio::test]
async fn plan_mode_request_exposes_planning_read_and_execute_tools() {
    let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(mimir_tools::file_read::ReadFileTool)
        .tool(mimir_tools::glob_tool::GlobTool)
        .tool(mimir_tools::grep_tool::GrepTool)
        .tool(mimir_tools::file_write::WriteFileTool)
        .tool(mimir_tools::anchor_edit::EditFileTool)
        .tool(mimir_tools::shell::ShellTool)
        .tool(mimir_tools::status_update::StatusUpdateTool)
        .tool(mimir_tools::submit::SubmitTool)
        .tool(mimir_tools::intermediate_answer::IntermediateAnswerTool)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("default work"))
        .await
        .expect("default-mode run should complete");
    agent.set_mode(crate::SessionMode::Plan);
    run_agent(&agent, RunInput::new("plan this"))
        .await
        .expect("plan-mode run should complete");

    let requests = captured.requests();
    assert!(requests.len() >= 2);

    let default_tools: Vec<_> = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect();
    assert!(default_tools.contains(&mimir_tools::tool_names::READ_FILE));
    assert!(default_tools.contains(&mimir_tools::tool_names::GLOB));
    assert!(default_tools.contains(&mimir_tools::tool_names::GREP));
    assert!(default_tools.contains(&mimir_tools::tool_names::WRITE_FILE));
    assert!(default_tools.contains(&mimir_tools::tool_names::EDIT_FILE));
    assert!(default_tools.contains(&mimir_tools::tool_names::SHELL));
    assert!(default_tools.contains(&mimir_tools::tool_names::UPDATE_STATUS));
    assert!(!default_tools.contains(&mimir_tools::tool_names::SUBMIT));
    assert!(!default_tools.contains(&mimir_tools::tool_names::INTERMEDIATE_ANSWER));

    let plan_tools: Vec<_> = requests[1]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect();
    assert!(plan_tools.contains(&mimir_tools::tool_names::READ_FILE));
    assert!(plan_tools.contains(&mimir_tools::tool_names::GLOB));
    assert!(plan_tools.contains(&mimir_tools::tool_names::GREP));
    assert!(!plan_tools.contains(&mimir_tools::tool_names::UPDATE_STATUS));
    assert!(plan_tools.contains(&mimir_tools::tool_names::SUBMIT));
    assert!(plan_tools.contains(&mimir_tools::tool_names::INTERMEDIATE_ANSWER));
    assert!(plan_tools.contains(&mimir_tools::tool_names::SHELL));

    let plan_shell = requests[1]
        .tools
        .iter()
        .find(|tool| tool.name == mimir_tools::tool_names::SHELL)
        .expect("plan mode should expose shell");
    assert!(plan_shell.description.contains("brave-by-default"));
    assert!(
        plan_shell
            .description
            .contains("no built-in command allowlist")
    );
    assert!(
        plan_shell
            .description
            .contains("terminal status as authoritative")
    );
    assert!(!plan_tools.contains(&mimir_tools::tool_names::WRITE_FILE));
    assert!(!plan_tools.contains(&mimir_tools::tool_names::EDIT_FILE));

    let plan_read = requests[1]
        .tools
        .iter()
        .find(|tool| tool.name == mimir_tools::tool_names::READ_FILE)
        .expect("plan mode should expose read_file");
    assert!(plan_read.description.contains("regular text file"));
    assert!(
        plan_read
            .description
            .contains("directory paths are invalid")
    );
    assert!(
        plan_read.input_schema["properties"]["paths"]["description"]
            .as_str()
            .is_some_and(|description| description.contains("Directory paths are not valid"))
    );
}

#[tokio::test]
async fn plan_mode_prose_only_end_turn_does_not_retry_or_rewrite_history() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = StaticTextProvider::new("I am still drafting the plan.");
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .memory(memory.clone())
        .session_id("plan-retry-session")
        .build()
        .expect("agent should build");
    agent.set_mode(crate::SessionMode::Plan);

    run_agent(&agent, RunInput::new("plan configurable formatting"))
        .await
        .expect("plan-mode run should complete");

    assert_eq!(captured.requests().len(), 1);
    let stored = memory
        .load("plan-retry-session")
        .await
        .expect("history should load after run");
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[0].display_text(), "plan configurable formatting");
    assert_eq!(stored[1].display_text(), "I am still drafting the plan.");
}

#[tokio::test]
async fn submit_tool_result_emits_plan_submitted() {
    let provider = StaticToolCallProvider::new(
        mimir_tools::tool_names::SUBMIT,
        review_ready_submit_input(),
    );
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(mimir_tools::submit::SubmitTool)
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    agent.set_mode(crate::SessionMode::Plan);

    let events = collect_stream_events(Arc::clone(&agent), "plan formatting").await;

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Plan(PlanEvent::Submitted { id, session_id, plan })
                if id == "tool-call-1" && session_id == "plan-session" && plan == &expected_plan_proposal()
        )
    }));
}

#[tokio::test]
async fn prior_transcript_submission_does_not_turn_a_new_plan_into_an_update() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .checkpoint(
            "plan-session",
            &[
                Message::user("plan formatting"),
                Message::tool_result_with_details(
                    "first-submit",
                    mimir_tools::tool_names::SUBMIT,
                    mimir_types::ToolResultContent::Text("Plan submitted".to_string()),
                    false,
                    serde_json::json!({
                        "tool": mimir_tools::tool_names::SUBMIT,
                        "plan": expected_plan_proposal(),
                    }),
                ),
            ],
            &[],
        )
        .await
        .expect("seed history should checkpoint");
    let provider = StaticToolCallProvider::new(
        mimir_tools::tool_names::SUBMIT,
        review_ready_submit_input(),
    );
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(mimir_tools::submit::SubmitTool)
            .memory(memory)
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    agent.set_mode(crate::SessionMode::Plan);

    let events = collect_stream_events(Arc::clone(&agent), "revise plan").await;

    assert!(events.iter().any(|event| {
        matches!(event, SessionEvent::Plan(PlanEvent::Submitted { plan, .. }) if plan == &expected_plan_proposal())
    }));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, SessionEvent::Plan(PlanEvent::Updated { .. })))
    );
}

#[tokio::test]
async fn new_structured_submissions_remain_new_across_turns() {
    let provider = StaticToolCallProvider::new(
        mimir_tools::tool_names::SUBMIT,
        review_ready_submit_input(),
    );
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(mimir_tools::submit::SubmitTool)
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    agent.set_mode(crate::SessionMode::Plan);

    let first_events = collect_stream_events(Arc::clone(&agent), "plan formatting").await;
    assert!(first_events.iter().any(|event| {
        matches!(event, SessionEvent::Plan(PlanEvent::Submitted { plan, .. }) if plan == &expected_plan_proposal())
    }));

    let second_events = collect_stream_events(Arc::clone(&agent), "revise plan").await;

    assert!(second_events.iter().any(|event| {
        matches!(event, SessionEvent::Plan(PlanEvent::Submitted { plan, .. }) if plan == &expected_plan_proposal())
    }));
    assert!(
        !second_events
            .iter()
            .any(|event| matches!(event, SessionEvent::Plan(PlanEvent::Updated { .. })))
    );
}

#[tokio::test]
async fn unavailable_tools_are_hidden_from_model_requests() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .tool(mimir_tools::file_read::ReadFileTool)
        .tool(UnavailableReadTool)
        .build()
        .expect("agent should build");

    run_agent(&agent, RunInput::new("fix the bug"))
        .await
        .expect("run should complete");

    let requests = captured.requests();
    assert_eq!(requests.len(), 1);
    let tools: Vec<_> = requests[0]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect();
    assert!(tools.contains(&mimir_tools::tool_names::READ_FILE));
    assert!(!tools.contains(&"UnavailableRead"));
}


#[test]
fn finish_goal_requires_verification_before_termination() {
    let agent = Agent::builder()
        .provider(StaticToolCallProvider::new(
            mimir_tools::tool_names::FINISH_GOAL,
            serde_json::json!({}),
        ))
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .build()
        .expect("goal agent should build");

    assert!(!agent
        .runtime.tools
        .terminal_tool_names
        .contains(mimir_tools::tool_names::FINISH_GOAL));
}
