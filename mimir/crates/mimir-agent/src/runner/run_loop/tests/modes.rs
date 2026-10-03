fn prompt_context(content: &str) -> mimir_tools::prompt_context::PromptContextRegistry {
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
async fn mode_only_session_history_restore_remembers_coarse_mode() {
    for mode in [SessionMode::Build, SessionMode::Plan] {
        let memory = mimir_memory::JsonlSessionStore::temporary();
        persist_test_mode(&memory, "mode-only-session", mode).await;
        let agent = Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory)
            .session_id("mode-only-session")
            .build()
            .unwrap();
        super::super::history::load_session_history_silent(&agent)
            .await
            .unwrap();
        assert_eq!(agent.recorded_mode(), Some(mode));
        assert_eq!(agent.mode(), mode);
    }
}

#[tokio::test]
async fn default_build_calls_only_main_provider_and_records_no_auxiliary_usage() {
    let temp = tempfile::tempdir().unwrap();
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(mimir_memory::JsonlSessionStore::temporary())
            .session_id("default-build")
            .root_session_id("root-session")
            .shared_usage_journal(Arc::clone(&journal))
            .model("main-model")
            .build()
            .unwrap(),
    );
    let events = collect_stream_events(Arc::clone(&agent), "Explain the call graph").await;
    let requests = captured.requests();
    assert_eq!(requests.len(), 1);
    assert!(
        crate::runner::retained_context::text(&requests[0])
            .contains("You are operating in [BUILD] mode.")
    );
    assert_eq!(agent.mode(), SessionMode::Build);
    assert_eq!(agent.recorded_mode(), Some(SessionMode::Build));
    assert_eq!(agent.auxiliary_usage(), Usage::default());
    assert!(events.iter().any(|event| matches!(event,
        SessionEvent::Run(RunEvent::ExecutionFinished(summary)) if summary.model_calls == 1)));
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::Turn(TurnEvent::ModeSelected {
            mode: SessionMode::Build,
            previous_mode: None
        })
    )));
    let records = journal.load().await.unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].source, mimir_memory::UsageSource::Main);
    assert_eq!(records[0].provider, "capture");
    assert_eq!(records[0].model, "main-model");
    assert_eq!(records[0].root_session_id, "root-session");
    assert_eq!(records[0].session_id, "default-build");
}

#[tokio::test]
async fn explicit_plan_intents_reach_main_provider_in_plan() {
    for intent in [
        TaskIntent::Mode {
            mode: SessionMode::Plan,
        },
        TaskIntent::PlanDraft,
    ] {
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Arc::new(Agent::builder().provider(provider).build().unwrap());
        let events = collect_stream_events_input(
            Arc::clone(&agent),
            RunInput::new("Plan the change").with_task_intent(intent),
        )
        .await;
        let requests = captured.requests();
        assert_eq!(requests.len(), 1);
        assert!(
            crate::runner::retained_context::text(&requests[0]).contains(
                "You are operating in [PLAN] mode until a later runtime update changes it."
            )
        );
        assert_eq!(agent.recorded_mode(), Some(SessionMode::Plan));
        assert!(events.iter().any(|event| matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModeSelected {
                mode: SessionMode::Plan,
                previous_mode: None
            })
        )));
    }
}

#[tokio::test]
async fn explicit_mode_changes_persist_and_continuation_reuses_restored_mode() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = CapturingProvider::new(vec![StopReason::EndTurn; 2]);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("mode-changes")
            .build()
            .unwrap(),
    );
    run_agent(
        &agent,
        RunInput::new("Plan the change").with_task_intent(TaskIntent::Mode {
            mode: SessionMode::Plan,
        }),
    )
    .await
    .unwrap();
    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::new("Implement the change").with_task_intent(TaskIntent::Mode {
            mode: SessionMode::Build,
        }),
    )
    .await;
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::Turn(TurnEvent::ModeSelected {
            mode: SessionMode::Build,
            previous_mode: Some(SessionMode::Plan)
        })
    )));
    let entries = memory.session_entries("mode-changes").await.unwrap();
    let modes = entries
        .iter()
        .filter_map(|entry| entry.mode().copied())
        .collect::<Vec<_>>();
    assert_eq!(modes, [SessionMode::Plan, SessionMode::Build]);
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let reopened = Agent::builder()
        .provider(provider)
        .memory(memory.clone())
        .session_id("mode-changes")
        .build()
        .unwrap();
    super::super::history::load_session_history_silent(&reopened)
        .await
        .unwrap();
    assert_eq!(reopened.mode(), SessionMode::Build);
    run_agent(&reopened, RunInput::continue_task(""))
        .await
        .unwrap();
    assert_eq!(captured.requests().len(), 1);
    assert_eq!(reopened.recorded_mode(), Some(SessionMode::Build));
    let projection = memory
        .project_session("mode-changes", mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(projection.mode, Some(SessionMode::Build));
}

#[tokio::test]
async fn direct_reopen_uses_saved_mode_unless_an_explicit_mode_was_selected() {
    for saved_mode in [SessionMode::Build, SessionMode::Plan] {
        for selected_mode in [None, Some(SessionMode::Build), Some(SessionMode::Plan)] {
            for continue_task in [false, true] {
                let memory = mimir_memory::JsonlSessionStore::temporary();
                persist_test_mode(&memory, "direct-reopen", saved_mode).await;
                let provider = CapturingProvider::new([StopReason::EndTurn]);
                let captured = provider.clone();
                let agent = Agent::builder()
                    .provider(provider)
                    .memory(memory)
                    .session_id("direct-reopen")
                    .build()
                    .unwrap();
                agent.runtime.tools.tool_runtime.set_status_update(
                    mimir_tools::status_update::StatusSnapshot {
                        items: vec![mimir_tools::status_update::StatusItem {
                            step: "Previous task".into(),
                            active_form: "Finishing previous task".into(),
                            status: mimir_tools::status_update::StatusItemStatus::Completed,
                            blocked_by: Vec::new(),
                        }],
                        ..Default::default()
                    });
                if let Some(mode) = selected_mode {
                    agent.set_mode(mode);
                }
                let input = if continue_task {
                    RunInput::continue_task("Continue the task")
                } else {
                    RunInput::new("Explain the task")
                };
                run_agent(&agent, input).await.unwrap();
                let expected_mode = selected_mode.unwrap_or(saved_mode);
                assert_eq!(agent.mode(), expected_mode, "saved={saved_mode:?}, selected={selected_mode:?}, continue={continue_task}");
                assert_eq!(captured.requests().len(), 1);
                assert!(crate::runner::retained_context::text(&captured.requests()[0])
                    .contains(&format!("You are operating in [{}] mode", expected_mode.mode_id())));
                let requests = captured.requests();
                let user_message = requests[0].messages.iter()
                    .find(|message| matches!(message, Message::User(_)))
                    .unwrap();
                assert_eq!(user_message.model_text().contains("mode=\"plan\""),
                    expected_mode == SessionMode::Plan);
                assert_eq!(agent.status_items().is_empty(), expected_mode == SessionMode::Build);
            }
        }
    }
}

#[tokio::test]
async fn accepted_plan_implementation_forces_build_from_plan() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Arc::new(Agent::builder().provider(provider).build().unwrap());
    agent.set_mode(SessionMode::Plan);
    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::accepted_plan_artifact(
            "# Plan\nImplement the requested change",
            crate::AcceptedPlanContext::FreshSession,
            mimir_types::PlanArtifactIdentity::new(
                "accepted-plan",
                "accepted-plan",
                "Accepted plan",
            ),
        ),
    )
    .await;
    let requests = captured.requests();
    assert_eq!(requests.len(), 1);
    assert!(
        crate::runner::retained_context::text(&requests[0])
            .contains("You are operating in [BUILD] mode.")
    );
    assert_eq!(agent.recorded_mode(), Some(SessionMode::Build));
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::Turn(TurnEvent::ModeSelected {
            mode: SessionMode::Build,
            ..
        })
    )));
}

#[tokio::test]
async fn ordinary_prompt_kinds_preserve_requested_session_mode() {
    for mode in [SessionMode::Build, SessionMode::Plan] {
        let provider = CapturingProvider::new(vec![StopReason::EndTurn; 4]);
        let captured = provider.clone();
        let agent = Agent::builder().provider(provider).build().unwrap();
        agent.set_mode(mode);
        for input in [
            RunInput::new("inspect this"),
            RunInput::ask_mode("explain it"),
            RunInput::continue_task("continue"),
            RunInput::new("one more constraint").realtime_follow_up(),
        ] {
            run_agent(&agent, input).await.unwrap();
            assert_eq!(agent.mode(), mode);
        }
        let requests = captured.requests();
        assert_eq!(requests.len(), 4);
        for request in requests {
            assert!(
                crate::runner::retained_context::text(&request).contains(match mode {
                    SessionMode::Build => "You are operating in [BUILD] mode.",
                    SessionMode::Plan =>
                        "You are operating in [PLAN] mode until a later runtime update changes it.",
                })
            );
        }
    }
}

#[tokio::test]
async fn hidden_boundary_follow_up_preserves_mode_without_redundant_record_or_event() {
    for mode in [SessionMode::Build, SessionMode::Plan] {
        let memory = mimir_memory::JsonlSessionStore::temporary();
        persist_test_mode(&memory, "boundary-mode", mode).await;
        let provider = CapturingProvider::new([StopReason::EndTurn]);
        let captured = provider.clone();
        let agent = Arc::new(
            Agent::builder()
                .provider(provider)
                .memory(memory.clone())
                .session_id("boundary-mode")
                .build()
                .unwrap(),
        );
        agent.set_mode(mode);
        let events = collect_stream_events_input(
            Arc::clone(&agent),
            RunInput::boundary_follow_up([completed_subagent()], []),
        )
        .await;
        assert_eq!(captured.requests().len(), 1);
        assert_eq!(agent.recorded_mode(), Some(mode));
        assert!(
            events
                .iter()
                .all(|event| !matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { .. })))
        );
        let entries = memory.session_entries("boundary-mode").await.unwrap();
        assert_eq!(
            entries
                .iter()
                .filter(|entry| entry.mode().is_some())
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn build_mode_is_reused_for_tool_loop_and_followup() {
    let provider = FastToolThenEndProvider::default();
    let agent = Agent::builder()
        .provider(provider.clone())
        .tool(FastTool)
        .build()
        .unwrap();
    let output = run_agent(&agent, RunInput::new("use the tool"))
        .await
        .unwrap();
    assert_eq!(provider.calls(), 2);
    assert_eq!(output.tool_calls.len(), 1);
    assert_eq!(agent.recorded_mode(), Some(SessionMode::Build));
    let followup = run_agent(&agent, RunInput::continue_task("continue"))
        .await
        .unwrap();
    assert_eq!(provider.calls(), 3);
    assert!(followup.tool_calls.is_empty());
    assert_eq!(agent.recorded_mode(), Some(SessionMode::Build));
}

#[tokio::test]
async fn repaired_execution_preserves_original_provider_history() {
    fn tool_input(messages: &[mimir_types::Message]) -> Option<serde_json::Value> {
        messages.iter().find_map(|message| {
            message
                .content_blocks()
                .into_iter()
                .find_map(|block| match block {
                    mimir_types::ContentBlock::ToolCall { id, arguments, .. }
                        if id == "tool-call-1" =>
                    {
                        Some(arguments)
                    }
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
    assert_eq!(tool_input(&agent.messages()), Some(serde_json::json!({})));
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        tool_input(&requests[1].messages),
        Some(serde_json::json!({}))
    );
    let stored = memory
        .load("effective-model-tool-input")
        .await
        .expect("effective history should load");
    assert_eq!(tool_input(&stored), Some(serde_json::json!({})));
    drop(rewrite);
}

#[tokio::test]
async fn matching_acceptance_pack_is_injected_only_into_request_guidance() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .prompt_context_registry(prompt_context("project instructions remain authoritative"))
        .build()
        .expect("agent should build");

    run_agent(
        &agent,
        RunInput::new("Fix the responsive React checkout page and inspect it in a browser"),
    )
    .await
    .expect("agent should complete");

    let request = &captured.requests()[0];
    let request_local = crate::runner::retained_context::text(request);
    assert!(request_local.contains("[frontend_visual_verification]"));
    assert!(
        request_local
            .contains("Explicit user requirements and project instructions have higher priority")
    );
    assert!(
        !request
            .instructions
            .stable
            .as_deref()
            .unwrap_or_default()
            .contains("[frontend_visual_verification]")
    );
    assert!(agent.messages().iter().any(|message| {
        matches!(message, Message::System(_))
            && message
                .model_text()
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
        .instructions
        .stable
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
async fn switching_to_plan_appends_the_mode_and_keeps_the_cached_prefix() {
    let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .prompt_context_registry(prompt_context("base instructions"))
        .tool(mimir_tools::file_read::ReadFileTool)
        .tool(mimir_tools::anchor_edit::EditFileTool)
        .tool(mimir_tools::shell::ShellTool)
        .tool(mimir_tools::status_update::StatusUpdateTool)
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
    let (build, plan) = (&requests[0], requests.last().expect("plan request"));
    assert_eq!(plan.instructions.stable, build.instructions.stable);
    assert_eq!(plan.tools, build.tools);
    assert_eq!(
        plan.options.cache_affinity.prompt_cache_key,
        build.options.cache_affinity.prompt_cache_key
    );
    // The earlier request is an exact prefix of the later one.
    assert_eq!(plan.messages[..build.messages.len()], build.messages[..]);
    let update = plan.messages.last().expect("mode update").model_text();
    assert!(
        update
            .contains("<section name=\"mode\">\n### ACTIVE MODE\nYou are operating in [PLAN] mode")
    );
    let user = plan
        .messages
        .iter()
        .rev()
        .find(|message| matches!(message, Message::User(_)))
        .expect("plan request user turn")
        .model_text();
    assert!(user.starts_with("<issue_description mode=\"plan\">"));
    assert!(
        agent
            .messages()
            .iter()
            .all(|message| !message.display_text().contains("ACTIVE MODE"))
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
    assert_eq!(stored.len(), 3);
    assert_eq!(stored[0].display_text(), "plan configurable formatting");
    assert!(matches!(stored[1], Message::System(_)));
    assert_eq!(stored[2].display_text(), "I am still drafting the plan.");
}

#[tokio::test]
async fn proposed_plan_block_emits_one_parsed_proposal() {
    let agent = Arc::new(
        Agent::builder()
            .provider(StaticTextProvider::new(PROPOSED_PLAN_ANSWER))
            .session_id("plan-session")
            .build()
            .expect("agent should build"),
    );
    agent.set_mode(crate::SessionMode::Plan);

    let events = collect_stream_events(Arc::clone(&agent), "plan formatting").await;
    let proposals = events
        .iter()
        .filter_map(|event| match event {
            SessionEvent::Plan(PlanEvent::Proposed {
                session_id,
                markdown,
                ..
            }) => Some((session_id, markdown)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(proposals.len(), 1);
    let (session_id, markdown) = proposals[0];
    assert_eq!(session_id, "plan-session");
    assert!(markdown.starts_with("# formatter-plan\n## Requirements"));
    assert_eq!(
        mimir_types::PlanProposal::from_markdown(markdown),
        Some(expected_plan_proposal())
    );
}

#[tokio::test]
async fn plan_blocks_outside_plan_mode_are_ordinary_text() {
    let agent = Arc::new(
        Agent::builder()
            .provider(StaticTextProvider::new(PROPOSED_PLAN_ANSWER))
            .session_id("build-session")
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events(Arc::clone(&agent), "explain the plan").await;
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, SessionEvent::Plan(_)))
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
