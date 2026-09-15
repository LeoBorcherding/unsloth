#[tokio::test]
async fn checkpoint_sync_precedes_new_user_message_and_run_start_persistence() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "checkpoint-order",
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user(format!(
                    "{}MANUAL_RAW_USER_TAIL",
                    "old task ".repeat(2_000)
                ))),
                mimir_memory::SessionAppendItem::Message(Message::assistant_with_metadata(
                    MessageContent::Text(format!(
                        "{}MANUAL_RAW_ASSISTANT_TAIL",
                        "old outcome ".repeat(1_000)
                    )),
                    MessageMetadata {
                        usage: Some(Usage {
                            input_tokens: 30,
                            output_tokens: 12,
                            ..Usage::default()
                        }),
                        ..MessageMetadata::default()
                    },
                )),
                mimir_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "old-run",
                    mimir_memory::RunLifecycleStatus::Completed,
                )),
            ],
        )
        .await
        .expect("completed history should append");
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let agent = Arc::new(
        Agent::builder()
            .provider(provider.clone())
            .memory(memory.clone())
            .session_id("checkpoint-order")
            .model("model")
            .build()
            .expect("agent should build"),
    );
    agent
        .compress_history(&CancellationToken::new())
        .await
        .expect("history compression should succeed");
    assert_eq!(agent.usage().input_tokens, 30);
    assert_eq!(agent.usage().output_tokens, 12);

    let events = collect_stream_events(Arc::clone(&agent), "new task").await;
    assert!(matches!(
        events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));
    assert_eq!(agent.usage().input_tokens, 40);
    assert_eq!(agent.usage().output_tokens, 17);
    let transcript = memory
        .load_transcript("checkpoint-order")
        .await
        .expect("transcript should load");
    let checkpoint_index = transcript
        .entries
        .iter()
        .position(|entry| entry.compaction().is_some())
        .expect("checkpoint should persist");
    let user_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry.message().is_some_and(|message| {
                message.role() == Role::User && message.display_text().contains("new task")
            })
        })
        .expect("new user message should persist");
    let run_start_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry
                .run_lifecycle()
                .is_some_and(|run| run.status == mimir_memory::RunLifecycleStatus::Started)
        })
        .expect("run start should persist");
    assert!(checkpoint_index < user_index);
    assert!(user_index < run_start_index);

    let requests = provider.requests();
    let request = requests.last().expect("agent request should be captured");
    let model_context = request
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(model_context.contains("History processor:"));
    assert!(model_context.contains("new task"));
    assert!(!model_context.contains("MANUAL_RAW_USER_TAIL"));
    assert!(!model_context.contains("MANUAL_RAW_ASSISTANT_TAIL"));
}

#[tokio::test]
async fn completed_history_stays_uncompressed_for_every_input_kind_below_pressure() {
    let completion = mimir_types::PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        mimir_types::SubagentRunStatus::Completed,
        "Found the call graph",
    );
    let inputs = [
        ("fresh", RunInput::new("next prompt")),
        ("ask", RunInput::ask_mode("what changed?")),
        (
            "continue",
            RunInput::continue_task("tighten the current fix"),
        ),
        (
            "realtime",
            RunInput::new("steer the current fix").realtime_follow_up(),
        ),
        (
            "subagent",
            RunInput::subagent_completion_follow_up([completion]),
        ),
    ];

    for (kind, input) in inputs {
        let memory = mimir_memory::JsonlSessionStore::temporary();
        let provider = CapturingProvider::new([StopReason::EndTurn, StopReason::EndTurn]);
        let agent = Arc::new(
            Agent::builder()
                .provider(provider)
                .memory(memory.clone())
                .session_id(kind)
                .model("model")
                .build()
                .expect("agent should build"),
        );

        let first = collect_stream_events(Arc::clone(&agent), "initial task").await;
        assert!(matches!(
            first.last(),
            Some(SessionEvent::Run(RunEvent::Complete(_)))
        ));
        let next = collect_stream_events_input(agent, input).await;
        assert!(
            next.iter().all(|event| {
                !matches!(
                    event,
                    SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                        if checkpoint.trigger == mimir_memory::SessionCompactionTrigger::Automatic
                            && checkpoint.phase == crate::HistoryCheckpointPhase::Applied
                )
            }),
            "input kind {kind} unexpectedly applied a checkpoint: {next:?}"
        );

        let transcript = memory
            .load_transcript(kind)
            .await
            .expect("transcript should load");
        assert_eq!(
            transcript
                .entries
                .iter()
                .filter_map(mimir_memory::SessionEntry::compaction)
                .count(),
            0,
            "input kind {kind}"
        );
    }
}

#[tokio::test]
async fn prepared_checkpoint_uses_cas_when_the_session_changes() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::with_input_tokens(
                [StopReason::EndTurn, StopReason::EndTurn],
                116_000,
            ))
            .memory(memory.clone())
            .session_id("automatic-cas")
            .model("model")
            .build()
            .expect("agent should build"),
    );

    collect_stream_events(Arc::clone(&agent), "initial task").await;
    memory
        .append_entries(
            "automatic-cas",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::Message(
                Message::assistant("external session update"),
            )],
        )
        .await
        .expect("external update should persist");

    let next = collect_stream_events(agent, "next prompt").await;
    assert!(next.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                if checkpoint.trigger == mimir_memory::SessionCompactionTrigger::Automatic
                    && checkpoint.phase == crate::HistoryCheckpointPhase::Skipped
        )
    }));
    assert_eq!(
        memory
            .load_transcript("automatic-cas")
            .await
            .expect("transcript should load")
            .entries
            .iter()
            .filter_map(mimir_memory::SessionEntry::compaction)
            .count(),
        0
    );
}

#[tokio::test]
async fn cold_reopen_applies_one_incremental_checkpoint_before_incoming_user_turn() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "cold-checkpoint",
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user(
                    "completed task ".repeat(20_000),
                )),
                mimir_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    mimir_memory::RunLifecycleStatus::Started,
                )),
                mimir_memory::SessionAppendItem::Message(Message::assistant("completed facts")),
                mimir_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    mimir_memory::RunLifecycleStatus::Completed,
                )),
            ],
        )
        .await
        .expect("completed history should persist");
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::with_context_window(
                [StopReason::EndTurn],
                10_000,
            ))
            .memory(memory.clone())
            .session_id("cold-checkpoint")
            .model("model")
            .build()
            .expect("reopened agent should build"),
    );

    let events = collect_stream_events(agent, "incoming task").await;
    assert!(matches!(
        events.last(),
        Some(SessionEvent::Run(RunEvent::Complete(_)))
    ));
    let transcript = memory
        .load_transcript("cold-checkpoint")
        .await
        .expect("reopened transcript should load");
    let compactions = transcript
        .entries
        .iter()
        .filter_map(mimir_memory::SessionEntry::compaction)
        .collect::<Vec<_>>();
    assert_eq!(compactions.len(), 1);
    assert_eq!(
        compactions[0].trigger,
        mimir_memory::SessionCompactionTrigger::Automatic
    );
    assert_eq!(compactions[0].messages.len(), 2);
    let checkpoint_index = transcript
        .entries
        .iter()
        .position(|entry| entry.compaction().is_some())
        .expect("automatic checkpoint should persist");
    let incoming_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry
                .message()
                .is_some_and(|message| message.display_text() == "incoming task")
        })
        .expect("incoming task should persist");
    assert!(checkpoint_index < incoming_index);
}

#[tokio::test]
async fn prospective_user_message_can_cross_the_checkpoint_threshold() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "prospective-checkpoint",
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user(
                    "completed task ".repeat(1_000),
                )),
                mimir_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    mimir_memory::RunLifecycleStatus::Started,
                )),
                mimir_memory::SessionAppendItem::Message(Message::assistant("completed facts")),
                mimir_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    mimir_memory::RunLifecycleStatus::Completed,
                )),
            ],
        )
        .await
        .expect("completed history should persist");
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::with_context_window(
                [StopReason::EndTurn],
                10_000,
            ))
            .memory(memory.clone())
            .session_id("prospective-checkpoint")
            .model("model")
            .build()
            .expect("reopened agent should build"),
    );

    let events = collect_stream_events(agent, &"incoming task ".repeat(20_000)).await;

    assert!(events.iter().any(|event| {
        matches!(
            event,
            SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
                if checkpoint.trigger == mimir_memory::SessionCompactionTrigger::Automatic
                    && checkpoint.phase == crate::HistoryCheckpointPhase::Applied
        )
    }));
    let transcript = memory
        .load_transcript("prospective-checkpoint")
        .await
        .expect("transcript should load");
    let checkpoint_index = transcript
        .entries
        .iter()
        .position(|entry| entry.compaction().is_some())
        .expect("prospective pressure should checkpoint");
    let incoming_index = transcript
        .entries
        .iter()
        .position(|entry| {
            entry.message().is_some_and(|message| {
                message
                    .display_text()
                    .starts_with("incoming task incoming task")
            })
        })
        .expect("incoming task should persist");
    assert!(checkpoint_index < incoming_index);
}

#[tokio::test]
async fn cold_reopen_never_processes_an_unfinished_latest_run() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "unfinished-reopen",
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(Message::user("completed task")),
                mimir_memory::SessionAppendItem::Message(Message::assistant("completed facts")),
                mimir_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "completed-run",
                    mimir_memory::RunLifecycleStatus::Completed,
                )),
                mimir_memory::SessionAppendItem::Message(Message::user("unfinished task")),
                mimir_memory::SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "unfinished-run",
                    mimir_memory::RunLifecycleStatus::Started,
                )),
                mimir_memory::SessionAppendItem::Message(Message::assistant("partial work")),
            ],
        )
        .await
        .expect("unfinished history should persist");
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("unfinished-reopen")
            .model("model")
            .build()
            .expect("reopened agent should build"),
    );

    collect_stream_events(agent, "incoming task").await;

    let transcript = memory
        .load_transcript("unfinished-reopen")
        .await
        .expect("reopened transcript should load");
    assert!(
        transcript
            .entries
            .iter()
            .all(|entry| entry.compaction().is_none())
    );
}

#[tokio::test]
async fn two_automatic_processing_cycles_keep_older_and_later_task_facts() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::with_input_tokens(
                [
                    StopReason::EndTurn,
                    StopReason::EndTurn,
                    StopReason::EndTurn,
                ],
                116_000,
            ))
            .memory(memory.clone())
            .session_id("two-automatic-cycles")
            .model("model")
            .build()
            .expect("agent should build"),
    );

    collect_stream_events(Arc::clone(&agent), "older actionable task").await;
    collect_stream_events(Arc::clone(&agent), "later actionable task").await;
    collect_stream_events(agent, "third task").await;

    let transcript = memory
        .load_transcript("two-automatic-cycles")
        .await
        .expect("transcript should load");
    let summaries = transcript
        .entries
        .iter()
        .filter_map(mimir_memory::SessionEntry::compaction)
        .map(|compaction| compaction.messages[0].model_text())
        .collect::<Vec<_>>();

    assert_eq!(summaries.len(), 2);
    assert!(summaries[1].contains("older actionable task"));
    assert!(summaries[1].contains("later actionable task"));
}

#[test]
fn hidden_subagent_completion_does_not_gain_visible_fallback_text() {
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .expect("agent should build");
    let completion = crate::PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        crate::SubagentRunStatus::Completed,
        "Found the call graph",
    );

    let input = effective_input_for_run(
        &agent,
        RunInput::subagent_completion_follow_up([completion]),
    );

    assert!(input.visible_text().is_empty());
    assert_eq!(input.subagent_completions().len(), 1);
    assert_eq!(
        effective_input_for_run(&agent, RunInput::continue_task("")).visible_text(),
        CONTINUE_TASK_FALLBACK
    );
}

#[tokio::test]
async fn empty_goal_resume_does_not_repeat_the_prior_user_message() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    memory
        .append_entries(
            "goal-resume-persistence",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::Message(Message::user(
                "original goal",
            ))],
        )
        .await
        .unwrap();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("goal-resume-persistence")
            .build()
            .unwrap(),
    );
    let input = RunInput::continue_task("").with_task_intent(TaskIntent::Goal {
        goal: mimir_types::GoalContext::new(mimir_types::GoalId::new("goal-resume"), None),
    });

    collect_stream_events_input(agent, input).await;
    let messages = memory.load("goal-resume-persistence").await.unwrap();
    let users = messages
        .iter()
        .filter(|message| message.role() == Role::User)
        .collect::<Vec<_>>();

    assert_eq!(users.len(), 2);
    assert_eq!(users[0].display_text(), "original goal");
    assert!(users[1].display_text().is_empty());
    assert_eq!(
        users
            .iter()
            .filter(|message| message.display_text() == "original goal")
            .count(),
        1
    );
}

#[tokio::test]
async fn hidden_subagent_completion_persists_without_a_visible_user_turn() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("completion-persistence")
            .build()
            .expect("agent should build"),
    );
    let completion = crate::PromptCommandSubagentCompletion::new(
        "agent-42",
        "explore",
        "Trace auth callers",
        crate::SubagentRunStatus::Completed,
        "Found the call graph",
    )
    .with_usage(Usage {
        input_tokens: 40,
        output_tokens: 2,
        total_tokens: 42,
        ..Default::default()
    });

    let events =
        collect_stream_events_input(agent, RunInput::subagent_completion_follow_up([completion]))
            .await;
    assert!(
        matches!(
            events.last(),
            Some(SessionEvent::Run(RunEvent::Complete(_)))
        ),
        "{events:?}"
    );

    let messages = memory
        .load("completion-persistence")
        .await
        .expect("persisted completion history should load");
    let user = messages
        .iter()
        .find(|message| message.role() == Role::User)
        .expect("completion context should persist as a user-role model message");

    assert!(user.display_text().is_empty());
    assert!(user.model_text().contains("<subagent_completion>"));
    assert!(user.model_text().contains("agent-42"));
    assert!(!user.model_text().contains("[SUBAGENT_COMPLETION]"));

    let projection = memory
        .project_session(
            "completion-persistence",
            mimir_memory::SessionLeafTarget::Default,
        )
        .await
        .expect("completion usage should project");
    assert_eq!(projection.usage.input_tokens, 50);
    assert_eq!(projection.usage.output_tokens, 7);
}

#[tokio::test]
async fn hidden_subagent_completion_falls_back_from_incompatible_active_mode() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    persist_test_mode(
        &memory,
        "incompatible-completion",
        selected_mode(
            crate::turn_mode::TurnMode::Plan,
            crate::turn_mode::ModeSelectionOrigin::Persisted,
        ),
    )
    .await;
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory)
            .session_id("incompatible-completion")
            .build()
            .expect("agent should build"),
    );

    let events = collect_stream_events_input(
        Arc::clone(&agent),
        RunInput::subagent_completion_follow_up([completed_subagent()]),
    )
    .await;

    assert_eq!(captured.requests().len(), 1);
    assert!(
        captured.requests()[0]
            .instructions
            .request_local
            .as_deref()
            .is_some_and(|system| system.contains("You are operating in [CODE] mode."))
    );
    assert_eq!(agent.selected_mode(), Some(active_code_selection()));
    assert!(events.iter().any(|event| {
        matches!(event, SessionEvent::Turn(TurnEvent::ModeSelected { selected, .. }) if *selected == active_code_selection())
    }));
}

#[tokio::test(start_paused = true)]
async fn active_checkpoint_stops_at_hard_deadline() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let summary = PendingProvider::default();
    let projection_details = serde_json::json!({
        "tool_output_projection": {
            "display_availability": "canonical_message",
            "raw_artifact": null,
            "reductions": [],
            "retention": {
                "shell": null,
                "source_reads": [],
                "file_changes": [],
                "retrieval": null,
                "failure": {
                    "is_error": false,
                    "retry_policy": "retryable",
                    "critical_lines": []
                }
            }
        }
    });
    let messages = vec![
        Message::user("checkpoint before deadline"),
        checkpoint_tool_call("slow-summary", "custom_tool"),
        Message::tool_result_with_details(
            "slow-summary",
            "custom_tool",
            mimir_types::ToolResultContent::Text("large result ".repeat(10_000)),
            false,
            projection_details,
        ),
        checkpoint_tool_call("recent", "shell"),
        Message::tool_result("recent", "shell", "recent", false),
    ];
    persist_active_checkpoint_history(&memory, "checkpoint-timeout", &messages).await;
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .shared_summary_provider(
            Arc::new(summary.clone()),
            "summary-model",
            Some(512),
            mimir_provider::ProviderOptions::default(),
        )
        .memory(memory)
        .session_id("checkpoint-timeout")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (events, _registration) = capture_observations(&agent, "checkpoint-timeout");
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let window = crate::ExecutionWindow::new(
        Duration::from_secs(10),
        crate::ExecutionBudgetSource::ConfiguredRoot,
    );
    let execution = ExecutionController::new(Some(&window));

    let outcome = process_active_checkpoint(
        &agent,
        &event_tx,
        &run_cancel,
        &graceful_cancel,
        &execution,
        "timeout test",
    )
    .await
    .expect("hard-deadline timeout should be contained")
    .expect("checkpoint should return an outcome");

    agent.observation_broker().drain().await;

    assert!(matches!(
        outcome,
        crate::HistoryCompressionOutcome::TimeUnavailable
    ));
    assert_eq!(execution.snapshot().elapsed_ms, 10_000);
    assert_eq!(summary.calls(), 1);
    let events = events.lock().unwrap();
    assert!(events.iter().any(|event| matches!(
        event,
        SessionEvent::Context(ContextEvent::Checkpoint(checkpoint))
            if checkpoint.phase == crate::HistoryCheckpointPhase::Skipped
                && checkpoint.duration_ms == Some(10_000)
                && checkpoint.execution.as_ref().is_some_and(|snapshot| snapshot.remaining_ms == Some(0))
    )));
}

#[tokio::test]
async fn active_checkpoint_preserves_live_status_when_projection_omits_its_tool_round() {
    use mimir_tools::status_update::{StatusItem, StatusItemStatus, StatusSnapshot};

    let memory = mimir_memory::JsonlSessionStore::temporary();
    let snapshot = StatusSnapshot {
        analysis: Some("Cadence implementation is active".to_string()),
        items: vec![StatusItem {
            step: "Implement cadence".to_string(),
            active_form: "Implementing cadence".to_string(),
            status: StatusItemStatus::InProgress,
            blocked_by: vec![],
        }],
        next_step: Some("Run focused tests".to_string()),
    };
    let messages = vec![
        Message::user("preserve the live work status"),
        checkpoint_tool_call("status-old", mimir_tools::tool_names::UPDATE_STATUS),
        Message::tool_result_with_details(
            "status-old",
            mimir_tools::tool_names::UPDATE_STATUS,
            mimir_types::ToolResultContent::Text("Status updated".to_string()),
            false,
            serde_json::json!({
                "tool": mimir_tools::tool_names::UPDATE_STATUS,
                "analysis": snapshot.analysis,
                "items": snapshot.items,
                "next_step": snapshot.next_step,
                "completed": 0,
                "total": 1
            }),
        ),
        checkpoint_tool_call("read-old", "read_file"),
        Message::tool_result("read-old", "read_file", "old output ".repeat(20_000), false),
        checkpoint_tool_call("shell-recent", "shell"),
        Message::tool_result(
            "shell-recent",
            "shell",
            "recent output ".repeat(20_000),
            false,
        ),
    ];
    persist_active_checkpoint_history(&memory, "status-active-checkpoint", &messages).await;
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory)
        .session_id("status-active-checkpoint")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    agent
        .runtime
        .tools
        .tool_runtime
        .set_status_update(snapshot.clone());
    let event_tx = agent.event_emitter();

    let outcome = process_active_checkpoint(
        &agent,
        &event_tx,
        &CancellationToken::new(),
        &CancellationToken::new(),
        &ExecutionController::new(None),
        "status preservation test",
    )
    .await
    .expect("active checkpoint should succeed")
    .expect("active checkpoint should return an outcome");
    let crate::HistoryCompressionOutcome::Applied { projection, .. } = outcome else {
        panic!("active checkpoint should apply");
    };

    assert!(!projection.model_messages.iter().any(|message| {
        message
            .as_tool_result()
            .is_some_and(|result| result.tool_name == mimir_tools::tool_names::UPDATE_STATUS)
    }));
    assert_eq!(
        mimir_tools::status_update::latest_status_from_messages(&projection.model_messages),
        Some(snapshot.clone()),
        "the removed tool round must survive as checkpoint metadata"
    );
    let reopened = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .build()
        .unwrap();
    reopened.restore_session_projection(&projection);
    assert_eq!(
        reopened.runtime.tools.tool_runtime.get_status_update(),
        Some(snapshot.clone())
    );
    assert_eq!(
        agent.runtime.tools.tool_runtime.get_status_update(),
        Some(snapshot)
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the test validates two checkpoints and their shared persisted history"
)]

async fn assembled_pressure_and_later_pressure_apply_repeated_active_checkpoints() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 120_000);
    let messages = active_checkpoint_history();
    persist_active_checkpoint_history(&memory, "repeated-active", &messages).await;
    let agent = Agent::builder()
        .provider(provider.clone())
        .memory(memory.clone())
        .session_id("repeated-active")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());

    stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &active_code_selection(),
        &ExecutionController::new(None),
        &graceful_cancel,
    )
    .await
    .expect("assembled pressure should apply the first checkpoint");
    assert_eq!(provider.requests().len(), 1);

    let later_rounds = vec![
        checkpoint_tool_call("call-3", "read_file"),
        Message::tool_result("call-3", "read_file", "later old ".repeat(20_000), false),
        checkpoint_tool_call("call-4", "shell"),
        Message::tool_result("call-4", "shell", "later recent ".repeat(20_000), false),
    ];
    memory
        .append_entries(
            "repeated-active",
            mimir_memory::SessionAppendParent::Active,
            &later_rounds
                .into_iter()
                .map(mimir_memory::SessionAppendItem::Message)
                .collect::<Vec<_>>(),
        )
        .await
        .expect("later tool rounds should persist");

    agent.runtime.tools.tool_runtime.record_runtime_observation(
        mimir_tools::RuntimeObservation::new(
            mimir_tools::RuntimeObservationKind::Tool,
            "shell",
            "represented before checkpoint",
        ),
    );
    assert_eq!(
        agent
            .runtime
            .tools
            .tool_runtime
            .runtime_observations(8)
            .len(),
        1
    );
    let outcome = agent
        .runtime
        .history_compression
        .process_active_run(
            &agent,
            crate::history_compression::ActiveCheckpointContext {
                event_tx: &event_tx,
                run_cancel: &run_cancel,
                graceful_cancel: &graceful_cancel,
                execution: &ExecutionController::new(None),
                cause: "later assembled request pressure",
            },
        )
        .await
        .expect("later active checkpoint should process");
    assert!(matches!(
        outcome,
        crate::HistoryCompressionOutcome::Applied { .. }
    ));

    assert!(
        agent
            .runtime
            .tools
            .tool_runtime
            .runtime_observations(8)
            .is_empty(),
        "successful projection reload must clear represented transient observations"
    );

    let transcript = memory
        .load_transcript("repeated-active")
        .await
        .expect("transcript should load");
    assert_eq!(
        transcript
            .entries
            .iter()
            .filter(|entry| entry.compaction().is_some())
            .count(),
        2
    );
    let projection = memory
        .project_session("repeated-active", mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("projection should load");
    assert!(projection.model_messages.iter().any(|message| {
        message
            .model_text()
            .contains("preserve this active task exactly")
    }));
}

#[tokio::test]
async fn repeated_provider_overflow_does_not_retry_checkpoint_twice() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = ContextOverflowCheckpointProvider::new(true);
    let messages = active_checkpoint_history();
    persist_active_checkpoint_history(&memory, "repeated-overflow", &messages).await;
    let agent = Agent::builder()
        .provider(provider.clone())
        .memory(memory)
        .session_id("repeated-overflow")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());

    let error = stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &active_code_selection(),
        &ExecutionController::new(None),
        &graceful_cancel,
    )
    .await
    .expect_err("the second provider overflow should be terminal");

    assert!(error.is_context_limit());
    assert_eq!(provider.requests().len(), 2);
}

#[tokio::test]
async fn stream_context_overflow_before_output_checkpoints_and_retries_once() {
    let (result, provider, memory) = run_stream_context_overflow(false, "stream-overflow").await;
    let response = result.expect("overflow before output should recover");

    assert_eq!(response.stop_reason, StopReason::EndTurn);
    assert_eq!(provider.requests().len(), 2);
    assert_eq!(compaction_count(&memory, "stream-overflow").await, 1);
}

#[tokio::test]
async fn context_overflow_rebuild_is_attributed_as_retry() {
    let temp = tempfile::tempdir().expect("usage journal tempdir");
    let journal = Arc::new(mimir_memory::UsageJournal::new(
        temp.path().join("usage.jsonl"),
    ));
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let provider = ContextOverflowCheckpointProvider::streaming(false);
    let messages = active_checkpoint_history();
    persist_active_checkpoint_history(&memory, "overflow-attribution", &messages).await;
    let agent = Agent::builder()
        .provider(provider.clone())
        .memory(memory)
        .shared_usage_journal(Arc::clone(&journal))
        .session_id("overflow-attribution")
        .model("model")
        .with_messages(messages)
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (_control_tx, mut control_rx) = mpsc::channel(1);
    let run_cancel = CancellationToken::new();
    let graceful_cancel = CancellationToken::new();
    let mut guidance = GuidanceQueue::new();
    let mut tool_state = ToolExecutionState::new(&agent, run_cancel.clone());

    stream_model_turn(
        &agent,
        &event_tx,
        &mut control_rx,
        &run_cancel,
        1,
        &mut guidance,
        &mut tool_state,
        &active_code_selection(),
        &ExecutionController::new(None),
        &graceful_cancel,
    )
    .await
    .expect("overflow rebuild should complete");

    assert_eq!(provider.requests().len(), 2);
    let records = journal.load().await.expect("usage journal should load");
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].source, mimir_memory::UsageSource::Main);
    assert_eq!(records[1].source, mimir_memory::UsageSource::Retry);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "test fixture keeps request-frame messages inline"
)]
async fn request_frame_preserves_old_tool_results_before_model_call() {
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 80_000);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .with_messages(vec![
            mimir_types::Message::user("inspect summary_runtime.rs"),
            mimir_types::Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
                invocation: None,
                id: "old_read".to_string(),
                name: mimir_tools::tool_names::READ_FILE.to_string(),
                arguments: serde_json::json!({
                    "paths": ["src/summary_runtime.rs"],
                    "start_line": 1
                }),
                provider_data: serde_json::Value::Null,

                provider_metadata: mimir_types::ProviderMetadata::default(),
            }]),
            mimir_types::Message::tool_result(
                "old_read",
                mimir_tools::tool_names::READ_FILE,
                "old source lines ".repeat(2_500),
                false,
            ),
            mimir_types::Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
                invocation: None,
                id: "middle_shell".to_string(),
                name: mimir_tools::tool_names::SHELL.to_string(),
                arguments: serde_json::json!({
                    "command": "echo middle"
                }),
                provider_data: serde_json::Value::Null,

                provider_metadata: mimir_types::ProviderMetadata::default(),
            }]),
            mimir_types::Message::tool_result(
                "middle_shell",
                mimir_tools::tool_names::SHELL,
                "middle output",
                false,
            ),
            mimir_types::Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
                invocation: None,
                id: "latest_read".to_string(),
                name: mimir_tools::tool_names::READ_FILE.to_string(),
                arguments: serde_json::json!({
                    "paths": ["src/summary_runtime.rs"],
                    "start_line": 225
                }),
                provider_data: serde_json::Value::Null,

                provider_metadata: mimir_types::ProviderMetadata::default(),
            }]),
            mimir_types::Message::tool_result(
                "latest_read",
                mimir_tools::tool_names::READ_FILE,
                "latest source lines ".repeat(100),
                false,
            ),
        ])
        .build()
        .expect("agent should build");
    let event_tx = agent.event_emitter();
    let (events, _registration) = capture_observations(&agent, "request-compaction");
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
    .expect("model turn should complete");

    agent.observation_broker().drain().await;

    let request = captured
        .requests()
        .into_iter()
        .next()
        .expect("provider should receive one request");
    let old_result = request
        .messages
        .iter()
        .filter_map(mimir_types::Message::as_tool_result)
        .find(|result| result.tool_call_id == "old_read")
        .expect("old tool result should be present");
    let latest_result = request
        .messages
        .iter()
        .filter_map(mimir_types::Message::as_tool_result)
        .find(|result| result.tool_call_id == "latest_read")
        .expect("latest tool result should be present");

    assert!(old_result.model_content_text().contains("old source lines"));
    assert!(
        latest_result
            .model_content_text()
            .contains("latest source lines")
    );
    assert!(
        !events
            .lock()
            .unwrap()
            .iter()
            .any(|event| matches!(event, SessionEvent::Tool(ToolEvent::ResultCompacted(_))))
    );
}

#[tokio::test]
async fn execution_state_uses_repaired_request_frame() {
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 80_000);
    let captured = provider.clone();
    let orphan_details = mimir_tools::ToolResult::success("orphan output").details();
    let agent = Agent::builder()
        .provider(provider)
        .with_messages(vec![
            mimir_types::Message::user("continue"),
            mimir_types::Message::tool_result_with_details(
                "orphan-call",
                "orphan_probe_tool",
                mimir_types::ToolResultContent::Text("orphan output".to_string()),
                false,
                orphan_details,
            ),
        ])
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
    .expect("model turn should complete");

    let request = captured
        .requests()
        .into_iter()
        .next()
        .expect("provider should receive one request");
    let system = request
        .instructions
        .stable
        .as_deref()
        .expect("system prompt should render");

    assert!(!system.contains("orphan_probe_tool"));
    assert!(
        request
            .messages
            .iter()
            .filter_map(mimir_types::Message::as_tool_result)
            .all(|result| result.tool_call_id != "orphan-call")
    );
}

#[tokio::test]
async fn request_frame_preserves_persisted_history_content() {
    let provider = CapturingProvider::with_context_window([StopReason::EndTurn], 80_000);
    let captured = provider.clone();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let old_source = "old source lines ".repeat(2_500);
    let latest_source = "latest source lines ".repeat(100);
    let persisted = vec![
        mimir_types::Message::user("inspect summary_runtime.rs"),
        mimir_types::Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
            invocation: None,
            id: "old_read".to_string(),
            name: mimir_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({
                "paths": ["src/summary_runtime.rs"],
                "start_line": 1
            }),
            provider_data: serde_json::Value::Null,

            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        mimir_types::Message::tool_result(
            "old_read",
            mimir_tools::tool_names::READ_FILE,
            old_source.clone(),
            false,
        ),
        mimir_types::Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
            invocation: None,
            id: "middle_shell".to_string(),
            name: mimir_tools::tool_names::SHELL.to_string(),
            arguments: serde_json::json!({
                "command": "echo middle"
            }),
            provider_data: serde_json::Value::Null,

            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        mimir_types::Message::tool_result(
            "middle_shell",
            mimir_tools::tool_names::SHELL,
            "middle output",
            false,
        ),
        mimir_types::Message::assistant_blocks(vec![mimir_types::ContentBlock::ToolCall {
            invocation: None,
            id: "latest_read".to_string(),
            name: mimir_tools::tool_names::READ_FILE.to_string(),
            arguments: serde_json::json!({
                "paths": ["src/summary_runtime.rs"],
                "start_line": 225
            }),
            provider_data: serde_json::Value::Null,

            provider_metadata: mimir_types::ProviderMetadata::default(),
        }]),
        mimir_types::Message::tool_result(
            "latest_read",
            mimir_tools::tool_names::READ_FILE,
            latest_source,
            false,
        ),
    ];
    memory
        .checkpoint("session-a", &persisted, &[])
        .await
        .expect("initial history should checkpoint");

    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .memory(memory.clone())
            .session_id("session-a")
            .build()
            .expect("agent should build"),
    );

    collect_stream_events(agent, "continue")
        .await
        .into_iter()
        .for_each(drop);

    let request = captured
        .requests()
        .into_iter()
        .next()
        .expect("provider should receive one request");
    let old_request_result = request
        .messages
        .iter()
        .filter_map(mimir_types::Message::as_tool_result)
        .find(|result| result.tool_call_id == "old_read")
        .expect("old request tool result should be present");
    assert!(
        old_request_result
            .model_content_text()
            .contains(&old_source)
    );

    let stored = memory
        .load("session-a")
        .await
        .expect("history should load after run");
    let old_stored_result = stored
        .iter()
        .filter_map(mimir_types::Message::as_tool_result)
        .find(|result| result.tool_call_id == "old_read")
        .expect("old stored tool result should be present");
    assert_eq!(old_stored_result.model_content_text(), old_source);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "the regression keeps compression, reopen, and lifecycle transitions together"
)]
async fn saved_plan_context_survives_compression_and_reopen_without_reopening_review() {
    use mimir_memory::{PlanLifecycleStatus, PlanNoticeKind, SessionPlanLifecycle};
    let temp = tempfile::tempdir().unwrap();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let artifact = mimir_types::PlanArtifactIdentity::new("original", "original", "Original task");
    let path = artifact.path_in(temp.path());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        "# Requirements\nOriginal\n# Delivery Plan\n1. Implement\nVerify behavior",
    )
    .unwrap();
    memory
        .append_entries(
            "plan-continuity",
            SessionAppendParent::Active,
            &[
                SessionAppendItem::Message(Message::user("Plan the original task")),
                SessionAppendItem::Message(Message::assistant("Plan saved")),
                SessionAppendItem::RunLifecycle(test_run_lifecycle(
                    "old-run",
                    mimir_memory::RunLifecycleStatus::Completed,
                )),
                SessionAppendItem::PlanLifecycle(SessionPlanLifecycle {
                    artifact: artifact.clone(),
                    status: PlanLifecycleStatus::SavedStopped,
                    notice_kind: PlanNoticeKind::Submitted,
                    source_tool_id: None,
                }),
            ],
        )
        .await
        .unwrap();
    let make_agent = || {
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("plan-continuity")
            .working_dir(temp.path())
            .build()
            .unwrap()
    };
    let warm = make_agent();
    let prepared =
        prepare_plan_input_for_run(&warm, RunInput::new("Plan another task"), SessionMode::Plan)
            .await
            .unwrap();
    assert!(matches!(
        prepared.task_intent(),
        TaskIntent::PlanRefine {
            default_new: true,
            ..
        }
    ));
    let expected_guidance = prepared.plan_guidance(temp.path()).unwrap();
    assert!(expected_guidance.contains("Default to a fresh planning task"));
    warm.compress_history(&CancellationToken::new())
        .await
        .unwrap();
    let cold = make_agent();
    let restored =
        prepare_plan_input_for_run(&cold, RunInput::new("Plan another task"), SessionMode::Plan)
            .await
            .unwrap();
    assert_eq!(
        restored.plan_guidance(temp.path()).unwrap(),
        expected_guidance
    );
    for (status, default_new) in [
        (PlanLifecycleStatus::Drafting, false),
        (PlanLifecycleStatus::ReviewPending, false),
        (PlanLifecycleStatus::SavedStopped, true),
        (PlanLifecycleStatus::Accepted, true),
        (PlanLifecycleStatus::Implementing, true),
    ] {
        cold.append_plan_lifecycle(SessionPlanLifecycle {
            artifact: artifact.clone(),
            status,
            notice_kind: PlanNoticeKind::Submitted,
            source_tool_id: None,
        })
        .await
        .unwrap();
        let prepared =
            prepare_plan_input_for_run(&cold, RunInput::new("Next request"), SessionMode::Plan)
                .await
                .unwrap();
        assert!(
            matches!(prepared.task_intent(), TaskIntent::PlanRefine { default_new: actual, .. } if *actual == default_new)
        );
    }
    cold.append_plan_lifecycle(SessionPlanLifecycle {
        artifact: artifact.clone(),
        status: PlanLifecycleStatus::Completed,
        notice_kind: PlanNoticeKind::Submitted,
        source_tool_id: None,
    })
    .await
    .unwrap();
    let fresh = prepare_plan_input_for_run(&cold, RunInput::new("New task"), SessionMode::Plan)
        .await
        .unwrap();
    assert!(matches!(fresh.task_intent(), TaskIntent::AutoRoute));
    let stale =
        RunInput::plan_refinement_artifact("Queued feedback", "Old content", artifact.clone());
    assert!(
        prepare_plan_input_for_run(&cold, stale, SessionMode::Plan)
            .await
            .is_err()
    );
    cold.append_plan_lifecycle(SessionPlanLifecycle {
        artifact: artifact.clone(),
        status: PlanLifecycleStatus::SavedStopped,
        notice_kind: PlanNoticeKind::Submitted,
        source_tool_id: None,
    })
    .await
    .unwrap();
    std::fs::remove_file(&path).unwrap();
    let fresh = prepare_plan_input_for_run(&cold, RunInput::new("New task"), SessionMode::Plan)
        .await
        .unwrap();
    assert!(matches!(fresh.task_intent(), TaskIntent::PlanDraft));
    let explicit = RunInput::plan_refinement_artifact("Revise the saved file", "Old", artifact);
    assert!(
        prepare_plan_input_for_run(&cold, explicit, SessionMode::Plan)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn accepted_plan_lifecycle_follows_actual_run_outcomes_without_a_frontend() {
    use mimir_memory::{PlanLifecycleStatus as Status, PlanNoticeKind, SessionPlanLifecycle};
    let temp = tempfile::tempdir().unwrap();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let artifact =
        mimir_types::PlanArtifactIdentity::new("durable-plan-id", "sdk-plan", "SDK plan");
    std::fs::create_dir_all(artifact.path_in(temp.path()).parent().unwrap()).unwrap();
    std::fs::write(artifact.path_in(temp.path()), "Implement the saved task").unwrap();
    let agent = Arc::new(
        Agent::builder()
            .provider(PendingProvider::default())
            .memory(memory.clone())
            .session_id("sdk-plan-session")
            .model("model")
            .working_dir(temp.path())
            .build()
            .unwrap(),
    );
    agent
        .append_plan_lifecycle(SessionPlanLifecycle {
            artifact: artifact.clone(),
            status: Status::Accepted,
            notice_kind: PlanNoticeKind::Submitted,
            source_tool_id: None,
        })
        .await
        .unwrap();
    let input = || {
        RunInput::accepted_plan_artifact(
            "Implement the saved task",
            mimir_types::AcceptedPlanContext::CurrentSession,
            artifact.clone(),
        )
    };
    let mut stream = agent.run_stream(input());
    wait_for_stream_event(&mut stream, "implementation request", |event| {
        matches!(
            event,
            SessionEvent::Turn(crate::TurnEvent::ModelRequestStarted { .. })
        )
    })
    .await;
    stream.control().cancel();
    let output = wait_for_stream_completion(&mut stream, "implementation cancellation").await;
    assert_eq!(output.stop_reason, StopReason::Cancelled);
    let projection = memory
        .project_session("sdk-plan-session", mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(
        projection.latest_plan_lifecycle.as_ref().unwrap().status,
        Status::Implementing
    );
    let cold = Arc::new(
        Agent::builder()
            .provider(CapturingProvider::new([StopReason::EndTurn]))
            .memory(memory.clone())
            .session_id("sdk-plan-session")
            .model("model")
            .working_dir(temp.path())
            .build()
            .unwrap(),
    );
    cold.restore_session_projection(&projection);
    let guidance = prepare_plan_input_for_run(
        &cold,
        RunInput::new("tighten scope")
            .with_prompt_intent(mimir_types::PromptIntent::RealtimeFollowUp),
        SessionMode::Build,
    )
    .await
    .unwrap();
    assert_eq!(
        guidance.prompt_intent(),
        mimir_types::PromptIntent::RealtimeFollowUp
    );
    assert!(
        matches!(guidance.task_intent(), TaskIntent::PlanImplement { artifact: current, .. } if current == &artifact)
    );
    collect_stream_events_input(cold.clone(), RunInput::new("continue")).await;
    let projection = memory
        .project_session("sdk-plan-session", mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    let lifecycle = projection.latest_plan_lifecycle.as_ref().unwrap();
    assert_eq!(lifecycle.status, Status::Completed);
    assert_eq!(lifecycle.artifact, artifact);
    let fresh =
        prepare_plan_input_for_run(&cold, RunInput::new("Plan a new task"), SessionMode::Plan)
            .await
            .unwrap();
    assert!(matches!(fresh.task_intent(), TaskIntent::AutoRoute));
}

#[tokio::test]
async fn automatic_checkpoint_retains_visible_anchors_but_rejects_changed_source() {
    use mimir_tools::{Tool, anchor_edit::EditFileTool, file_read::ReadFileTool};

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("sample.txt");
    std::fs::write(&path, "one\ntwo\n").unwrap();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory.clone())
        .session_id("retained-anchors")
        .working_dir(temp.path())
        .model("model")
        .build()
        .unwrap();
    let state = ToolExecutionState::new(&agent, CancellationToken::new());
    let input = serde_json::json!({"paths":["sample.txt"], "include_anchors":true});
    let read = ReadFileTool.execute(input, &state.tool_ctx).await;
    assert!(!read.is_error, "{}", read.content);
    let anchor = read
        .content
        .lines()
        .find(|line| line.ends_with("§two"))
        .unwrap()
        .to_string();
    let mut messages = active_checkpoint_history();
    messages.push(checkpoint_tool_call("read-retained", "read_file"));
    messages.push(Message::tool_result_with_details(
        "read-retained",
        "read_file",
        mimir_types::ToolResultContent::Text(read.content.clone()),
        false,
        read.details(),
    ));
    persist_active_checkpoint_history(&memory, "retained-anchors", &messages).await;
    *agent.conversation.messages.lock() = messages;
    assert!(
        state
            .tool_ctx
            .tool_runtime
            .read_file_hash(&path, true)
            .is_some()
    );
    let outcome = process_active_checkpoint(
        &agent,
        &agent.event_emitter(),
        &CancellationToken::new(),
        &CancellationToken::new(),
        &ExecutionController::new(None),
        "retained anchor regression",
    )
    .await
    .unwrap()
    .unwrap();
    let crate::HistoryCompressionOutcome::Applied { projection, .. } = outcome else {
        panic!("checkpoint must apply")
    };
    assert!(
        projection
            .model_messages
            .iter()
            .any(|message| message.model_text().contains(&anchor))
    );
    let restored = ToolExecutionState::new(&agent, CancellationToken::new());
    assert!(
        restored
            .context_ledger
            .allowed_anchor_words("sample.txt", temp.path())
            .unwrap()
            .contains(anchor.split_once('§').unwrap().0)
    );
    assert!(
        state
            .tool_ctx
            .tool_runtime
            .read_file_hash(&path, true)
            .is_none()
    );
    let edit = serde_json::json!({"files":[{"path":"sample.txt", "edits":[{"edit_type":"replace", "anchor":anchor, "end_anchor":anchor, "text":"TWO"}]}]});
    let result = EditFileTool.execute(edit.clone(), &state.tool_ctx).await;
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\nTWO\n");
    std::fs::write(&path, "one\nexternal\n").unwrap();
    let stale_result = EditFileTool.execute(edit, &state.tool_ctx).await;
    assert!(stale_result.is_error);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\nexternal\n");
}
