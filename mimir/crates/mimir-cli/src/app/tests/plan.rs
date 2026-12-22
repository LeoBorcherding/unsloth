use super::super::*;

use super::support::*;

// Replay the host's chronological patches; old plan state in history is not current.
fn current_runtime_context(messages: &[Message]) -> String {
    let texts = messages
        .iter()
        .filter(|message| matches!(message, Message::System(_)))
        .map(Message::model_text)
        .collect::<Vec<_>>();
    let sections = mimir_test_support::current_runtime_context(texts.iter().map(String::as_str));
    assert!(
        !sections.is_empty(),
        "request must contain retained runtime context"
    );
    sections.into_values().collect::<Vec<_>>().join("\n")
}

fn timestamped_plan_path(root: &std::path::Path, plan_slug: &str) -> Option<std::path::PathBuf> {
    let suffix = format!("-{plan_slug}.md");
    std::fs::read_dir(root.join(".mimir").join("plans"))
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(&suffix))
        })
}

async fn finish_plan_decision(app: &mut App, status: mimir_memory::PlanLifecycleStatus) {
    finish_loading(app).await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while app.state.plan.lifecycle().map(|lifecycle| lifecycle.status) != Some(status) {
            handle_next_session_event(app, "authoritative plan decision should arrive").await;
        }
    })
    .await
    .expect("plan decision update should arrive");
}

#[tokio::test]
async fn completed_plan_lifecycle_clears_the_current_plan_for_fresh_planning() {
    let tmp = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let document = app
        .plan_store
        .save_proposed("session-a", &sample_plan_markdown("Completed plan"))
        .expect("saved plan should write");
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::Accepted,
    )
    .expect("accepted lifecycle should restore");
    assert!(app.state.plan.has_document());

    let completed = document.lifecycle(mimir_memory::PlanLifecycleStatus::Completed);
    app.apply_session_update(Ok((
        None,
        crate::runtime::controller::SessionUpdate::PlanChanged(completed),
    )))
    .await;

    assert!(!app.state.plan.has_document());
    assert!(app.state.plan.lifecycle().is_none());
    assert!(!app.state.plan.review_is_pending());

    app.toggle_plan_mode();
    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.review_is_pending());
}

fn assert_proposed_transcript_contract(app: &App) {
    let parts = app
        .state
        .transcript
        .turns
        .last()
        .expect("proposed turn should commit")
        .parts
        .as_slice();
    let card = parts
        .iter()
        .find_map(|part| match part {
            crate::state::TurnPart::Plan(card) => Some(card),
            _ => None,
        })
        .expect("the proposed plan should commit as a card");
    assert!(card.complete);
    assert_eq!(
        card.markdown,
        sample_plan_markdown("Structured plan").trim()
    );
    assert!(parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Text(text)
            if text.content() == "draft text that stays transcript text"
    )));
    assert!(parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Tool(tool)
            if tool.id == "tool-1" && tool.status == crate::state::ToolStatus::Done
    )));
}

#[tokio::test]
async fn plan_proposal_thin_app_flow_persists_and_opens_review() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.set_input_mode(crate::state::InputMode::Plan).await;
    attach_noop_agent(&mut app);
    app.state
        .set_status_items(vec![in_progress_status("Draft plan")]);
    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: "draft text that stays transcript text".to_string(),
    })));
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Started {
        target_path: None,
        invocation_id: "read-invocation-1".into(),
        name: "read_file".to_string(),
        id: "tool-1".to_string(),
        input: json!({ "path": "crates/mimir-cli/src/app/plan_flow.rs" }),
        presentation: ToolPresentation::new(ToolDisplayKind::FileRead, "Read file"),
    })));
    app.handle_agent_event(Some(SessionEvent::Tool(ToolEvent::Finished(
        crate::state::finished_tool_for_test(
            "tool-1",
            "read_file",
            "plan flow contents",
            false,
            ToolOutputProfile::default(),
            ToolPresentation::new(ToolDisplayKind::FileRead, "Read file"),
            Some(Duration::from_millis(12)),
        ),
    ))));

    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 1,
        text: format!(
            "<proposed_plan>\n{}</proposed_plan>\n",
            sample_plan_markdown("Structured plan")
        ),
    })));
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(crate::plan::tests::proposed(
            "plan-1".to_string(),
            "session-a".to_string(),
            &sample_plan("Structured plan"),
        )),
    )
    .await;

    let document = app
        .state
        .plan
        .document()
        .expect("reducer must expose the persisted plan");
    assert!(document.slug.ends_with("-structured-plan"));
    assert!(
        document.path.exists(),
        "event must cross the PlanStore seam"
    );
    assert!(app.state.plan.review_finalization_pending());
    assert!(app.state.status.is_empty());
    assert!(app.state.view.is_streaming);

    app.state.insert_str("keep this draft");
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "keep this draft");

    complete_agent_turn(&mut app);
    assert!(app.state.plan.review_is_pending());
    assert_proposed_transcript_contract(&app);
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: false,
            focus: crate::state::PlanControlFocus::Actions,
        }
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.plan.is_view_open());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: true,
            prompt_empty: false,
            focus: crate::state::PlanControlFocus::Actions,
        }
    );
}

#[tokio::test]
async fn persisted_plan_resume_replays_the_answer_plan_card() {
    let tmp = tempfile::tempdir().unwrap();
    let mut session_config = SessionConfig::with_id(tmp.path().join("workspace"), "session-a");
    session_config.agent_dir = tmp.path().join("agent");
    session_config.dir = tmp.path().join("sessions");
    session_config.trace = crate::observability::AgentTraceSettings::disabled();
    let memory =
        mimir_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let document = crate::plan::PlanStore::for_cwd(&session_config.cwd)
        .save_proposed("session-a", &sample_plan_markdown("Structured plan"))
        .expect("proposed plan should save");

    memory
        .checkpoint(
            "session-a",
            &[
                Message::user("make a plan"),
                Message::assistant(format!(
                    "Here is the plan.\n<proposed_plan>\n{}</proposed_plan>",
                    sample_plan_markdown("Structured plan")
                )),
            ],
            &[],
        )
        .await
        .expect("session should checkpoint");
    memory
        .append_entries(
            "session-a",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::PlanLifecycle(
                document.lifecycle(mimir_memory::PlanLifecycleStatus::ReviewPending),
            )],
        )
        .await
        .expect("plan lifecycle should store");

    let projection = memory
        .project_session("session-a", mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("session should project");

    let durable_lifecycle = projection
        .latest_plan_lifecycle
        .as_ref()
        .expect("projection owner must retain review lifecycle");
    assert_eq!(
        durable_lifecycle.status,
        mimir_memory::PlanLifecycleStatus::ReviewPending
    );
    assert_eq!(durable_lifecycle.artifact, document.identity());
    let snapshot = crate::plan::PlanStore::for_cwd(&session_config.cwd)
        .artifact_snapshot("session-a", &durable_lifecycle.artifact);
    let cold_document = crate::plan::PlanStore::load_artifact(&snapshot)
        .expect("cold artifact read should succeed")
        .expect("durable lifecycle must address a plan");
    assert_eq!(cold_document.sections, document.sections);
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.apply_session_projection(&projection);

    let card = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| turn.parts.iter())
        .find_map(|part| match part {
            crate::state::TurnPart::Plan(card) => Some(card),
            _ => None,
        })
        .expect("the proposed plan should replay as a card");
    assert!(card.markdown.starts_with("# Structured plan"));
    assert_eq!(
        mimir_types::PlanProposal::from_markdown(&card.markdown)
            .unwrap()
            .delivery_steps
            .iter()
            .map(|step| step.title.as_str())
            .collect::<Vec<_>>(),
        ["Tool metadata", "Mimir save"]
    );
}

#[tokio::test]
async fn plan_proposed_event_is_ignored_outside_plan_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_agent_event(Some(SessionEvent::Plan(crate::plan::tests::proposed(
        "plan-1".to_string(),
        "session-a".to_string(),
        &sample_plan("Structured plan"),
    ))));

    assert!(app.state.plan.document().is_none());
    assert!(!app.state.plan.is_view_open());
    assert!(timestamped_plan_path(tmp.path(), "structured-plan").is_none());
}

#[tokio::test]
async fn restore_plan_for_session_uses_lifecycle_plan_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let old = app
        .plan_store
        .save_proposed("session-a", &sample_plan_markdown("Old plan"))
        .expect("old plan should save");
    app.plan_store
        .save_proposed(
            "session-a",
            &sample_plan_markdown("Unrelated restored plan"),
        )
        .expect("saved plan should save");

    restore_plan_for_document(
        &mut app,
        &old,
        mimir_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("lifecycle plan should restore");

    let document = app
        .state
        .plan
        .document()
        .expect("lifecycle plan should restore");
    assert!(document.slug.ends_with("-old-plan"));
    assert!(document.markdown.contains("Ship the structured plan."));
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
}

#[tokio::test]
async fn invalid_plan_edit_blocks_decisions_and_recovers_without_stale_review() {
    let temp = tempfile::tempdir().unwrap();
    let mut app = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), "session-a"),
    );
    attach_noop_agent(&mut app);
    let saved = app
        .plan_store
        .save_proposed("session-a", &sample_plan_markdown("Exact Display Name"))
        .unwrap();
    let identity =
        mimir_types::PlanArtifactIdentity::new("durable-id", &saved.slug, "Exact Display Name");
    let artifact = app.plan_store.artifact_snapshot("session-a", &identity);
    let document = crate::plan::PlanStore::load_artifact(&artifact)
        .unwrap()
        .unwrap();
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::ReviewPending,
    )
    .unwrap();
    let lifecycle = app.state.plan.lifecycle().cloned().unwrap();
    let generation = app.plan_watcher.generation();
    app.state.plan.open_view();
    std::fs::write(
        &document.path,
        "---\nsessionId: session-a\n---\n## Summary\n---",
    )
    .unwrap();
    app.handle_plan_artifact_changed(generation, &document.path);
    assert!(!app.state.plan.has_document());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.plan.tracked_artifact(), Some(&artifact));
    assert_eq!(app.state.plan.lifecycle(), Some(&lifecycle));
    assert!(app.plan_watcher.accepts_event(generation, &document.path));
    let count = app.state.transcript.turns.len();
    assert!(!app.reload_current_plan());
    assert!(!app.reload_current_plan());
    assert_eq!(
        app.state.transcript.turns.len(),
        count,
        "unchanged invalid content must not repeat diagnostics"
    );
    app.handle_plan_action(crate::state::PlanAction::Implement);
    app.handle_plan_action(crate::state::PlanAction::SaveAndStop);
    assert!(!app.transition_pending());
    assert_eq!(app.state.plan.lifecycle(), Some(&lifecycle));
    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(!app.state.plan.is_view_open());

    std::fs::write(&document.path, &document.markdown).unwrap();
    app.handle_plan_artifact_changed(generation, &document.path);
    assert_eq!(app.state.plan.document().unwrap().identity(), identity);
    assert_eq!(
        app.state.transcript.turns.len(),
        count,
        "revalidation must not announce another plan"
    );

    std::fs::write(
        &document.path,
        document
            .markdown
            .replace("sessionId: session-a", "sessionId: other"),
    )
    .unwrap();
    assert!(!app.reload_current_plan());
    assert_eq!(app.state.plan.tracked_artifact(), Some(&artifact));
    std::fs::write(&document.path, &document.markdown).unwrap();
    assert!(app.reload_current_plan());
    assert_eq!(app.state.plan.document().unwrap().identity(), identity);
}

#[tokio::test]
async fn plan_feedback_revises_the_artifact_under_review_with_the_same_tools() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let recorded = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&recorded));
    app.set_input_mode(crate::state::InputMode::Plan).await;
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(crate::plan::tests::proposed(
            "plan-1".to_string(),
            "session-a".to_string(),
            &sample_plan("Ship feature"),
        )),
    )
    .await;
    complete_agent_turn(&mut app);
    let document = app
        .state
        .plan
        .document()
        .expect("plan event should save document")
        .clone();
    let reloaded_markdown = document
        .markdown
        .replace("Ship the structured plan.", "Reloaded plan body from disk.");
    std::fs::write(&document.path, reloaded_markdown)
        .expect("test should update saved plan artifact");
    assert!(
        app.reload_current_plan(),
        "PlanStore owner should reload disk edits"
    );
    app.state.insert_str("tighten the saved plan");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    let prompt = match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => prompt,
        event => panic!("expected submit app event, got {event:?}"),
    };
    app.submit_prompt(prompt).await;
    assert!(app.controller().is_busy(), "revision stream should start");
    drain_until_idle(&mut app).await;
    assert!(app.state.plan.review_is_pending());

    let recorded = recorded
        .lock()
        .expect("recorded request mutex should not be poisoned")
        .take()
        .unwrap_or_else(|| {
            panic!(
                "provider should capture request; transcript={:?}",
                app.state.transcript.turns
            )
        });
    let context = current_runtime_context(&recorded.messages);
    assert!(context.contains(&document.path.display().to_string()));
    assert!(context.contains("Status: review_pending"));
    assert!(context.contains("[PLAN] mode"));
    let model_text = recorded
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        model_text.contains(
            "<issue_description mode=\"plan\">\ntighten the saved plan\n</issue_description>"
        ),
        "{model_text}"
    );
    assert!(
        recorded
            .tool_names
            .iter()
            .any(|name| name == mimir_tools::tool_names::EDIT_FILE)
    );
}

#[tokio::test]
async fn no_new_plan_completion_restores_existing_review_chooser() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state
        .plan
        .review_sample_plan(crate::plan::tests::document(
            ("ship-feature", "ship-feature", "ship-feature"),
            sample_plan("ship-feature"),
        ));
    app.state
        .plan
        .review_action_mut()
        .expect("review action should exist")
        .select_index(2);
    app.state.plan.mark_proposal_pending();

    app.handle_assistant_completion();

    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.selected_review_action(),
        Some(crate::state::PlanAction::SaveAndStop)
    );
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions,
        }
    );
}

#[tokio::test]
async fn realtime_follow_up_defers_plan_binding_until_the_shared_run_boundary() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    attach_noop_agent(&mut app);
    let session_id = app.session.config.id.clone();
    app.state.plan.start_session(&session_id);
    assert!(
        app.state.plan.set_document(
            PlanDocument::from_proposal(
                session_id,
                mimir_types::PlanArtifactIdentity::new(
                    "ship-feature",
                    "ship-feature",
                    "ship-feature"
                ),
                "plan.md".into(),
                None,
                String::new(),
                sample_plan("ship-feature"),
            )
            .unwrap()
        )
    );
    set_plan_lifecycle(&mut app, mimir_memory::PlanLifecycleStatus::Implementing);
    app.set_input_mode(crate::state::InputMode::Chat).await;

    let _admission = app.controller().acquire_prompt().unwrap();
    enqueue_realtime_follow_up(&mut app, prompt_submission("tighten scope")).await;
    assert_eq!(
        app.state
            .transcript
            .pending_inputs()
            .last()
            .map(crate::state::PendingInput::text),
        Some("tighten scope")
    );
    assert!(app.state.transcript.turns.is_empty());
    assert!(app.state.view.dirty);

    let follow_up = app
        .controller()
        .follow_ups
        .front()
        .expect("follow-up should be queued");
    assert_eq!(follow_up.input().visible_text(), "tighten scope");
    assert_eq!(
        follow_up.input().prompt_intent(),
        mimir_agent::PromptIntent::RealtimeFollowUp
    );
    assert!(matches!(
        follow_up.input().task_intent(),
        mimir_agent::TaskIntent::Task
    ));
}

#[tokio::test]
async fn plan_review_completion_records_durably_without_parent_turn() {
    for completion_before_run_complete in [true, false] {
        let temp = tempfile::tempdir().expect("temporary project should open");
        let session_id = if completion_before_run_complete {
            "plan-completion-before"
        } else {
            "plan-completion-after"
        };
        let mut app = App::new_with_session_config(
            EventHandler::new_for_test(),
            SessionConfig::with_id(temp.path(), session_id),
        );
        let memory = app.memory.clone();
        attach_noop_agent_with_memory(&mut app, memory.clone());
        app.set_input_mode(crate::state::InputMode::Plan).await;
        app.state.begin_stream();
        handle_observed_agent_event(
            &mut app,
            SessionEvent::Plan(crate::plan::tests::proposed(
                "plan-1".to_string(),
                session_id.to_string(),
                &sample_plan("Completion barrier"),
            )),
        )
        .await;

        let run_id = format!("agent-{session_id}");
        let record_completion = |app: &mut App| {
            app.subagents
                .complete_snapshot_for_test(completed_subagent_snapshot(
                    &run_id,
                    "Inspect Plan completion",
                ));
            app.handle_subagent_completed(&run_id);
        };
        if completion_before_run_complete {
            record_completion(&mut app);
        }
        complete_agent_turn(&mut app);
        if !completion_before_run_complete {
            record_completion(&mut app);
        }

        app.controller()
            .host_for_test()
            .finish_plan_turn()
            .await
            .unwrap();

        assert!(!app.controller().is_busy());
        assert!(
            app.subagents
                .outcome(&run_id)
                .expect("subagent should remain addressable")
                .is_some()
        );

        let deadline = Instant::now() + Duration::from_secs(1);
        let projection = loop {
            assert!(
                Instant::now() < deadline,
                "completion notice should reach session persistence"
            );
            let projection = memory
                .project_session(session_id, mimir_memory::SessionLeafTarget::Default)
                .await
                .expect("session should project");
            let matching = projection
                .prompt_commands
                .iter()
                .filter(|command| {
                    command.status == mimir_memory::PromptCommandStatus::Started
                        && command
                            .subagent_completions
                            .iter()
                            .any(|completion| completion.agent_id() == run_id)
                })
                .count();
            if matching == 1 {
                break projection;
            }
            tokio::task::yield_now().await;
        };
        assert!(projection.display_items.iter().any(|item| {
            matches!(
                &item.item,
                mimir_memory::SessionDisplayItem::SubagentCompletions(completions)
                    if completions.iter().any(|completion| completion.agent_id() == run_id)
            )
        }));
    }
}

#[tokio::test]
async fn completed_plan_implementation_clears_active_plan_lifecycle() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_noop_agent_with_memory(&mut app, memory.clone());
    let session_id = app.session.config.id.clone();
    app.state.plan.start_session(&session_id);
    let document = PlanDocument::from_proposal(
        session_id.clone(),
        mimir_types::PlanArtifactIdentity::new("ship-feature", "ship-feature", "ship-feature"),
        "plan.md".into(),
        None,
        String::new(),
        sample_plan("ship-feature"),
    )
    .unwrap();
    assert!(app.state.plan.set_document(document.clone()));
    set_plan_lifecycle(&mut app, mimir_memory::PlanLifecycleStatus::Implementing);
    app.state.begin_stream();

    app.handle_agent_event_for_stream(
        Some(ActiveStreamKind::AgentTurn),
        Some(SessionEvent::Run(RunEvent::Complete(Box::new(
            empty_agent_output(),
        )))),
        None,
    );

    // Run completion alone no longer retires the plan; the controller's
    // durable lifecycle publication owns the retire.
    assert!(app.state.plan.document().is_some());

    app.apply_session_update(Ok((
        None,
        crate::runtime::controller::SessionUpdate::PlanChanged(
            document.lifecycle(mimir_memory::PlanLifecycleStatus::Completed),
        ),
    )))
    .await;

    let projection = memory
        .project_session(&session_id, mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("active branch should project");
    assert!(projection.plan_lifecycle.is_none());
    assert!(app.state.plan.is_idle());
    assert!(app.state.plan.document().is_none());
}

#[tokio::test]
async fn implement_in_a_fresh_context_shows_the_handoff_in_the_transcript() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.set_input_mode(crate::state::InputMode::Plan).await;
    attach_noop_agent(&mut app);
    app.memory
        .checkpoint(
            "session-a",
            &[
                Message::user("plan the feature"),
                Message::assistant(format!(
                    "<proposed_plan>\n{}</proposed_plan>",
                    sample_plan_markdown("Ship feature")
                )),
            ],
            &[],
        )
        .await
        .unwrap();
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(crate::plan::tests::proposed(
            "plan-1".to_string(),
            "session-a".to_string(),
            &sample_plan("Ship feature"),
        )),
    )
    .await;
    complete_agent_turn(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(app.pending_transition.is_some());
    finish_loading(&mut app).await;

    let handoff = |app: &App| {
        app.state.transcript.turns.iter().any(|turn| {
            turn.parts.iter().any(|part| {
                matches!(
                    part,
                    crate::state::TurnPart::Checkpoint(notice)
                        if notice.trigger == mimir_memory::SessionCompactionTrigger::PlanHandoff
                            && notice.phase == mimir_agent::HistoryCheckpointPhase::Applied
                )
            })
        })
    };
    tokio::time::timeout(Duration::from_secs(2), async {
        while !handoff(&app) {
            handle_next_session_event(&mut app, "the handoff checkpoint should arrive").await;
        }
    })
    .await
    .expect("the transcript should show the cleared context");
    let area = ratatui::layout::Rect::new(0, 0, 100, 40);
    let mut buffer = ratatui::buffer::Buffer::empty(area);
    crate::ui::render_app_for_test(&mut app, area, &mut buffer);
    let rendered: String = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    assert!(
        rendered.contains("Context cleared for implementation"),
        "{rendered}"
    );
}

#[tokio::test]
async fn save_and_stop_thin_flow_preserves_cold_reload_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.set_input_mode(crate::state::InputMode::Plan).await;
    attach_noop_agent(&mut app);
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(crate::plan::tests::proposed(
            "plan-1".to_string(),
            "session-a".to_string(),
            &sample_plan("Ship feature"),
        )),
    )
    .await;
    complete_agent_turn(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.plan.is_view_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.pending_transition.is_some());
    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    finish_plan_decision(&mut app, mimir_memory::PlanLifecycleStatus::SavedStopped).await;

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(!app.state.plan.is_view_open());
    assert!(!app.state.plan.review_is_pending());
    assert!(app.state.plan.is_idle());
    assert!(app.state.plan.document().is_some());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    let saved = app
        .state
        .plan
        .document()
        .expect("save-and-stop must retain the artifact owner")
        .clone();
    let cold_snapshot = crate::plan::PlanStore::for_cwd(tmp.path())
        .artifact_snapshot("session-a", &saved.identity());
    let cold_document = crate::plan::PlanStore::load_artifact(&cold_snapshot)
        .expect("cold PlanStore read should succeed")
        .expect("saved-stopped artifact should remain readable");
    assert_eq!(cold_document.markdown, saved.markdown);

    assert!(timestamped_plan_path(tmp.path(), "ship-feature").is_some());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.plan.is_view_open());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanView {
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions,
            controls_visible: true,
        }
    );
    assert!(!app.state.plan.review_is_pending());

    let resumed_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut resumed = App::new_with_session_config(EventHandler::new_for_test(), resumed_config);
    assert_eq!(app.state.plan.document(), Some(&saved));
    restore_plan_for_document(
        &mut resumed,
        &saved,
        mimir_memory::PlanLifecycleStatus::SavedStopped,
    )
    .expect("fresh session should restore saved plan artifact");
    assert!(!resumed.state.plan.is_view_open());
    assert!(!resumed.state.plan.review_is_pending());
    assert_eq!(
        resumed.state.input_surface(),
        crate::state::InputSurface::Prompt
    );

    resumed
        .handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    let document = resumed
        .state
        .plan
        .document()
        .expect("saved plan should stay loaded after Ctrl-P");
    assert!(document.slug.ends_with("-ship-feature"));
    assert!(resumed.state.plan.is_view_open());
    assert_eq!(
        resumed.state.input_surface(),
        crate::state::InputSurface::PlanView {
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions,
            controls_visible: true,
        }
    );
}

#[tokio::test]
async fn plan_context_requests_read_proposed_saved_and_restored_lifecycles() {
    let temp = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(temp.path(), "session-a");
    let captured = Arc::new(std::sync::Mutex::new(None));
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let memory = app.memory.clone();
    attach_recording_agent_with_memory(&mut app, Arc::clone(&captured), memory.clone());
    app.set_input_mode(crate::state::InputMode::Plan).await;
    app.state.begin_stream();
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(crate::plan::tests::proposed(
            "plan-1".to_string(),
            "session-a".to_string(),
            &sample_plan("Ship feature"),
        )),
    )
    .await;
    complete_agent_turn(&mut app);
    let plan_path = app
        .state
        .plan
        .document()
        .expect("proposed plan should be loaded")
        .path
        .display()
        .to_string();

    app.set_input_mode(crate::state::InputMode::Chat).await;
    app.start_agent_input(mimir_agent::RunInput::new("Where is the proposed plan?"));
    drain_until_idle(&mut app).await;
    let proposed = captured
        .lock()
        .expect("request mutex should not be poisoned")
        .take()
        .expect("ordinary request should be captured");
    let proposed_context = current_runtime_context(&proposed.messages);
    assert!(proposed_context.contains(&format!("Artifact: {plan_path}")));
    assert!(proposed_context.contains("Name: Ship feature"));
    assert!(proposed_context.contains("Status: review_pending"));
    assert!(!proposed_context.contains("Status: saved_stopped"));

    app.set_input_mode(crate::state::InputMode::Plan).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .expect("plan view should open");
    app.handle_key_events(KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE))
        .await
        .expect("save-and-stop should select");
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .expect("save-and-stop should apply");

    assert!(app.pending_transition.is_some());
    finish_plan_decision(&mut app, mimir_memory::PlanLifecycleStatus::SavedStopped).await;

    app.start_agent_input(mimir_agent::RunInput::new("What status is the plan?"));
    drain_until_idle(&mut app).await;
    let saved = captured
        .lock()
        .expect("request mutex should not be poisoned")
        .take()
        .expect("saved-stop request should be captured");
    let saved_context = current_runtime_context(&saved.messages);
    assert!(saved_context.contains(&format!("Artifact: {plan_path}")));
    assert!(saved_context.contains("Status: saved_stopped"));
    assert!(!saved_context.contains("Status: review_pending"));

    let projection = memory
        .project_session("session-a", mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("session should project");
    assert_eq!(
        projection
            .latest_plan_lifecycle
            .as_ref()
            .expect("latest plan lifecycle should project")
            .status,
        mimir_memory::PlanLifecycleStatus::SavedStopped
    );
    let durable = projection
        .latest_plan_lifecycle
        .as_ref()
        .expect("durable owner should expose the current lifecycle");
    assert!(durable.artifact.slug.ends_with("-ship-feature"));
    assert_eq!(durable.artifact.display_name, "Ship feature");

    assert!(projection.model_messages.iter().all(|message| {
        !message.display_text().contains("saved_stopped")
            && !message.display_text().contains(&plan_path)
    }));

    let restored_capture = Arc::new(std::sync::Mutex::new(None));
    let restored_config = SessionConfig::with_id(temp.path(), "session-a");
    let mut restored = App::new_with_session_config(EventHandler::new_for_test(), restored_config);
    attach_recording_agent_with_memory(&mut restored, Arc::clone(&restored_capture), memory);
    restored.apply_session_projection(&projection);
    restored.start_agent_input(mimir_agent::RunInput::new("Find the restored plan."));
    drain_until_idle(&mut restored).await;
    let restored_request = restored_capture
        .lock()
        .expect("request mutex should not be poisoned")
        .take()
        .expect("restored ordinary request should be captured");
    let restored_context = current_runtime_context(&restored_request.messages);
    assert!(restored_context.contains(&format!("Artifact: {plan_path}")));
    assert!(restored_context.contains("Status: saved_stopped"));
    assert!(!restored_context.contains("Status: review_pending"));
}

#[tokio::test]
async fn fork_flow_reowns_saved_plan_artifact() {
    let tempdir = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tempdir.path(), "source-session");
    let memory =
        mimir_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    memory
        .checkpoint(
            &session_config.id,
            &[
                Message::user("root prompt"),
                Message::assistant("root answer"),
            ],
            &[],
        )
        .await
        .expect("source session should checkpoint");
    let store = crate::plan::PlanStore::for_cwd(&session_config.cwd);
    let source_document = store
        .save_proposed(&session_config.id, &sample_plan_markdown("Forked Plan"))
        .expect("source plan should save");
    let source_lifecycle =
        source_document.lifecycle(mimir_memory::PlanLifecycleStatus::SavedStopped);
    memory
        .append_entries(
            &session_config.id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::PlanLifecycle(source_lifecycle.clone()),
                mimir_memory::SessionAppendItem::Message(Message::user("refine this plan")),
            ],
        )
        .await
        .expect("source plan lifecycle should persist");
    let transcript = memory
        .load_transcript(&session_config.id)
        .await
        .expect("source transcript should load");
    let selected_entry_id = transcript
        .default_leaf_id()
        .expect("source session should have an active leaf")
        .clone();

    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.fork_tree_session(crate::state::TreeActionTarget { selected_entry_id })
        .await
        .expect("fork should preserve the active plan");
    finish_loading(&mut app).await;

    let target_session_id = app.session.config.id.clone();
    let projection = memory
        .project_session(&target_session_id, mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("forked projection should load");
    let target_lifecycle = projection
        .plan_lifecycle
        .as_ref()
        .expect("fork should retain an active plan lifecycle");
    assert_eq!(target_lifecycle.status, source_lifecycle.status);
    assert_eq!(
        target_lifecycle.artifact.display_name,
        source_lifecycle.artifact.display_name
    );
    assert_ne!(
        target_lifecycle.artifact.slug,
        source_lifecycle.artifact.slug
    );

    let target_snapshot = store.artifact_snapshot(&target_session_id, &target_lifecycle.artifact);
    let target_document = crate::plan::PlanStore::load_artifact(&target_snapshot)
        .expect("target plan should be readable")
        .expect("target plan should exist");

    assert_eq!(
        target_lifecycle.artifact.plan_id,
        target_document.identity().plan_id
    );
    assert_eq!(
        target_lifecycle.artifact.slug,
        target_document.identity().slug,
        "forked lifecycle must address the copied PlanStore artifact"
    );
    assert_eq!(target_lifecycle.artifact.display_name, "Forked Plan");
    assert_eq!(target_document.session_id, target_session_id);
    assert_eq!(target_document.sections, source_document.sections);
    assert_eq!(
        app.state
            .plan
            .document()
            .expect("forked plan should be restored")
            .session_id,
        app.session.config.id
    );
    let source_snapshot = store.artifact_snapshot("source-session", &source_lifecycle.artifact);
    assert!(
        crate::plan::PlanStore::load_artifact(&source_snapshot)
            .expect("source plan should remain readable")
            .is_some()
    );
}

#[tokio::test]
async fn restore_accepted_lifecycle_returns_to_actionable_review() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let document = app
        .plan_store
        .save_proposed("session-a", &sample_plan_markdown("Accepted plan"))
        .expect("saved plan should save");
    let accepted = document;

    restore_plan_for_document(
        &mut app,
        &accepted,
        mimir_memory::PlanLifecycleStatus::Accepted,
    )
    .expect("accepted lifecycle should restore");

    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.selected_review_action(),
        Some(crate::state::PlanAction::Implement)
    );
}

#[tokio::test]
async fn restore_without_lifecycle_ignores_untagged_markdown() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let messages = vec![
        Message::user("Add configurable formatting"),
        Message::assistant("# Requirements\nPlain markdown plan"),
    ];

    app.state.replace_history(&messages);
    restore_without_plan_lifecycle(&mut app);

    assert!(app.state.plan.document().is_none());
    assert!(!app.state.plan.is_view_open());
    assert!(
        !tmp.path()
            .join(".mimir/plans/add-configurable-formatting.md")
            .exists()
    );
}

#[tokio::test]
async fn plan_entry_review_state_follows_lifecycle() {
    use mimir_memory::PlanLifecycleStatus;
    for status in [
        PlanLifecycleStatus::ReviewPending,
        PlanLifecycleStatus::SavedStopped,
        PlanLifecycleStatus::Accepted,
        PlanLifecycleStatus::Implementing,
    ] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        open_plan_review(&mut app);
        set_plan_lifecycle(&mut app, status);
        app.set_input_mode(crate::state::InputMode::Chat).await;
        app.toggle_plan_mode();
        assert_eq!(
            app.state.plan.review_is_pending(),
            matches!(
                status,
                PlanLifecycleStatus::ReviewPending | PlanLifecycleStatus::Accepted
            )
        );
    }
}
