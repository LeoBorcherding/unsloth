use super::super::*;

use super::support::*;

// Replay the host's chronological patches; old plan state in history is not current.
fn current_runtime_context(messages: &[Message]) -> String {
    let mut sections = std::collections::BTreeMap::new();
    let mut baseline = false;
    for message in messages {
        if !matches!(message, Message::System(_)) {
            continue;
        }
        let text = message.model_text();
        if !text.starts_with("Host runtime context update (v1).") {
            continue;
        }
        let (_, json) = text.split_once('\n').expect("context update has a body");
        let update: serde_json::Value = serde_json::from_str(json).unwrap();
        if update["reset"].as_bool().unwrap() {
            sections.clear();
            baseline = true;
        }
        assert!(baseline, "context patches require a baseline");
        for (name, value) in update["sections"].as_object().unwrap() {
            if value.is_null() {
                sections.remove(name);
            } else {
                sections.insert(name.clone(), value.as_str().unwrap().to_owned());
            }
        }
    }
    assert!(baseline, "request must contain retained runtime context");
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
        .save_submitted("session-a", &submitted_plan("Completed plan"))
        .expect("saved plan should write");
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::Accepted,
    )
    .expect("accepted lifecycle should restore");
    assert!(app.state.plan.has_document());

    let completed = document.lifecycle(
        mimir_memory::PlanLifecycleStatus::Completed,
        mimir_memory::PlanNoticeKind::Submitted,
        None,
    );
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

#[tokio::test]
async fn ctrl_p_without_submitted_plan_keeps_plan_draft_closed() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.insert_str("draft prompt");

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.prompt.text(), "draft prompt");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.prompt.text(), "draft prompt");
    assert_eq!(app.state.view.status, "No submitted plan yet");
}

#[tokio::test]
async fn ctrl_p_toggles_plan_review_view_without_clearing_actions() {
    let temp = tempfile::tempdir().unwrap();
    let mut app = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), "session-a"),
    );
    open_plan_review(&mut app);
    let document = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Ship feature"))
        .unwrap();
    app.state.plan.review_submitted_plan(document);

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, "Plan review");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, "Plan review");

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, "Plan review");
}

#[tokio::test]
async fn ctrl_p_without_plan_reports_no_plan() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(!app.state.plan.is_view_open());
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert_eq!(app.state.view.status, "No submitted plan yet");
}

#[tokio::test]
async fn shift_tab_toggles_chat_and_plan_modes() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(!app.state.plan.is_view_open());
    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "x");
    assert!(app.pending_transition.is_some());
    finish_loading(&mut app).await;
    assert_eq!(app.state.prompt.text(), "x");

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(!app.state.plan.review_is_pending());
}

#[tokio::test]
async fn slash_plan_toggles_plan_mode() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/plan")).await;
    finish_loading(&mut app).await;

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.view.status, "Ready");
}

#[tokio::test]
async fn plan_progress_update_does_not_open_actions_or_save_plan() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.transcript.turns.push(crate::state::Turn {
        role: crate::state::TurnRole::Assistant,
        parts: vec![crate::state::TurnPart::Text(
            "I am still investigating the codebase.".into(),
        )],
    });

    app.handle_assistant_completion();

    assert!(app.state.plan.document().is_none());
    assert!(!app.state.plan.is_view_open());
    assert!(!app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, PLAN_FORMAT_STATUS);
    assert!(!tmp.path().join(".mimir/plans/progress.md").exists());
}

fn assert_submitted_transcript_contract(app: &App) {
    let parts = app
        .state
        .transcript
        .turns
        .last()
        .expect("submitted turn should commit")
        .parts
        .as_slice();
    let preview = parts
        .iter()
        .find_map(|part| match part {
            crate::state::TurnPart::PlanReady(preview) => Some(preview),
            _ => None,
        })
        .expect("plan-ready preview should be committed");
    assert_eq!(preview.name, "Structured plan");
    assert_eq!(
        preview
            .steps
            .iter()
            .map(|step| step.title.as_str())
            .collect::<Vec<_>>(),
        ["Tool metadata", "Mimir save"]
    );
    assert_eq!(preview.total_steps, 2);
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
    assert!(!parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Text(text)
            if text.content().contains("should be discarded")
    )));
    assert!(!parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::Tool(tool) if tool.name == "plan_ready"
    )));
}

#[tokio::test]
async fn plan_submission_thin_app_flow_persists_and_opens_review() {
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

    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Structured plan"),
        }),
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
    assert_eq!(
        app.state.view.status,
        "Plan finalization is finishing; draft retained"
    );

    complete_agent_turn(&mut app);
    assert!(app.state.plan.review_is_pending());
    assert_submitted_transcript_contract(&app);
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
async fn submitted_plan_store_write_survives_cold_reload() {
    let tmp = tempfile::tempdir().expect("tempdir should be created");
    let store = crate::plan::PlanStore::for_cwd(tmp.path());
    let written = store
        .save_submitted("session-a", &submitted_plan("Structured plan"))
        .expect("submitted plan should persist");

    assert_eq!(written.proposal, submitted_plan("Structured plan"));
    assert!(written.markdown.contains("# Delivery Plan"));
    let snapshot = crate::plan::PlanStore::for_cwd(tmp.path())
        .artifact_snapshot("session-a", &written.identity());
    let reloaded = crate::plan::PlanStore::load_artifact(&snapshot)
        .expect("cold load should succeed")
        .expect("plan should exist");
    assert_eq!(reloaded.session_id, "session-a");
    assert_eq!(reloaded.slug, written.slug);

    assert_eq!(reloaded.markdown, written.markdown);
    assert_eq!(
        reloaded
            .sections
            .iter()
            .map(|section| section.title.as_str())
            .collect::<Vec<_>>(),
        [
            "Requirements",
            "Technical Design",
            "Testing",
            "Delivery Plan"
        ]
    );
    assert!(reloaded.sections[3].body.contains("Tool metadata"));
}

#[tokio::test]
async fn plan_submitted_event_commits_work_duration_footer() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.set_input_mode(crate::state::InputMode::Plan).await;
    attach_noop_agent(&mut app);

    app.state.apply_stream_event(&StreamEvent::TextDelta {
        index: 0,
        text: "draft plan text".to_string(),
    });
    app.state.view.stream_started_at = Instant::now().checked_sub(Duration::from_secs(121));
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Structured plan"),
        }),
    )
    .await;
    complete_agent_turn(&mut app);

    let parts = app
        .state
        .transcript
        .turns
        .last()
        .expect("assistant turn should be committed")
        .parts
        .as_slice();
    assert!(parts.iter().any(|part| matches!(
        part,
        crate::state::TurnPart::WorkDuration(duration) if duration.as_secs() > 60
    )));
}

#[tokio::test]
async fn persisted_plan_resume_thin_flow_replays_delivery_preview() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig {
        id: "session-a".to_string(),
        agent_dir: tmp.path().join("agent"),
        dir: tmp.path().join("sessions"),
        cwd: tmp.path().join("workspace"),
        thinking_effort: crate::session::ThinkingEffort::default(),
        classifier: None,

        summary_model: None,
        brainstorm_mode_enabled: true,
        default_provider: None,
        default_model: None,
        hidden_models: std::collections::HashMap::new(),
        custom_providers: std::collections::HashMap::new(),

        model_catalog: Default::default(),
        default_project_trust: crate::trust::DefaultProjectTrust::Ask,
        project_trusted: true,
        web_search_provider: mimir_tools::web_search::WebSearchProvider::default(),
        subagents: crate::config::SubagentSettings::default(),

        theme_name: crate::ui::theme::DEFAULT_THEME_NAME.to_string(),
        trace: crate::observability::AgentTraceSettings::disabled(),
    };
    let memory =
        mimir_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let document = crate::plan::PlanStore::for_cwd(&session_config.cwd)
        .save_submitted("session-a", &submitted_plan("Structured plan"))
        .expect("submitted plan should save");

    memory
        .checkpoint("session-a", &[Message::user("make a plan")], &[])
        .await
        .expect("session should checkpoint");
    memory
        .append_entries(
            "session-a",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::PlanLifecycle(
                document.lifecycle(
                    mimir_memory::PlanLifecycleStatus::ReviewPending,
                    mimir_memory::PlanNoticeKind::Submitted,
                    Some("plan-1".to_string()),
                ),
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

    let preview = app
        .state
        .transcript
        .turns
        .iter()
        .flat_map(|turn| turn.parts.iter())
        .find_map(|part| match part {
            crate::state::TurnPart::PlanReady(preview) => Some(preview),
            crate::state::TurnPart::Text(_)
            | crate::state::TurnPart::Thinking(_)
            | crate::state::TurnPart::Tool(_)
            | crate::state::TurnPart::WorkDuration(_)
            | crate::state::TurnPart::Shell(_)
            | crate::state::TurnPart::Checkpoint(_)
            | crate::state::TurnPart::SubagentNotice(_)
            | crate::state::TurnPart::PluginSnapshot(_)
            | crate::state::TurnPart::BranchSummary(_) => None,
        })
        .expect("submitted plan preview should replay inline");

    assert_eq!(preview.name, "Structured plan");
    assert_eq!(
        preview
            .steps
            .iter()
            .map(|step| step.title.as_str())
            .collect::<Vec<_>>(),
        ["Tool metadata", "Mimir save"]
    );
    assert_eq!(preview.total_steps, 2);
}

#[tokio::test]
async fn plan_submitted_event_registers_runtime_plan_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);
    app.set_input_mode(crate::state::InputMode::Plan).await;

    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Structured plan"),
        }),
    )
    .await;

    let document = app
        .state
        .plan
        .document()
        .expect("submitted plan should save");
    assert_registered_plan_artifact(&app, document, "Structured plan");
}

#[tokio::test]
async fn plan_updated_replaces_content_without_moving_current_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.set_input_mode(crate::state::InputMode::Plan).await;
    attach_noop_agent(&mut app);

    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Original plan"),
        }),
    )
    .await;
    complete_agent_turn(&mut app);
    app.state.plan.mark_submit_pending();
    app.state.begin_stream();
    let artifact_path = app.state.plan.document().unwrap().path.clone();
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(PlanEvent::Updated {
            artifact_path,
            id: "plan-2".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Replacement plan"),
        }),
    )
    .await;
    assert!(app.state.view.is_streaming);
    assert!(!app.state.plan.review_is_pending());
    complete_agent_turn(&mut app);

    assert_eq!(
        app.state
            .plan
            .lifecycle()
            .map(|lifecycle| lifecycle.notice_kind),
        Some(mimir_memory::PlanNoticeKind::Updated)
    );
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .flat_map(|turn| &turn.parts)
            .any(|part| matches!(
                part,
                crate::state::TurnPart::PlanReady(preview)
                    if preview.notice_kind == mimir_memory::PlanNoticeKind::Updated
            ))
    );

    let document = app
        .state
        .plan
        .document()
        .expect("replacement plan should be current");

    assert!(document.slug.ends_with("-original-plan"));
    assert_eq!(document.proposal.name, "Replacement plan");
    assert!(document.markdown.contains("Ship the structured plan."));
    assert_eq!(
        timestamped_plan_path(tmp.path(), "original-plan").as_deref(),
        Some(document.path.as_path())
    );
    assert!(timestamped_plan_path(tmp.path(), "replacement-plan").is_none());
    assert!(!app.state.view.is_streaming);
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::PlanReview {
            plan_view_open: false,
            prompt_empty: true,
            focus: crate::state::PlanControlFocus::Actions
        }
    );
}

#[tokio::test]
async fn plan_submitted_event_is_ignored_outside_plan_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-a".to_string(),
        plan: submitted_plan("Structured plan"),
    })));

    assert!(app.state.plan.document().is_none());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.view.status, "Plan ignored · not in Plan Mode");
    assert!(timestamped_plan_path(tmp.path(), "structured-plan").is_none());
}

#[tokio::test]
async fn plan_submitted_event_for_other_session_is_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.state.set_input_mode(crate::state::InputMode::Plan);

    app.handle_agent_event(Some(SessionEvent::Plan(PlanEvent::Submitted {
        id: "plan-1".to_string(),
        session_id: "session-b".to_string(),
        plan: submitted_plan("Structured plan"),
    })));

    assert!(app.state.plan.document().is_none());
    assert_eq!(app.state.view.status, "Plan ignored · session mismatch");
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
        .save_submitted("session-a", &submitted_plan("Old plan"))
        .expect("old plan should save");
    app.plan_store
        .save_submitted("session-a", &submitted_plan("Unrelated restored plan"))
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
    assert_registered_plan_artifact(&app, document, "Old plan");
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
}

#[tokio::test]
async fn session_reload_surfaces_missing_plan_artifact() {
    let tmp = tempfile::tempdir().expect("tempdir should be created");
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let document = PlanDocument::from_proposal(
        "session-a".into(),
        mimir_types::PlanArtifactIdentity::new("missing-id", "missing-plan", "Missing plan"),
        tmp.path().join("missing-plan.md"),
        None,
        String::new(),
        submitted_plan("Missing plan"),
    )
    .unwrap();
    let transcript =
        transcript_with_plan_lifecycle(&document, mimir_memory::PlanLifecycleStatus::ReviewPending);

    app.state
        .replace_history_transcript(&transcript)
        .expect("session transcript should project");
    let projection = mimir_memory::SessionProjectionSnapshot::from_transcript(
        &app.session.config.id,
        0,
        &transcript,
        &mimir_memory::SessionLeafTarget::Entry("plan".to_string()),
    )
    .expect("plan lifecycle should project");
    app.restore_plan_for_session(projection.plan_lifecycle);

    assert!(app.state.plan.document().is_none());
    assert_eq!(app.state.view.status, "Plan unavailable · file missing");
    assert!(app.state.transcript.turns.iter().any(|turn| {
        turn.role == crate::state::TurnRole::System
            && turn.text_content().contains("Plan unavailable")
            && turn.text_content().contains("file is missing")
    }));
}

#[tokio::test]
async fn restore_plan_for_session_keeps_accepted_plan_transcript_active() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let document = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Accepted plan"))
        .expect("saved plan should save");
    let accepted = document;
    let messages = vec![
        Message::user(mimir_agent::RunInput::ACCEPTED_PLAN_VISIBLE_TEXT),
        Message::assistant("Implementation work after accepting the plan."),
    ];

    app.state.replace_history(&messages);
    restore_plan_for_document(
        &mut app,
        &accepted,
        mimir_memory::PlanLifecycleStatus::Implementing,
    )
    .expect("accepted plan should restore as implementing state");

    assert!(
        app.controller()
            .host_for_test()
            .session
            .plan_artifact()
            .is_none()
    );
    assert!(!app.state.plan.is_view_open());
    assert!(!app.state.plan.review_is_pending());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert_eq!(
        app.state
            .transcript
            .turns
            .last()
            .map(crate::state::Turn::text_content),
        Some("Implementation work after accepting the plan.".to_string())
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    assert!(app.state.plan.is_view_open());
    assert_eq!(app.state.view.status, "Plan view");
}

#[tokio::test]
async fn ctrl_p_reloads_current_plan_from_disk() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    let document = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Restored plan"))
        .expect("plan should save");
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("saved plan should restore");
    std::fs::write(&document.path, "---\nsessionId: session-a\n---\n\n# Requirements\nEdited on disk\n# Delivery Plan\n1. Verify\n   Run tests.").unwrap();

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();

    let document = app
        .state
        .plan
        .document()
        .expect("plan should remain loaded");
    assert!(app.state.plan.is_view_open());
    assert!(document.markdown.contains("# Requirements\nEdited on disk"));
}

#[tokio::test]
async fn saved_stopped_plan_reload_preserves_refinement_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);

    let document = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Restored plan"))
        .expect("plan should save");
    let path = document.path.clone();
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::SavedStopped,
    )
    .expect("saved plan should restore");
    let mut stale_document = document.clone();
    stale_document.modified_at = Some(std::time::SystemTime::UNIX_EPOCH);
    std::fs::write(&document.path, "---\nsessionId: session-a\n---\n\n# Requirements\nEdited on disk\n# Delivery Plan\n1. Verify\n   Run tests.").unwrap();
    app.state.plan.set_document(stale_document);

    let generation = app.plan_watcher.generation();
    app.handle_plan_artifact_changed(generation, &path);

    let document = app
        .state
        .plan
        .document()
        .expect("plan should remain loaded");
    assert!(document.markdown.contains("# Requirements\nEdited on disk"));
    assert_eq!(
        app.state.plan.lifecycle().map(|lifecycle| lifecycle.status),
        Some(mimir_memory::PlanLifecycleStatus::SavedStopped)
    );
    assert_registered_plan_artifact(&app, document, &document.display_name());
    assert!(app.state.view.dirty);
}

#[tokio::test]
async fn plan_artifact_change_clears_missing_current_plan_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    let document = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Restored plan"))
        .expect("plan should save");
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("saved plan should restore");
    let generation = app.plan_watcher.generation();
    let path = document.path.clone();
    std::fs::remove_file(&path).expect("plan artifact should be removable");

    app.handle_plan_artifact_changed(generation, &path);

    assert!(app.state.plan.document().is_none());
    assert_eq!(app.state.plan.tracked_artifact().unwrap().path(), path);
    assert!(
        app.controller()
            .host_for_test()
            .session
            .plan_artifact()
            .is_none()
    );
    assert_eq!(app.state.view.status, "Plan unavailable · file missing");
}

#[tokio::test]
async fn invalid_plan_edit_preserves_retry_refinement_and_recovers_without_stale_review() {
    let temp = tempfile::tempdir().unwrap();
    let mut app = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), "session-a"),
    );
    attach_noop_agent(&mut app);
    let saved = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Exact Display Name"))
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
        "---\nsessionId: session-a\n---\ninvalid body",
    )
    .unwrap();
    app.handle_plan_artifact_changed(generation, &document.path);
    assert!(!app.state.plan.has_document());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.plan.tracked_artifact(), Some(&artifact));
    assert_eq!(app.state.plan.lifecycle(), Some(&lifecycle));
    assert!(app.plan_watcher.accepts_event(generation, &document.path));
    let runtime_artifact = app
        .controller()
        .host_for_test()
        .session
        .plan_artifact()
        .unwrap();
    assert_eq!(runtime_artifact.path(), document.path);
    assert_eq!(runtime_artifact.name(), Some("Exact Display Name"));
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
    assert_eq!(app.state.view.status, "Plan unavailable · invalid plan");

    std::fs::write(&document.path, &document.markdown).unwrap();
    app.handle_plan_artifact_changed(generation, &document.path);
    assert_eq!(app.state.plan.document().unwrap().identity(), identity);
    assert_registered_plan_artifact(
        &app,
        app.state.plan.document().unwrap(),
        "Exact Display Name",
    );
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
    assert!(
        app.controller()
            .host_for_test()
            .session
            .plan_artifact()
            .is_none()
    );
    assert_eq!(app.state.plan.tracked_artifact(), Some(&artifact));
    std::fs::write(&document.path, &document.markdown).unwrap();
    assert!(app.reload_current_plan());
    assert_eq!(app.state.plan.document().unwrap().identity(), identity);
}

#[tokio::test]
async fn stale_plan_artifact_change_is_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);

    let document = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Restored plan"))
        .expect("plan should save");
    restore_plan_for_document(
        &mut app,
        &document,
        mimir_memory::PlanLifecycleStatus::ReviewPending,
    )
    .expect("saved plan should restore");
    std::fs::write(&document.path, "---\nsessionId: session-a\n---\n\n# Requirements\nEdited on disk\n# Delivery Plan\n1. Verify\n   Run tests.").unwrap();

    let stale_generation = app.plan_watcher.generation().saturating_sub(1);
    app.handle_plan_artifact_changed(stale_generation, &document.path);

    let document = app
        .state
        .plan
        .document()
        .expect("plan should remain loaded");
    assert!(document.markdown.contains("Ship the structured plan."));
    assert!(!document.markdown.contains("Edited on disk"));
}

#[tokio::test]
async fn inline_plan_review_tab_cycles_actions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(
        PlanDocument::from_proposal(
            "session-a".into(),
            mimir_types::PlanArtifactIdentity::new("ship-feature", "ship-feature", "ship-feature"),
            "plan.md".into(),
            None,
            String::new(),
            submitted_plan("ship-feature"),
        )
        .unwrap(),
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.plan.selected_tab(), 0);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        1
    );

    app.handle_key_events(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT))
        .await
        .unwrap();

    assert_eq!(app.state.plan.selected_tab(), 0);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        0
    );
}

#[tokio::test]
async fn plan_view_tabs_keep_focus_when_action_chooser_is_open() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(
        PlanDocument::from_proposal(
            "session-a".into(),
            mimir_types::PlanArtifactIdentity::new("ship-feature", "ship-feature", "ship-feature"),
            "plan.md".into(),
            None,
            String::new(),
            submitted_plan("ship-feature"),
        )
        .unwrap(),
    );
    app.state.plan.open_view();

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.plan.selected_tab(), 1);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        0
    );
}

#[tokio::test]
async fn plan_review_down_from_last_action_focuses_prompt() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    for _ in 0..PlanActionChooser::actions().len().saturating_sub(1) {
        app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
            .await
            .unwrap();
    }

    assert_eq!(
        app.state
            .plan
            .review_action()
            .map(PlanActionChooser::selected_index),
        Some(PlanActionChooser::actions().len().saturating_sub(1))
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Actions
    );
}

#[tokio::test]
async fn plan_review_escape_focuses_prompt_without_closing_actions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );
}

#[tokio::test]
async fn plan_review_number_selects_action_without_typing() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(
        app.state
            .plan
            .review_action()
            .map(PlanActionChooser::selected_index),
        Some(1)
    );
    assert_eq!(app.state.prompt.text(), "");
}

#[tokio::test]
async fn streaming_plan_view_keeps_tab_navigation_enabled() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(
        PlanDocument::from_proposal(
            "session-a".into(),
            mimir_types::PlanArtifactIdentity::new("ship-feature", "ship-feature", "ship-feature"),
            "plan.md".into(),
            None,
            String::new(),
            submitted_plan("ship-feature"),
        )
        .unwrap(),
    );
    app.state.plan.open_view();
    app.state.view.is_streaming = true;

    app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.plan.selected_tab(), 1);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        0
    );

    app.state.plan.update_scroll_dimensions(20, 5);
    app.state.plan.scroll_to_top();

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.plan.scroll_offset(), 1);
    assert_eq!(
        app.state
            .plan
            .review_action()
            .expect("action chooser should remain open")
            .selected_index(),
        0
    );

    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.plan.is_view_open());
}

#[tokio::test]
async fn plan_review_allows_prompt_editing() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.prompt.text(), "x");
    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );
}

#[tokio::test]
async fn non_empty_plan_review_enter_submits_refinement_text() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);
    app.state.insert_str("tighten the testing plan");

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.prompt.text(), "");
    match app.events.next().await.unwrap() {
        Event::App(AppEvent::SubmitInput(prompt)) => {
            assert_eq!(prompt.text(), "tighten the testing plan");
        }
        event => panic!("expected submit app event, got {event:?}"),
    }
}

#[tokio::test]
async fn plan_feedback_owner_emits_existing_artifact_request() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    let recorded = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&recorded));
    app.set_input_mode(crate::state::InputMode::Plan).await;
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Ship feature"),
        }),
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
    assert!(
        app.controller().is_busy(),
        "refinement stream should start; status was {}",
        app.state.view.status
    );
    drain_until_idle(&mut app).await;
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.view.status, "Error");

    let recorded = recorded
        .lock()
        .expect("recorded request mutex should not be poisoned")
        .take()
        .unwrap_or_else(|| {
            panic!(
                "provider should capture request; status was {}; transcript={:?}",
                app.state.view.status, app.state.transcript.turns
            )
        });
    assert!(recorded.instructions.contains("## SAVED-PLAN REFINEMENT"));
    let context = current_runtime_context(&recorded.messages);
    assert!(context.contains("Reloaded plan body from disk."));
    assert!(context.contains("related feedback refines this artifact"));
    assert!(recorded.instructions.contains("include_anchors=true"));
    assert!(context.contains(&document.path.display().to_string()));
    let model_text = recorded
        .messages
        .iter()
        .map(Message::model_text)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(model_text.contains("<issue_update>\ntighten the saved plan\n</issue_update>"));
    assert!(!model_text.contains("<real_time_follow_up>"));
    assert!(
        recorded
            .tool_names
            .iter()
            .any(|name| name == mimir_tools::tool_names::EDIT_FILE)
    );
    assert_eq!(
        recorded.submit_schema,
        Some(mimir_tools::submit::existing_plan_submit_schema())
    );
}

#[tokio::test]
async fn no_new_plan_completion_restores_existing_review_chooser() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(
        PlanDocument::from_proposal(
            "session-a".into(),
            mimir_types::PlanArtifactIdentity::new("ship-feature", "ship-feature", "ship-feature"),
            "plan.md".into(),
            None,
            String::new(),
            submitted_plan("ship-feature"),
        )
        .unwrap(),
    );
    app.state
        .plan
        .review_action_mut()
        .expect("review action should exist")
        .select_index(1);
    app.state.plan.mark_submit_pending();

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
    assert_eq!(app.state.view.status, "Plan review");
}

#[tokio::test]
async fn slash_plan_feedback_preserves_review_refinement_state() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let recorded = Arc::new(std::sync::Mutex::new(None));
    attach_recording_agent(&mut app, Arc::clone(&recorded));
    open_plan_review(&mut app);
    app.state
        .plan
        .review_action_mut()
        .expect("review action should exist")
        .select_index(1);

    app.submit_prompt(prompt_submission("/plan tighten the saved plan"))
        .await;
    assert!(
        app.controller().is_busy(),
        "slash refinement stream should start"
    );
    drain_until_idle(&mut app).await;

    assert!(
        recorded
            .lock()
            .expect("recorded request mutex should not be poisoned")
            .is_some()
    );
    assert!(app.state.plan.review_is_pending());
    assert_eq!(
        app.state.plan.selected_review_action(),
        Some(crate::state::PlanAction::SaveAndStop)
    );
    assert_eq!(app.state.view.status, "Error");
}

#[tokio::test]
async fn empty_plan_review_prompt_enter_activates_selected_action() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    app.set_input_mode(crate::state::InputMode::Plan).await;
    attach_noop_agent(&mut app);
    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Ship feature"),
        }),
    )
    .await;
    complete_agent_turn(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );
    assert_eq!(app.state.prompt.text(), "");

    let controller = app.controller().clone();
    let locked_host = controller.host_for_test();

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    tokio::task::yield_now().await;
    assert!(
        app.pending_transition
            .as_ref()
            .is_some_and(|pending| !pending.task.is_finished()),
        "plan persistence should remain blocked by the held host lock"
    );
    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();
    assert_eq!(app.state.prompt.text(), "x");
    drop(locked_host);
    finish_plan_decision(&mut app, mimir_memory::PlanLifecycleStatus::SavedStopped).await;

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(!app.state.plan.review_is_pending());
    assert_eq!(
        app.state.input_surface(),
        crate::state::InputSurface::Prompt
    );
    assert!(timestamped_plan_path(tmp.path(), "ship-feature").is_some());
    assert!(app.state.view.status.starts_with("Plan saved · "));
}

#[tokio::test]
async fn full_plan_review_typing_focuses_and_edits_prompt() {
    let temp = tempfile::tempdir().unwrap();
    let mut app = App::new_with_session_config(
        EventHandler::new_for_test(),
        SessionConfig::with_id(temp.path(), "session-a"),
    );
    open_plan_review(&mut app);
    let document = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Ship feature"))
        .unwrap();
    app.state.plan.review_submitted_plan(document);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE))
        .await
        .unwrap();
    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert!(app.state.is_plan_mode());
    assert!(app.state.plan.is_view_open());
    assert!(app.state.plan.review_is_pending());
    assert_eq!(app.state.prompt.text(), "bxc");
    assert_eq!(
        app.state.plan.control_focus(),
        crate::state::PlanControlFocus::Prompt
    );
}

#[tokio::test]
async fn bare_enter_without_agent_keeps_plan_review_pending() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(app.state.plan.review_is_pending());
    assert!(app.state.plan.document().is_some());
    assert_eq!(app.state.view.status, "No agent attached");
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
                submitted_plan("ship-feature"),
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
            .optimistic_user_turns()
            .last()
            .map(crate::state::OptimisticUserTurn::text_content),
        Some("tighten scope".to_string())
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
        mimir_agent::TaskIntent::AutoRoute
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
            SessionEvent::Plan(PlanEvent::Submitted {
                id: "plan-1".to_string(),
                session_id: session_id.to_string(),
                plan: submitted_plan("Completion barrier"),
            }),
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
        submitted_plan("ship-feature"),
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
        crate::runtime::controller::SessionUpdate::PlanChanged(document.lifecycle(
            mimir_memory::PlanLifecycleStatus::Completed,
            mimir_memory::PlanNoticeKind::Submitted,
            None,
        )),
    )))
    .await;

    let projection = memory
        .project_session(&session_id, mimir_memory::SessionLeafTarget::Default)
        .await
        .expect("active branch should project");
    assert!(projection.plan_lifecycle.is_none());
    assert!(app.state.plan.is_idle());
    assert!(app.state.plan.document().is_none());
    assert!(
        app.controller()
            .host_for_test()
            .session
            .plan_artifact()
            .is_none()
    );
}

#[tokio::test]
async fn saved_stopped_plan_refinement_reuses_active_artifact() {
    let tmp = tempfile::tempdir().unwrap();
    let session_config = SessionConfig::with_id(tmp.path(), "session-a");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), session_config);
    attach_noop_agent(&mut app);
    let original = app
        .plan_store
        .save_submitted("session-a", &submitted_plan("Saved plan"))
        .expect("saved plan should write");
    app.memory
        .append_entries(
            "session-a",
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::PlanLifecycle(
                original.lifecycle(
                    mimir_memory::PlanLifecycleStatus::SavedStopped,
                    mimir_memory::PlanNoticeKind::Submitted,
                    None,
                ),
            )],
        )
        .await
        .expect("saved plan lifecycle should persist");
    app.state.plan.start_session("session-a");
    assert!(app.state.plan.set_document(original.clone()));
    app.set_input_mode(crate::state::InputMode::Plan).await;
    app.state.plan.begin_planning();

    handle_observed_agent_event(
        &mut app,
        SessionEvent::Plan(PlanEvent::Updated {
            artifact_path: original.path.clone(),
            id: "plan-2".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Renamed plan"),
        }),
    )
    .await;

    let updated = app
        .state
        .plan
        .document()
        .expect("refined plan should remain active");
    assert_eq!(updated.path, original.path);
    assert_eq!(updated.slug, original.slug);
    assert!(updated.markdown.contains("Ship the structured plan."));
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
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Ship feature"),
        }),
    )
    .await;
    complete_agent_turn(&mut app);

    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(app.state.plan.is_view_open());

    app.handle_key_events(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE))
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
    assert!(app.state.view.status.starts_with("Plan saved · "));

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
async fn plan_context_requests_read_submitted_saved_and_restored_lifecycles() {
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
        SessionEvent::Plan(PlanEvent::Submitted {
            id: "plan-1".to_string(),
            session_id: "session-a".to_string(),
            plan: submitted_plan("Ship feature"),
        }),
    )
    .await;
    complete_agent_turn(&mut app);
    let plan_path = app
        .state
        .plan
        .document()
        .expect("submitted plan should be loaded")
        .path
        .display()
        .to_string();

    app.set_input_mode(crate::state::InputMode::Chat).await;
    app.start_agent_input(mimir_agent::RunInput::new("Where is the submitted plan?"));
    drain_until_idle(&mut app).await;
    let submitted = captured
        .lock()
        .expect("request mutex should not be poisoned")
        .take()
        .expect("ordinary request should be captured");
    let submitted_context = current_runtime_context(&submitted.messages);
    assert!(submitted_context.contains(&format!("Artifact: {plan_path}")));
    assert!(submitted_context.contains("Name: Ship feature"));
    assert!(submitted_context.contains("Status: review_pending"));
    assert!(!submitted_context.contains("Status: saved_stopped"));

    app.set_input_mode(crate::state::InputMode::Plan).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL))
        .await
        .expect("plan view should open");
    app.handle_key_events(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE))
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
async fn mouse_click_selects_visible_plan_tab() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.state.plan.start_session("session-a");
    app.state.plan.set_document(
        PlanDocument::from_proposal(
            "session-a".into(),
            mimir_types::PlanArtifactIdentity::new("ship-feature", "ship-feature", "ship-feature"),
            "plan.md".into(),
            None,
            String::new(),
            submitted_plan("ship-feature"),
        )
        .unwrap(),
    );
    app.state.plan.toggle_view();
    app.state.view.messages_area = Some(ratatui::layout::Rect::new(1, 0, 80, 12));

    app.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: 16,
        row: 1,
        modifiers: KeyModifiers::NONE,
    })
    .await;

    assert_eq!(app.state.plan.selected_tab(), 1);
}

#[tokio::test]
async fn slash_plan_with_prompt_enters_plan_mode_and_submits_seed() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/plan add shell context"))
        .await;

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Plan);
    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.review_is_pending());
    assert!(app.state.plan.tracked_artifact().is_none());
    assert_eq!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .as_deref(),
        Some("add shell context")
    );
    assert_eq!(app.state.view.status, "No agent attached");
}

#[tokio::test]
async fn slash_init_exits_plan_mode_without_clearing_plan_document() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.set_input_mode(crate::state::InputMode::Plan).await;
    app.state.plan.start_session("session-a");
    app.state.plan.review_submitted_plan(
        PlanDocument::from_proposal(
            "session-a".into(),
            mimir_types::PlanArtifactIdentity::new("ship-feature", "ship-feature", "ship-feature"),
            "plan.md".into(),
            None,
            String::new(),
            submitted_plan("ship-feature"),
        )
        .unwrap(),
    );

    app.submit_prompt(prompt_submission("/init")).await;

    assert_eq!(app.state.input_mode(), crate::state::InputMode::Chat);
    assert!(app.state.plan.is_idle());
    assert!(app.state.plan.has_document());
    assert!(!app.state.plan.is_view_open());
    assert_eq!(app.state.view.status, "No agent attached");
    assert!(
        app.state
            .transcript
            .turns
            .first()
            .map(crate::state::Turn::text_content)
            .is_some_and(|text| text.contains("## [INIT] Project Guidelines"))
    );
}

#[tokio::test]
async fn plan_prompt_without_agent_does_not_mark_submit_pending() {
    let mut app = App::new_with_events(EventHandler::new_for_test());

    app.submit_prompt(prompt_submission("/plan")).await;
    finish_loading(&mut app).await;
    app.submit_prompt(prompt_submission("add typed plan review"))
        .await;

    assert!(app.state.is_plan_mode());
    assert!(!app.state.plan.review_is_pending());
    assert!(!app.state.view.is_streaming);
    assert_eq!(app.state.view.status, "No agent attached");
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
        .save_submitted(&session_config.id, &submitted_plan("Forked Plan"))
        .expect("source plan should save");
    let source_lifecycle = source_document.lifecycle(
        mimir_memory::PlanLifecycleStatus::SavedStopped,
        mimir_memory::PlanNoticeKind::Submitted,
        Some("submit-plan".to_string()),
    );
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
        .save_submitted("session-a", &submitted_plan("Accepted plan"))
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
        PlanLifecycleStatus::Drafting,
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

#[tokio::test]
async fn planning_side_answer_does_not_complete_an_interrupted_implementation() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    open_plan_review(&mut app);
    set_plan_lifecycle(&mut app, mimir_memory::PlanLifecycleStatus::Implementing);
    app.state.begin_stream();
    app.handle_agent_event_for_stream(
        Some(ActiveStreamKind::AgentTurn),
        Some(SessionEvent::Run(RunEvent::Complete(Box::new(
            empty_agent_output(),
        )))),
        None,
    );
    assert!(app.state.plan.is_implementing());
    assert!(app.state.plan.has_document());
}
