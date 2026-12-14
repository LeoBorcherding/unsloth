use super::super::SessionController;
use super::*;
use tokio_util::sync::CancellationToken;

fn controller(
    runtime: &RuntimeHost,
    config: crate::session::SessionConfig,
) -> Arc<SessionController> {
    Arc::new(SessionController::new(
        runtime.clone(),
        crate::runtime::SessionHost::for_test(config),
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ))
}

#[tokio::test]
async fn ambient_handles_views_and_tools_do_not_own_the_session() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "ambient-access");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let opening = runtime.sessions.reserve(&config.id).unwrap();
    assert!(matches!(
        runtime.current(&config.id).err(),
        Some(mimir_plugin::session_control::SessionError::NotReady)
    ));
    let first_controller = controller(&runtime, config.clone());
    let owner = opening.attach(first_controller.clone());
    let another_owner = runtime
        .open(config.id.clone(), Some(config.project_trusted))
        .await
        .unwrap();
    let ambient = runtime.current(&config.id).unwrap();
    let view = ambient.open_view(api::ViewDetail::Full).unwrap();
    let tools = ambient
        .clone()
        .tools(mimir_plugin::ToolCallContext {
            plugin_id: "ambient-test".into(),
            command_invocation: None,
            cancellation: CancellationToken::new(),
            deadline: None,
            parent: None,
        })
        .await
        .unwrap();
    assert_eq!(
        Arc::strong_count(&owner),
        2,
        "ambient access must not acquire ownership"
    );
    owner.release().await.unwrap();
    assert!(
        ambient.open_view(api::ViewDetail::Full).is_ok(),
        "the remaining explicit owner keeps it live"
    );
    another_owner.release().await.unwrap();
    assert!(first_controller.host.lock().await.is_none());
    assert!(ambient.open_view(api::ViewDetail::Full).is_err());
    assert!(ambient.state().await.is_err());
    assert!(runtime.current(&config.id).is_err());

    // Keep the old controller allocated to prove incarnation pinning, not merely
    // a failed Weak upgrade. A same-ID reopen must not retarget old capabilities.
    let replacement = controller(&runtime, config.clone());
    let owner = runtime
        .sessions
        .reserve(&config.id)
        .unwrap()
        .attach(replacement.clone());
    let fresh = runtime.current(&config.id).unwrap();
    assert!(fresh.open_view(api::ViewDetail::Full).is_ok());
    assert!(ambient.open_view(api::ViewDetail::Full).is_err());
    assert!(ambient.cancel_request("unknown").await.is_err());
    ambient.cancel_all();
    assert!(!replacement.prompt_cancel.lock().unwrap().is_cancelled());
    drop(tools);
    drop(view);
    ambient.release().await.unwrap();
    assert!(fresh.open_view(api::ViewDetail::Full).is_ok());
    owner.release().await.unwrap();
    assert!(fresh.open_view(api::ViewDetail::Full).is_err());
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn ambient_mcp_owner_upgrade_is_explicit_and_incarnation_checked() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "ambient-mcp");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let live = controller(&runtime, config.clone());
    let owner = runtime
        .sessions
        .reserve(&config.id)
        .unwrap()
        .attach(live.clone());
    let ambient = SessionAccess::Ambient(Arc::downgrade(&live));
    let mcp_owner = ambient.owner().unwrap();
    owner.release().await.unwrap();
    assert!(ambient.controller().is_ok());
    mcp_owner.release().await.unwrap();
    assert!(ambient.owner().is_err());
    runtime.shutdown().await.unwrap();
}

struct LiveSession {
    runtime: RuntimeHost,
    live: Arc<SessionController>,
    owner: Arc<crate::runtime::session_registry::SessionAttachment>,
    access: Arc<dyn PluginSession>,
}

impl LiveSession {
    async fn shutdown(self) {
        drop(self.access);
        self.owner.release().await.unwrap();
        self.runtime.shutdown().await.unwrap();
    }
}

fn live_session(temp: &tempfile::TempDir, id: &str) -> LiveSession {
    let mut config = crate::session::SessionConfig::with_id(temp.path(), id);
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let live = controller(&runtime, config.clone());
    let owner = runtime
        .sessions
        .reserve(&config.id)
        .unwrap()
        .attach(live.clone());
    let access = runtime.current(&config.id).unwrap();
    LiveSession {
        runtime,
        live,
        owner,
        access,
    }
}

async fn receive_completion(
    view: &mut Box<dyn mimir_plugin::session_control::SessionView>,
) -> api::Completion {
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        loop {
            if let api::ViewItem::Completed(completion) =
                view.next().await.expect("the view remains live").item
            {
                break completion;
            }
        }
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn pending_command_does_not_own_attachment_or_block_last_owner_close() {
    use crate::commands::{CommandArgument, CommandDescriptor, CommandOutcome, CommandOwner};
    let temp = tempfile::tempdir().unwrap();
    let LiveSession {
        runtime,
        live,
        owner,
        access,
    } = live_session(&temp, "command-close");
    drop(access);
    let access = Arc::new(SessionAccess::owned(owner));
    let entered = CancellationToken::new();
    let dropped = CancellationToken::new();
    let _registration = live
        .commands
        .add(
            CommandOwner::guest("close.test", "activation"),
            CommandDescriptor::new("held", "held", CommandArgument::None, 0),
            {
                let entered = entered.clone();
                let dropped = dropped.clone();
                move |_| {
                    let entered = entered.clone();
                    let dropped = dropped.clone();
                    async move {
                        let _guard = dropped.drop_guard();
                        entered.cancel();
                        std::future::pending::<Result<CommandOutcome, String>>().await
                    }
                }
            },
        )
        .unwrap();
    let idle = access.quiescence().unwrap();
    assert!(idle.quiescent);
    let mut invocation = access.command("held".into(), String::new(), CancellationToken::new());
    assert!(futures::poll!(invocation.as_mut()).is_pending());
    assert!(entered.is_cancelled());
    assert!(!access.quiescence().unwrap().quiescent);
    let refused = access.close_if_quiescent(idle.epoch).await.unwrap();
    assert!(!refused.released && !refused.lease_released);
    assert!(
        !dropped.is_cancelled(),
        "idle retirement must not cancel command work"
    );
    assert_eq!(
        Arc::strong_count(&access),
        1,
        "execution must not own the attachment"
    );
    let (closed, outcome) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        futures::join!(access.release(), invocation)
    })
    .await
    .unwrap();
    closed.unwrap();
    assert!(
        matches!(outcome, Err(api::SessionError::Failed(message)) if message == "command cancelled")
    );
    assert!(
        dropped.is_cancelled(),
        "native close actually drained the callback"
    );
    assert!(live.host.lock().await.is_none());
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn effective_commands_include_contributors_aliases_and_reject_negative_and_busy_work() {
    use crate::commands::{
        CommandArgument, CommandAvailability, CommandDescriptor, CommandOutcome, CommandOwner,
    };
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "effective-commands");
    let registration = session
        .live
        .commands
        .add(
            CommandOwner::guest("test.contribution", "generation"),
            CommandDescriptor::new(
                "inspect",
                "Contributed inspection",
                CommandArgument::None,
                0,
            )
            .aliases(["look"])
            .availability(CommandAvailability::IdleOnly),
            |_| async { Ok(CommandOutcome::Display("public inspection".into())) },
        )
        .unwrap();
    let commands = session.access.commands().unwrap();
    let contributed = commands.iter().find(|d| d.name == "inspect").unwrap();
    assert_eq!(contributed.aliases, ["look"]);
    assert_eq!(contributed.description, "Contributed inspection");
    assert!(matches!(
        contributed.availability,
        mimir_plugin::human_commands::Availability::IdleOnly
    ));
    assert!(
        !commands
            .iter()
            .any(|d| ["quit", "sessions", "model"].contains(&d.name.as_str()))
    );
    assert!(commands.iter().any(|d| d.name == "compress"));
    assert!(
        matches!(session.access.command("look".into(), String::new(), CancellationToken::new()).await.unwrap(), api::CommandResult::Display(text) if text == "public inspection")
    );
    let before = session.live.projection().await.unwrap();
    let active = session.live.acquire_prompt().unwrap();
    for name in ["inspect", "missing", "quit"] {
        assert!(
            session
                .access
                .command(name.into(), String::new(), CancellationToken::new())
                .await
                .is_err()
        );
    }
    assert!(session.live.follow_ups.ids().is_empty());
    assert_eq!(
        format!("{:?}", before.model_messages),
        format!(
            "{:?}",
            session.live.projection().await.unwrap().model_messages
        )
    );
    assert!(!active.cancellation_token().is_cancelled());
    drop(active);
    session
        .live
        .commands
        .withdraw(
            &CommandOwner::guest("test.contribution", "generation"),
            registration.generation(),
        )
        .await
        .unwrap();
    assert!(
        !session
            .access
            .commands()
            .unwrap()
            .iter()
            .any(|d| d.name == "inspect")
    );
    session.shutdown().await;
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn native_compression_preserves_public_entry_ids_and_content_at_the_new_cut() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "compression-public-history");
    let id = &session.live.session_id;
    session
        .live
        .memory
        .append_entries(
            id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(mimir_types::Message::user(
                    "original public user",
                )),
                mimir_memory::SessionAppendItem::Message(mimir_types::Message::assistant(
                    "original public assistant",
                )),
                mimir_memory::SessionAppendItem::RunLifecycle(mimir_memory::SessionRunLifecycle {
                    run_id: "completed-run".into(),
                    status: mimir_memory::RunLifecycleStatus::Completed,
                    prompt_command_id: "original".into(),
                    budget_source: mimir_types::ExecutionBudgetSource::InteractiveUnbounded,
                    budget_limit_ms: None,
                    started_at: "2026-07-11T00:00:00.000Z".into(),
                    deadline_at: None,
                    finished_at: Some("2026-07-11T00:00:01.000Z".into()),
                    terminal_cause: Some(mimir_types::ExecutionTerminalCause::Completed),
                    consumed_ms: 1000,
                    model_calls: 1,
                    tool_calls: 0,
                    auxiliary_usage: mimir_types::Usage::default(),
                }),
            ],
        )
        .await
        .unwrap();
    let agent = Arc::new(
        mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .session_id(id)
            .shared_memory(Arc::new(session.live.memory.clone()))
            .build()
            .unwrap(),
    );
    let _delivery = session
        .live
        .updates
        .attach_native(agent.observation_broker(), id);
    session.live.attach_test_agent(agent);
    let mut view = session.access.open_view(api::ViewDetail::Full).unwrap();
    let api::ViewItem::Start(start) = view.next().await.unwrap().item else {
        panic!("atomic start")
    };
    let before = session
        .access
        .read_entries(api::EntrySelection {
            cut: start.root.cut.clone(),
            anchor: api::EntryAnchor::Latest,
            max_entries: 128,
            max_bytes: 256 * 1024,
        })
        .await
        .unwrap();
    let api::CommandResult::Submitted(request) = session
        .access
        .command("compress".into(), String::new(), CancellationToken::new())
        .await
        .unwrap()
    else {
        panic!("exact compression receipt")
    };
    let mut applied = false;
    let mut cut = start.root.cut;
    let completion = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            match view.next().await.unwrap().item {
                api::ViewItem::Observation(v) => {
                    if let mimir_plugin::session_observation::Event::HistoryCheckpoint(checkpoint) =
                        v.observation.event
                        && checkpoint.trigger == "manual"
                        && checkpoint.phase == "applied"
                    {
                        applied = true;
                    }
                }
                api::ViewItem::Checkpoint(checkpoint)
                    if matches!(checkpoint.cut.journal, api::JournalRef::Root) =>
                {
                    cut = checkpoint.cut;
                }
                api::ViewItem::Completed(completion) if completion.request_id == request => {
                    break completion;
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap();
    assert!(applied, "real native checkpoint must have applied");
    assert!(completion.error.is_none());
    assert_eq!(completion.stop_reason, "end_turn");
    let after = session
        .access
        .read_entries(api::EntrySelection {
            cut,
            anchor: api::EntryAnchor::Latest,
            max_entries: 128,
            max_bytes: 256 * 1024,
        })
        .await
        .unwrap();
    for original in before.entries {
        let api::PageEntry::Entry(original) = original else {
            panic!("small original entry")
        };
        let preserved = after
            .entries
            .iter()
            .find_map(|e| match e {
                api::PageEntry::Entry(e) if e.id == original.id => Some(e),
                _ => None,
            })
            .expect("compression retains every original public entry ID");
        assert_eq!(
            format!("{:?}", preserved.item),
            format!("{:?}", original.item)
        );
    }
    assert!(after.entries.iter().any(|e| matches!(
        e,
        api::PageEntry::Entry(api::DisplayEntry {
            item: api::DisplayItem::Compaction(_),
            ..
        })
    )));
    assert!(
        session
            .access
            .state()
            .await
            .unwrap()
            .active_request
            .is_none()
    );
    session.shutdown().await;
}

#[tokio::test]
async fn a_lagging_view_resets_with_the_completion_it_missed() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "compression-status");
    session.live.attach_test_agent(Arc::new(
        mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .session_id(&session.live.session_id)
            .shared_memory(Arc::new(session.live.memory.clone()))
            .build()
            .unwrap(),
    ));
    let mut lagged = session.access.open_view(api::ViewDetail::Full).unwrap();
    let api::ViewItem::Start(_) = lagged.next().await.unwrap().item else {
        panic!("views begin with their capture");
    };
    let mut events = session
        .access
        .open_view(api::ViewDetail::Lifecycle)
        .unwrap();
    let api::CommandResult::Submitted(id) = session
        .access
        .command("compress".into(), String::new(), CancellationToken::new())
        .await
        .unwrap()
    else {
        panic!("compression must return its admitted request id");
    };
    let completion = receive_completion(&mut events).await;
    drop(events);
    // Evict the terminal event while the slow reader has not read it.
    for _ in 0..=4096 {
        session.live.display("overflow");
    }
    let reset = tokio::time::timeout(std::time::Duration::from_secs(3), async {
        loop {
            match lagged.next().await.expect("the view remains live").item {
                api::ViewItem::Reset(start) => break start,
                api::ViewItem::Completed(_) => panic!("completion should have been evicted"),
                _ => {}
            }
        }
    })
    .await
    .unwrap();
    // The reset recovers the missed terminal state from saved requests.
    let state = session.access.state().await.unwrap();
    session.shutdown().await;
    assert_eq!(completion.request_id, id);
    assert_eq!(completion.stop_reason, "end_turn");
    assert!(completion.error.is_none());
    for state in [&reset.state, &state] {
        assert!(state.active_request.is_none());
        assert_eq!(state.requests.len(), 1);
        assert_eq!(state.requests[0].id, id);
        assert!(matches!(
            state.requests[0].status,
            api::RequestStatus::Completed
        ));
    }
    let reopened =
        mimir_memory::JsonlSessionStore::with_cwd(temp.path().join("sessions"), temp.path());
    let target = reopened
        .active_leaf_target("compression-status")
        .await
        .unwrap();
    let projection = reopened
        .project_session("compression-status", target)
        .await
        .unwrap();
    let request = projection
        .prompt_commands
        .iter()
        .find(|request| request.command_id == id)
        .unwrap();
    assert_eq!(request.status, mimir_memory::PromptCommandStatus::Completed);
    assert_eq!(request.text, "/compress");
}

#[tokio::test]
async fn explicit_compression_reports_typed_busy_without_disturbing_the_active_request() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "compression-busy");
    session.live.attach_test_agent(Arc::new(
        mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::unreachable(
                "busy compression must not call a model",
            ))
            .session_id("compression-busy")
            .build()
            .unwrap(),
    ));
    let occupied = session.live.acquire_prompt().unwrap();
    let id = occupied.id().to_string();
    let error = session
        .access
        .command("compress".into(), String::new(), CancellationToken::new())
        .await
        .unwrap_err();
    assert!(
        matches!(error, SessionError::Busy(ref reason) if reason.contains("already active")),
        "{error:?}"
    );
    assert_eq!(
        session
            .access
            .state()
            .await
            .unwrap()
            .active_request
            .as_deref(),
        Some(id.as_str())
    );
    drop(occupied);
    session.shutdown().await;
}

#[tokio::test]
async fn compression_cancellation_and_failure_reach_views_and_state() {
    for cancelled in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let session_id = if cancelled {
            "compression-cancelled"
        } else {
            "compression-failed"
        };
        let session = live_session(&temp, session_id);
        let mut builder = mimir_agent::Agent::builder()
            .provider(mimir_test_support::NoopProvider::unreachable(
                "compression must not call a model",
            ))
            .session_id(session_id);
        if cancelled {
            builder = builder.shared_memory(Arc::new(session.live.memory.clone()));
        }
        // Without memory, compression fails through its real ordered-store check.
        session
            .live
            .attach_test_agent(Arc::new(builder.build().unwrap()));
        let mut events = session
            .access
            .open_view(api::ViewDetail::Lifecycle)
            .unwrap();
        let api::CommandResult::Submitted(id) = session
            .access
            .command("compress".into(), String::new(), CancellationToken::new())
            .await
            .unwrap()
        else {
            panic!("compression must return its admitted request id");
        };
        if cancelled {
            // The current-thread driver cannot poll the spawned compression until
            // admission returns. Hold its host access to gate cancellation cleanup.
            let host = session.live.host.lock().await;
            assert!(
                !session
                    .access
                    .cancel_request("other-request")
                    .await
                    .unwrap()
            );
            assert!(session.access.cancel_request(&id).await.unwrap());
            assert_eq!(
                session
                    .access
                    .state()
                    .await
                    .unwrap()
                    .active_request
                    .as_deref(),
                Some(id.as_str())
            );
            drop(host);
        }
        let completion = receive_completion(&mut events).await;
        drop(events);
        assert_eq!(completion.request_id, id);
        if cancelled {
            assert_eq!(completion.stop_reason, "cancelled");
            assert!(completion.error.is_none());
        } else {
            assert_eq!(completion.stop_reason, "error");
            assert!(
                completion
                    .error
                    .as_deref()
                    .unwrap()
                    .contains("History compression requires an ordered session store")
            );
        }
        let state = session.access.state().await.unwrap();
        assert!(state.active_request.is_none());
        assert!(!session.access.cancel_request(&id).await.unwrap());
        assert_eq!(state.requests.len(), 1);
        assert_eq!(state.requests[0].id, id);
        assert!(matches!(
            (&state.requests[0].status, cancelled),
            (api::RequestStatus::Cancelled, true) | (api::RequestStatus::Failed, false)
        ));
        session.shutdown().await;
        let reopened =
            mimir_memory::JsonlSessionStore::with_cwd(temp.path().join("sessions"), temp.path());
        let target = reopened.active_leaf_target(session_id).await.unwrap();
        let projection = reopened.project_session(session_id, target).await.unwrap();
        let request = projection
            .prompt_commands
            .iter()
            .find(|request| request.command_id == id)
            .unwrap();
        assert_eq!(
            request.status,
            if cancelled {
                mimir_memory::PromptCommandStatus::Cancelled
            } else {
                mimir_memory::PromptCommandStatus::Errored
            }
        );
        assert_eq!(request.text, "/compress");
    }
}

#[tokio::test]
async fn state_reports_requests_their_submission_keys_and_the_plan() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "state-access");
    let (live, access) = (&session.live, &session.access);
    live.persist_request(
        &mimir_agent::RunInput::new("inspect")
            .with_prompt_command_id("request-1")
            .with_submission_key("client-7"),
        mimir_memory::PromptCommandStatus::Completed,
    )
    .await
    .unwrap();
    live.memory
        .append_entries(
            &live.session_id,
            mimir_memory::SessionAppendParent::Active,
            &[mimir_memory::SessionAppendItem::PlanLifecycle(
                mimir_memory::SessionPlanLifecycle {
                    artifact: mimir_types::PlanArtifactIdentity::new(
                        "plan-1", "ship-it", "Ship it",
                    ),
                    status: mimir_memory::PlanLifecycleStatus::ReviewPending,
                    fingerprint: "0".repeat(64),
                    markdown: None,
                },
            )],
        )
        .await
        .unwrap();
    let state = access.state().await.unwrap();
    assert_eq!(state.info.id, "state-access");
    assert_eq!(state.requests.len(), 1);
    assert_eq!(state.requests[0].id, "request-1");
    assert_eq!(
        state.requests[0].submission_key.as_deref(),
        Some("client-7")
    );
    let plan = state.plan.unwrap();
    assert_eq!(
        (plan.id.as_str(), plan.name.as_str()),
        ("plan-1", "Ship it")
    );
    assert_eq!(plan.status, api::PlanStatus::ReviewPending);
    assert!(state.goal.is_none() && state.user_requests.is_empty());
    session.shutdown().await;
}

#[tokio::test]
async fn submission_lookup_is_read_only_and_finds_inactive_branch_keys_after_reopening() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "submission-lookup");
    session
        .live
        .persist_request(
            &mimir_agent::RunInput::new("old branch")
                .with_prompt_command_id("original-request")
                .with_submission_key("old-key"),
            mimir_memory::PromptCommandStatus::Completed,
        )
        .await
        .unwrap();
    session
        .live
        .memory
        .move_active_leaf(
            &session.live.session_id,
            mimir_memory::SessionLeafTarget::Root,
            None,
        )
        .await
        .unwrap();
    assert!(session.access.state().await.unwrap().requests.is_empty());
    let path = session.live.memory.session_path(&session.live.session_id);
    let before = std::fs::read(&path).unwrap();
    assert_eq!(
        session
            .access
            .submitted_request("old-key".into())
            .await
            .unwrap(),
        Some("original-request".into())
    );
    assert_eq!(
        session
            .access
            .submitted_request("unaccepted".into())
            .await
            .unwrap(),
        None
    );
    for key in [String::new(), "k".repeat(257)] {
        assert!(matches!(
            session.access.submitted_request(key).await,
            Err(SessionError::Invalid(_))
        ));
    }
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "lookup must never append or retarget the journal"
    );
    assert_eq!(
        session
            .live
            .memory
            .active_leaf_target(&session.live.session_id)
            .await
            .unwrap(),
        mimir_memory::SessionLeafTarget::Root
    );
    let old_access = session.access.clone();
    session.shutdown().await;
    assert!(matches!(
        old_access.submitted_request("old-key".into()).await,
        Err(SessionError::Closed)
    ));
    let reopened = live_session(&temp, "submission-lookup");
    assert!(reopened.access.state().await.unwrap().requests.is_empty());
    assert_eq!(
        reopened
            .access
            .submitted_request("old-key".into())
            .await
            .unwrap(),
        Some("original-request".into())
    );
    let receipt = reopened
        .access
        .prompt(
            api::Input {
                references: Vec::new(),
                subagent_mentions: Vec::new(),
                text: "retry".into(),
                images: Vec::new(),
                skills: Vec::new(),
            },
            api::Delivery::Start,
            Some("old-key".into()),
        )
        .await
        .unwrap();
    assert_eq!(
        receipt, "original-request",
        "native admission still owns deduplication"
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
    reopened.shutdown().await;
}

#[tokio::test]
async fn keyed_follow_ups_expose_only_pending_visible_input_and_withdraw_without_stopping_the_root()
{
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "keyed-follow-ups");
    let root = session.live.acquire_prompt().unwrap();
    let root_id = root.id().to_string();

    for (key, kind) in [
        ("next", api::FollowUpKind::Queue),
        ("adjust", api::FollowUpKind::Steer),
    ] {
        let input = || api::Input {
            text: "界".repeat(200),
            images: vec![],
            skills: vec![],
            references: vec![],
            subagent_mentions: vec![],
        };
        let submit = || match kind {
            api::FollowUpKind::Queue => {
                session
                    .access
                    .prompt(input(), api::Delivery::FollowUp, Some(key.into()))
            }
            api::FollowUpKind::Steer => session.access.steer_prompt(input(), Some(key.into())),
        };
        let request = submit().await.unwrap();
        let retried = submit().await.unwrap();
        assert_eq!(retried, request);
        let state = session.access.state().await.unwrap();
        let pending = state.requests.iter().find(|r| r.id == request).unwrap();
        assert!(matches!(pending.status, api::RequestStatus::Queued));
        let previews = session.access.pending_follow_ups().unwrap();
        let preview = previews.iter().find(|p| p.request_id == request).unwrap();
        assert_eq!(preview.preview, "界".repeat(160));
        assert_eq!(preview.delivery, kind);
        assert!(!session.access.withdraw(&root_id).await.unwrap());
        assert!(session.access.withdraw(&request).await.unwrap());
        assert!(!session.access.withdraw(&request).await.unwrap());
        let state = session.access.state().await.unwrap();
        assert_eq!(state.active_request.as_deref(), Some(root_id.as_str()));
        let settled = state.requests.iter().find(|r| r.id == request).unwrap();
        assert!(matches!(settled.status, api::RequestStatus::Cancelled));
        assert!(session.access.pending_follow_ups().unwrap().is_empty());
    }

    drop(root);
    session.shutdown().await;
}

#[tokio::test]
async fn a_repeated_submission_key_returns_the_original_request_after_reopening() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "keyed-admission");
    let started = Arc::new(tokio::sync::Notify::new());
    session.live.attach_test_agent(Arc::new(
        mimir_agent::Agent::builder()
            .provider(
                mimir_test_support::PendingProvider::signalling(Arc::clone(&started))
                    .with_context_window(32_768),
            )
            .session_id(&session.live.session_id)
            .shared_memory(Arc::new(session.live.memory.clone()))
            .build()
            .unwrap(),
    ));
    let input = || api::Input {
        references: Vec::new(),
        subagent_mentions: Vec::new(),
        text: "build the parser".into(),
        images: Vec::new(),
        skills: Vec::new(),
    };
    let first = session
        .access
        .prompt(input(), api::Delivery::Start, Some("client-1".into()))
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(3), started.notified())
        .await
        .unwrap();
    // The reply was lost: the client resubmits with the same key while it runs.
    let repeated = session
        .access
        .prompt(input(), api::Delivery::Start, Some("client-1".into()))
        .await
        .unwrap();
    assert_eq!(repeated, first, "a known key never admits new work");
    assert!(matches!(
        session
            .access
            .prompt(input(), api::Delivery::Start, Some("client-2".into()))
            .await,
        Err(SessionError::Busy(_))
    ));
    for key in [String::new(), "k".repeat(257)] {
        assert!(matches!(
            session
                .access
                .prompt(input(), api::Delivery::FollowUp, Some(key))
                .await,
            Err(SessionError::Invalid(_))
        ));
    }
    let state = session.access.state().await.unwrap();
    assert_eq!(state.requests.len(), 1);
    assert_eq!(
        state.requests[0].submission_key.as_deref(),
        Some("client-1")
    );
    session.shutdown().await;

    // A new controller reads the saved key and still does not run it again.
    // Actual process restarts: plugins/studio-frontend/tests/reconnect.py.
    let reopened = live_session(&temp, "keyed-admission");
    let after_restart = reopened
        .access
        .prompt(input(), api::Delivery::Start, Some("client-1".into()))
        .await
        .unwrap();
    assert_eq!(after_restart, first);
    let state = reopened.access.state().await.unwrap();
    assert_eq!(state.requests.len(), 1);
    assert!(matches!(
        state.requests[0].status,
        api::RequestStatus::Interrupted | api::RequestStatus::Cancelled
    ));
    reopened.shutdown().await;
}

#[tokio::test]
async fn terminal_only_commands_are_neither_listed_nor_invoked_externally() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "terminal-commands");
    // The test host registers the native terminal command table, as the TUI does.
    assert!(
        session
            .live
            .command_snapshot()
            .unwrap()
            .descriptors()
            .any(|command| command.name == "model" && command.terminal_only)
    );
    let listed = session.access.commands().unwrap();
    assert!(
        listed.iter().all(|command| command.name != "model"),
        "terminal-only commands must not look invocable"
    );
    assert!(listed.iter().any(|command| command.name == "compress"));
    let error = session
        .access
        .command("model".into(), String::new(), CancellationToken::new())
        .await
        .unwrap_err();
    assert_eq!(error.message(), "command requires the native TUI");
    session.shutdown().await;
}

#[tokio::test]
async fn child_controls_are_parent_scoped_and_fenced_to_one_attempt() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "child-controls");
    session
        .live
        .subagents()
        .restore(vec![crate::subagents::test_support::delegation_record(
            "agent-done",
            mimir_types::SubagentRunStatus::Completed,
        )]);
    let children = session.access.children().await.unwrap();
    assert_eq!(children.len(), 1);
    assert_eq!(children[0].handle, "agent-done");
    assert_eq!(children[0].profile, "general-purpose");
    assert!(!children[0].completion_pending);
    let outcome = session
        .access
        .child_outcome("agent-done", 1)
        .unwrap()
        .unwrap();
    assert_eq!(outcome.attempt, 1);
    assert_eq!(outcome.result.as_deref(), Some("agent-done result"));
    assert!(matches!(
        session.access.child_outcome("agent-done", 2),
        Err(SessionError::NotFound(_))
    ));
    assert!(matches!(
        session.access.child_outcome("agent-done", 0),
        Err(SessionError::Invalid(_))
    ));
    assert!(matches!(
        session
            .access
            .stop_child("agent-done", 1, api::ControlSource::User),
        Ok(api::ChildControl::Terminal)
    ));
    assert!(matches!(
        session
            .access
            .stop_child("agent-done", 2, api::ControlSource::User),
        Ok(api::ChildControl::AttemptChanged(1))
    ));
    assert!(matches!(
        session
            .access
            .steer_child("agent-done", 1, "more".into(), api::ControlSource::User),
        Ok(api::ChildControl::Terminal)
    ));
    assert!(matches!(
        session
            .access
            .steer_child("agent-done", 1, " ".into(), api::ControlSource::User),
        Err(SessionError::Invalid(_))
    ));
    assert!(matches!(
        session
            .access
            .stop_child("agent-done", 0, api::ControlSource::User),
        Err(SessionError::Invalid(_))
    ));
    for result in [
        session
            .access
            .stop_child("agent-missing", 1, api::ControlSource::User),
        session
            .access
            .steer_child("agent-missing", 1, "text".into(), api::ControlSource::User),
    ] {
        assert!(matches!(result, Err(SessionError::NotFound(_))));
    }
    assert!(matches!(
        session.access.child_outcome("agent-missing", 1),
        Err(SessionError::NotFound(_))
    ));
    session.shutdown().await;
}

#[tokio::test]
async fn a_restored_child_says_who_or_what_ended_its_attempt() {
    use mimir_types::{SubagentRunStatus as Status, SubagentStopSource as Source};
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "child-ends");
    let record = |handle: &str, status, stop, error: Option<&str>| {
        let mut record = crate::subagents::test_support::delegation_record(handle, status);
        record.stop_requested_by = stop;
        record.error = error.map(Into::into);
        record
    };
    session.live.subagents().restore(vec![
        record("agent-user", Status::Stopped, Some(Source::User), None),
        record("agent-parent", Status::Stopped, Some(Source::Parent), None),
        record("agent-goal", Status::Stopped, Some(Source::Goal), None),
        record("agent-unknown", Status::Stopped, None, None),
        record(
            "agent-failed",
            Status::Failed,
            None,
            Some("Provider returned 500"),
        ),
        record(
            "agent-deadline",
            Status::Deadline,
            None,
            Some("Window ran out"),
        ),
        record("agent-active", Status::Running, None, None),
        record("agent-done", Status::Completed, Some(Source::User), None),
    ]);
    let children = session.access.children().await.unwrap();
    let ended_by = |handle: &str| {
        children
            .iter()
            .find(|child| child.handle == handle)
            .unwrap()
            .ended_by
            .clone()
    };
    assert!(matches!(ended_by("agent-user"), Some(api::ChildEnd::User)));
    assert!(matches!(
        ended_by("agent-parent"),
        Some(api::ChildEnd::Parent)
    ));
    assert!(matches!(ended_by("agent-goal"), Some(api::ChildEnd::Goal)));
    assert!(
        ended_by("agent-unknown").is_none(),
        "a stop saved without who asked is unknown"
    );
    assert!(matches!(
        ended_by("agent-failed"),
        Some(api::ChildEnd::Failure(message)) if message == "Provider returned 500"
    ));
    assert!(matches!(
        ended_by("agent-deadline"),
        Some(api::ChildEnd::Deadline)
    ));
    assert!(
        matches!(ended_by("agent-active"), Some(api::ChildEnd::Restart)),
        "an attempt still active when Mimir stopped was interrupted by the restart"
    );
    assert!(
        ended_by("agent-done").is_none(),
        "an attempt that completed before a stop took effect completed"
    );
    session.shutdown().await;
}

#[tokio::test]
async fn the_sessions_own_terminals_can_be_read_and_stopped_by_launch() {
    use mimir_tools::Tool as _;
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "terminals");
    assert!(session.access.terminals().unwrap().is_empty());
    let ctx = mimir_tools::ToolContext {
        working_dir: temp.path().into(),
        session_id: "terminals".into(),
        cancel_token: CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,
        invocation_deadline: None,
        session_mode: mimir_types::SessionMode::Build,
        tool_runtime: session.live.tool_runtime_for_test(),
        extensions: mimir_tools::Extensions::default(),
    };
    let command = "printf 'serving\\n'; sleep 60";
    let input = serde_json::json!({"command":command,"yield_time_ms":250,"timeout_seconds":120});
    let launched = mimir_tools::shell::ShellTool.execute(input, &ctx).await;
    assert!(!launched.is_error, "{}", launched.content);
    let terminals = session.access.terminals().unwrap();
    let [terminal] = terminals.as_slice() else {
        panic!("one terminal: {terminals:?}");
    };
    assert!(matches!(terminal.status, api::TerminalStatus::Running));
    assert_eq!(terminal.command, command);
    assert_eq!(terminal.termination_reason, None);
    let id = terminal.launch_id.clone();
    let tail = session.access.terminal_tail(&id, 4).unwrap().unwrap();
    assert_eq!(tail, "ing\n");

    assert!(session.access.stop_terminal(&id).await.unwrap());
    let stopped = session.access.terminals().unwrap();
    assert!(matches!(stopped[0].status, api::TerminalStatus::Terminated));
    assert!(matches!(
        stopped[0].termination_reason,
        Some(api::TerminationReason::StoppedByUser)
    ));
    assert!(
        !session.access.stop_terminal(&id).await.unwrap(),
        "already ended"
    );
    assert_eq!(
        session.access.terminal_tail(&id, 4096).unwrap().as_deref(),
        Some("serving\n")
    );
    let unknown = uuid::Uuid::new_v4().to_string();
    assert!(matches!(
        session.access.stop_terminal(&unknown).await,
        Err(SessionError::NotFound(_))
    ));
    assert_eq!(session.access.terminal_tail(&unknown, 4096).unwrap(), None);
    assert!(matches!(
        session.access.stop_terminal("session-1").await,
        Err(SessionError::Invalid(_))
    ));
    session.shutdown().await;
}

#[tokio::test]
async fn lifecycle_views_skip_deltas_and_display_text() {
    let temp = tempfile::tempdir().unwrap();
    let session = live_session(&temp, "lifecycle-access");
    let (live, access) = (&session.live, &session.access);
    let mut full = access.open_view(api::ViewDetail::Full).unwrap();
    let mut lifecycle = access.open_view(api::ViewDetail::Lifecycle).unwrap();
    for view in [&mut full, &mut lifecycle] {
        assert!(matches!(
            view.next().await.unwrap().item,
            api::ViewItem::Start(_)
        ));
    }
    let source = mimir_agent::SessionObservationSource {
        session_id: "lifecycle-access".into(),
        run_id: "run".into(),
        agent_id: "lifecycle-access".into(),
        parent_agent_id: None,
        command_invocation: None,
        turn: None,
        model_attempt: None,
        tool_call_id: None,
    };
    live.display("progress text");
    for event in [
        mimir_agent::events::SessionEvent::Stream(mimir_agent::events::StreamEvent::TextDelta {
            index: 0,
            text: "partial".into(),
        }),
        mimir_agent::events::SessionEvent::Tool(mimir_agent::events::ToolEvent::ApprovalSettled {
            id: "call-1".into(),
        }),
        mimir_agent::events::SessionEvent::Run(mimir_agent::RunEvent::Status("working".into())),
    ] {
        live.updates.observe(
            &mimir_agent::SessionObservation {
                sequence: 1,
                source: source.clone(),
                event,
            },
            "lifecycle-access",
        );
    }
    live.display("final marker");
    let kind = |item: api::ViewItem| match item {
        api::ViewItem::Display(text) => format!("display {text}"),
        api::ViewItem::Observation(observed) => match observed.observation.event {
            mimir_plugin::session_observation::Event::TextDelta(_) => "text-delta".into(),
            mimir_plugin::session_observation::Event::ToolApprovalSettled(_) => {
                "approval-settled".into()
            }
            mimir_plugin::session_observation::Event::Status(_) => "status".into(),
            _ => "other".into(),
        },
        api::ViewItem::State(_) => "state".into(),
        _ => "other".into(),
    };
    let mut full_kinds = Vec::new();
    for _ in 0..6 {
        full_kinds.push(kind(full.next().await.unwrap().item));
    }
    assert_eq!(
        full_kinds,
        [
            "display progress text",
            "text-delta",
            "approval-settled",
            "state",
            "status",
            "display final marker"
        ],
        "a settled approval is followed by the state it changed"
    );
    let mut lifecycle_kinds = Vec::new();
    for _ in 0..5 {
        lifecycle_kinds.push(kind(lifecycle.next().await.unwrap().item));
    }
    assert_eq!(
        lifecycle_kinds,
        [
            "display progress text",
            "approval-settled",
            "state",
            "status",
            "display final marker"
        ],
        "lifecycle views withhold streamed deltas but keep every other item"
    );
    session.shutdown().await;
}

#[tokio::test]
async fn plugin_release_records_parent_cancelled() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "plugin-release");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let mut host = crate::runtime::SessionHost::for_test(config.clone());
    let started = Arc::new(tokio::sync::Notify::new());
    host.session.attach_agent(Arc::new(
        mimir_agent::Agent::builder()
            .provider(
                mimir_test_support::PendingProvider::signalling(Arc::clone(&started))
                    .with_context_window(32_768),
            )
            .session_id(&config.id)
            .shared_memory(host.memory.clone())
            .build()
            .unwrap(),
    ));
    let live = Arc::new(SessionController::new(
        runtime.clone(),
        host,
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ));
    let owner = runtime
        .sessions
        .reserve(&config.id)
        .unwrap()
        .attach(live.clone());
    let session: Arc<dyn PluginSession> = Arc::new(SessionAccess::owned(owner));
    live.submit(
        mimir_agent::RunInput::new("wait for the plugin"),
        super::super::InputDelivery::Start,
    )
    .await
    .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(3), started.notified())
        .await
        .unwrap();

    session.release().await.unwrap();

    let projection = live.projection().await.unwrap();
    let run = projection.run_lifecycle.as_ref().unwrap();
    assert_eq!(
        run.terminal_cause,
        Some(mimir_types::ExecutionTerminalCause::ParentCancelled)
    );
    assert_eq!(run.status, mimir_memory::RunLifecycleStatus::Interrupted);
    runtime.shutdown().await.unwrap();
}
