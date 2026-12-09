//! Session Control command lifetime and admitted goal identity regressions.
use super::*;
use mimir_plugin::session_control::PluginSession;
use std::task::Poll;

fn terms(objective: &str) -> api::GoalTerms {
    api::GoalTerms {
        objective: objective.into(),
        done_when: Vec::new(),
        max_rounds: None,
    }
}

#[tokio::test]
async fn session_command_cancellation_settles_callback_and_preserves_caller_scope() {
    for source in ["session", "caller", "retirement"] {
        let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
        let session =
            crate::runtime::controller::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
        let entered = CancellationToken::new();
        let dropped = CancellationToken::new();
        let _registration = controller
            .commands
            .add(
                CommandOwner::guest("test.commands", "activation"),
                CommandDescriptor::new("stalled", "stalled", CommandArgument::None, 0),
                {
                    let entered = entered.clone();
                    let dropped = dropped.clone();
                    move |_| {
                        let entered = entered.clone();
                        let dropped = dropped.clone();
                        async move {
                            let _dropped = dropped.drop_guard();
                            entered.cancel();
                            std::future::pending::<Result<CommandOutcome, String>>().await
                        }
                    }
                },
            )
            .unwrap();
        let caller = CancellationToken::new();
        let invocation = session.command("stalled".into(), String::new(), caller.clone());
        tokio::pin!(invocation);
        assert!(futures::poll!(&mut invocation).is_pending());
        assert!(entered.is_cancelled(), "callback is already waiting");
        match source {
            "session" => session.cancel_all(),
            "caller" => caller.cancel(),
            "retirement" => controller.retire(),
            _ => unreachable!(),
        }
        assert!(
            matches!(futures::poll!(&mut invocation), Poll::Ready(Err(error)) if error.message() == "command cancelled"),
            "{source} cancellation must settle the waiting command"
        );
        assert!(
            dropped.is_cancelled(),
            "callback was dropped before returning"
        );
        assert_eq!(caller.is_cancelled(), source == "caller");
        assert!(!controller.is_busy());
        assert!(controller.follow_ups.ids().is_empty());
        if source != "retirement" {
            let _handled = add(&controller, "handled", CommandOutcome::Handled);
            assert!(matches!(
                session
                    .command("handled".into(), String::new(), CancellationToken::new())
                    .await
                    .unwrap(),
                api::CommandResult::Handled
            ));
        }
        controller.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn session_command_caller_cancellation_during_admission_keeps_exact_request() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let active = controller.acquire_prompt().unwrap();
    let _submit = add(
        &controller,
        "submit",
        CommandOutcome::Submit {
            input: Box::new(RunInput::new("accepted despite response cancellation")),
            delivery: InputDelivery::Realtime,
        },
    );
    // Realtime admission takes the host lock after installing its receipt.
    // Hold it to cancel the caller at that exact boundary, not on a timer.
    let locked = controller.host_for_test_async().await;
    let caller = CancellationToken::new();
    let invocation = controller.invoke_command("submit", "", &caller);
    tokio::pin!(invocation);
    assert!(futures::poll!(&mut invocation).is_pending());
    let admitted_id = {
        let observers = controller.request_completions.lock().unwrap();
        assert_eq!(observers.len(), 1, "submission reached admission");
        observers.keys().next().unwrap().clone()
    };
    caller.cancel();
    assert!(
        futures::poll!(&mut invocation).is_pending(),
        "caller cancellation cannot drop in-progress admission"
    );
    drop(locked);
    let api::CommandResult::Submitted(id) = invocation.await.unwrap() else {
        panic!("admitted work retains its receipt")
    };
    assert_eq!(id, admitted_id);
    assert_eq!(controller.follow_ups.ids(), std::slice::from_ref(&id));
    assert!(!active.cancellation_token().is_cancelled());
    assert!(controller.cancel_request(&id).await.unwrap());
    drop(active);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn session_command_goal_start_returns_exact_cancellable_request_id() {
    goal_command_returns_exact_cancellable_request_id(false).await;
}

#[tokio::test]
async fn session_command_goal_resume_returns_exact_cancellable_request_id() {
    goal_command_returns_exact_cancellable_request_id(true).await;
}

fn prepare_goal_agent(controller: &SessionController, resume: bool) -> Arc<tokio::sync::Notify> {
    let started = Arc::new(tokio::sync::Notify::new());
    {
        let mut host = controller.host_for_test();
        let agent = mimir_agent::Agent::builder()
            .provider(mimir_test_support::PendingProvider::signalling(
                started.clone(),
            ))
            .session_id(&host.config().id)
            .shared_memory(host.memory.clone())
            .build()
            .unwrap();
        host.session.attach_agent(Arc::new(agent));
        if resume {
            let crate::goal::GoalAction::Start(goal) = host
                .session
                .lower_goal(
                    crate::commands::GoalCommand::Start {
                        objective: "finish safely".into(),
                        done_when: Vec::new(),
                        max_rounds: None,
                    },
                    Some(RunInput::new("finish safely")),
                    None,
                    None,
                )
                .unwrap()
            else {
                panic!("prepare goal to resume")
            };
            host.session.commit_goal(goal);
            host.session
                .lower_goal(crate::commands::GoalCommand::Pause, None, None, None)
                .unwrap();
        }
        controller.publish_presentation(&host);
    }
    started
}

async fn goal_command_returns_exact_cancellable_request_id(resume: bool) {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let started = prepare_goal_agent(&controller, resume);
    let caller = CancellationToken::new();
    let tail = if resume { "resume" } else { "finish safely" };
    let api::CommandResult::Submitted(id) = controller
        .invoke_command("goal", tail, &caller)
        .await
        .unwrap()
    else {
        panic!("goal start/resume must return the admitted prompt lease ID")
    };
    let mut completion = controller.observe_request_completion(&id);
    tokio::time::timeout(Duration::from_secs(3), started.notified())
        .await
        .unwrap();
    assert_eq!(
        controller
            .lifecycle
            .lock()
            .unwrap()
            .active_request
            .as_deref(),
        Some(id.as_str())
    );
    let active_cancel = controller.prompt_cancel.lock().unwrap().clone();
    caller.cancel();
    assert!(
        !active_cancel.is_cancelled(),
        "admitted goal is session-owned"
    );
    let mut successor = controller
        .submit(RunInput::new("queued successor"), InputDelivery::FollowUp)
        .await
        .unwrap();
    assert!(controller.cancel_request(&id).await.unwrap());
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(3), completion.outcome())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .stop_reason,
        mimir_types::StopReason::Cancelled
    );
    tokio::time::timeout(Duration::from_secs(3), started.notified())
        .await
        .unwrap();
    assert_eq!(
        controller
            .lifecycle
            .lock()
            .unwrap()
            .active_request
            .as_deref(),
        Some(successor.id.as_str())
    );
    assert!(!controller.cancel_request(&id).await.unwrap());
    assert!(!controller.prompt_cancel.lock().unwrap().is_cancelled());
    assert!(controller.cancel_request(&successor.id).await.unwrap());
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(3), successor.completion.outcome())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .stop_reason,
        mimir_types::StopReason::Cancelled
    );
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn plugin_goal_control_matches_the_goal_command() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let session =
        crate::runtime::controller::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
    let start = |objective: &str| api::GoalChange::Start(terms(objective));
    assert!(matches!(
        session.change_goal(session.state().await.unwrap().goal_controls.revision, start("ship it")).await,
        Err(api::SessionError::Invalid(message)) if message.to_lowercase().contains("connect a model")
    ));
    let started = prepare_goal_agent(&controller, false);
    for invalid in [
        api::GoalTerms {
            done_when: vec![" ".into()],
            ..terms("ship it")
        },
        api::GoalTerms {
            max_rounds: Some(0),
            ..terms("ship it")
        },
        terms("  "),
    ] {
        assert!(matches!(
            session
                .change_goal(
                    session.state().await.unwrap().goal_controls.revision,
                    api::GoalChange::Start(invalid)
                )
                .await,
            Err(api::SessionError::Invalid(_))
        ));
    }
    assert!(matches!(
        session
            .change_goal(
                session.state().await.unwrap().goal_controls.revision,
                api::GoalChange::Pause
            )
            .await,
        Err(api::SessionError::Invalid(_))
    ));

    let id = session
        .change_goal(
            session.state().await.unwrap().goal_controls.revision,
            start("old objective"),
        )
        .await
        .unwrap()
        .expect("starting a goal admits a request");
    let mut completion = controller.observe_request_completion(&id);
    tokio::time::timeout(Duration::from_secs(3), started.notified())
        .await
        .unwrap();
    assert!(matches!(
        session
            .change_goal(
                session.state().await.unwrap().goal_controls.revision,
                start("another")
            )
            .await,
        Err(api::SessionError::Busy(_))
    ));
    assert_eq!(
        session
            .change_goal(
                session.state().await.unwrap().goal_controls.revision,
                api::GoalChange::Edit(api::GoalTerms {
                    done_when: vec!["CSV export works".into()],
                    max_rounds: Some(30),
                    ..terms("new objective")
                })
            )
            .await
            .unwrap(),
        None
    );
    assert_eq!(
        session
            .change_goal(
                session.state().await.unwrap().goal_controls.revision,
                api::GoalChange::Pause
            )
            .await
            .unwrap(),
        None
    );
    tokio::time::timeout(Duration::from_secs(3), completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    let goal = session.state().await.unwrap().goal.expect("goal info");
    assert_eq!(goal.objective, "new objective");
    assert_eq!(goal.max_rounds, Some(30));
    assert_eq!(goal.done_when.len(), 1);
    assert_eq!(goal.done_when[0].text, "CSV export works");
    assert!(goal.done_when[0].evidence.is_none());
    assert_eq!(goal.phase, api::GoalPhase::Paused);
    assert_eq!(goal.cause, api::GoalCause::UserPaused);
    assert!(goal.completion.is_none());
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn delayed_goal_edit_never_starts_or_steers_successor_work() {
    for stop in ["cancel", "pause", "clear"] {
        for successor in [false, true] {
            tokio::time::timeout(
                Duration::from_secs(5),
                delayed_edit_after_stop(stop, successor),
            )
            .await
            .unwrap();
        }
    }
}

async fn delayed_edit_after_stop(stop: &str, successor: bool) {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let started = prepare_goal_agent(&controller, false);
    let session =
        crate::runtime::controller::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
    let root_id = session
        .change_goal(
            session.state().await.unwrap().goal_controls.revision,
            api::GoalChange::Start(terms("original")),
        )
        .await
        .unwrap()
        .unwrap();
    started.notified().await;
    let mut completion = controller.observe_request_completion(&root_id);
    let entered = CancellationToken::new();
    let release = CancellationToken::new();
    *controller.goal_edit_steering_barrier.lock().unwrap() =
        Some((entered.clone(), release.clone()));
    let revision = session.state().await.unwrap().goal_controls.revision;
    let edit = tokio::spawn({
        let owner = controller.clone();
        async move {
            crate::runtime::controller::plugin::SessionAccess::Ambient(Arc::downgrade(&owner))
                .change_goal(revision, api::GoalChange::Edit(terms("new objective")))
                .await
        }
    });
    entered.cancelled().await;
    // Native mutation/persistence finished, but steering has not been registered.
    assert_eq!(
        session.state().await.unwrap().goal.unwrap().objective,
        "new objective"
    );
    match stop {
        "cancel" => assert!(controller.cancel_request(&root_id).await.unwrap()),
        "pause" | "clear" => {
            session
                .change_goal(
                    session.state().await.unwrap().goal_controls.revision,
                    if stop == "pause" {
                        api::GoalChange::Pause
                    } else {
                        api::GoalChange::Clear
                    },
                )
                .await
                .unwrap();
        }
        _ => unreachable!(),
    }
    assert_eq!(
        completion.outcome().await.unwrap().unwrap().stop_reason,
        mimir_types::StopReason::Cancelled
    );
    assert!(!controller.is_busy(), "original root is fully settled");
    let next = successor.then(|| controller.acquire_prompt().unwrap());
    release.cancel();
    assert_eq!(edit.await.unwrap().unwrap(), None);
    assert!(
        controller.follow_ups.ids().is_empty(),
        "{stop}: old edit must not steer successor"
    );
    assert_eq!(
        controller.is_busy(),
        successor,
        "{stop}: old edit must not start a new root"
    );
    assert!(
        !controller
            .projection()
            .await
            .unwrap()
            .prompt_commands
            .iter()
            .any(|command| command
                .text
                .contains("The user explicitly edited this Goal")),
        "omitted guidance has no durable prompt acceptance"
    );
    drop(next);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "One contract flow exercises stale goal, activity ABA, and reopened owner identities"
)]
async fn plugin_goal_controls_reject_stale_goal_activity_and_owner_identities() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let started = prepare_goal_agent(&controller, false);
    let session =
        crate::runtime::controller::plugin::SessionAccess::Ambient(Arc::downgrade(&controller));
    let idle = session.state().await.unwrap().goal_controls;
    let id = session
        .change_goal(
            idle.revision.clone(),
            api::GoalChange::Start(terms("deliver")),
        )
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), started.notified())
        .await
        .unwrap();
    let mut completion = controller.observe_request_completion(&id);
    assert!(
        matches!(session.change_goal(idle.revision, api::GoalChange::Clear).await, Err(api::SessionError::Invalid(message)) if message.contains("stale"))
    );
    let running = session.state().await.unwrap();
    assert!(
        running
            .goal_controls
            .actions
            .iter()
            .filter(|entry| matches!(
                entry.action,
                api::GoalAction::Edit | api::GoalAction::Pause | api::GoalAction::Clear
            ))
            .all(|entry| entry.admitted && entry.reason.is_none())
    );
    assert!(
        !running
            .goal_controls
            .actions
            .iter()
            .find(|entry| entry.action == api::GoalAction::Start)
            .unwrap()
            .admitted
    );
    session
        .change_goal(
            running.goal_controls.revision.clone(),
            api::GoalChange::Edit(terms("edited")),
        )
        .await
        .unwrap();
    assert!(
        matches!(session.change_goal(running.goal_controls.revision, api::GoalChange::Pause).await, Err(api::SessionError::Invalid(message)) if message.contains("stale"))
    );
    let edited = session.state().await.unwrap();
    {
        let host = controller.host_for_test_async().await;
        let context = host.session.goal_context().unwrap();
        let record = context.controller.snapshot().unwrap();
        context
            .controller
            .review(
                record.revision,
                mimir_types::GoalVerdict::new(Vec::new(), Some("exercise entry point".into())),
                mimir_types::GoalCompletion {
                    checklist: Vec::new(),
                    limitations: None,
                    completed_at: "2026-09-28T10:30:00Z".into(),
                },
            )
            .unwrap();
    }
    controller.persist_goal_changes().await.unwrap();
    assert!(
        matches!(session.change_goal(edited.goal_controls.revision, api::GoalChange::Clear).await, Err(api::SessionError::Invalid(message)) if message.contains("stale"))
    );
    let gap = session.state().await.unwrap();
    assert_eq!(
        gap.goal.as_ref().unwrap().review_gap.as_deref(),
        Some("exercise entry point")
    );
    assert!(gap.goal.as_ref().unwrap().completion.is_none());
    session
        .change_goal(gap.goal_controls.revision, api::GoalChange::Pause)
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(3), completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let paused = session.state().await.unwrap();
    let active = controller.acquire_prompt().unwrap();
    let busy = session.state().await.unwrap();
    assert_ne!(paused.goal_controls.revision, busy.goal_controls.revision);
    assert!(
        matches!(session.change_goal(paused.goal_controls.revision.clone(), api::GoalChange::Edit(terms("wrong"))).await, Err(api::SessionError::Invalid(message)) if message.contains("stale"))
    );
    drop(active);
    let settled = session.state().await.unwrap();
    assert_ne!(
        paused.goal_controls.revision, settled.goal_controls.revision,
        "idle -> busy -> idle cannot reuse controls"
    );
    assert!(
        matches!(session.change_goal(paused.goal_controls.revision, api::GoalChange::Resume(None)).await, Err(api::SessionError::Invalid(message)) if message.contains("stale"))
    );
    // A replacement native owner cannot accept the previous owner's identity.
    let old = settled.goal_controls.revision;
    controller.shutdown().await.unwrap();
    let (_other_temp, successor) = super::controller(crate::runtime::SessionFrontend::Headless);
    let other =
        crate::runtime::controller::plugin::SessionAccess::Ambient(Arc::downgrade(&successor));
    assert_ne!(old, other.state().await.unwrap().goal_controls.revision);
    assert!(
        matches!(other.change_goal(old, api::GoalChange::Clear).await, Err(api::SessionError::Invalid(message)) if message.contains("stale"))
    );
    successor.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_goal_admission_matrix_preserves_busy_and_model_guards() {
    use mimir_types::{GoalCause, GoalId, GoalPhase, GoalRecord};

    let (_temp, owner) = controller(crate::runtime::SessionFrontend::Headless);
    for (phase, expected) in [
        (None, [true, false, false, false, false]),
        (Some(GoalPhase::Active), [false, true, true, false, true]),
        (Some(GoalPhase::Paused), [false, true, false, true, true]),
        (Some(GoalPhase::Blocked), [false, true, false, true, true]),
        (Some(GoalPhase::Complete), [true, false, false, false, true]),
        (Some(GoalPhase::Cleared), [true, false, false, false, false]),
    ] {
        let record = phase.map(|phase| GoalRecord {
            id: GoalId::new("goal-matrix"),
            revision: 1,
            objective: "deliver".into(),
            phase,
            cause: GoalCause::Started,
            reason: None,
            review_gap: None,
            work_rounds_started: 1,
            completion: None,
            done_when: Vec::new(),
            max_rounds: None,
            started_at: "2026-10-13T05:00:00Z".into(),
            alternative: None,
            accepted_alternatives: Vec::new(),
        });
        for connected in [false, true] {
            for busy in [false, true] {
                for related in [false, true] {
                    let lease = busy.then(|| owner.acquire_prompt().unwrap());
                    let lifecycle = owner.lifecycle.lock().unwrap();
                    let controls = owner.goal_controls(
                        record.as_ref(),
                        &lifecycle,
                        connected,
                        record.as_ref().filter(|_| related).map(|record| &record.id),
                    );
                    for (index, action) in controls.actions.iter().enumerate() {
                        let starts = matches!(
                            action.action,
                            api::GoalAction::Start | api::GoalAction::Resume
                        );
                        assert_eq!(
                            action.admitted,
                            expected[index] && (!starts || (connected && !busy)),
                            "{phase:?} {:?}, model={connected} busy={busy} related={related}",
                            action.action
                        );
                        assert_eq!(action.reason.is_none(), action.admitted);
                    }
                    drop(lifecycle);
                    drop(lease);
                }
            }
        }
    }
    let before = owner.view_state().await.unwrap().goal_controls.revision;
    let application = owner.begin_extension_application().unwrap();
    assert_ne!(
        before,
        owner.view_state().await.unwrap().goal_controls.revision
    );
    drop(application);
    assert_ne!(
        before,
        owner.view_state().await.unwrap().goal_controls.revision
    );
    owner.shutdown().await.unwrap();
}
