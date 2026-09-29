//! Session Control command lifetime and admitted goal identity regressions.
use super::*;
use mimir_plugin::session_control::PluginSession;
use std::task::Poll;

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
                        duration: None,
                    },
                    Some(RunInput::new("finish safely")),
                    None,
                )
                .unwrap()
            else {
                panic!("prepare goal to resume")
            };
            host.session.commit_goal(goal);
            host.session
                .lower_goal(crate::commands::GoalCommand::Pause, None, None)
                .unwrap();
        }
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
    let start = |objective: &str, duration_seconds| {
        api::GoalChange::Start(api::GoalStart {
            objective: objective.into(),
            duration_seconds,
        })
    };
    assert!(matches!(
        session.change_goal(start("ship it", None)).await,
        Err(api::SessionError::Invalid(message)) if message.contains("connect a model")
    ));
    let started = prepare_goal_agent(&controller, false);
    assert!(matches!(
        session.change_goal(start("  ", None)).await,
        Err(api::SessionError::Invalid(_))
    ));
    for too_short in [0, 60, 1_799] {
        assert!(matches!(
            session.change_goal(start("ship it", Some(too_short))).await,
            Err(api::SessionError::Invalid(message)) if message.contains("at least 30 minutes")
        ));
    }
    assert!(matches!(
        session.change_goal(api::GoalChange::Pause).await,
        Err(api::SessionError::Invalid(_))
    ));

    let id = session
        .change_goal(start("old objective", Some(1_800)))
        .await
        .unwrap()
        .expect("starting a goal admits a request");
    let mut completion = controller.observe_request_completion(&id);
    tokio::time::timeout(Duration::from_secs(3), started.notified())
        .await
        .unwrap();
    assert!(matches!(
        session.change_goal(start("another", None)).await,
        Err(api::SessionError::Busy(_))
    ));
    assert_eq!(
        session
            .change_goal(api::GoalChange::Edit("new objective".into()))
            .await
            .unwrap(),
        None
    );
    assert_eq!(
        session.change_goal(api::GoalChange::Pause).await.unwrap(),
        None
    );
    tokio::time::timeout(Duration::from_secs(3), completion.outcome())
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    let goal = session.status().await.unwrap().goal.expect("goal info");
    assert_eq!(goal.objective, "new objective");
    assert_eq!(goal.phase, api::GoalPhase::Paused);
    assert_eq!(goal.cause, api::GoalCause::UserPaused);
    assert!(goal.completion.is_none());
    assert_eq!(
        session.snapshot().await.unwrap().goal.map(|goal| goal.id),
        Some(goal.id)
    );
    controller.shutdown().await.unwrap();
}
