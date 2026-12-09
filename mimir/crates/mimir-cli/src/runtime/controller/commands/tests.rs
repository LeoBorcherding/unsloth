mod forwarding;
mod image_outcomes;
mod images;
mod review;
mod subagent_mentions;

use super::*;
use crate::commands::{CommandArgument, CommandDescriptor, CommandOwner};
use crate::runtime::controller::InputDelivery;
use std::time::Duration;

#[tokio::test]
async fn guest_availability_is_rechecked_before_callback_in_every_frontend() {
    use crate::commands::CommandAvailability;
    use std::sync::atomic::{AtomicBool, Ordering};

    for frontend in [
        crate::runtime::SessionFrontend::Tui,
        crate::runtime::SessionFrontend::Headless,
    ] {
        for availability in [CommandAvailability::IdleOnly, CommandAvailability::Any] {
            let (_temp, controller) = controller(frontend);
            let called = Arc::new(AtomicBool::new(false));
            let callback_called = called.clone();
            let _registration = controller
                .commands
                .add(
                    CommandOwner::guest("test.commands", "activation"),
                    CommandDescriptor::new("loop", "loop control", CommandArgument::None, 0)
                        .availability(availability),
                    move |_| {
                        callback_called.store(true, Ordering::SeqCst);
                        async { Ok(CommandOutcome::Handled) }
                    },
                )
                .unwrap();
            // Acceptance from an idle snapshot must not bypass a later busy state.
            let request = controller
                .prepare_frontend_input(RunInput::new("/loop"))
                .unwrap();
            assert!(request.is_command());
            let parent = controller.acquire_prompt().unwrap();
            let parent_cancel = parent.cancellation_token();
            let (sender, mut output) = tokio::sync::mpsc::unbounded_channel();
            let result = request.run(sender).await;
            match availability {
                CommandAvailability::IdleOnly => {
                    assert!(
                        matches!(result, Err(super::super::PromptError::InvalidInput(error)) if error.contains("idle session"))
                    );
                    assert!(!called.load(Ordering::SeqCst));
                }
                CommandAvailability::Any => {
                    assert!(result.unwrap().outcome.is_ok());
                    assert!(called.load(Ordering::SeqCst));
                }
            }
            assert!(!parent_cancel.is_cancelled());
            assert!(controller.follow_ups.ids().is_empty());
            assert!(output.try_recv().is_err());
            drop(parent);
            controller.shutdown().await.unwrap();
        }
    }
}

#[tokio::test]
async fn command_completion_forwards_its_pending_tool_observations_before_display() {
    use super::super::SessionUpdate;
    use mimir_agent::{
        SessionEventEmitter,
        events::{SessionEvent, ToolEvent},
    };

    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let invocation = Arc::new(std::sync::Mutex::new(None));
    let command_invocation = invocation.clone();
    let emitter = SessionEventEmitter::activity(
        controller.observation_broker.clone(),
        controller.session_id.clone(),
        "example.completion".into(),
    );
    let _registration = controller
        .commands
        .add(
            CommandOwner::guest("example.completion", "activation"),
            CommandDescriptor::new("complete", "complete tool", CommandArgument::None, 0),
            move |_| {
                let emitter = emitter
                    .clone()
                    .with_command_invocation(command_invocation.lock().unwrap().clone());
                async move {
                    emitter.emit(SessionEvent::Tool(ToolEvent::CompletionStatus {
                        id: "final-tool".into(),
                        is_error: false,
                    }));
                    Ok(CommandOutcome::Display("done".into()))
                }
            },
        )
        .unwrap();
    let request = controller
        .prepare_frontend_input(RunInput::new("/complete"))
        .unwrap();
    *invocation.lock().unwrap() = Some(request.command.as_ref().unwrap().invocation_id().into());
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    // No scheduling delay: the command returns with its final observation queued.
    let completed = request.drive(sender).await.unwrap();
    assert_eq!(
        completed.outcome.unwrap().stop_reason,
        mimir_types::StopReason::EndTurn
    );
    let first = receiver
        .try_recv()
        .expect("tool observation before command display");
    assert!(
        matches!(first,
            SessionUpdate::Event { event, .. }
            if matches!(event.as_ref(), SessionEvent::Tool(ToolEvent::CompletionStatus { id, is_error: false }) if id == "final-tool")
        ),
        "the command must settle its queued observation before returning display"
    );
    assert!(matches!(receiver.try_recv().unwrap(), SessionUpdate::Display(text) if text == "done"));
    assert!(receiver.try_recv().is_err());
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn concurrent_commands_receive_only_their_tagged_tool_observations() {
    use super::super::SessionUpdate;
    use mimir_agent::{
        SessionEventEmitter,
        events::{SessionEvent, ToolEvent},
    };
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let parent = controller.acquire_prompt().unwrap();
    let parent_cancel = parent.cancellation_token();
    let entered = Arc::new(tokio::sync::Barrier::new(3));
    let release = CancellationToken::new();
    let command_entered = entered.clone();
    let command_release = release.clone();
    let _registration = controller
        .commands
        .add(
            CommandOwner::guest("example.routing", "activation"),
            CommandDescriptor::new("route", "route events", CommandArgument::None, 0)
                .availability(crate::commands::CommandAvailability::Any),
            move |_| {
                let entered = command_entered.clone();
                let release = command_release.clone();
                async move {
                    entered.wait().await;
                    release.cancelled().await;
                    Ok(CommandOutcome::Handled)
                }
            },
        )
        .unwrap();
    let first = controller
        .prepare_frontend_input(RunInput::new("/route"))
        .unwrap();
    let second = controller
        .prepare_frontend_input(RunInput::new("/route"))
        .unwrap();
    let first_id = first.command.as_ref().unwrap().invocation_id().to_string();
    let second_id = second.command.as_ref().unwrap().invocation_id().to_string();
    assert_ne!(first_id, second_id);
    let (first_tx, mut first_rx) = tokio::sync::mpsc::unbounded_channel();
    let (second_tx, mut second_rx) = tokio::sync::mpsc::unbounded_channel();
    let first_run = tokio::spawn(first.run(first_tx));
    let second_run = tokio::spawn(second.run(second_tx));
    tokio::time::timeout(Duration::from_secs(2), entered.wait())
        .await
        .unwrap();
    for (tag, tool_id) in [
        (Some(first_id), "first"),
        (None, "ambient"),
        (Some(second_id), "second"),
    ] {
        SessionEventEmitter::activity(
            controller.observation_broker.clone(),
            controller.session_id.clone(),
            "example.routing".into(),
        )
        .with_command_invocation(tag.map(Into::into))
        .emit(SessionEvent::Tool(ToolEvent::Progress {
            id: tool_id.into(),
            text: "progress".into(),
        }));
    }
    controller.observation_broker.drain().await;
    release.cancel();
    for task in [first_run, second_run] {
        let result = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            result.outcome.unwrap().stop_reason,
            mimir_types::StopReason::EndTurn
        );
    }
    for (receiver, expected) in [(&mut first_rx, "first"), (&mut second_rx, "second")] {
        let mut ids = Vec::new();
        while let Ok(update) = receiver.try_recv() {
            match update {
                SessionUpdate::Event { event, .. } => {
                    if let SessionEvent::Tool(ToolEvent::Progress { id, .. }) = event.as_ref() {
                        ids.push(id.clone());
                    }
                }
                other => panic!("Handled command fabricated output: {other:?}"),
            }
        }
        assert_eq!(
            ids,
            [expected],
            "must not capture ambient or another command's events"
        );
    }
    assert!(!parent_cancel.is_cancelled());
    drop(parent);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn submission_preserves_absolute_execution_window_in_queue() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let active = controller.acquire_prompt().unwrap();
    let _registration = add(
        &controller,
        "bounded",
        CommandOutcome::Submit {
            input: Box::new(RunInput::new("queued")),
            delivery: InputDelivery::FollowUp,
        },
    );
    let window = mimir_agent::ExecutionWindow::new(
        Duration::from_mins(1),
        mimir_types::ExecutionBudgetSource::ConfiguredRoot,
    );
    let request = controller
        .prepare_frontend_input(RunInput::new("/bounded").with_execution_window(window.clone()))
        .unwrap();
    let (sender, _) = tokio::sync::mpsc::unbounded_channel();
    let run = tokio::spawn(request.run(sender));
    let queued = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(queued) = controller.follow_ups.front() {
                break queued;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let inherited = queued.input().execution_window().cloned();
    controller
        .cancel_request(queued.command_id())
        .await
        .unwrap();
    run.await.unwrap().unwrap();
    drop(active);
    controller.shutdown().await.unwrap();
    assert_eq!(
        inherited.as_ref(),
        Some(&window),
        "dispatch and queue must consume the original budget, never reset it"
    );
}

fn controller(
    frontend: crate::runtime::SessionFrontend,
) -> (tempfile::TempDir, Arc<SessionController>) {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "command-tests");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = crate::runtime::RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        frontend,
    );
    let host = crate::runtime::SessionHost::for_test(config);
    let controller = Arc::new(SessionController::new(
        runtime,
        host,
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ));
    (temp, controller)
}

#[tokio::test]
async fn lagged_submission_keeps_exact_completion_and_parent_alive() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let active = controller.acquire_prompt().unwrap();
    let active_cancel = active.cancellation_token();
    let _registration = add(
        &controller,
        "submit",
        CommandOutcome::Submit {
            input: Box::new(RunInput::new("queued")),
            delivery: InputDelivery::FollowUp,
        },
    );
    let request = controller
        .prepare_frontend_input(RunInput::new("/submit"))
        .unwrap();
    let (sender, _) = tokio::sync::mpsc::unbounded_channel();
    let run = tokio::spawn(request.run(sender));
    let id = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let Some(id) = controller.follow_ups.ids().first() {
                break id.clone();
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    for _ in 0..8192 {
        let _ = controller.updates.send((
            Some("unrelated".into()),
            super::super::SessionUpdate::Display("noise".into()),
        ));
    }
    tokio::task::yield_now().await;
    assert!(
        !run.is_finished(),
        "lag must not end the accepted request observer"
    );
    controller.cancel_request(&id).await.unwrap();
    let completed = tokio::time::timeout(Duration::from_secs(2), run)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(completed.id, id);
    assert_eq!(
        completed.outcome.unwrap().stop_reason,
        mimir_types::StopReason::Cancelled
    );
    assert!(!active_cancel.is_cancelled());
    drop(active);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn submitted_failure_records_actual_run_finished_trace() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let config = {
        let mut host = controller.host.lock().await;
        let host = host.as_mut().unwrap();
        let mut config = host.config().clone();
        config.trace.enabled = true;
        host.trace_recorder = crate::observability::AgentTraceRecorder::start(&config).unwrap();
        config
    };
    let _registration = add(
        &controller,
        "submit",
        CommandOutcome::Submit {
            input: Box::new(RunInput::new("requires an agent")),
            delivery: InputDelivery::Start,
        },
    );
    let (sender, _) = tokio::sync::mpsc::unbounded_channel();
    let completed = tokio::time::timeout(
        Duration::from_secs(2),
        controller
            .prepare_frontend_input(RunInput::new("/submit"))
            .unwrap()
            .run(sender),
    )
    .await
    .unwrap()
    .unwrap();
    let error = completed.outcome.as_ref().unwrap_err().to_string();
    let payload =
        serde_json::json!({"outcome": "error", "error": error, "request_id": completed.id});
    completed.record_run_finished(&payload).await.unwrap();
    let records = std::fs::read_to_string(config.trace_path()).unwrap();
    let terminals = records
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|record| record["event"] == "run_finished")
        .collect::<Vec<_>>();
    assert_eq!(terminals.len(), 1);
    assert_eq!(terminals[0]["payload"], payload);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn receipt_completion_survives_eviction_and_observer_drop_does_not_cancel() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let active = controller.acquire_prompt().unwrap();
    let active_cancel = active.cancellation_token();
    let mut receipt = controller
        .submit(RunInput::new("observed"), InputDelivery::FollowUp)
        .await
        .unwrap();
    let mut updates = controller.subscribe();
    controller.cancel_request(&receipt.id).await.unwrap();
    for _ in 0..8192 {
        let _ = controller
            .updates
            .send((None, super::super::SessionUpdate::Display("noise".into())));
    }
    assert!(matches!(
        updates.try_recv(),
        Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_))
    ));
    assert_eq!(
        receipt
            .completion
            .outcome()
            .await
            .unwrap()
            .unwrap()
            .stop_reason,
        mimir_types::StopReason::Cancelled
    );
    let receipt = controller
        .submit(RunInput::new("unobserved"), InputDelivery::FollowUp)
        .await
        .unwrap();
    let id = receipt.id.clone();
    drop(receipt);
    assert!(controller.follow_ups.ids().contains(&id));
    assert!(controller.request_completions.lock().unwrap().is_empty());
    assert!(!active_cancel.is_cancelled());
    controller.cancel_request(&id).await.unwrap();
    drop(active);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn display_and_handled_finish_while_parent_is_busy_without_model_admission() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let active = controller.acquire_prompt().unwrap();
    let before = controller.projection().await.unwrap();
    let _display = add(
        &controller,
        "display",
        CommandOutcome::Display("transient-only".into()),
    );
    let _handled = add(&controller, "handled", CommandOutcome::Handled);
    for name in ["display", "handled"] {
        let (sender, mut output) = tokio::sync::mpsc::unbounded_channel();
        let request = controller
            .prepare_frontend_input(RunInput::new(format!("/{name}")))
            .unwrap();
        let result = tokio::time::timeout(Duration::from_secs(2), request.run(sender))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            result.outcome.unwrap().stop_reason,
            mimir_types::StopReason::EndTurn
        );
        if name == "display" {
            assert!(
                matches!(output.try_recv().unwrap(), super::super::SessionUpdate::Display(text) if text == "transient-only")
            );
        }
        assert!(
            output.try_recv().is_err(),
            "exactly one Display; no Handled output"
        );
        assert!(!active.cancellation_token().is_cancelled());
        assert!(controller.is_busy());
    }
    let after = controller.projection().await.unwrap();
    assert_eq!(
        format!("{:?}", before.model_messages),
        format!("{:?}", after.model_messages)
    );
    assert!(!format!("{after:?}").contains("transient-only"));
    drop(active);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn session_command_api_is_transient_busy_safe_and_returns_exact_submitted_id() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let active = controller.acquire_prompt().unwrap();
    let before = controller.projection().await.unwrap();
    let _display = add(
        &controller,
        "display",
        CommandOutcome::Display("transient".into()),
    );
    let _handled = add(&controller, "handled", CommandOutcome::Handled);
    let _submit = add(
        &controller,
        "submit",
        CommandOutcome::Submit {
            input: Box::new(RunInput::new("queued from a human command")),
            delivery: InputDelivery::FollowUp,
        },
    );
    let cancel = CancellationToken::new();
    assert!(
        matches!(controller.invoke_command("display", "", &cancel).await.unwrap(), api::CommandResult::Display(text) if text == "transient")
    );
    assert!(matches!(
        controller
            .invoke_command("handled", "", &cancel)
            .await
            .unwrap(),
        api::CommandResult::Handled
    ));
    assert!(matches!(
        controller.invoke_command("unknown", "", &cancel).await,
        Err(api::SessionError::NotFound(message)) if message.contains("unknown command")
    ));
    let after = controller.projection().await.unwrap();
    assert_eq!(
        format!("{:?}", before.model_messages),
        format!("{:?}", after.model_messages)
    );
    let api::CommandResult::Submitted(id) = controller
        .invoke_command("submit", "", &cancel)
        .await
        .unwrap()
    else {
        panic!("submit must return admission identity")
    };
    assert_eq!(controller.follow_ups.ids(), std::slice::from_ref(&id));
    cancel.cancel();
    assert_eq!(
        controller.follow_ups.ids(),
        std::slice::from_ref(&id),
        "response cancellation cannot revoke accepted work"
    );
    controller.cancel_request(&id).await.unwrap();
    assert!(!active.cancellation_token().is_cancelled());
    drop(active);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn session_command_api_rejects_unavailable_and_cancelled_invocations() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let active = controller.acquire_prompt().unwrap();
    let _idle = controller
        .commands
        .add(
            CommandOwner::guest("test.commands", "activation"),
            CommandDescriptor::new("idle", "idle only", CommandArgument::None, 0)
                .availability(crate::commands::CommandAvailability::IdleOnly),
            |_| async { panic!("busy callback must never execute") },
        )
        .unwrap();
    let cancel = CancellationToken::new();
    assert!(
        controller
            .invoke_command("idle", "", &cancel)
            .await
            .unwrap_err()
            .message()
            .contains("idle session")
    );
    drop(active);
    let _display = add(&controller, "display", CommandOutcome::Display("no".into()));
    cancel.cancel();
    assert!(
        controller
            .invoke_command("display", "", &cancel)
            .await
            .is_err()
    );
    assert!(controller.follow_ups.ids().is_empty());
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn session_command_api_accepts_qualified_names_and_refuses_a_shared_short_name() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let register = |plugin: &str, text: &str| {
        let text = text.to_string();
        controller
            .commands
            .add(
                CommandOwner::guest(plugin, "activation"),
                CommandDescriptor::new("permissions", "permissions", CommandArgument::None, 0)
                    .availability(crate::commands::CommandAvailability::Any),
                move |_| {
                    let text = text.clone();
                    async move { Ok(CommandOutcome::Display(text)) }
                },
            )
            .unwrap()
    };
    let _first = register("first.plugin", "first");
    let cancel = CancellationToken::new();
    for name in ["permissions", "first.plugin:permissions"] {
        assert!(matches!(
            controller.invoke_command(name, "", &cancel).await.unwrap(),
            api::CommandResult::Display(text) if text == "first"
        ));
    }
    let _second = register("second.plugin", "second");
    assert!(matches!(
        controller.invoke_command("second.plugin:permissions", "", &cancel).await.unwrap(),
        api::CommandResult::Display(text) if text == "second"
    ));
    let Err(api::SessionError::Invalid(message)) =
        controller.invoke_command("permissions", "", &cancel).await
    else {
        panic!("a short name two plugins share must not pick one")
    };
    assert_eq!(
        message,
        "Command /permissions is ambiguous. Use /first.plugin:permissions or /second.plugin:permissions."
    );
    assert!(matches!(
        controller
            .invoke_command("third.plugin:permissions", "", &cancel)
            .await,
        Err(api::SessionError::NotFound(_))
    ));
    controller.shutdown().await.unwrap();
}

impl SessionController {
    pub(crate) fn enable_test_image_input(&self) {
        self.supports_images
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn add_test_command(
        &self,
        name: &str,
        outcome: CommandOutcome,
    ) -> impl Sized + use<> {
        add(self, name, outcome)
    }
}

fn add(controller: &SessionController, name: &str, outcome: CommandOutcome) -> impl Sized + use<> {
    controller
        .commands
        .add(
            CommandOwner::guest("test.commands", "activation"),
            CommandDescriptor::new(name, name, CommandArgument::None, 0)
                .availability(crate::commands::CommandAvailability::Any),
            move |_| {
                let outcome = outcome.clone();
                async move { Ok(outcome) }
            },
        )
        .unwrap()
}

#[tokio::test]
async fn explicit_submission_waits_for_exact_queued_completion_in_every_frontend() {
    for frontend in [
        crate::runtime::SessionFrontend::Tui,
        crate::runtime::SessionFrontend::Headless,
    ] {
        let (_temp, controller) = controller(frontend);
        let active = controller.acquire_prompt().unwrap();
        let active_cancel = active.cancellation_token();
        let _registration = add(
            &controller,
            "submit",
            CommandOutcome::Submit {
                input: Box::new(RunInput::new("explicit queued input")),
                delivery: InputDelivery::FollowUp,
            },
        );
        let request = controller
            .prepare_frontend_input(RunInput::new("/submit"))
            .unwrap();
        let (sender, mut output) = tokio::sync::mpsc::unbounded_channel();
        let run = tokio::spawn(request.run(sender));
        let queued_id = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(id) = controller.follow_ups.ids().first() {
                    break id.clone();
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(
            !run.is_finished(),
            "acceptance is not completion: {frontend:?}"
        );
        assert!(!active_cancel.is_cancelled());
        let other = controller
            .submit(RunInput::new("other queued input"), InputDelivery::FollowUp)
            .await
            .unwrap();
        controller.cancel_request(&other.id).await.unwrap();
        assert!(
            !run.is_finished(),
            "another request cannot complete the command: {frontend:?}"
        );
        controller.cancel_request(&queued_id).await.unwrap();
        let completed = tokio::time::timeout(Duration::from_secs(2), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(completed.id, queued_id);
        assert_eq!(
            completed.outcome.unwrap().stop_reason,
            mimir_types::StopReason::Cancelled
        );
        assert!(!active_cancel.is_cancelled());
        assert!(
            output.try_recv().is_err(),
            "queued control must not fabricate model output"
        );
        drop(active);
        controller.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn handled_and_start_delivery_do_not_take_or_replace_parent_lease() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let active = controller.acquire_prompt().unwrap();
    let active_cancel = active.cancellation_token();
    let _handled = add(&controller, "handled", CommandOutcome::Handled);
    let _start = add(
        &controller,
        "start",
        CommandOutcome::Submit {
            input: Box::new(RunInput::new("must not replace parent")),
            delivery: InputDelivery::Start,
        },
    );
    let (sender, mut output) = tokio::sync::mpsc::unbounded_channel();
    let handled = controller
        .prepare_frontend_input(RunInput::new("/handled"))
        .unwrap()
        .run(sender)
        .await
        .unwrap();
    assert_eq!(
        handled.outcome.unwrap().stop_reason,
        mimir_types::StopReason::EndTurn
    );
    assert!(output.try_recv().is_err());
    let (sender, _) = tokio::sync::mpsc::unbounded_channel();
    let result = controller
        .prepare_frontend_input(RunInput::new("/start"))
        .unwrap()
        .run(sender)
        .await;
    assert!(
        matches!(result, Err(super::super::PromptError::InvalidInput(error)) if error.contains("already active"))
    );
    assert!(!active_cancel.is_cancelled());
    assert!(controller.follow_ups.ids().is_empty());
    drop(active);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn retirement_cancels_stalled_command_without_retargeting_successor() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let entered = Arc::new(tokio::sync::Notify::new());
    let _registration = controller
        .commands
        .add(
            CommandOwner::guest("test.commands", "activation"),
            CommandDescriptor::new("stalled", "stalled", CommandArgument::None, 0),
            {
                let entered = entered.clone();
                move |_| {
                    let entered = entered.clone();
                    async move {
                        entered.notify_one();
                        std::future::pending::<Result<CommandOutcome, String>>().await
                    }
                }
            },
        )
        .unwrap();
    let request = controller
        .prepare_frontend_input(RunInput::new("/stalled"))
        .unwrap();
    let (sender, mut output) = tokio::sync::mpsc::unbounded_channel();
    let run = tokio::spawn(request.run(sender));
    entered.notified().await;
    assert!(!controller.is_busy());
    controller.retire();
    let completed = tokio::time::timeout(Duration::from_secs(2), run)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(
        completed.outcome.unwrap().stop_reason,
        mimir_types::StopReason::Cancelled
    );
    assert!(output.try_recv().is_err());
    controller.shutdown().await.unwrap();
}

#[test]
fn native_session_commands_share_one_lowering_contract() {
    let plan = lower_session_command(
        crate::commands::SessionCommand::Plan {
            task: Some("tighten tests".into()),
        },
        RunInput::new("/plan tighten tests"),
    );
    let SessionCommandAction::Start { mode, input } = plan else {
        panic!("plan task should start a request");
    };
    assert_eq!(mode, mimir_agent::SessionMode::Plan);
    assert_eq!(input.visible_text(), "tighten tests");

    let goal = lower_session_command(
        crate::commands::SessionCommand::Goal(crate::commands::GoalCommand::Start {
            objective: "finish safely".into(),
            done_when: Vec::new(),
            max_rounds: None,
        }),
        RunInput::new("/goal finish safely"),
    );
    let SessionCommandAction::Goal {
        input: Some(input), ..
    } = goal
    else {
        panic!("goal start should retain lowered input");
    };
    assert_eq!(input.visible_text(), "finish safely");

    let init = lower_session_command(
        crate::commands::SessionCommand::Init {
            focus: Some("api docs".into()),
        },
        RunInput::new("/init api docs"),
    );
    let SessionCommandAction::Start { mode, input } = init else {
        panic!("init should start a request");
    };
    assert_eq!(mode, mimir_agent::SessionMode::Build);
    assert_eq!(input.task_intent(), &mimir_agent::TaskIntent::Task);
    assert!(input.visible_text().ends_with("## User Focus\napi docs"));
}
