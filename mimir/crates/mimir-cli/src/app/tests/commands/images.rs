use super::*;
use crate::state::SubmittedPrompt;

fn image_draft(app: &mut App) -> SubmittedPrompt {
    app.state.insert_str("/workflow inspect ");
    app.state.insert_image(ImageSource::local_path(
        "/owned/sample.png",
        Some(mimir_types::ImageDetail::High),
    ));
    let prompt = app.state.prepare_input_submission().unwrap();
    app.state.commit_input_submission(&prompt);
    prompt
}

fn workflow(
    registry: &HumanCommandRegistry,
    result: Result<CommandOutcome, String>,
) -> impl Sized + use<> {
    registry
        .add(
            CommandOwner::guest("test.images", "activation"),
            CommandDescriptor::new("workflow", "workflow", CommandArgument::optional("task"), 0),
            move |_| {
                let result = result.clone();
                async move { result }
            },
        )
        .unwrap()
}

#[tokio::test]
async fn non_submitting_image_commands_restore_original_or_recoverable_draft() {
    for result in [
        Ok(CommandOutcome::Display("help".into())),
        Ok(CommandOutcome::Handled),
        Err("failure".into()),
    ] {
        for newer in [false, true] {
            let mut app = App::new_with_events(EventHandler::new_for_test());
            app.controller().enable_test_image_input();
            let registry = HumanCommandRegistry::new();
            let _registration = workflow(&registry, result.clone());
            let prompt = image_draft(&mut app);
            let expected = prompt.clone().into_agent_input();
            app.execute_accepted_command(
                registry.snapshot().accept(prompt.text()).unwrap().unwrap(),
                Some(prompt),
            )
            .await;
            if newer {
                app.state.insert_str("newer draft ");
                app.state.insert_image(test_image_source("newer-image"));
            }
            finish_one_command(&mut app).await;
            assert!(app.pending_human_commands.is_empty());
            if newer {
                assert_eq!(app.state.prompt.text(), "newer draft [Image #1]");
                assert_eq!(app.state.prompt.image_count(), 1);
                assert!(
                    app.state
                        .transcript
                        .turns
                        .iter()
                        .any(|turn| turn.text_content().contains("press Up to recover"))
                );
                app.state.clear_input();
                app.state.history_previous();
            }
            let recovered = app
                .state
                .prepare_input_submission()
                .unwrap()
                .into_agent_input();
            assert_eq!(recovered.visible_text(), expected.visible_text());
            assert_eq!(recovered.images(), expected.images());
        }
    }
}

#[tokio::test]
async fn cancelled_image_command_retains_draft_until_command_settles() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.controller().enable_test_image_input();
    let registry = HumanCommandRegistry::new();
    let entered = Arc::new(tokio::sync::Notify::new());
    let called = entered.clone();
    let _registration = registry
        .add(
            CommandOwner::guest("test.images", "activation"),
            CommandDescriptor::new("workflow", "workflow", CommandArgument::optional("task"), 0),
            move |_| {
                called.notify_one();
                async { std::future::pending::<Result<CommandOutcome, String>>().await }
            },
        )
        .unwrap();
    let prompt = image_draft(&mut app);
    let expected = prompt.clone().into_agent_input();
    app.execute_accepted_command(
        registry.snapshot().accept(prompt.text()).unwrap().unwrap(),
        Some(prompt),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), entered.notified())
        .await
        .unwrap();
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    assert_eq!(
        app.pending_human_commands.len(),
        1,
        "cancellation is not settlement"
    );
    finish_one_command(&mut app).await;
    assert!(app.pending_human_commands.is_empty());
    let recovered = app
        .state
        .prepare_input_submission()
        .unwrap()
        .into_agent_input();
    assert_eq!(recovered.images(), expected.images());
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.text_content().contains("command cancelled"))
    );
}

#[tokio::test]
async fn image_command_admission_restores_only_rejected_payload() {
    use crate::runtime::controller::InputDelivery;
    for delivery in [InputDelivery::Start, InputDelivery::FollowUp] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.controller().enable_test_image_input();
        let registry = HumanCommandRegistry::new();
        let _registration = registry
            .add(
                CommandOwner::guest("test.images", "activation"),
                CommandDescriptor::new(
                    "workflow",
                    "workflow",
                    CommandArgument::optional("task"),
                    0,
                )
                .availability(crate::commands::CommandAvailability::Any),
                move |tail| async move {
                    Ok(CommandOutcome::Submit {
                        input: Box::new(mimir_agent::RunInput::new(format!("expanded {tail}"))),
                        delivery,
                    })
                },
            )
            .unwrap();
        let prompt = image_draft(&mut app);
        let expected = prompt.clone().into_agent_input();
        let active = app.controller().acquire_prompt().unwrap();
        app.execute_accepted_command(
            registry.snapshot().accept(prompt.text()).unwrap().unwrap(),
            Some(prompt),
        )
        .await;
        app.state.insert_str("newer draft");
        finish_one_command(&mut app).await;
        assert_eq!(app.state.prompt.text(), "newer draft");
        assert_eq!(app.state.prompt.image_count(), 0);
        assert!(app.pending_human_commands.is_empty());
        if delivery == InputDelivery::FollowUp {
            assert!(app.controller().has_queued_inputs());
            assert_eq!(app.state.prompt.history(), ["/workflow inspect [Image #1]"]);
            assert_eq!(app.state.prompt.text(), "newer draft");
            assert_eq!(app.controller().cancel_queued_inputs().len(), 1);
        } else {
            app.state.clear_input();
            app.state.history_previous();
            assert_eq!(
                app.state
                    .prepare_input_submission()
                    .unwrap()
                    .into_agent_input()
                    .images(),
                expected.images()
            );
            assert!(!app.controller().has_queued_inputs());
        }
        drop(active);
    }
}

#[tokio::test]
async fn late_image_command_cannot_mutate_replacement_composer_or_history() {
    for newer in [false, true] {
        let mut app = App::new_with_events(EventHandler::new_for_test());
        app.controller().enable_test_image_input();
        let registry = HumanCommandRegistry::new();
        let _registration = workflow(&registry, Err("old command failed".into()));
        let prompt = image_draft(&mut app);
        let expected = prompt.clone().into_agent_input();
        app.execute_accepted_command(
            registry.snapshot().accept(prompt.text()).unwrap().unwrap(),
            Some(prompt),
        )
        .await;
        let mut replacement = App::new_with_events(EventHandler::new_for_test());
        std::mem::swap(&mut app.attachment, &mut replacement.attachment);
        if newer {
            app.state.insert_str("new session draft");
        }
        let text = app.state.prompt.text();
        let history = app
            .state
            .prompt
            .history()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let turns = app.state.transcript.turns.len();
        finish_one_command(&mut app).await;
        assert_eq!(app.state.prompt.text(), text);
        assert_eq!(app.state.prompt.image_count(), 0);
        assert_eq!(app.state.prompt.history(), history);
        assert_eq!(app.state.transcript.turns.len(), turns);
        assert!(app.pending_human_commands.is_empty());
        app.state.clear_input();
        app.state.history_previous();
        let recovered = app
            .state
            .prepare_input_submission()
            .unwrap()
            .into_agent_input();
        assert_eq!(recovered.visible_text(), expected.visible_text());
        assert_eq!(recovered.images(), expected.images());
    }
}

#[tokio::test]
async fn busy_image_command_restores_payload_without_plugin_effects() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.controller().enable_test_image_input();
    let registry = HumanCommandRegistry::new();
    let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = called.clone();
    let _registration = registry
        .add(
            CommandOwner::guest("test.images", "activation"),
            CommandDescriptor::new("workflow", "workflow", CommandArgument::optional("task"), 0),
            move |_| {
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                async { Ok(CommandOutcome::Handled) }
            },
        )
        .unwrap();
    let prompt = image_draft(&mut app);
    let active = app.controller().acquire_prompt().unwrap();
    app.execute_accepted_command(
        registry.snapshot().accept(prompt.text()).unwrap().unwrap(),
        Some(prompt),
    )
    .await;
    assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
    assert_eq!(app.state.prompt.text(), "/workflow inspect [Image #1]");
    assert_eq!(app.state.prompt.image_count(), 1);
    assert!(app.pending_human_commands.is_empty());
    drop(active);
}
