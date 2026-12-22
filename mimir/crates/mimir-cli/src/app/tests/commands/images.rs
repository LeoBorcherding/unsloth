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
