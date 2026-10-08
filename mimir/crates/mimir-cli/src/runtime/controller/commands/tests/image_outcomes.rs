use super::*;
use mimir_types::ImageSource;

#[tokio::test]
async fn combined_images_reject_label_conflicts_and_total_limit_before_admission() {
    for (returned, original, expected) in [
        (vec!["[Image #1]"], vec!["[Image #1]"], "conflicting labels"),
        (
            vec!["[Plugin image]"],
            vec!["[Image #1]", "[Image #2]", "[Image #3]", "[Image #4]"],
            "at most 4 images",
        ),
    ] {
        let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
        controller.enable_test_image_input();
        let original = original
            .into_iter()
            .map(|label| RunImage::new(label, ImageSource::base64("image/png", "YWJj", None)))
            .collect::<Vec<_>>();
        let returned = returned
            .into_iter()
            .map(|label| RunImage::new(label, ImageSource::base64("image/png", "ZGVm", None)))
            .collect::<Vec<_>>();
        let _registration = controller
            .commands
            .add(
                CommandOwner::guest("test.images", "activation"),
                CommandDescriptor::new(
                    "workflow",
                    "workflow",
                    CommandArgument::optional("task"),
                    0,
                ),
                move |_| {
                    let images = returned.clone();
                    async move {
                        Ok(CommandOutcome::Submit {
                            input: Box::new(RunInput::new("work").with_images(images)),
                            delivery: InputDelivery::Start,
                        })
                    }
                },
            )
            .unwrap();
        let accepted = controller
            .command_snapshot()
            .unwrap()
            .accept("/workflow inspect")
            .unwrap()
            .unwrap();
        let result = controller
            .execute_human_command(accepted, &controller.command_token(), &original, None)
            .await;
        assert!(matches!(result, Err(error) if error.contains(expected)));
        assert!(!controller.is_busy());
        assert!(controller.follow_ups.ids().is_empty());
        controller.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn frontend_non_submitting_image_outcomes_report_unused_payload() {
    for outcome in [
        Ok(CommandOutcome::Display("help".into())),
        Ok(CommandOutcome::Handled),
        Err("callback failed".into()),
    ] {
        let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
        controller.enable_test_image_input();
        let expected_error = outcome.as_ref().err().cloned();
        let _registration = controller
            .commands
            .add(
                CommandOwner::guest("test.images", "activation"),
                CommandDescriptor::new(
                    "workflow",
                    "workflow",
                    CommandArgument::optional("task"),
                    0,
                ),
                move |_| {
                    let outcome = outcome.clone();
                    async move { outcome }
                },
            )
            .unwrap();
        let request = controller
            .prepare_frontend_input(RunInput::new("/workflow inspect [Image #1]").with_image(
                RunImage::new("[Image #1]", ImageSource::base64("image/png", "YWJj", None)),
            ))
            .unwrap();
        let (sender, mut output) = tokio::sync::mpsc::unbounded_channel();
        let result = request.run(sender).await;
        if let Some(expected) = expected_error {
            assert!(
                matches!(result, Err(super::super::super::PromptError::InvalidInput(error)) if error == expected)
            );
        } else {
            assert_eq!(
                result.unwrap().outcome.unwrap().stop_reason,
                mimir_types::StopReason::EndTurn
            );
        }
        assert!(
            matches!(output.try_recv().unwrap(), super::super::super::SessionUpdate::Display(text)
            if text == "The command did not submit the attached images. Retry with the original input to send them.")
        );
        assert!(!controller.is_busy());
        controller.shutdown().await.unwrap();
    }
}

#[test]
fn init_command_lowering_retains_frontend_images() {
    let image = RunImage::new(
        "[Image #1]",
        ImageSource::local_path("/owned/image.png", Some(mimir_types::ImageDetail::Low)),
    );
    let action = lower_session_command(
        crate::commands::SessionCommand::Init {
            focus: Some("inspect [Image #1]".into()),
        },
        RunInput::new("/init inspect [Image #1]").with_image(image.clone()),
    );
    let SessionCommandAction::Start { input, .. } = action else {
        panic!("init must submit");
    };
    assert_eq!(input.images(), [image]);
    assert!(
        input
            .visible_text()
            .ends_with("## User Focus\ninspect [Image #1]")
    );
}
