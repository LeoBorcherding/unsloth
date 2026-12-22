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
