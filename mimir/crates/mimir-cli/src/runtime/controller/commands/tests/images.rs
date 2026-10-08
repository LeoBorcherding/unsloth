use super::*;
use base64::Engine as _;
use mimir_types::{ImageDetail, ImageSource};
use std::sync::atomic::{AtomicBool, Ordering};

struct ImageProvider(mimir_test_support::CapturingProvider);

#[async_trait::async_trait]
impl mimir_provider::Provider for ImageProvider {
    fn name(&self) -> &'static str {
        "capture-images"
    }

    fn context_window(&self, _: &str) -> u64 {
        128_000
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities {
            streaming: true,
            vision: true,
            ..Default::default()
        }
    }

    async fn complete(
        &self,
        request: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        self.0.complete(request).await
    }
}

#[tokio::test]
async fn frontend_slash_image_submission_reaches_model_provider() {
    let (temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    let provider = mimir_test_support::CapturingProvider::new([mimir_types::StopReason::EndTurn]);
    let agent = mimir_agent::Agent::builder()
        .provider(ImageProvider(provider.clone()))
        .session_id(&controller.session_id)
        .shared_memory(Arc::new(controller.memory.clone()))
        .working_dir(temp.path())
        .build()
        .unwrap();
    controller.attach_test_agent(Arc::new(agent));
    controller.enable_test_image_input();
    let path = temp.path().join("image.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]))
        .save(&path)
        .unwrap();
    let source = ImageSource::local_path(path.to_str().unwrap(), Some(ImageDetail::High));
    let _registration = controller
        .commands
        .add(
            CommandOwner::guest("test.images", "activation"),
            CommandDescriptor::new("workflow", "workflow", CommandArgument::optional("task"), 0),
            |tail| async move {
                Ok(CommandOutcome::Submit {
                    input: Box::new(RunInput::new(format!("expanded {tail}"))),
                    delivery: InputDelivery::Start,
                })
            },
        )
        .unwrap();
    let request = controller
        .prepare_frontend_input(
            RunInput::new("/workflow inspect [Image #1]")
                .with_image(RunImage::new("[Image #1]", source.clone())),
        )
        .unwrap();
    let (sender, _) = tokio::sync::mpsc::unbounded_channel();
    let completed = tokio::time::timeout(Duration::from_secs(2), request.run(sender))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        completed.outcome.unwrap().stop_reason,
        mimir_types::StopReason::EndTurn
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 1);
    let images = requests[0]
        .messages
        .iter()
        .flat_map(mimir_types::Message::content_blocks)
        .filter_map(|block| {
            if let mimir_types::ContentBlock::Image { source } = block {
                Some(source)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let expected_source = ImageSource::base64(
        "image/png",
        base64::engine::general_purpose::STANDARD.encode(std::fs::read(path).unwrap()),
        Some(ImageDetail::High),
    );
    assert_eq!(images, [expected_source]);
    assert!(
        requests[0]
            .messages
            .iter()
            .any(|message| message.display_text().contains("expanded inspect"))
    );
    controller.shutdown().await.unwrap();
}

fn image(label: &str) -> RunImage {
    RunImage::new(
        label,
        ImageSource::local_path("/owned/image.png", Some(ImageDetail::High)),
    )
}

#[tokio::test]
async fn frontend_slash_submission_retains_images_alongside_plugin_images() {
    let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
    controller.supports_images.store(true, Ordering::Release);
    let active = controller.acquire_prompt().unwrap();
    let frontend_image = image("[Image #1]");
    let plugin_image = RunImage::new(
        "[Plugin image]",
        ImageSource::base64("image/png", "YWJj", None),
    );
    let returned_image = plugin_image.clone();
    let _registration = controller
        .commands
        .add(
            CommandOwner::guest("test.images", "activation"),
            CommandDescriptor::new("workflow", "workflow", CommandArgument::optional("task"), 0)
                .availability(crate::commands::CommandAvailability::Any),
            move |tail| {
                let plugin_image = returned_image.clone();
                async move {
                    Ok(CommandOutcome::Submit {
                        input: Box::new(
                            RunInput::new(format!("expanded {tail}")).with_image(plugin_image),
                        ),
                        delivery: InputDelivery::FollowUp,
                    })
                }
            },
        )
        .unwrap();
    let window = mimir_agent::ExecutionWindow::new(
        Duration::from_mins(1),
        mimir_types::ExecutionBudgetSource::ConfiguredRoot,
    );
    let request = controller
        .prepare_frontend_input(
            RunInput::new("/workflow inspect [Image #1]")
                .with_image(frontend_image.clone())
                .with_execution_window(window.clone()),
        )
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
    let input = queued.input().clone();
    controller
        .cancel_request(queued.command_id())
        .await
        .unwrap();
    run.await.unwrap().unwrap();
    drop(active);
    controller.shutdown().await.unwrap();
    assert_eq!(input.visible_text(), "expanded inspect [Image #1]");
    assert_eq!(input.images(), [plugin_image, frontend_image]);
    assert_eq!(input.execution_window(), Some(&window));
}

#[tokio::test]
async fn slash_images_reject_unsupported_models_and_no_argument_commands_before_effects() {
    for (argument, supports_images, expected) in [
        (
            CommandArgument::optional("task"),
            false,
            "does not accept image",
        ),
        (CommandArgument::None, true, "takes no arguments"),
    ] {
        let (_temp, controller) = controller(crate::runtime::SessionFrontend::Headless);
        controller
            .supports_images
            .store(supports_images, Ordering::Release);
        let called = Arc::new(AtomicBool::new(false));
        let callback_called = called.clone();
        let _registration = controller
            .commands
            .add(
                CommandOwner::guest("test.images", "activation"),
                CommandDescriptor::new("workflow", "workflow", argument, 0),
                move |_| {
                    callback_called.store(true, Ordering::SeqCst);
                    async { Ok(CommandOutcome::Handled) }
                },
            )
            .unwrap();
        let request = controller
            .prepare_frontend_input(RunInput::new("/workflow").with_image(image("[Image #1]")))
            .unwrap();
        let (sender, _) = tokio::sync::mpsc::unbounded_channel();
        let result = request.run(sender).await;
        assert!(
            matches!(result, Err(super::super::super::PromptError::InvalidInput(error)) if error.contains(expected)),
            "images must be rejected before plugin effects"
        );
        assert!(!called.load(Ordering::SeqCst));
        assert!(controller.follow_ups.ids().is_empty());
        controller.shutdown().await.unwrap();
    }
}
