use super::*;
use crate::{HostFrame, InputKey, InputModifiers, InputOutcome, TuiBrokerService, TuiInput};

struct TuiAttachment(TuiBrokerService);
#[async_trait]
impl Component for TuiAttachment {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new().provide(crate::TUI_BROKER_SERVICE)
    }
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        scope
            .provide(crate::TUI_BROKER_SERVICE, self.0.clone())
            .await?;
        Ok(())
    }
}

fn key(character: char) -> TuiInput {
    TuiInput::Key {
        key: InputKey::Character(character),
        modifiers: InputModifiers::default(),
    }
}

#[tokio::test]
async fn typed_tui_callback_uses_activation_instance_and_exact_surface_generations() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "com.example.tui-input",
        &mimir_test_support::guest("tui_input"),
    );
    let guest = runtime.compile(&package).unwrap().instantiate().unwrap();
    let broker = TuiBrokerService::new();
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Tui,
            "fixture",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(TuiAttachment(broker.clone())))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    broker.prepare(80, 24, 0, HostFrame::default());
    assert_eq!(runtime.live_instance_count(), 1);
    let old = broker.snapshot()[0].1;
    let snapshot = broker.snapshot();
    let blocks = &snapshot[0].2.scenes.as_ref().unwrap().wide.blocks;
    assert!(matches!(
        &blocks[1],
        crate::SceneBlock::Table(table)
            if table.rows[0].callback.is_some()
                && table.rows[0].cells[0][0].link.as_deref() == Some("https://example.com/second")
                && table.rows[0].cells[0][0].decoration.underline
    ));
    assert!(matches!(
        &blocks[2],
        crate::SceneBlock::Markdown(source) if source == "**Guest Markdown** and `code`"
    ));
    assert_eq!(
        broker.route_input(key('a')).await.unwrap(),
        InputOutcome::Consumed
    );
    let current = broker.snapshot()[0].1;
    assert_ne!(old, current);
    assert!(format!("{:?}", broker.snapshot()[0].2).contains("calls:1 fired:first"));
    // The host moves focus to the second handler; the guest tells which of
    // its handlers fired by the borrowed handle's identity.
    assert_eq!(
        broker
            .route_input(TuiInput::Key {
                key: InputKey::Tab,
                modifiers: InputModifiers::default(),
            })
            .await
            .unwrap(),
        InputOutcome::Consumed
    );
    assert_eq!(
        broker.route_input(key('a')).await.unwrap(),
        InputOutcome::Consumed
    );
    assert!(format!("{:?}", broker.snapshot()[0].2).contains("calls:2 fired:second"));
    assert_eq!(runtime.live_instance_count(), 1);
    assert!(broker.route_input(key('f')).await.is_err());
    assert!(
        mount.failure().await.is_none(),
        "declared callback errors do not poison the actor"
    );
    assert_eq!(
        broker.route_input(key('p')).await.unwrap(),
        InputOutcome::Consumed,
        "modal Pass cannot leak to composer"
    );
    assert_eq!(
        broker.route_input(key('d')).await.unwrap(),
        InputOutcome::Consumed
    );
    assert!(broker.snapshot().is_empty());
    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}

#[tokio::test]
async fn tui_callback_trap_and_cancelled_spin_fail_stop_without_replay() {
    for character in ['t', 's'] {
        let temp = tempfile::tempdir().unwrap();
        let runtime = PluginRuntime::new(None).unwrap();
        let package = package(
            temp.path(),
            "com.example.tui-failure",
            &mimir_test_support::guest("tui_input"),
        );
        let guest = runtime.compile(&package).unwrap().instantiate().unwrap();
        let broker = TuiBrokerService::new();
        let context = Context::new();
        context
            .mount(Arc::new(crate::FoundationHost::new(
                temp.path().join("storage"),
                Frontend::Tui,
                "fixture",
                temp.path(),
                mimir_tools::prompt_context::PromptContextRegistry::new(),
            )))
            .await
            .unwrap();
        context
            .mount(Arc::new(TuiAttachment(broker.clone())))
            .await
            .unwrap();
        let guest = Arc::new(guest);
        let mount = context.mount(guest.clone()).await.unwrap();
        let mounted = Arc::new(mount);
        guest.bind_mount(&mounted);
        broker.prepare(80, 24, 0, HostFrame::default());
        if character == 's' {
            assert!(
                tokio::time::timeout(
                    std::time::Duration::from_millis(100),
                    broker.route_input(key(character)),
                )
                .await
                .is_err()
            );
            mounted
                .carrier_failed("TUI callback cancelled while spinning")
                .await;
        } else {
            assert!(broker.route_input(key(character)).await.is_err());
        }
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while mounted.failure().await.is_none() || !broker.snapshot().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        context.shutdown().await;
        assert_eq!(runtime.live_instance_count(), 0);
    }
}

#[tokio::test]
async fn shipped_composer_guest_activates_and_serves_shortcut_and_completion() {
    let temp = tempfile::tempdir().unwrap();
    let runtime = PluginRuntime::new(None).unwrap();
    let package = package(
        temp.path(),
        "example.composer",
        &mimir_test_support::guest("composer"),
    );
    let guest = runtime.compile(&package).unwrap().instantiate().unwrap();
    let broker = TuiBrokerService::new();
    broker.sync_composer(
        crate::ComposerDraft {
            session_id: "fixture".into(),
            text: "Discuss #".into(),
            cursor: 9,
            revision: 0,
        },
        Vec::new(),
    );
    let generations = Arc::new(AtomicUsize::new(0));
    let next_generation = Arc::clone(&generations);
    let commands = HumanCommandsService::new(move |_, _, _, _, _, _, _, _| {
        let generation = next_generation.fetch_add(1, Ordering::SeqCst) as u64 + 1;
        Ok(HumanCommandRegistration::new(generation, || async {
            Ok(())
        }))
    });
    let context = Context::new();
    context
        .mount(Arc::new(crate::FoundationHost::new(
            temp.path().join("storage"),
            Frontend::Tui,
            "fixture",
            temp.path(),
            mimir_tools::prompt_context::PromptContextRegistry::new(),
        )))
        .await
        .unwrap();
    context
        .mount(Arc::new(HumanCommandsAttachment(commands)))
        .await
        .unwrap();
    context
        .mount(Arc::new(TuiAttachment(broker.clone())))
        .await
        .unwrap();
    let mount = context.mount(Arc::new(guest)).await.unwrap();
    assert!(
        mount.failure().await.is_none(),
        "{:?}",
        mount.failure().await
    );
    assert_eq!(
        broker.shortcut_command(&TuiInput::Key {
            key: InputKey::Character('g'),
            modifiers: InputModifiers {
                control: true,
                ..InputModifiers::default()
            },
        }),
        Some("example.composer:draft-issue".into())
    );
    let draft = broker.composer_draft().unwrap();
    assert!(broker.composer_completion_available(&draft));
    let candidates = broker.complete_composer(draft).await.unwrap().unwrap();
    assert_eq!(candidates.len(), 3);
    assert_eq!(candidates[0].replacement, "#42");
    context.shutdown().await;
    assert_eq!(runtime.live_instance_count(), 0);
}
