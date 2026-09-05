use super::*;
use crate::tui::{
    HostFrame, PanelRole, PreparedScene, ResponsiveScenes, SceneBounds, SceneLine, SceneSpan,
    SurfaceContribution, SurfaceRefresh,
};
use mimir_runtime::{ActivationScope, Component, ComponentResult, ComponentSpec, Context, UseGate};
use std::sync::Mutex;

struct CaptureGate(Arc<Mutex<Option<UseGate>>>);
#[async_trait]
impl Component for CaptureGate {
    fn spec(&self) -> ComponentSpec {
        ComponentSpec::new()
    }
    async fn activate(&self, scope: ActivationScope) -> ComponentResult {
        *self.0.lock().unwrap() = Some(scope.use_gate().await?);
        Ok(())
    }
}

#[derive(Default)]
struct Handler {
    events: Mutex<Vec<(ContributionGeneration, InputHandlerId, TuiInput)>>,
    outcome: Mutex<Option<Result<InputDisposition, String>>>,
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
    block: std::sync::atomic::AtomicBool,
}
#[async_trait]
impl TuiInputHandler for Handler {
    async fn input(
        &self,
        generation: ContributionGeneration,
        handler: InputHandlerId,
        input: TuiInput,
    ) -> Result<InputDisposition, String> {
        self.events
            .lock()
            .unwrap()
            .push((generation, handler, input));
        self.entered.notify_one();
        if self.block.load(Ordering::Acquire) {
            self.release.notified().await;
        }
        self.outcome
            .lock()
            .unwrap()
            .clone()
            .unwrap_or(Ok(InputDisposition::Consumed))
    }
}

async fn source(
    broker: &TuiBrokerService,
    owner: &TuiOwner,
) -> (Context, mimir_runtime::MountHandle, Arc<Handler>) {
    let captured = Arc::new(Mutex::new(None));
    let context = Context::new();
    let mount = context
        .mount(Arc::new(CaptureGate(captured.clone())))
        .await
        .unwrap();
    let handler = Arc::new(Handler::default());
    broker
        .bind_input_source(
            owner.clone(),
            captured.lock().unwrap().take().unwrap(),
            handler.clone(),
        )
        .unwrap();
    (context, mount, handler)
}

fn contribution(id: &str, kind: SurfaceKind) -> SurfaceContribution {
    SurfaceContribution {
        stable_id: id.into(),
        author_order: 0,
        kind,
        scenes: ResponsiveScenes {
            wide: SceneSnapshot {
                bounds: SceneBounds {
                    min_width: 1,
                    preferred_width: 16,
                    min_height: 3,
                    max_height: 3,
                },
                callbacks: (1..=3)
                    .map(|id| SceneCallback {
                        handler: InputHandlerId(id),
                        enabled: true,
                        focusable: true,
                    })
                    .collect(),
                blocks: (1..=3)
                    .map(|id| {
                        SceneBlock::Line(SceneLine {
                            spans: vec![SceneSpan::plain(format!("item {id}"))],
                            callback: Some(InputHandlerId(id)),
                        })
                    })
                    .collect(),
            },
            narrow: None,
            tiny: None,
        },
    }
}

fn add(
    broker: &TuiBrokerService,
    owner: &TuiOwner,
    contribution: SurfaceContribution,
) -> ContributionGeneration {
    broker
        .commit(
            owner.clone(),
            vec![contribution],
            Arc::new(std::sync::atomic::AtomicBool::new(true)),
        )
        .unwrap()
        .remove(0)
        .generation()
}
fn prepare(broker: &TuiBrokerService) -> PreparedScene {
    broker.prepare(100, 30, 0, HostFrame::default())
}
fn key(key: InputKey) -> TuiInput {
    TuiInput::Key {
        key,
        modifiers: InputModifiers::default(),
    }
}
fn target(owner: &TuiOwner, generation: ContributionGeneration, handler: u32) -> FocusTarget {
    FocusTarget::Surface {
        owner: owner.clone(),
        generation,
        handler: Some(InputHandlerId(handler)),
    }
}

#[tokio::test]
async fn remembered_view_focus_and_eligibility_use_current_prepared_scene() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("a", "1");
    let (_context, _mount, _handler) = source(&broker, &owner).await;
    let a = add(
        &broker,
        &owner,
        contribution("a", SurfaceKind::View { title: "A".into() }),
    );
    let mut scene = contribution("b", SurfaceKind::View { title: "B".into() });
    scene.scenes.wide.callbacks[0].enabled = false;
    scene.scenes.wide.callbacks[1].focusable = false;
    let b = add(&broker, &owner, scene);
    broker.select_view(Some(a)).unwrap();
    prepare(&broker);
    broker.focus(&owner, a, InputHandlerId(2)).unwrap();
    broker.select_view(Some(b)).unwrap();
    assert_eq!(broker.focus_target(), Some(target(&owner, b, 3)));
    assert!(broker.focus(&owner, b, InputHandlerId(1)).is_err());
    broker.select_view(Some(a)).unwrap();
    assert_eq!(broker.focus_target(), Some(target(&owner, a, 2)));
    broker.withdraw_surface(&owner, a).unwrap();
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::Composer))
    );
    assert!(broker.focus(&owner, a, InputHandlerId(2)).is_err());
}

#[tokio::test]
async fn modal_scope_pointer_addressing_reserved_keys_and_exactly_once_dismissal() {
    let broker = TuiBrokerService::new();
    let a = TuiOwner::guest("a", "1");
    let b = TuiOwner::guest("b", "1");
    let (_ca, _ma, ha) = source(&broker, &a).await;
    let (_cb, _mb, hb) = source(&broker, &b).await;
    let lower = add(
        &broker,
        &a,
        contribution("lower", SurfaceKind::Overlay { modal: false }),
    );
    let upper = add(
        &broker,
        &b,
        contribution("upper", SurfaceKind::Overlay { modal: true }),
    );
    let scene = prepare(&broker);
    assert_eq!(broker.focus_target(), Some(target(&b, upper, 1)));
    assert!(broker.focus(&a, lower, InputHandlerId(1)).is_err());
    let area = scene
        .surfaces
        .iter()
        .find(|surface| surface.generation == upper)
        .unwrap()
        .content_area();
    let pointer = TuiInput::Pointer {
        x: area.x,
        y: area.y + 1,
        action: PointerAction::Down,
        button: 1,
        modifiers: InputModifiers::default(),
    };
    assert_eq!(
        broker.route_input(pointer).await.unwrap(),
        InputOutcome::Consumed
    );
    assert_eq!(broker.focus_target(), Some(target(&b, upper, 2)));
    assert_eq!(hb.events.lock().unwrap().len(), 1);
    assert_eq!(ha.events.lock().unwrap().len(), 0);
    let reserved = TuiInput::Key {
        key: InputKey::Character('c'),
        modifiers: InputModifiers {
            control: true,
            ..Default::default()
        },
    };
    assert_eq!(
        broker.route_input(reserved).await.unwrap(),
        InputOutcome::Reserved
    );
    assert_eq!(hb.events.lock().unwrap().len(), 1);
    broker.route_input(key(InputKey::Escape)).await.unwrap();
    broker.dismiss(&b, upper).await.unwrap();
    assert_eq!(
        hb.events
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, _, event)| *event == TuiInput::Dismiss)
            .count(),
        1
    );
    assert_eq!(broker.snapshot().len(), 1);
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::Composer))
    );
    broker.present(&b, upper).unwrap();
    assert_eq!(broker.focus_target(), Some(target(&b, upper, 1)));
}

#[tokio::test]
async fn pass_is_the_only_callback_fallback_and_tab_never_captures_another_source() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("a", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let generation = add(
        &broker,
        &owner,
        contribution(
            "panel",
            SurfaceKind::Panel {
                role: PanelRole::Inspection,
                fill_height: false,
            },
        ),
    );
    prepare(&broker);
    broker.focus(&owner, generation, InputHandlerId(1)).unwrap();
    assert_eq!(
        broker.route_input(key(InputKey::Enter)).await.unwrap(),
        InputOutcome::Consumed
    );
    *handler.outcome.lock().unwrap() = Some(Ok(InputDisposition::Pass));
    assert_eq!(
        broker.route_input(key(InputKey::Enter)).await.unwrap(),
        InputOutcome::Native(HostFocus::Composer)
    );
    assert_eq!(
        broker.route_input(key(InputKey::Tab)).await.unwrap(),
        InputOutcome::Consumed
    );
    assert_eq!(broker.focus_target(), Some(target(&owner, generation, 2)));
    assert_eq!(handler.events.lock().unwrap().len(), 3);
    *handler.outcome.lock().unwrap() = Some(Err("callback failed".into()));
    assert!(broker.route_input(key(InputKey::Enter)).await.is_err());
    assert_eq!(handler.events.lock().unwrap().len(), 4);
}

#[tokio::test]
async fn stale_pass_completion_cannot_reach_composer_or_replacement() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("a", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let original = contribution("view", SurfaceKind::View { title: "A".into() });
    let generation = add(&broker, &owner, original.clone());
    broker.select_view(Some(generation)).unwrap();
    prepare(&broker);
    handler.block.store(true, Ordering::Release);
    *handler.outcome.lock().unwrap() = Some(Ok(InputDisposition::Pass));
    let route = {
        let broker = broker.clone();
        tokio::spawn(async move { broker.route_input(key(InputKey::Enter)).await })
    };
    handler.entered.notified().await;
    broker
        .refresh(
            owner.clone(),
            vec![SurfaceRefresh {
                expected: generation,
                contribution: original,
            }],
        )
        .unwrap();
    handler.release.notify_one();
    assert_eq!(route.await.unwrap().unwrap(), InputOutcome::Consumed);
    assert_eq!(handler.events.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn retiring_source_is_hidden_and_drains_input_before_context_teardown() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("a", "1");
    let (context, mount, handler) = source(&broker, &owner).await;
    let generation = add(
        &broker,
        &owner,
        contribution("modal", SurfaceKind::Overlay { modal: true }),
    );
    prepare(&broker);
    handler.block.store(true, Ordering::Release);
    let route = {
        let broker = broker.clone();
        tokio::spawn(async move { broker.route_input(key(InputKey::Enter)).await })
    };
    handler.entered.notified().await;
    let gate = broker.inner.state.lock().unwrap().input.sources[&owner]
        .gate
        .clone();
    let retirement = tokio::spawn(async move { mount.retire().await });
    gate.closed().await;
    assert!(broker.snapshot().is_empty());
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::Composer))
    );
    assert!(broker.check_current(&owner, generation).is_err());
    assert!(!retirement.is_finished());
    assert_eq!(
        broker.route_input(key(InputKey::Enter)).await.unwrap(),
        InputOutcome::Native(HostFocus::Composer)
    );
    assert_eq!(handler.events.lock().unwrap().len(), 1);
    handler.release.notify_one();
    assert_eq!(route.await.unwrap().unwrap(), InputOutcome::Consumed);
    retirement.await.unwrap();
    broker.retire_owner(&owner).unwrap();
    assert!(broker.inner.state.lock().unwrap().input.sources.is_empty());
    context.shutdown().await;
}

#[tokio::test]
async fn native_modal_scope_keeps_escape_and_pointer_away_from_guest_overlay() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("guest", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let generation = add(
        &broker,
        &owner,
        contribution("guest", SurfaceKind::Overlay { modal: false }),
    );
    broker.set_host_input(HostInputState {
        overlay: true,
        ..Default::default()
    });
    for prepared_native in [false, true] {
        if prepared_native {
            add(
                &broker,
                &TuiOwner::native("modal"),
                contribution("native", SurfaceKind::Overlay { modal: true }),
            );
        }
        let scene = prepare(&broker);
        let area = scene
            .surfaces
            .iter()
            .find(|surface| surface.generation == generation)
            .unwrap()
            .area;
        assert_eq!(
            broker.route_input(key(InputKey::Escape)).await.unwrap(),
            InputOutcome::Native(HostFocus::Overlay)
        );
        assert_eq!(
            broker
                .route_input(TuiInput::Pointer {
                    x: area.x,
                    y: area.y,
                    action: PointerAction::Down,
                    button: 1,
                    modifiers: InputModifiers::default()
                })
                .await
                .unwrap(),
            InputOutcome::Native(HostFocus::Overlay)
        );
        assert!(
            broker
                .snapshot()
                .iter()
                .any(|(_, current, _)| *current == generation)
        );
        assert!(handler.events.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn blank_and_disabled_guest_rows_never_click_through_without_pass() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("guest", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let mut panel = contribution(
        "panel",
        SurfaceKind::Panel {
            role: PanelRole::Inspection,
            fill_height: false,
        },
    );
    panel.scenes.wide.callbacks[0].enabled = false;
    panel.scenes.wide.blocks[1] = SceneBlock::Spacer(1);
    let generation = add(&broker, &owner, panel);
    let scene = prepare(&broker);
    let area = scene
        .surfaces
        .iter()
        .find(|surface| surface.generation == generation)
        .unwrap()
        .area;
    for row in 0..2 {
        assert_eq!(
            broker
                .route_input(TuiInput::Pointer {
                    x: area.x,
                    y: area.y + row,
                    action: PointerAction::Down,
                    button: 1,
                    modifiers: InputModifiers::default()
                })
                .await
                .unwrap(),
            InputOutcome::Consumed
        );
    }
    assert!(handler.events.lock().unwrap().is_empty());
}

#[tokio::test]
async fn dismissal_uses_current_responsive_handler_exactly_once_even_on_error() {
    for width in [80, 40] {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("guest", "1");
        let (_context, _mount, handler) = source(&broker, &owner).await;
        let mut overlay = contribution("modal", SurfaceKind::Overlay { modal: true });
        let mut small = overlay.scenes.wide.clone();
        small.callbacks[0].enabled = false;
        overlay.scenes.narrow = Some(small.clone());
        overlay.scenes.tiny = Some(small);
        let generation = add(&broker, &owner, overlay);
        broker.prepare(width, 24, 0, HostFrame::default());
        *handler.outcome.lock().unwrap() = Some(Err("dismiss failed".into()));
        assert!(broker.route_input(key(InputKey::Escape)).await.is_err());
        broker.dismiss(&owner, generation).await.unwrap();
        assert_eq!(
            *handler.events.lock().unwrap(),
            vec![(generation, InputHandlerId(2), TuiInput::Dismiss)]
        );
        assert!(broker.snapshot().is_empty());
    }
}
