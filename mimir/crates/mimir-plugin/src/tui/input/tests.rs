use super::*;
use crate::tui::{
    HostFrame, PanelRole, PreparedScene, ResponsiveScenes, SceneBlock, SceneBounds, SceneLine,
    SceneSnapshot, SceneSpan, SurfaceContribution, SurfaceRefresh,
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
    refresh: Mutex<Option<(TuiBrokerService, TuiOwner, SurfaceContribution)>>,
}
#[async_trait]
impl TuiInputHandler for Handler {
    async fn input(
        &self,
        target: TuiInputTarget,
        handler: InputHandlerId,
        input: TuiInput,
    ) -> Result<InputDisposition, String> {
        let generation = target.generation();
        self.events
            .lock()
            .unwrap()
            .push((generation, handler, input));
        if let Some((broker, owner, contribution)) = self.refresh.lock().unwrap().as_mut()
            && let Some((_, _, TuiInput::Control(ControlEvent::Change { control, value }))) =
                self.events.lock().unwrap().last()
        {
            for block in &mut contribution.scenes.as_mut().unwrap().wide.blocks {
                if let SceneBlock::TextField {
                    control: field,
                    value: current,
                    ..
                } = block
                    && &field.id == control
                {
                    current.clone_from(value);
                }
            }
            broker
                .refresh(
                    owner.clone(),
                    vec![SurfaceRefresh {
                        expected: generation,
                        contribution: contribution.clone(),
                    }],
                )
                .unwrap();
        }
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
        scenes: Some(ResponsiveScenes {
            wide: SceneSnapshot {
                header: Vec::new(),
                footer: Vec::new(),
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
        }),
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
/// Whether the first surface shows that it holds input focus.
fn focused(scene: &PreparedScene) -> bool {
    scene.surfaces[0]
        .content
        .marker
        .is_some_and(|marker| marker.focused)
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
        control: None,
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
        contribution(
            "a",
            SurfaceKind::View {
                title: "A".into(),
                extent: super::super::ViewExtent::Content,
            },
        ),
    );
    let mut scene = contribution(
        "b",
        SurfaceKind::View {
            title: "B".into(),
            extent: super::super::ViewExtent::Content,
        },
    );
    scene.scenes.as_mut().unwrap().wide.callbacks[0].enabled = false;
    scene.scenes.as_mut().unwrap().wide.callbacks[1].focusable = false;
    let b = add(&broker, &owner, scene);
    broker.select_view(Some(a)).unwrap();
    prepare(&broker);
    broker
        .focus(&owner, a, &SurfaceFocus::Handler(InputHandlerId(2)))
        .unwrap();
    broker.select_view(Some(b)).unwrap();
    assert_eq!(broker.focus_target(), Some(target(&owner, b, 3)));
    assert!(
        broker
            .focus(&owner, b, &SurfaceFocus::Handler(InputHandlerId(1)))
            .is_err()
    );
    broker.select_view(Some(a)).unwrap();
    assert_eq!(broker.focus_target(), Some(target(&owner, a, 2)));
    broker.withdraw_surface(&owner, a).unwrap();
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::Composer))
    );
    assert!(
        broker
            .focus(&owner, a, &SurfaceFocus::Handler(InputHandlerId(2)))
            .is_err()
    );
}
#[tokio::test]
async fn escape_from_inline_focus_returns_to_composer_without_guest_callback() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("usage", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let generation = add(
        &broker,
        &owner,
        contribution(
            "usage",
            SurfaceKind::Inline {
                title: "Usage".into(),
                fallback: "usage".into(),
                saveable: false,
            },
        ),
    );
    prepare(&broker);
    broker
        .focus(
            &owner,
            generation,
            &SurfaceFocus::Handler(InputHandlerId(1)),
        )
        .unwrap();

    assert_eq!(
        broker.route_input(key(InputKey::Escape)).await.unwrap(),
        InputOutcome::Consumed
    );
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::Composer))
    );
    assert!(handler.events.lock().unwrap().is_empty());
}

#[tokio::test]
async fn escape_passed_back_by_a_docked_surface_returns_to_composer_and_stops() {
    for kind in [
        SurfaceKind::Panel {
            role: PanelRole::Inspection,
            fill_height: false,
        },
        SurfaceKind::HostSlot {
            slot: crate::tui::HostSlot::AboveComposer,
        },
    ] {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("monitor", "1");
        let (_context, _mount, handler) = source(&broker, &owner).await;
        let generation = add(&broker, &owner, contribution("monitor", kind));
        assert!(!focused(&prepare(&broker)));
        broker
            .focus(
                &owner,
                generation,
                &SurfaceFocus::Handler(InputHandlerId(1)),
            )
            .unwrap();
        assert!(focused(&prepare(&broker)));
        *handler.outcome.lock().unwrap() = Some(Ok(InputDisposition::Pass));
        let mut changes = broker.subscribe();
        changes.mark_unchanged();

        assert_eq!(
            broker.route_input(key(InputKey::Escape)).await.unwrap(),
            InputOutcome::Consumed
        );
        assert_eq!(handler.events.lock().unwrap().len(), 1);
        assert_eq!(
            broker.focus_target(),
            Some(FocusTarget::Host(HostFocus::Composer))
        );
        assert!(changes.has_changed().unwrap());
        assert!(!focused(&prepare(&broker)));
        // Only an Esc typed at the composer reaches it.
        assert_eq!(
            broker.route_input(key(InputKey::Escape)).await.unwrap(),
            InputOutcome::Native(HostFocus::Composer)
        );
        assert_eq!(handler.events.lock().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn focus_scrolls_a_row_handler_into_view() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("rows", "1");
    let (_context, _mount, _handler) = source(&broker, &owner).await;
    let mut rows = contribution(
        "rows",
        SurfaceKind::View {
            title: "Rows".into(),
            extent: super::super::ViewExtent::Content,
        },
    );
    let scene = &mut rows.scenes.as_mut().unwrap().wide;
    scene.bounds.max_height = 30;
    scene.callbacks = (1..=12)
        .map(|id| SceneCallback {
            handler: InputHandlerId(id),
            enabled: true,
            focusable: true,
        })
        .collect();
    scene.blocks = (1..=12)
        .map(|id| {
            SceneBlock::Line(SceneLine {
                spans: vec![SceneSpan::plain(format!("item {id}"))],
                callback: Some(InputHandlerId(id)),
            })
        })
        .collect();
    let generation = add(&broker, &owner, rows);
    broker.select_view(Some(generation)).unwrap();
    let visible = |broker: &TuiBrokerService| {
        broker.prepare(48, 8, 0, HostFrame::default()).surfaces[0]
            .content
            .rows
            .iter()
            .map(|row| row.spans.iter().map(|span| span.text.as_str()).collect())
            .collect::<Vec<String>>()
    };
    assert!(!visible(&broker).contains(&"item 12".to_string()));

    broker
        .focus(
            &owner,
            generation,
            &SurfaceFocus::Handler(InputHandlerId(12)),
        )
        .unwrap();
    let shown = visible(&broker);
    assert!(shown.contains(&"item 12".to_string()), "{shown:?}");
    assert!(!shown.contains(&"item 1".to_string()), "{shown:?}");
    broker
        .focus(
            &owner,
            generation,
            &SurfaceFocus::Handler(InputHandlerId(1)),
        )
        .unwrap();
    let shown = visible(&broker);
    assert!(shown.contains(&"item 1".to_string()), "{shown:?}");
    // The focused row is marked beside it, without a background.
    let surface = &broker.prepare(48, 8, 0, HostFrame::default()).surfaces[0];
    let first = surface.content.rows[0].area;
    let marker = surface.content.marker.unwrap();
    assert!(marker.focused);
    assert_eq!((marker.area.x, marker.area.y), (first.x - 2, first.y));
    assert!(surface.content.selections.is_empty());
    for _ in 1..12 {
        broker.route_input(key(InputKey::Tab)).await.unwrap();
    }
    assert_eq!(broker.focus_target(), Some(target(&owner, generation, 12)));
    let shown = visible(&broker);
    assert!(shown.contains(&"item 12".to_string()), "{shown:?}");
    let surface = &broker.prepare(48, 8, 0, HostFrame::default()).surfaces[0];
    let content = surface.content_area();
    let thumb = surface
        .content
        .scroll_thumb
        .expect("an overflowing body shows a scroll thumb");
    assert_eq!(thumb.x, content.x + content.width);
    assert_eq!(thumb.y + thumb.height, content.y + content.height);
    // The wheel scrolls freely; the anchored row does not pull the view back.
    broker
        .route_input(TuiInput::Pointer {
            x: content.x,
            y: content.y,
            action: PointerAction::ScrollUp,
            button: 0,
            modifiers: InputModifiers::default(),
        })
        .await
        .unwrap();
    let shown = visible(&broker);
    assert!(!shown.contains(&"item 12".to_string()), "{shown:?}");
    assert!(
        visible(&broker) == shown,
        "a repeated frame keeps the reader's scroll"
    );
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
    assert!(
        broker
            .focus(&a, lower, &SurfaceFocus::Handler(InputHandlerId(1)))
            .is_err()
    );
    let second = scene
        .surfaces
        .iter()
        .find(|surface| surface.generation == upper)
        .unwrap()
        .content
        .rows[1]
        .area;
    let pointer = TuiInput::Pointer {
        x: second.x,
        y: second.y,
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
async fn clicking_a_non_focusable_panel_row_focuses_the_panel_and_reaches_the_row() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("sidebar", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let mut panel = contribution(
        "sidebar",
        SurfaceKind::Panel {
            role: PanelRole::Inspection,
            fill_height: false,
        },
    );
    for callback in &mut panel.scenes.as_mut().unwrap().wide.callbacks {
        callback.focusable = callback.handler == InputHandlerId(1);
    }
    let generation = add(&broker, &owner, panel);
    let scene = prepare(&broker);
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::Composer))
    );
    let row = scene.surfaces[0]
        .content
        .rows
        .iter()
        .find(|row| row.spans.iter().any(|span| span.text == "item 2"))
        .unwrap()
        .area;
    let pointer = TuiInput::Pointer {
        x: row.x,
        y: row.y,
        action: PointerAction::Down,
        button: 1,
        modifiers: InputModifiers::default(),
    };

    assert_eq!(
        broker.route_input(pointer.clone()).await.unwrap(),
        InputOutcome::Consumed
    );
    assert_eq!(broker.focus_target(), Some(target(&owner, generation, 1)));
    assert_eq!(
        *handler.events.lock().unwrap(),
        [(generation, InputHandlerId(2), pointer)]
    );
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
    broker
        .focus(
            &owner,
            generation,
            &SurfaceFocus::Handler(InputHandlerId(1)),
        )
        .unwrap();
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
    assert_eq!(handler.events.lock().unwrap().len(), 2);
    *handler.outcome.lock().unwrap() = Some(Err("callback failed".into()));
    assert!(broker.route_input(key(InputKey::Enter)).await.is_err());
    assert_eq!(handler.events.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn stale_pass_completion_cannot_reach_composer_or_replacement() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("a", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let original = contribution(
        "view",
        SurfaceKind::View {
            title: "A".into(),
            extent: super::super::ViewExtent::Content,
        },
    );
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
    panel.scenes.as_mut().unwrap().wide.callbacks[0].enabled = false;
    panel.scenes.as_mut().unwrap().wide.blocks[1] = SceneBlock::Spacer(1);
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
        let mut small = overlay.scenes.as_ref().unwrap().wide.clone();
        small.callbacks[0].enabled = false;
        overlay.scenes.as_mut().unwrap().narrow = Some(small.clone());
        overlay.scenes.as_mut().unwrap().tiny = Some(small);
        let generation = add(&broker, &owner, overlay.clone());
        broker.prepare(width, 24, 0, HostFrame::default());
        *handler.outcome.lock().unwrap() = Some(Err("dismiss failed".into()));
        assert!(broker.route_input(key(InputKey::Escape)).await.is_err());
        broker.dismiss(&owner, generation).await.unwrap();
        assert_eq!(
            *handler.events.lock().unwrap(),
            vec![(generation, InputHandlerId(2), TuiInput::Dismiss)]
        );
        assert!(broker.snapshot().is_empty());
        let refreshed = broker
            .refresh(
                owner.clone(),
                vec![SurfaceRefresh {
                    expected: generation,
                    contribution: overlay,
                }],
            )
            .unwrap()
            .remove(0)
            .generation();
        assert!(
            broker
                .prepare(width, 24, 0, HostFrame::default())
                .surfaces
                .is_empty()
        );
        broker.present(&owner, refreshed).unwrap();
        assert_eq!(
            broker
                .prepare(width, 24, 0, HostFrame::default())
                .surfaces
                .len(),
            1
        );
        broker.retire_owner(&owner).unwrap();
        prepare(&broker);
        assert!(
            broker
                .inner
                .state
                .lock()
                .unwrap()
                .input
                .dismissed
                .is_empty()
        );
    }
}

fn controls_view() -> SurfaceContribution {
    use crate::tui::{
        Align, ColumnWidth, SceneColumn, SceneControl, SceneTab, SceneTable, SceneTableRow,
        TabStyle, ViewExtent,
    };
    let control = |id: &str| SceneControl {
        id: id.into(),
        handler: InputHandlerId(1),
    };
    let field = |id: &str, placeholder: &str| SceneBlock::TextField {
        control: control(id),
        label: Vec::new(),
        value: String::new(),
        placeholder: placeholder.into(),
    };
    let mut view = contribution(
        "catalog",
        SurfaceKind::View {
            title: "Catalog".into(),
            extent: ViewExtent::Content,
        },
    );
    let scene = &mut view.scenes.as_mut().unwrap().wide;
    scene.bounds.preferred_width = 60;
    scene.bounds.max_height = 30;
    scene.header = vec![SceneBlock::Tabs {
        control: control("tabs"),
        style: TabStyle::Filled,
        items: (0..2)
            .map(|index| SceneTab {
                id: format!("item-{index}"),
                label: vec![SceneSpan::plain(format!("Item {index}"))],
            })
            .collect(),
        selected: "item-0".into(),
    }];
    // One model row takes focus, as a plugin-owned selection does.
    let models = SceneTable {
        columns: vec![
            SceneColumn {
                width: ColumnWidth::Fill,
                align: Align::Start,
            },
            SceneColumn {
                width: ColumnWidth::Fit,
                align: Align::End,
            },
        ],
        rows: (0..8)
            .map(|index| SceneTableRow {
                cells: vec![
                    vec![SceneSpan::plain(format!("Model {index}"))],
                    vec![SceneSpan::plain(format!("{index} GB"))],
                ],
                callback: (index == 6).then_some(InputHandlerId(2)),
            })
            .collect(),
    };
    scene.blocks = vec![
        SceneBlock::TextField {
            control: control("query"),
            label: vec![SceneSpan::plain("Search")],
            value: "猫ab".into(),
            placeholder: "Search models".into(),
        },
        SceneBlock::Spacer(8),
        SceneBlock::Table(models),
    ];
    scene.footer = vec![field("download", "Download")];
    view
}

fn focused_control(broker: &TuiBrokerService) -> Option<String> {
    match broker.focus_target() {
        Some(FocusTarget::Surface { control, .. }) => control,
        _ => None,
    }
}

struct QueuedHandler {
    broker: TuiBrokerService,
    owner: TuiOwner,
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
    delivered: Mutex<Vec<(ContributionGeneration, TuiInput)>>,
}

#[async_trait]
impl TuiInputHandler for QueuedHandler {
    async fn input(
        &self,
        target: TuiInputTarget,
        handler: InputHandlerId,
        input: TuiInput,
    ) -> Result<InputDisposition, String> {
        self.entered.notify_one();
        self.release.notified().await;
        if let Some(generation) =
            self.broker
                .resolve_input(&self.owner, &target, handler, &input)?
        {
            self.delivered.lock().unwrap().push((generation, input));
        }
        Ok(InputDisposition::Consumed)
    }
}

#[tokio::test]
async fn queued_controls_and_dismissal_follow_refresh_but_not_retirement() {
    for case in ["cancel", "dismiss", "withdraw", "remove-control"] {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("catalog", "1");
        let (context, _mount, _handler) = source(&broker, &owner).await;
        let queued = Arc::new(QueuedHandler {
            broker: broker.clone(),
            owner: owner.clone(),
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            delivered: Mutex::new(Vec::new()),
        });
        broker
            .inner
            .state
            .lock()
            .unwrap()
            .input
            .sources
            .get_mut(&owner)
            .unwrap()
            .handler = queued.clone();
        let mut contribution = controls_view();
        let SceneBlock::TextField { control, .. } =
            &mut contribution.scenes.as_mut().unwrap().wide.footer[0]
        else {
            panic!("field")
        };
        control.id = "cancel".into();
        let original = add(&broker, &owner, contribution.clone());
        broker.select_view(Some(original)).unwrap();
        prepare(&broker);
        broker
            .focus(&owner, original, &SurfaceFocus::Control("cancel".into()))
            .unwrap();
        let route = {
            let broker = broker.clone();
            tokio::spawn(async move {
                broker
                    .route_input(key(if case == "dismiss" {
                        InputKey::Escape
                    } else {
                        InputKey::Enter
                    }))
                    .await
            })
        };
        queued.entered.notified().await;
        let mut current = original;
        if case == "withdraw" {
            broker.withdraw_surface(&owner, original).unwrap();
            current = add(&broker, &owner, contribution);
        } else {
            if case == "remove-control" {
                contribution.scenes.as_mut().unwrap().wide.footer.clear();
            }
            for _ in 0..3 {
                current = broker
                    .refresh(
                        owner.clone(),
                        vec![SurfaceRefresh {
                            expected: current,
                            contribution: contribution.clone(),
                        }],
                    )
                    .unwrap()
                    .remove(0)
                    .generation();
            }
        }
        assert!(
            broker.check_current(&owner, original).is_err(),
            "external stale resources remain invalid"
        );
        queued.release.notify_one();
        assert_eq!(route.await.unwrap().unwrap(), InputOutcome::Consumed);
        if matches!(case, "withdraw" | "remove-control") {
            assert!(queued.delivered.lock().unwrap().is_empty());
        } else {
            let event = if case == "dismiss" {
                TuiInput::Dismiss
            } else {
                TuiInput::Control(ControlEvent::Submit {
                    control: "cancel".into(),
                    value: String::new(),
                })
            };
            assert_eq!(*queued.delivered.lock().unwrap(), vec![(current, event)]);
        }
        broker.retire_owner(&owner).unwrap();
        context.shutdown().await;
    }
}

#[tokio::test]
async fn controls_share_handlers_and_keep_unicode_cursor_through_refresh() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("catalog", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let mut contribution = controls_view();
    let generation = add(&broker, &owner, contribution.clone());
    broker.select_view(Some(generation)).unwrap();
    prepare(&broker);
    assert_eq!(focused_control(&broker).as_deref(), Some("tabs"));
    broker.route_input(key(InputKey::Tab)).await.unwrap();
    assert_eq!(focused_control(&broker).as_deref(), Some("query"));
    broker.route_input(key(InputKey::Home)).await.unwrap();
    broker.route_input(key(InputKey::Right)).await.unwrap();
    broker
        .route_input(TuiInput::Paste("é\n".into()))
        .await
        .unwrap();
    assert_eq!(
        handler.events.lock().unwrap().last().unwrap().2,
        TuiInput::Control(ControlEvent::Change {
            control: "query".into(),
            value: "猫éab".into()
        })
    );
    let SceneBlock::TextField { value, .. } =
        &mut contribution.scenes.as_mut().unwrap().wide.blocks[0]
    else {
        panic!("field")
    };
    *value = "猫éab".into();
    let next = broker
        .refresh(
            owner.clone(),
            vec![SurfaceRefresh {
                expected: generation,
                contribution,
            }],
        )
        .unwrap()
        .remove(0)
        .generation();
    assert_eq!(focused_control(&broker).as_deref(), Some("query"));
    broker.route_input(key(InputKey::Right)).await.unwrap();
    broker.route_input(key(InputKey::Backspace)).await.unwrap();
    assert_eq!(
        handler.events.lock().unwrap().last().unwrap(),
        &(
            next,
            InputHandlerId(1),
            TuiInput::Control(ControlEvent::Change {
                control: "query".into(),
                value: "猫éb".into()
            })
        )
    );
    broker.route_input(key(InputKey::Enter)).await.unwrap();
    assert_eq!(
        handler.events.lock().unwrap().last().unwrap().2,
        TuiInput::Control(ControlEvent::Submit {
            control: "query".into(),
            value: "猫éb".into()
        })
    );
    assert_eq!(handler.events.lock().unwrap().len(), 3);
    broker.set_host_input(HostInputState {
        user_request: true,
        ..HostInputState::default()
    });
    broker.prepare(
        60,
        20,
        0,
        HostFrame {
            host_input: true,
            ..HostFrame::default()
        },
    );
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::UserRequest))
    );
    broker.set_host_input(HostInputState::default());
    prepare(&broker);
    assert_eq!(focused_control(&broker).as_deref(), Some("query"));
}

#[tokio::test]
async fn callback_and_inactive_view_refresh_keep_the_exact_control_focus() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("catalog", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    prepare(&broker);
    let contribution = controls_view();
    *handler.refresh.lock().unwrap() = Some((broker.clone(), owner.clone(), contribution.clone()));
    let first = add(&broker, &owner, contribution.clone());
    broker.present(&owner, first).unwrap();
    broker
        .focus(&owner, first, &SurfaceFocus::Control("query".into()))
        .unwrap();
    for ch in ['x', 'y'] {
        broker
            .route_input(key(InputKey::Character(ch)))
            .await
            .unwrap();
        assert_eq!(focused_control(&broker).as_deref(), Some("query"));
    }
    let (current, scene) = broker
        .snapshot()
        .into_iter()
        .find_map(|(_, generation, scene)| {
            (scene.stable_id == "catalog").then_some((generation, scene))
        })
        .unwrap();
    let mut other = contribution;
    other.stable_id = "other".into();
    let second = add(&broker, &owner, other);
    broker.select_view(Some(second)).unwrap();
    prepare(&broker);
    let refreshed = broker
        .refresh(
            owner.clone(),
            vec![SurfaceRefresh {
                expected: current,
                contribution: scene,
            }],
        )
        .unwrap()
        .remove(0)
        .generation();
    prepare(&broker);
    broker.select_view(Some(refreshed)).unwrap();
    assert_eq!(focused_control(&broker).as_deref(), Some("query"));
    broker
        .route_input(key(InputKey::Character('z')))
        .await
        .unwrap();
    assert_eq!(
        handler.events.lock().unwrap().last().unwrap().2,
        TuiInput::Control(ControlEvent::Change {
            control: "query".into(),
            value: "猫abxyz".into()
        })
    );
    let current = broker
        .snapshot()
        .into_iter()
        .find_map(|(_, generation, scene)| (scene.stable_id == "catalog").then_some(generation))
        .unwrap();
    broker.withdraw_surface(&owner, current).unwrap();
    *handler.refresh.lock().unwrap() = None;
    assert!(
        !broker
            .inner
            .state
            .lock()
            .unwrap()
            .input
            .controls
            .contains_key(&(owner, "catalog".into()))
    );
}

#[test]
fn selected_filled_tab_is_highlighted_where_it_is_hit() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("catalog", "1");
    let generation = add(&broker, &owner, controls_view());
    broker.select_view(Some(generation)).unwrap();
    let prepared = broker.prepare(60, 16, 0, HostFrame::default());
    let content = &prepared.surfaces[0].content;
    let tab = content
        .hits
        .iter()
        .find(|hit| hit.control.as_deref() == Some("tabs") && hit.item.as_deref() == Some("item-0"))
        .unwrap()
        .area;
    assert_eq!(content.selections, [tab]);
}

#[tokio::test]
async fn pinned_controls_share_hit_geometry_and_focus_scrolls_the_body() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("catalog", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    let generation = add(&broker, &owner, controls_view());
    broker.select_view(Some(generation)).unwrap();
    broker.prepare(48, 8, 0, HostFrame::default());
    broker
        .focus(
            &owner,
            generation,
            &SurfaceFocus::Handler(InputHandlerId(2)),
        )
        .unwrap();
    let prepared = broker.prepare(48, 8, 0, HostFrame::default());
    let surface = &prepared.surfaces[0];
    assert_eq!(
        surface.content.rows.first().unwrap().area.y,
        surface.content_area().y
    );
    assert_eq!(
        surface.content.rows.last().unwrap().area.y,
        surface.content_area().y + surface.content_area().height - 1
    );
    let hit = surface
        .content
        .hits
        .iter()
        .find(|hit| hit.handler == InputHandlerId(2))
        .unwrap();
    let row = surface
        .content
        .rows
        .iter()
        .find(|row| row.area.y == hit.area.y)
        .unwrap();
    assert!(
        row.spans.iter().any(|span| span.text.contains("Model 6")),
        "focus scrolled its table row into view"
    );
    assert_eq!(surface.content.marker.unwrap().area.y, hit.area.y);
    broker
        .route_input(TuiInput::Pointer {
            x: hit.area.x,
            y: hit.area.y,
            action: PointerAction::Down,
            button: 1,
            modifiers: InputModifiers::default(),
        })
        .await
        .unwrap();
    assert_eq!(
        handler.events.lock().unwrap().last().unwrap().1,
        InputHandlerId(2)
    );
    broker.route_input(key(InputKey::Tab)).await.unwrap();
    broker.route_input(key(InputKey::Enter)).await.unwrap();
    assert_eq!(
        handler.events.lock().unwrap().last().unwrap().2,
        TuiInput::Control(ControlEvent::Submit {
            control: "download".into(),
            value: String::new(),
        })
    );
}

#[tokio::test]
async fn pinned_controls_fit_narrow_frames_and_yield_to_composer_clicks() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("catalog", "1");
    let (_context, _mount, _handler) = source(&broker, &owner).await;
    let generation = add(&broker, &owner, controls_view());
    broker.select_view(Some(generation)).unwrap();
    broker.prepare(48, 8, 0, HostFrame::default());
    broker.route_input(key(InputKey::Tab)).await.unwrap();
    let narrow = broker.prepare(16, 6, 0, HostFrame::default());
    assert!(
        narrow.surfaces[0]
            .content
            .rows
            .iter()
            .all(|row| row.area.width <= 16)
    );
    let frame = broker.prepare(
        48,
        12,
        0,
        HostFrame {
            input_height: 3,
            ..HostFrame::default()
        },
    );
    assert_eq!(
        broker
            .route_input(TuiInput::Pointer {
                x: frame.frame.input.x,
                y: frame.frame.input.y,
                action: PointerAction::Down,
                button: 1,
                modifiers: InputModifiers::default(),
            })
            .await
            .unwrap(),
        InputOutcome::Native(HostFocus::Composer)
    );
    assert_eq!(
        broker
            .route_input(key(InputKey::Character('q')))
            .await
            .unwrap(),
        InputOutcome::Native(HostFocus::Composer)
    );
}

#[tokio::test]
async fn composer_at_zero_size_keeps_input_and_escape_away_from_native_draft() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("temporary", "1");
    let (_context, _mount, _handler) = source(&broker, &owner).await;
    let view = add(
        &broker,
        &owner,
        contribution(
            "temporary",
            SurfaceKind::View {
                title: "Temporary".into(),
                extent: crate::tui::ViewExtent::Composer,
            },
        ),
    );
    broker.present(&owner, view).unwrap();
    for (width, height) in [(0, 0), (1, 1), (80, 1)] {
        broker.prepare(
            width,
            height,
            0,
            HostFrame {
                header_height: 1,
                ..Default::default()
            },
        );
        for input in [
            key(InputKey::Character('x')),
            TuiInput::Paste("not native".into()),
            key(InputKey::Tab),
        ] {
            assert_eq!(
                broker.route_input(input).await.unwrap(),
                InputOutcome::Consumed
            );
        }
    }
    assert_eq!(
        broker.route_input(key(InputKey::Escape)).await.unwrap(),
        InputOutcome::Consumed
    );
    assert_eq!(broker.selected_view_extent(), None);
}

#[tokio::test]
async fn composer_raw_dismissal_clears_selection_before_awaiting_handler() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("temporary", "1");
    let (_context, mount, handler) = source(&broker, &owner).await;
    let mut view = contribution(
        "temporary",
        SurfaceKind::View {
            title: "Temporary".into(),
            extent: crate::tui::ViewExtent::Composer,
        },
    );
    let scene = &mut view.scenes.as_mut().unwrap().wide;
    scene.callbacks.truncate(1);
    scene.callbacks[0].focusable = false;
    scene.blocks = vec![SceneBlock::Paragraph(vec![SceneSpan::plain("Loading…")])];
    let generation = add(&broker, &owner, view);
    broker.present(&owner, generation).unwrap();
    prepare(&broker);
    for _ in 0..4 {
        assert_eq!(
            broker.route_input(key(InputKey::Tab)).await.unwrap(),
            InputOutcome::Consumed
        );
        assert!(
            matches!(broker.focus_target(), Some(FocusTarget::Surface { generation: current, .. }) if current == generation)
        );
    }
    handler.block.store(true, Ordering::Release);
    let dispatch_broker = broker.clone();
    let dispatch =
        tokio::spawn(async move { dispatch_broker.route_input(key(InputKey::Escape)).await });
    handler.entered.notified().await;
    assert_eq!(broker.selected_view_extent(), None);
    let target = broker
        .inner
        .state
        .lock()
        .unwrap()
        .input_target(generation)
        .unwrap();
    assert_eq!(
        broker
            .resolve_input(&owner, &target, InputHandlerId(1), &TuiInput::Dismiss)
            .unwrap(),
        Some(generation)
    );
    assert!(
        !dispatch.is_finished(),
        "dismissal awaits the owner's callback"
    );
    assert_eq!(
        *handler.events.lock().unwrap(),
        vec![(generation, InputHandlerId(1), TuiInput::Dismiss)]
    );
    handler.release.notify_one();
    assert_eq!(dispatch.await.unwrap().unwrap(), InputOutcome::Consumed);
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::Composer))
    );
    broker.present(&owner, generation).unwrap();
    mount.retire().await;
    broker.retire_owner(&owner).unwrap();
    assert_eq!(broker.selected_view_extent(), None);
    assert!(prepare(&broker).surfaces.is_empty());
}

#[tokio::test]
async fn escape_closes_overlay_then_view_and_preserves_native_focus() {
    assert_view_input_priority(crate::tui::ViewExtent::Terminal).await;
    assert_view_input_priority(crate::tui::ViewExtent::Composer).await;
}

async fn assert_view_input_priority(extent: crate::tui::ViewExtent) {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("catalog", "1");
    let (_context, _mount, handler) = source(&broker, &owner).await;
    broker.set_host_input(HostInputState {
        plan_view: true,
        ..HostInputState::default()
    });
    let mut catalog = controls_view();
    catalog.kind = SurfaceKind::View {
        title: "Catalog".into(),
        extent,
    };
    let view = add(&broker, &owner, catalog);
    broker.select_view(Some(view)).unwrap();
    prepare(&broker);
    for _ in 0..4 {
        broker.route_input(key(InputKey::Tab)).await.unwrap();
    }
    assert_eq!(focused_control(&broker).as_deref(), Some("tabs"));
    let overlay = add(
        &broker,
        &owner,
        contribution("dialog", SurfaceKind::Overlay { modal: true }),
    );
    prepare(&broker);
    broker
        .focus(&owner, overlay, &SurfaceFocus::Handler(InputHandlerId(2)))
        .unwrap();
    for expected in [HostFocus::PlanReview, HostFocus::UserRequest] {
        broker.set_host_input(HostInputState {
            plan_review: expected == HostFocus::PlanReview,
            user_request: expected == HostFocus::UserRequest,
            ..Default::default()
        });
        broker.prepare(
            100,
            30,
            0,
            HostFrame {
                host_input: true,
                ..Default::default()
            },
        );
        for input in [InputKey::Enter, InputKey::Down, InputKey::Escape] {
            assert_eq!(
                broker.route_input(key(input)).await.unwrap(),
                InputOutcome::Native(expected)
            );
        }
        assert!(handler.events.lock().unwrap().is_empty());
        broker.set_host_input(HostInputState {
            plan_view: true,
            ..Default::default()
        });
        prepare(&broker);
        assert_eq!(broker.focus_target(), Some(target(&owner, overlay, 2)));
    }
    broker.route_input(key(InputKey::Escape)).await.unwrap();
    assert!(
        matches!(broker.focus_target(), Some(FocusTarget::Surface { generation, .. }) if generation == view)
    );
    broker.route_input(key(InputKey::Escape)).await.unwrap();
    assert_eq!(
        broker.focus_target(),
        Some(FocusTarget::Host(HostFocus::PlanView))
    );
    assert_eq!(
        handler
            .events
            .lock()
            .unwrap()
            .iter()
            .map(|(generation, _, event)| (*generation, event.clone()))
            .collect::<Vec<_>>(),
        vec![(overlay, TuiInput::Dismiss), (view, TuiInput::Dismiss)]
    );
    broker.select_view(Some(view)).unwrap();
    assert_eq!(focused_control(&broker).as_deref(), Some("tabs"));
}
