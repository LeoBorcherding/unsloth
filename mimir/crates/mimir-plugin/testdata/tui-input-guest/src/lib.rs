#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({ path: "../../../mimir-plugin-sdk/wit", inline: r#"package mimir:fixture;
    world fixture { include mimir:plugin/component@2.0.0; export mimir:tui/tui-input-handler@4.0.0; }"#, world: "fixture", generate_all });

use exports::mimir::tui::tui_input_handler;
use mimir::tui::tui_broker as tui;
use std::cell::RefCell;

struct GuestUi;
struct State {
    handler: tui::InputHandler,
    surface: tui::SurfaceHandle,
    calls: usize,
}
thread_local! { static STATE: RefCell<Option<State>> = const { RefCell::new(None) }; }

fn scene(handler: &tui::InputHandler, calls: usize) -> tui::Contribution<'_> {
    tui::Contribution {
        stable_id: "fixture".into(),
        author_order: 0,
        surface: tui::Surface::Overlay(tui::Overlay {
            modal: true,
            scenes: tui::ResponsiveScenes {
                wide: tui::Scene {
                    header: Vec::new(),
                    footer: Vec::new(),
                    bounds: tui::Bounds {
                        min_width: 1,
                        preferred_width: 40,
                        min_height: 1,
                        max_height: 1,
                    },
                    callbacks: vec![tui::Callback {
                        handler,
                        enabled: true,
                        focusable: true,
                    }],
                    blocks: vec![tui::Block::Line(tui::Line {
                        spans: vec![tui::Span {
                            text: format!("calls:{calls}"),
                            tone: tui::Tone::Normal,
                            emphasis: tui::Emphasis::Plain,
                        }],
                        callback: Some(handler),
                    })],
                },
                narrow: None,
                tiny: None,
            },
        }),
    }
}

impl exports::mimir::plugin_core::lifecycle::Guest for GuestUi {
    async fn activate(_context: &mimir::plugin_core::plugin_runtime::CallContext) {
        let handler = tui::InputHandler::new();
        // Without an attached TUI the plugin stays active and shows nothing;
        // attaching one reactivates it.
        let Ok(mut surfaces) = tui::commit(&[scene(&handler, 0)]) else {
            return;
        };
        let surface = surfaces.remove(0);
        STATE.with(|state| {
            *state.borrow_mut() = Some(State {
                handler,
                surface,
                calls: 0,
            });
        });
    }
}

impl tui_input_handler::Guest for GuestUi {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while this deterministic fixture completes synchronously"
    )]
    async fn input(
        _handler: &tui::InputHandler,
        _context: &mimir::plugin_core::plugin_runtime::CallContext,
        surface: &tui::SurfaceHandle,
        event: tui::InputEvent,
    ) -> Result<tui::Disposition, String> {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            let state = state.as_mut().unwrap();
            state.calls += 1;
            match event {
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('t'),
                    ..
                }) => panic!("TUI callback trap"),
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('s'),
                    ..
                }) => loop {
                    core::hint::spin_loop();
                },
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('f'),
                    ..
                }) => return Err("TUI callback error".into()),
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('p'),
                    ..
                }) => return Ok(tui::Disposition::Pass),
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('d'),
                    ..
                }) => {
                    tui::dismiss(surface)?;
                    return Ok(tui::Disposition::Consumed);
                }
                tui::InputEvent::Dismiss => return Ok(tui::Disposition::Consumed),
                _ => {}
            }
            tui::refresh(&[tui::SceneRefresh {
                surface,
                contribution: scene(&state.handler, state.calls),
            }])?;
            tui::focus(&state.surface, &tui::FocusTarget::Handler(&state.handler))?;
            Ok(tui::Disposition::Consumed)
        })
    }
}

export!(GuestUi);
