wit_bindgen::generate!({ path: "../../wit", world: "tui-input-test" });

use exports::mimir::plugin_runtime::{
    agent_interceptor as interceptor, contributions, tui_input_handler,
};
use mimir::plugin_runtime::{callback_handlers, tui_broker as tui};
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
        surface: tui::Surface::Overlay(tui::Overlay { modal: true }),
        scenes: tui::ResponsiveScenes {
            wide: tui::Scene {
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
    }
}

impl Guest for GuestUi {
    fn activate() {
        let handler = tui::InputHandler::new();
        let surface = tui::commit(&[scene(&handler, 0)]).unwrap().remove(0);
        STATE.with(|state| {
            *state.borrow_mut() = Some(State {
                handler,
                surface,
                calls: 0,
            })
        });
    }
    fn observe() {}
}

impl tui_input_handler::Guest for GuestUi {
    fn input(
        _handler: &tui::InputHandler,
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
            let updated = tui::refresh(&[tui::SceneRefresh {
                surface,
                contribution: scene(&state.handler, state.calls),
            }])?
            .remove(0);
            assert!(
                tui::invalidate(surface).is_err(),
                "old surface resource must be stale after refresh"
            );
            state.surface = updated;
            Ok(tui::Disposition::Consumed)
        })
    }
}

impl contributions::Guest for GuestUi {
    fn get_handlers() -> contributions::Handlers {
        contributions::Handlers {
            lazy_skill: None,
            human_command: None,
        }
    }
    fn execute_command(
        _: &callback_handlers::HumanCommand,
        _: contributions::CommandRequest,
    ) -> Result<contributions::CommandOutcome, String> {
        unreachable!()
    }
    fn load_skill(
        _: &callback_handlers::LazySkill,
        _: contributions::PromptRequest,
    ) -> Result<String, String> {
        unreachable!()
    }
}

impl interceptor::Guest for GuestUi {
    fn intercept_turn_input(
        _: &callback_handlers::AgentInterceptor,
        _: interceptor::TurnInput,
    ) -> Result<interceptor::TurnInputOutcome, String> {
        unreachable!()
    }
    fn intercept_model_request(
        _: &callback_handlers::AgentInterceptor,
        _: interceptor::ModelRequest,
    ) -> Result<interceptor::ModelRequestOutcome, String> {
        unreachable!()
    }
    fn intercept_model_response_stream(
        _: &callback_handlers::AgentInterceptor,
    ) -> Result<interceptor::ModelStreamPoll, String> {
        unreachable!()
    }
    fn intercept_tool_pre_execution(
        _: &callback_handlers::AgentInterceptor,
        _: interceptor::ToolPreExecution,
    ) -> Result<interceptor::ToolPreExecutionOutcome, String> {
        unreachable!()
    }
    fn intercept_tool_execution(
        _: &callback_handlers::AgentInterceptor,
        _: interceptor::ToolExecution,
    ) -> Result<interceptor::ToolResult, String> {
        unreachable!()
    }
    fn intercept_tool_post_execution(
        _: &callback_handlers::AgentInterceptor,
        _: interceptor::ToolPostExecution,
    ) -> Result<interceptor::ToolPostExecution, String> {
        unreachable!()
    }
    fn intercept_turn_stopping(
        _: &callback_handlers::AgentInterceptor,
        _: interceptor::TurnStopping,
    ) -> Result<interceptor::TurnStoppingOutcome, String> {
        unreachable!()
    }
}

export!(GuestUi);
