mod images;

use super::super::*;
use super::support::*;
use crate::commands::{
    CommandArgument, CommandDescriptor, CommandOutcome, CommandOwner, HumanCommandRegistry,
};

#[tokio::test]
async fn mcp_commands_do_not_open_extensions_and_actions_are_awaited() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    for prompt in ["/mcp", "/mcp status"] {
        app.submit_prompt(prompt_submission(prompt)).await;
        assert!(matches!(app.state.view.overlay, Overlay::None));
        assert!(app.pending_transition.is_none());
    }
    for prompt in ["/mcp reload", "/mcp reconnect", "/mcp reconnect all"] {
        app.submit_prompt(prompt_submission(prompt)).await;
        assert!(matches!(app.state.view.overlay, Overlay::None));
        assert!(app.pending_transition.is_some());
        finish_loading(&mut app).await;
        assert!(app.pending_transition.is_none());
        assert!(matches!(app.state.view.overlay, Overlay::None));
        assert!(
            app.state
                .transcript
                .turns
                .last()
                .unwrap()
                .text_content()
                .contains("MCP")
        );
    }
}

#[tokio::test]
async fn command_bound_shortcut_cannot_bypass_busy_policy() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    let _shortcut = app
        .tui_broker()
        .register_shortcut(
            mimir_plugin::TuiOwner::native("test.shortcut"),
            mimir_plugin::Shortcut {
                key: mimir_plugin::InputKey::Character('g'),
                modifiers: mimir_plugin::InputModifiers {
                    control: true,
                    ..Default::default()
                },
                command: "model".into(),
            },
        )
        .unwrap();
    app.submit_prompt(prompt_submission("keep working")).await;
    wait_for_active_session_entry(&mut app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('g'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.controller().is_busy());
    app.controller().cancel();
    drain_until_idle(&mut app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('g'), KeyModifiers::CONTROL))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::Model(_)));
}

#[tokio::test]
async fn stalled_command_does_not_block_frontend_dispatch() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    let registry = HumanCommandRegistry::new();
    let release = Arc::new(tokio::sync::Notify::new());
    let _registration = registry
        .add(
            CommandOwner::guest("test.commands", "activation"),
            CommandDescriptor::new("stalled", "stalled", CommandArgument::None, 0),
            {
                let release = release.clone();
                move |_| {
                    let release = release.clone();
                    async move {
                        release.notified().await;
                        Ok(CommandOutcome::Display("released".into()))
                    }
                }
            },
        )
        .unwrap();
    let accepted = registry.snapshot().accept("/stalled").unwrap().unwrap();
    tokio::time::timeout(
        Duration::from_millis(100),
        app.execute_accepted_command(accepted, None),
    )
    .await
    .expect("a stalled command must return control to the event loop");
    app.state.mark_clean();
    app.handle_event(Event::Terminal(
        TerminalEvent::WindowResized(WindowSize {
            cols: 120,
            rows: 40,
            pixel_width: None,
            pixel_height: None,
        }),
        Instant::now(),
    ))
    .await
    .unwrap();
    assert!(app.state.view.dirty);
    let _second = registry
        .add(
            CommandOwner::guest("test.commands", "activation"),
            CommandDescriptor::new("second", "second", CommandArgument::None, 1),
            |_| async { Ok(CommandOutcome::Display("second completed".into())) },
        )
        .unwrap();
    app.execute_accepted_command(
        registry.snapshot().accept("/second").unwrap().unwrap(),
        None,
    )
    .await;
    finish_one_command(&mut app).await;
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.text_content().contains("second completed"))
    );
    app.submit_prompt(prompt_submission("parent remains active"))
        .await;
    wait_for_active_session_entry(&mut app).await;
    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: "parent stream remains responsive".into(),
    })));
    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();

    assert_eq!(app.pending_human_commands.len(), 1);
    assert!(
        app.controller().is_busy(),
        "commands must not cancel the parent turn"
    );
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
    assert_eq!(app.pending_human_commands.len(), 1);
    finish_one_command(&mut app).await;
    assert!(app.pending_human_commands.is_empty());
    assert!(
        app.controller().is_busy(),
        "command cancellation is independent of the parent"
    );
    release.notify_one();
    app.controller().cancel();
    drain_until_idle(&mut app).await;
}

async fn finish_one_command(app: &mut App) {
    loop {
        let event = tokio::time::timeout(Duration::from_secs(2), app.events.next())
            .await
            .unwrap()
            .unwrap();
        let finished = matches!(event, Event::App(AppEvent::HumanCommandFinished { .. }));
        app.handle_event(event).await.unwrap();
        if finished {
            break;
        }
    }
}
