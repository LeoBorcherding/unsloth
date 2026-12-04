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
async fn busy_command_menus_offer_native_observability_and_extensions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("keep working")).await;
    wait_for_active_session_entry(&mut app).await;

    for inline in [true, false] {
        if inline {
            app.open_command_menu();
        } else {
            app.open_commands();
        }
        let (Overlay::CommandMenu(menu) | Overlay::Commands(menu)) = &app.state.view.overlay else {
            panic!("expected commands");
        };
        let names: Vec<_> = menu
            .filtered_commands()
            .into_iter()
            .map(|item| item.name)
            .collect();
        assert_eq!(
            names,
            ["agents", "stats", "extensions", "plugins", "warnings"]
        );
    }
    app.controller().cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn busy_guest_command_is_listed_and_runs_without_interrupting_stream() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    let _registration = app
        .controller()
        .add_test_command("loop", CommandOutcome::Display("loop command ran".into()));
    app.submit_prompt(prompt_submission("keep working")).await;
    wait_for_active_session_entry(&mut app).await;

    for inline in [true, false] {
        if inline {
            app.open_command_menu();
        } else {
            app.open_commands();
        }
        let (Overlay::CommandMenu(menu) | Overlay::Commands(menu)) = &app.state.view.overlay else {
            panic!("expected commands");
        };
        let names: Vec<_> = menu
            .filtered_commands()
            .into_iter()
            .map(|item| item.name)
            .collect();
        assert!(names.iter().any(|name| name == "loop"));
        assert!(!names.iter().any(|name| name == "model"));
    }

    app.state.view.overlay = Overlay::None;
    app.submit_prompt(prompt_submission("/loop")).await;
    finish_one_command(&mut app).await;
    assert!(
        app.state
            .transcript
            .turns
            .iter()
            .any(|turn| turn.text_content().contains("loop command ran"))
    );
    assert!(app.controller().is_busy());
    assert!(!app.controller().has_queued_inputs());

    let snapshot = app.controller().command_snapshot().unwrap();
    let (generation, _) = snapshot
        .tui_menu_commands(true)
        .find(|(_, descriptor)| descriptor.name == "loop")
        .unwrap();
    app.execute_accepted_command(snapshot.accept_generation(generation, "").unwrap(), None)
        .await;
    finish_one_command(&mut app).await;
    assert!(app.controller().is_busy());
    assert!(!app.controller().has_queued_inputs());
    app.controller().cancel();
    drain_until_idle(&mut app).await;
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
async fn open_command_menus_follow_busy_and_idle_transitions() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    for inline in [true, false] {
        if inline {
            app.open_command_menu();
        } else {
            app.open_commands();
        }
        let (Overlay::CommandMenu(menu) | Overlay::Commands(menu)) = &app.state.view.overlay else {
            panic!("expected commands");
        };
        let idle_names: Vec<_> = menu
            .filtered_commands()
            .into_iter()
            .map(|item| item.name)
            .collect();
        assert!(idle_names.iter().any(|name| name == "quit"));
        assert!(idle_names.iter().any(|name| name == "model"));
        // Presentation can still be streaming after controller admission has ended.
        app.state.view.is_streaming = true;
        app.refresh_command_availability();
        let (Overlay::CommandMenu(menu) | Overlay::Commands(menu)) = &app.state.view.overlay else {
            panic!("expected commands");
        };
        assert_eq!(
            menu.filtered_commands()
                .iter()
                .map(|item| item.name.as_str())
                .collect::<Vec<_>>(),
            ["agents", "stats", "extensions", "plugins", "warnings"]
        );
        app.state.view.is_streaming = false;
        app.refresh_command_availability();
        let (Overlay::CommandMenu(menu) | Overlay::Commands(menu)) = &app.state.view.overlay else {
            panic!("expected commands");
        };
        assert_eq!(
            menu.filtered_commands()
                .into_iter()
                .map(|item| item.name)
                .collect::<Vec<_>>(),
            idle_names
        );
    }
}

#[tokio::test]
async fn busy_native_commands_cannot_be_typed_or_selected_from_idle_snapshot() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    let snapshot = app.controller().command_snapshot().unwrap();
    app.submit_prompt(prompt_submission("keep working")).await;
    wait_for_active_session_entry(&mut app).await;

    for (generation, descriptor) in snapshot.tui_menu_commands(false) {
        if matches!(
            descriptor.name.as_str(),
            "agents" | "stats" | "extensions" | "warnings" | "quit"
        ) {
            continue;
        }
        for name in std::iter::once(&descriptor.name).chain(&descriptor.aliases) {
            app.submit_prompt(prompt_submission(&format!("/{name}")))
                .await;
            assert!(matches!(app.state.view.overlay, Overlay::None));
        }
        app.execute_accepted_command(snapshot.accept_generation(generation, "").unwrap(), None)
            .await;
        assert!(!app.controller().has_queued_inputs());
        assert!(app.controller().is_busy());
    }
    app.controller().cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn busy_guest_command_is_rejected_before_callback_even_when_named_stats() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    let registry = HumanCommandRegistry::new();
    let called = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _registration = registry
        .add(
            CommandOwner::guest("test.commands", "activation"),
            CommandDescriptor::new("stats", "guest stats", CommandArgument::None, 0)
                .aliases(["quit"]),
            {
                let called = called.clone();
                move |_| {
                    called.store(true, std::sync::atomic::Ordering::SeqCst);
                    async { Ok(CommandOutcome::Handled) }
                }
            },
        )
        .unwrap();
    let snapshot = registry.snapshot();
    app.submit_prompt(prompt_submission("keep working")).await;
    wait_for_active_session_entry(&mut app).await;
    for text in [
        "/stats",
        "/quit",
        "/test.commands:stats",
        "/test.commands:quit",
    ] {
        app.execute_accepted_command(snapshot.accept(text).unwrap().unwrap(), None)
            .await;
        assert!(app.pending_human_commands.is_empty());
        assert!(!called.load(std::sync::atomic::Ordering::SeqCst));
    }
    app.controller().cancel();
    drain_until_idle(&mut app).await;
    app.execute_accepted_command(snapshot.accept("/stats").unwrap().unwrap(), None)
        .await;
    finish_one_command(&mut app).await;
    assert!(called.load(std::sync::atomic::Ordering::SeqCst));
}

#[tokio::test]
async fn quit_during_plugin_submitted_stream_stays_frontend_native() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    // Use the same controller submission path as a scheduled plugin prompt.
    app.controller()
        .submit(
            mimir_agent::RunInput::new("scheduled loop tick"),
            crate::runtime::controller::InputDelivery::Start,
        )
        .await
        .unwrap();
    wait_for_active_session_entry(&mut app).await;
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);

    app.submit_prompt(prompt_submission("/quit")).await;
    assert!(
        !app.controller().has_queued_inputs(),
        "frontend quit must never become queued model input"
    );
    assert!(app.state.transcript.turns.iter().all(|turn| {
        !turn
            .text_content()
            .contains("frontend-specific command reached session dispatch")
            && turn.text_content() != "/quit"
    }));
    let event = tokio::time::timeout(Duration::from_secs(1), app.events.next())
        .await
        .expect("busy quit must emit the native shutdown event")
        .unwrap();
    assert!(matches!(event, Event::App(AppEvent::Quit)));
    app.handle_event(event).await.unwrap();
    assert!(app.state.view.should_quit);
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

#[tokio::test]
async fn handled_command_emits_no_output() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let registry = HumanCommandRegistry::new();
    let _registration = registry
        .add(
            CommandOwner::guest("test.commands", "activation"),
            CommandDescriptor::new("handled", "handled", CommandArgument::None, 0),
            |_| async { Ok(CommandOutcome::Handled) },
        )
        .unwrap();
    let before = app.state.transcript.turns.len();
    app.execute_accepted_command(
        registry.snapshot().accept("/handled").unwrap().unwrap(),
        None,
    )
    .await;
    finish_one_command(&mut app).await;
    assert_eq!(app.state.transcript.turns.len(), before);
    assert!(!app.controller().is_busy());
}

#[tokio::test]
async fn late_command_result_cannot_update_replacement_controller() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let old = std::sync::Arc::downgrade(app.controller());
    let token = app.controller().command_token();
    app.pending_human_commands.insert(
        "late".into(),
        PendingHumanCommand {
            cancellation: token,
            prompt: None,
        },
    );
    let mut replacement = App::new_with_events(EventHandler::new_for_test());
    std::mem::swap(&mut app.attachment, &mut replacement.attachment);
    let before = app.state.transcript.turns.len();
    app.handle_app_event(AppEvent::HumanCommandFinished {
        id: "late".into(),
        session: old,
        result: Ok(crate::runtime::controller::CommandCompletion::Display(
            "stale result".into(),
        )),
    })
    .await
    .unwrap();
    assert_eq!(app.state.transcript.turns.len(), before);
    assert!(app.pending_human_commands.is_empty());
}

#[tokio::test]
async fn busy_palette_selection_follows_the_command_when_the_request_finishes() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_commands();
    app.state.view.is_streaming = true;
    app.refresh_command_availability();
    let selected = |app: &App| {
        let Overlay::Commands(menu) = &app.state.view.overlay else {
            panic!("expected commands");
        };
        menu.selected_command().map(|command| command.name)
    };
    while selected(&app).as_deref() != Some("warnings") {
        app.handle_key_events(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))
            .await
            .unwrap();
    }

    // The request finishes before the idle menu is drawn; Enter still means /warnings.
    app.state.view.is_streaming = false;
    let session_id = app.session_id().to_owned();
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(
        matches!(app.state.view.overlay, Overlay::Warnings(_)),
        "{:?}",
        std::mem::discriminant(&app.state.view.overlay)
    );
    assert!(!app.transition_pending());
    assert_eq!(app.session_id(), session_id);
}

#[tokio::test]
async fn palette_enter_does_not_run_a_fallback_when_the_highlighted_command_is_withdrawn() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    app.open_commands();
    let selected = |app: &App| {
        let Overlay::Commands(menu) = &app.state.view.overlay else {
            panic!("expected commands");
        };
        menu.selected_command().map(|command| command.name)
    };
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    while selected(&app).as_deref() != Some("model") {
        app.handle_key_events(key(KeyCode::Down)).await.unwrap();
    }

    // A request starts before the busy menu is drawn; /model is withdrawn under the highlight.
    app.state.view.is_streaming = true;
    let session_id = app.session_id().to_owned();
    app.handle_key_events(key(KeyCode::Enter)).await.unwrap();
    assert!(
        matches!(app.state.view.overlay, Overlay::Commands(_)),
        "{:?}",
        std::mem::discriminant(&app.state.view.overlay)
    );
    assert_eq!(selected(&app), None);
    assert!(!app.transition_pending());
    assert_eq!(app.session_id(), session_id);

    // The highlighted command returns with idle availability.
    app.state.view.is_streaming = false;
    app.refresh_command_availability();
    assert_eq!(selected(&app).as_deref(), Some("model"));

    // While busy, navigation highlights a row again and Enter runs it.
    app.state.view.is_streaming = true;
    app.refresh_command_availability();
    assert_eq!(selected(&app), None);
    app.handle_key_events(key(KeyCode::Down)).await.unwrap();
    assert_eq!(selected(&app).as_deref(), Some("agents"));
    app.handle_key_events(key(KeyCode::Enter)).await.unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::Agents(_)));
}
