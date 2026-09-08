use super::super::*;
use super::support::*;
use crate::commands::{
    CommandArgument, CommandDescriptor, CommandOutcome, CommandOwner, HumanCommandRegistry,
};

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
    app.submit_prompt(prompt_submission("parent remains active"))
        .await;
    wait_for_active_session_entry(&mut app).await;
    assert!(app.controller().is_busy());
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
    app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
        index: 0,
        text: "parent stream remains responsive".into(),
    })));
    app.handle_key_events(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE))
        .await
        .unwrap();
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
    assert_eq!(app.pending_human_commands.len(), 1);
    assert!(
        app.controller().is_busy(),
        "commands must not cancel the parent turn"
    );
    app.handle_app_event(AppEvent::Cancel).await.unwrap();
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
    app.pending_human_commands
        .insert("late".into(), token.drop_guard());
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
