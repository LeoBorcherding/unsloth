use super::super::*;
use super::support::*;
use crate::state::{ExtensionPage, ExtensionsOverlay};

async fn completion(app: &mut App) {
    let Event::App(event @ AppEvent::ExtensionsFinished { .. }) =
        tokio::time::timeout(Duration::from_secs(3), app.events.next())
            .await
            .expect("inventory must not wait for a turn")
            .unwrap()
    else {
        panic!("extension completion");
    };
    app.handle_app_event(event).await.unwrap();
}

#[tokio::test]
async fn typed_extensions_opens_and_browses_while_agent_is_streaming() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let memory = app.memory.clone();
    attach_pending_agent_with_memory(&mut app, memory);
    app.submit_prompt(prompt_submission("keep working")).await;
    wait_for_active_session_entry(&mut app).await;
    app.handle_key_events(KeyEvent::new(KeyCode::Char('/'), KeyModifiers::NONE))
        .await
        .unwrap();
    let area = ratatui::layout::Rect::new(0, 0, 120, 40);
    let mut buffer = ratatui::buffer::Buffer::empty(area);
    crate::ui::render_app_for_test(&mut app, area, &mut buffer);
    assert!(
        buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>()
            .contains("/extensions")
    );
    for character in "extensions".chars() {
        app.handle_key_events(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
            .await
            .unwrap();
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::Extensions(_)));
    completion(&mut app).await;
    assert!(app.controller().is_busy());
    let mut expected = String::new();
    for (index, (width, height)) in [(120, 40), (40, 15), (80, 24), (120, 40)]
        .into_iter()
        .enumerate()
    {
        app.handle_key_events(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
            .await
            .unwrap();
        let token = format!("phase-{index} ");
        expected.push_str(&token);
        app.handle_agent_event(Some(SessionEvent::Stream(StreamEvent::TextDelta {
            index: 0,
            text: token,
        })));
        let area = ratatui::layout::Rect::new(0, 0, width, height);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        crate::ui::render_app_for_test(&mut app, area, &mut buffer);
        assert!(matches!(app.state.view.overlay, Overlay::Extensions(_)));
        assert!(!app.state.view.is_cancelling_stream());
        let parts = app.state.transcript.progressing_parts();
        assert!(matches!(parts, [TurnPart::Text(text)] if text.content() == expected));
    }
    app.handle_key_events(KeyEvent::new(KeyCode::Escape, KeyModifiers::NONE))
        .await
        .unwrap();
    assert!(matches!(app.state.view.overlay, Overlay::None));
    assert!(app.controller().is_busy());
    assert!(app.state.view.is_streaming);
    assert!(!app.state.view.is_cancelling_stream());
    app.drain_extension_tasks().await;
    let area = ratatui::layout::Rect::new(0, 0, 120, 40);
    let mut buffer = ratatui::buffer::Buffer::empty(area);
    crate::ui::render_app_for_test(&mut app, area, &mut buffer);
    let rendered = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect::<String>();
    assert_eq!(
        rendered.matches(expected.trim_end()).count(),
        1,
        "{rendered}"
    );
    app.controller().cancel();
    drain_until_idle(&mut app).await;
}

#[tokio::test]
async fn extensions_failed_save_retains_draft_and_shutdown_joins_accepted_work() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let mut manager = ExtensionsOverlay::loading();
    manager.edit(crate::extensions::edit::ExtensionEdit::InstallPlugin);
    manager.insert_paste_text("/does-not-exist/mimir-extension-test");
    app.state.view.overlay = Overlay::Extensions(Box::new(manager));
    app.run_extension_action(crate::state::ExtensionAction::Save);
    completion(&mut app).await;
    let Overlay::Extensions(manager) = &app.state.view.overlay else {
        panic!("extensions");
    };
    assert!(manager.error.is_some());
    assert!(matches!(manager.page, ExtensionPage::Editor { .. }));
    app.open_extensions();
    app.state.view.overlay = Overlay::None;
    app.drain_extension_tasks().await;
    assert!(app.extension_tasks.is_empty());
    assert!(matches!(app.state.view.overlay, Overlay::None));
}
