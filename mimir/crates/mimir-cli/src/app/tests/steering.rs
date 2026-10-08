use super::super::*;
use super::support::*;

#[tokio::test]
async fn steering_submission_releases_ownership_in_either_receipt_order() {
    for (receipt_first, apply_before_receipt) in [(true, false), (false, false), (false, true)] {
        let temp = tempfile::tempdir().unwrap();
        let mut config = crate::session::SessionConfig::with_id(temp.path(), "receipt-order");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        let mut app = App::new_with_session_config(EventHandler::new_for_test(), config);
        let controller = app.controller().clone();
        let lease = controller.acquire_prompt().unwrap();
        app.enqueue_realtime_follow_up(prompt_submission("receipt order guidance"));
        let id = app
            .pending_follow_up_submissions
            .keys()
            .next()
            .unwrap()
            .clone();
        let receive_acknowledgement = async |app: &mut App| {
            loop {
                let update = app.updates.recv().await.unwrap();
                let accepted = matches!(
                    update.1,
                    crate::runtime::controller::SessionUpdate::FollowUpAccepted { .. }
                );
                app.apply_session_update(Ok(update)).await;
                if accepted {
                    break;
                }
            }
        };
        if receipt_first {
            receive_acknowledgement(&mut app).await;
        }
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let event = app.events.next().await.unwrap();
                let finished = matches!(
                    &event,
                    Event::App(crate::app::events::AppEvent::FollowUpSubmissionFinished { .. })
                );
                app.handle_event(event).await.unwrap();
                if finished {
                    break;
                }
            }
        })
        .await
        .unwrap();
        if apply_before_receipt {
            assert_eq!(controller.follow_ups.claim_realtime().len(), 1);
            controller.follow_ups.mark_applied(&id).unwrap();
            app.handle_steering_applied(Some(&id), "receipt order guidance");
        }
        if !receipt_first {
            receive_acknowledgement(&mut app).await;
        }
        assert!(app.pending_follow_up_submissions.is_empty());
        if apply_before_receipt {
            assert!(app.state.transcript.pending_inputs().is_empty());
            assert_eq!(app.state.transcript.turns.len(), 1);
            assert_eq!(
                app.state.transcript.turns[0].text_content(),
                "receipt order guidance"
            );
        } else {
            assert_eq!(app.state.transcript.pending_inputs().len(), 1);
        }
        app.cancel_pending_follow_ups().await;
        assert!(app.state.transcript.pending_inputs().is_empty());
        assert!(controller.follow_ups.pending_guidance().is_empty());
        drop(lease);
        controller.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn lost_acceptance_does_not_retain_submission_or_lose_queued_preview() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "lost-acceptance");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), config);
    let controller = app.controller().clone();
    let lease = controller.acquire_prompt().unwrap();
    app.enqueue_realtime_follow_up(prompt_submission("keep this exact queued guidance"));
    let id = app
        .pending_follow_up_submissions
        .keys()
        .next()
        .unwrap()
        .clone();
    loop {
        let event = app.events.next().await.unwrap();
        let finished = matches!(
            &event,
            Event::App(crate::app::events::AppEvent::FollowUpSubmissionFinished { .. })
        );
        app.handle_event(event).await.unwrap();
        if finished {
            break;
        }
    }
    for _ in 0..300 {
        controller.display("bounded suffix overflow");
    }
    let update = app.updates.recv().await;
    assert!(matches!(
        &update,
        Err(tokio::sync::broadcast::error::RecvError::Lagged(_))
    ));
    app.apply_session_update(update).await;
    assert!(app.pending_follow_up_submissions.is_empty());
    assert_eq!(app.state.transcript.pending_inputs().len(), 1);
    assert_eq!(app.state.transcript.pending_inputs()[0].command_id(), id);
    assert_eq!(
        app.state.transcript.pending_inputs()[0].text(),
        "keep this exact queued guidance"
    );
    let projection = controller.projection().await.unwrap();
    app.apply_session_projection(&projection);
    assert_eq!(app.state.transcript.pending_inputs().len(), 1);
    let input = controller.follow_ups.front().unwrap().into_input();
    assert!(controller.cancel_request(&id).await.unwrap());
    app.apply_session_update(Ok((None, crate::runtime::controller::SessionUpdate::State)))
        .await;
    assert!(app.state.transcript.pending_inputs().is_empty());
    app.apply_session_update(Ok((
        None,
        crate::runtime::controller::SessionUpdate::FollowUpAccepted {
            input: Arc::new(input),
        },
    )))
    .await;
    assert!(app.state.transcript.pending_inputs().is_empty());
    drop(lease);
    controller.shutdown().await.unwrap();
}

#[tokio::test]
async fn failed_steering_preserves_attachments_and_does_not_replace_a_newer_draft() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "failed-steering");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    std::fs::create_dir_all(&config.dir).unwrap();
    let mut app = App::new_with_session_config(EventHandler::new_for_test(), config);
    let controller = app.controller().clone();
    let lease = controller.acquire_prompt().unwrap();
    app.state.insert_str("original steering ");
    app.state
        .insert_image(test_image_source("attachment-bytes"));
    let prompt = app.state.prompt.submit().unwrap();
    let original = prompt.clone();
    let saved = temp.path().join("saved");
    std::fs::rename(temp.path().join("sessions"), &saved).unwrap();
    std::fs::write(temp.path().join("sessions"), "not a directory").unwrap();
    app.enqueue_realtime_follow_up(prompt);
    app.state.insert_str("newer draft");
    tokio::time::timeout(Duration::from_secs(2), async {
        while !app.pending_follow_up_submissions.is_empty() {
            let event = app.events.next().await.unwrap();
            app.handle_event(event).await.unwrap();
        }
    })
    .await
    .unwrap();
    assert_eq!(app.state.prompt.text(), "newer draft");
    assert!(app.state.transcript.pending_inputs().is_empty());
    assert_eq!(app.failed_follow_ups.len(), 1);
    assert_eq!(app.failed_follow_ups[0].1, original);
    app.state.prompt.clear();
    app.restore_failed_follow_up();
    assert_eq!(app.state.prompt.prepare_submission().unwrap(), original);
    assert_eq!(app.state.prompt.image_count(), 1);
    assert!(app.failed_follow_ups.is_empty());
    std::fs::remove_file(temp.path().join("sessions")).unwrap();
    std::fs::rename(saved, temp.path().join("sessions")).unwrap();
    drop(lease);
    controller.shutdown().await.unwrap();
}
