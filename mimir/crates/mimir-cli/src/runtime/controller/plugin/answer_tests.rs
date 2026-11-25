use super::*;
use mimir_tools::ask_user::{AskUserOption, AskUserQuestion};
use tokio_util::sync::CancellationToken;

fn question() -> AskUserQuestion {
    AskUserQuestion {
        id: "path".into(),
        prompt: "Which path?".into(),
        allow_multiple: false,
        options: vec![
            AskUserOption {
                label: "src".into(),
                description: "Source folder".into(),
            },
            AskUserOption {
                label: "tests".into(),
                description: "Test folder".into(),
            },
        ],
    }
}
fn answers() -> Vec<api::Answer> {
    vec![api::Answer {
        question_id: "path".into(),
        selected_options: vec!["src".into()],
        freeform_text: Some("  exact note  ".into()),
        none_of_above: false,
    }]
}
fn controller(
    runtime: &RuntimeHost,
    config: crate::session::SessionConfig,
) -> Arc<super::super::SessionController> {
    Arc::new(super::super::SessionController::new(
        runtime.clone(),
        crate::runtime::SessionHost::for_test(config),
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ))
}

#[tokio::test]
async fn answers_match_execution_question_and_incarnation_without_consuming_a_successor() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = crate::session::SessionConfig::with_id(temp.path(), "question-safety");
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let live = controller(&runtime, config.clone());
    let access = SessionAccess::Ambient(Arc::downgrade(&live));
    let tools = live.user_requests.lock().unwrap().clone().unwrap();
    let lease = live.acquire_prompt().unwrap();
    let mut wait = tools.begin_ask_user(vec![question()]).unwrap();
    let id = wait.request().id.clone();
    let state = access.state().await.unwrap();
    assert_eq!(state.active_request.as_deref(), Some(lease.id()));
    assert_eq!(state.user_request.unwrap().id, id);
    assert!(access.approval_details(&id).unwrap().is_none());

    for (execution, pending) in [("wrong", id.as_str()), (lease.id(), "wrong")] {
        assert!(access.answer(execution, pending, answers()).is_err());
        assert_eq!(tools.pending_user_request().unwrap().id, id);
    }
    let mut invalid = answers();
    invalid[0].selected_options = vec!["unknown".into()];
    assert!(access.answer(lease.id(), &id, invalid).is_err());
    assert_eq!(tools.pending_user_request().unwrap().id, id);
    access.answer(lease.id(), &id, answers()).unwrap();
    assert!(tools.pending_user_request().is_none());
    assert!(
        access.answer(lease.id(), &id, answers()).is_err(),
        "never accepted twice"
    );
    let response = (&mut wait).await.unwrap();
    assert_eq!(
        response.answers[0].freeform_text.as_deref(),
        Some("  exact note  ")
    );
    assert_eq!(wait.accepted_request_id(), Some(lease.id()));

    let newer = tools
        .begin_tool_approval(
            vec![question()],
            mimir_tools::ask_user::ToolApprovalDetails {
                tool: "shell".into(),
                cwd: "/project".into(),
                reason: "Run the tests".into(),
                input_json: Some(r#"{"command":"cargo test"}"#.into()),
            },
        )
        .unwrap();
    let newer_id = newer.request().id.clone();
    assert!(access.approval_details(&id).unwrap().is_none());
    let detail = access.approval_details(&newer_id).unwrap().unwrap();
    assert_eq!(
        detail.input_json.as_deref(),
        Some(r#"{"command":"cargo test"}"#)
    );
    assert!(access.answer(lease.id(), &id, answers()).is_err());
    drop(wait);
    assert_eq!(tools.pending_user_request().unwrap().id, newer_id);
    assert!(live.cancel_request(lease.id()).await.unwrap());
    assert!(
        access.answer(lease.id(), &newer_id, answers()).is_err(),
        "Stop closes answer admission before waiter cleanup"
    );
    assert_eq!(tools.pending_user_request().unwrap().id, newer_id);
    let old_execution = lease.id().to_owned();
    drop(lease);
    let successor = live.acquire_prompt().unwrap();
    assert!(access.answer(&old_execution, &newer_id, answers()).is_err());
    assert_eq!(tools.pending_user_request().unwrap().id, newer_id);
    drop(newer);
    drop(successor);

    // A retained old handle cannot retarget a fresh same-ID incarnation.
    live.retire();
    live.shutdown().await.unwrap();
    let replacement = controller(&runtime, config);
    let fresh = SessionAccess::Ambient(Arc::downgrade(&replacement));
    let lease = replacement.acquire_prompt().unwrap();
    let fresh_tools = replacement.user_requests.lock().unwrap().clone().unwrap();
    let fresh_wait = fresh_tools.begin_ask_user(vec![question()]).unwrap();
    assert!(
        access
            .answer(lease.id(), &fresh_wait.request().id, answers())
            .is_err()
    );
    assert_eq!(
        fresh_tools.pending_user_request().unwrap().id,
        fresh_wait.request().id
    );
    fresh
        .answer(lease.id(), &fresh_wait.request().id, answers())
        .unwrap();
    assert!(fresh_wait.await.is_ok());
    drop(lease);
    replacement.retire();
    replacement.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}
