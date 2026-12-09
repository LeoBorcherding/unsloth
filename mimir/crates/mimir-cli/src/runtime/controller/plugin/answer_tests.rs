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
async fn answers_match_the_pending_request_and_incarnation_without_consuming_another() {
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
    let tools = live.tool_runtime.state();
    let lease = live.acquire_prompt().unwrap();
    let mut wait = tools.begin_ask_user(vec![question()]);
    let id = wait.request().id.clone();
    let state = access.state().await.unwrap();
    assert_eq!(state.active_request.as_deref(), Some(lease.id()));
    assert_eq!(state.user_requests.len(), 1);
    assert_eq!(state.user_requests[0].request.id, id);
    assert!(matches!(
        state.user_requests[0].source,
        api::UserRequestSource::Main
    ));
    assert!(access.approval_details(&id).unwrap().is_none());

    assert!(access.answer("wrong", answers()).is_err());
    let mut invalid = answers();
    invalid[0].selected_options = vec!["unknown".into()];
    assert!(access.answer(&id, invalid).is_err());
    assert_eq!(tools.user_requests().pending()[0].id, id);
    access.answer(&id, answers()).unwrap();
    assert!(tools.user_requests().is_empty());
    assert!(
        access.answer(&id, answers()).is_err(),
        "never accepted twice"
    );
    let response = (&mut wait).await.unwrap();
    assert_eq!(
        response.answers[0].freeform_text.as_deref(),
        Some("  exact note  ")
    );
    assert_eq!(wait.accepted_request_id(), Some(lease.id()));

    let newer = tools.begin_tool_approval(
        vec![question()],
        mimir_tools::ask_user::ToolApprovalDetails {
            tool: "shell".into(),
            cwd: "/project".into(),
            reason: "Run the tests".into(),
            input_json: Some(r#"{"command":"cargo test"}"#.into()),
        },
    );
    let newer_id = newer.request().id.clone();
    assert!(access.approval_details(&id).unwrap().is_none());
    let detail = access.approval_details(&newer_id).unwrap().unwrap();
    assert_eq!(
        detail.input_json.as_deref(),
        Some(r#"{"command":"cargo test"}"#)
    );
    assert!(access.answer(&id, answers()).is_err());
    drop(wait);
    assert_eq!(tools.user_requests().pending()[0].id, newer_id);
    assert!(live.cancel_request(lease.id()).await.unwrap());
    assert!(
        access.answer(&newer_id, answers()).is_err(),
        "Stop closes answer admission before waiter cleanup"
    );
    assert_eq!(tools.user_requests().pending()[0].id, newer_id);
    drop(newer);
    drop(lease);

    // A retained old handle cannot retarget a fresh same-ID incarnation.
    live.retire();
    live.shutdown().await.unwrap();
    let replacement = controller(&runtime, config);
    let fresh = SessionAccess::Ambient(Arc::downgrade(&replacement));
    let lease = replacement.acquire_prompt().unwrap();
    let fresh_tools = replacement.tool_runtime.state();
    let fresh_wait = fresh_tools.begin_ask_user(vec![question()]);
    assert!(access.answer(&fresh_wait.request().id, answers()).is_err());
    assert_eq!(
        fresh_tools.user_requests().pending()[0].id,
        fresh_wait.request().id
    );
    fresh.answer(&fresh_wait.request().id, answers()).unwrap();
    assert!(fresh_wait.await.is_ok());
    drop(lease);
    replacement.retire();
    replacement.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}
