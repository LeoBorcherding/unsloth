//! Session Control prompt admission: a submission key names one request for the
//! whole conversation, and accepted work is announced to views.
use std::time::Duration;

use mimir_memory::{SessionAppendItem, SessionAppendParent, SessionLeafTarget};
use tokio_util::sync::CancellationToken;

use super::super::SessionController;
use super::*;

fn open(temp: &tempfile::TempDir, id: &str) -> (RuntimeHost, Arc<SessionController>) {
    let mut config = crate::session::SessionConfig::with_id(temp.path(), id);
    config.dir = temp.path().join("sessions");
    config.agent_dir = temp.path().join("agent");
    let runtime = RuntimeHost::new(
        crate::config::ConfigStore::from_agent_dir(&config.agent_dir),
        SessionFrontend::Headless,
    );
    let controller = Arc::new(SessionController::new(
        runtime.clone(),
        crate::runtime::SessionHost::for_test(config),
        Arc::new(std::sync::Mutex::new(CancellationToken::new())),
    ));
    (runtime, controller)
}

fn access(controller: &Arc<SessionController>) -> SessionAccess {
    SessionAccess::Ambient(Arc::downgrade(controller))
}

fn text(text: &str) -> api::Input {
    api::Input {
        references: Vec::new(),
        subagent_mentions: Vec::new(),
        text: text.into(),
        images: Vec::new(),
        skills: Vec::new(),
    }
}

async fn terminal(access: &SessionAccess, id: &str) -> api::RequestStatus {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let state = access.state().await.unwrap();
            if let Some(request) = state.requests.iter().find(|request| request.id == id)
                && !matches!(
                    request.status,
                    api::RequestStatus::Queued | api::RequestStatus::Running
                )
            {
                break request.status;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the request settles")
}

/// Every saved prompt record carrying `key`, from the whole journal.
async fn keyed_requests(controller: &SessionController, key: &str) -> Vec<String> {
    let mut ids = controller
        .memory
        .session_entries(&controller.session_id)
        .await
        .unwrap()
        .iter()
        .filter_map(|entry| entry.prompt_command())
        .filter(|command| command.submission_key.as_deref() == Some(key))
        .map(|command| command.command_id.clone())
        .collect::<Vec<_>>();
    ids.dedup();
    ids
}

async fn shutdown(runtime: RuntimeHost, controller: Arc<SessionController>) {
    controller.retire();
    controller.shutdown().await.unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn selected_subagent_catalog_and_durable_input_use_native_identity() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = open(&temp, "selected-subagent");
    controller
        .subagents()
        .set_types(vec![crate::subagents::runs::SubagentType {
            name: "explore".into(),
            description: "Native description".into(),
            plan_eligible: true,
            built_in: false,
            source: Some("PRIVATE_SOURCE".into()),
            effective_tools: vec!["read_file".into()],
            warning: None,
        }]);
    let session = access(&controller);
    let catalog = session.subagents().unwrap();
    assert_eq!(catalog.len(), 1);
    assert_eq!(catalog[0].name, "explore");
    assert_eq!(catalog[0].description, "Native description");
    assert!(catalog[0].plan_eligible);
    let mut input = text("é @explore");
    input.subagent_mentions.push(api::SubagentSelection {
        name: "unknown".into(),
        text_range: api::TextRange { start: 3, end: 11 },
    });
    assert!(matches!(
        session
            .prompt(input.clone(), api::Delivery::Start, Some("unknown".into()))
            .await,
        Err(SessionError::Invalid(_))
    ));
    assert!(keyed_requests(&controller, "unknown").await.is_empty());
    input.subagent_mentions[0].name = "explore".into();
    let id = session
        .prompt(input, api::Delivery::Start, Some("selected".into()))
        .await
        .unwrap();
    terminal(&session, &id).await;
    let entries = controller
        .memory
        .session_entries(&controller.session_id)
        .await
        .unwrap();
    let saved = entries
        .iter()
        .filter_map(|entry| entry.prompt_command())
        .find(|entry| entry.submission_key.as_deref() == Some("selected"))
        .unwrap();
    assert_eq!(saved.subagents.len(), 1);
    assert_eq!(saved.subagents[0].name, "explore");
    assert_eq!(saved.subagents[0].description, "Native description");
    assert_eq!(saved.subagents[0].text_range.as_ref().unwrap().start, 3);
    assert_eq!(saved.subagents[0].text_range.as_ref().unwrap().end, 11);
    assert!(
        controller.subagents().snapshots().is_empty(),
        "selection must not launch a child"
    );
    shutdown(runtime, controller).await;
    assert!(session.subagents().is_err());
}

#[tokio::test]
async fn a_saved_key_returns_its_request_before_new_input_is_checked() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = open(&temp, "keyed-images");
    controller
        .supports_images
        .store(true, std::sync::atomic::Ordering::Release);
    let session = access(&controller);
    let with_image = || api::Input {
        references: Vec::new(),
        subagent_mentions: Vec::new(),
        text: "describe this".into(),
        images: vec![mimir_plugin::session_control::Image {
            media_type: "image/png".into(),
            data: vec![1, 2, 3],
        }],
        skills: Vec::new(),
    };
    let first = session
        .prompt(with_image(), api::Delivery::Start, Some("client-7".into()))
        .await
        .unwrap();
    terminal(&session, &first).await;
    // The client lost the reply; meanwhile the session moved to a text-only model.
    controller
        .supports_images
        .store(false, std::sync::atomic::Ordering::Release);
    let repeated = session
        .prompt(with_image(), api::Delivery::Start, Some("client-7".into()))
        .await;
    assert_eq!(
        repeated.as_ref().ok(),
        Some(&first),
        "the saved key answers before the new input's images are checked: {repeated:?}"
    );
    assert!(matches!(
        session
            .prompt(with_image(), api::Delivery::Start, Some("client-8".into()))
            .await,
        Err(SessionError::Invalid(_))
    ));
    shutdown(runtime, controller).await;
}

#[tokio::test]
async fn keyed_rich_input_retains_exact_ranges_images_and_original_payload_after_retry() {
    use base64::Engine as _;
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = open(&temp, "keyed-rich-input");
    controller
        .supports_images
        .store(true, std::sync::atomic::Ordering::Release);
    let session = access(&controller);
    let mut bytes = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(1, 1)
        .write_to(&mut bytes, image::ImageFormat::Png)
        .unwrap();
    let bytes = bytes.into_inner();
    let input = || api::Input {
        references: Vec::new(),
        subagent_mentions: Vec::new(),
        text: "é @org.first:review".into(),
        images: vec![api::Image {
            media_type: "image/png".into(),
            data: bytes.clone(),
        }],
        skills: vec![api::SkillSelection {
            name: "org.first:review".into(),
            path: None,
            visible_text: "@org.first:review".into(),
            text_range: Some(api::TextRange { start: 3, end: 20 }),
        }],
    };
    let first = session
        .prompt(input(), api::Delivery::Start, Some("rich-key".into()))
        .await
        .unwrap();
    terminal(&session, &first).await;
    // Even an altered retry cannot replace the original accepted input. This is
    // native key semantics, not permission for a frontend to change its snapshot.
    let repeated = session
        .prompt(
            text("different payload"),
            api::Delivery::Start,
            Some("rich-key".into()),
        )
        .await
        .unwrap();
    assert_eq!(repeated, first);
    let entries = controller
        .memory
        .session_entries(&controller.session_id)
        .await
        .unwrap();
    let saved = entries
        .iter()
        .filter_map(|entry| entry.prompt_command())
        .filter(|command| command.submission_key.as_deref() == Some("rich-key"))
        .collect::<Vec<_>>();
    assert!(!saved.is_empty());
    for command in saved {
        assert_eq!(command.command_id, first);
        assert_eq!(command.text, "é @org.first:review");
        assert_eq!(command.skills.len(), 1);
        assert_eq!(command.skills[0].name, "org.first:review");
        assert_eq!(command.skills[0].text_range.as_ref().unwrap().start, 3);
        assert_eq!(command.skills[0].text_range.as_ref().unwrap().end, 20);
        assert_eq!(command.images.len(), 1);
        assert_eq!(
            command.images[0].source.media_type.as_deref(),
            Some("image/png")
        );
        assert_eq!(
            base64::engine::general_purpose::STANDARD
                .decode(command.images[0].source.data.as_deref().unwrap())
                .unwrap(),
            bytes
        );
    }
    shutdown(runtime, controller).await;
    // New controller incarnation: same saved request, no re-admission or new work.
    let (runtime, reopened) = open(&temp, "keyed-rich-input");
    let replay = access(&reopened)
        .prompt(input(), api::Delivery::Start, Some("rich-key".into()))
        .await
        .unwrap();
    assert_eq!(replay, first);
    assert_eq!(keyed_requests(&reopened, "rich-key").await, vec![first]);
    shutdown(runtime, reopened).await;
}

#[tokio::test]
async fn a_key_saved_before_a_rewind_still_names_its_request() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = open(&temp, "keyed-rewind");
    let session = access(&controller);
    let before = controller
        .memory
        .append_entries(
            &controller.session_id,
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(mimir_types::Message::user(
                "before",
            ))],
        )
        .await
        .unwrap()
        .entry_ids
        .remove(0);
    let first = session
        .prompt(
            text("run once"),
            api::Delivery::Start,
            Some("client-1".into()),
        )
        .await
        .unwrap();
    terminal(&session, &first).await;
    controller
        .memory
        .move_active_leaf(
            &controller.session_id,
            SessionLeafTarget::entry(&before),
            None,
        )
        .await
        .unwrap();
    assert!(
        session
            .state()
            .await
            .unwrap()
            .requests
            .iter()
            .all(|request| request.id != first),
        "the keyed request is off the active branch"
    );
    let repeated = session
        .prompt(
            text("run once"),
            api::Delivery::Start,
            Some("client-1".into()),
        )
        .await
        .unwrap();
    assert_eq!(repeated, first);
    assert_eq!(keyed_requests(&controller, "client-1").await, [first]);
    shutdown(runtime, controller).await;
}

/// A paused goal and an agent whose model call waits until cancelled.
fn paused_goal(controller: &SessionController) -> Arc<tokio::sync::Notify> {
    let started = Arc::new(tokio::sync::Notify::new());
    let mut host = controller.host_for_test();
    let agent = mimir_agent::Agent::builder()
        .provider(mimir_test_support::PendingProvider::signalling(
            started.clone(),
        ))
        .session_id(&host.config().id)
        .shared_memory(host.memory.clone())
        .build()
        .unwrap();
    host.session.attach_agent(Arc::new(agent));
    let crate::goal::GoalAction::Start(goal) = host
        .session
        .lower_goal(
            crate::commands::GoalCommand::Start {
                objective: "finish safely".into(),
                done_when: Vec::new(),
                max_rounds: None,
            },
            Some(mimir_agent::RunInput::new("finish safely")),
            None,
            None,
        )
        .unwrap()
    else {
        panic!("a goal starts");
    };
    host.session.commit_goal(goal);
    host.session
        .lower_goal(crate::commands::GoalCommand::Pause, None, None, None)
        .unwrap();
    started
}

#[tokio::test]
async fn a_keyed_goal_resume_keeps_its_key_while_running_after_cancel_and_after_reopening() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = open(&temp, "keyed-goal");
    let started = paused_goal(&controller);
    let session = access(&controller);
    let resume = || text("/goal resume");
    let id = session
        .prompt(resume(), api::Delivery::Start, Some("goal-key".into()))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    let retried = session
        .prompt(resume(), api::Delivery::Start, Some("goal-key".into()))
        .await;
    assert_eq!(
        retried.as_ref().ok(),
        Some(&id),
        "a retry while the resumed goal runs: {retried:?}"
    );
    assert!(session.cancel_request(&id).await.unwrap());
    terminal(&session, &id).await;
    assert_eq!(
        session
            .prompt(resume(), api::Delivery::Start, Some("goal-key".into()))
            .await
            .unwrap(),
        id,
        "a retry after cancellation"
    );
    let state = session.state().await.unwrap();
    let request = state
        .requests
        .iter()
        .find(|request| request.id == id)
        .unwrap();
    assert_eq!(request.submission_key.as_deref(), Some("goal-key"));
    shutdown(runtime, controller).await;

    let (runtime, reopened) = open(&temp, "keyed-goal");
    let session = access(&reopened);
    assert_eq!(
        session
            .prompt(resume(), api::Delivery::Start, Some("goal-key".into()))
            .await
            .unwrap(),
        id,
        "a retry after reopening"
    );
    assert_eq!(keyed_requests(&reopened, "goal-key").await, [id]);
    shutdown(runtime, reopened).await;
}

#[tokio::test]
async fn an_accepted_follow_up_reaches_views_as_queued_state_before_its_parent_ends() {
    let temp = tempfile::tempdir().unwrap();
    let (runtime, controller) = open(&temp, "queued-follow-up");
    let active = controller.acquire_prompt().unwrap();
    let session = access(&controller);
    let mut view = session.open_view(api::ViewDetail::Lifecycle).unwrap();
    assert!(matches!(
        view.next().await.unwrap().item,
        api::ViewItem::Start(_)
    ));
    let id = session
        .prompt(
            text("next"),
            api::Delivery::FollowUp,
            Some("client-2".into()),
        )
        .await
        .unwrap();
    let queued = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if let api::ViewItem::State(state) = view.next().await.unwrap().item
                && let Some(request) = state.requests.iter().find(|request| request.id == id)
            {
                break request.status;
            }
        }
    })
    .await;
    assert!(
        matches!(queued, Ok(api::RequestStatus::Queued)),
        "views learn of the queued follow-up while its parent runs: {queued:?}"
    );
    drop(active);
    shutdown(runtime, controller).await;
}
