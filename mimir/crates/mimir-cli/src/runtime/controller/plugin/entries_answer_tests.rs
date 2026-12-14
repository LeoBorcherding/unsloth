use super::*;
use mimir_tools::{
    Tool,
    ask_user::{AskUserQuestionTool, RequestPublisher},
};

/// One model-driven question, optionally holding its following inference open.
struct QuestionProvider {
    continuation: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
}

#[async_trait::async_trait]
impl mimir_provider::Provider for QuestionProvider {
    fn name(&self) -> &'static str {
        "question-regression"
    }

    fn context_window(&self, _: &str) -> u64 {
        32_768
    }

    fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
        mimir_provider::ProviderCapabilities::default()
    }

    async fn complete(
        &self,
        request: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        if request
            .messages
            .iter()
            .any(|message| matches!(message, Message::ToolResult(_)))
        {
            let (entered, release) = self
                .continuation
                .as_ref()
                .expect("Stop must not resume inference after the question");
            entered.notify_one();
            release.notified().await;
            return mimir_provider::Provider::complete(
                &mimir_test_support::NoopProvider::new(),
                request,
            )
            .await;
        }
        let (sender, receiver) = tokio::sync::mpsc::channel(8);
        for event in [
            mimir_types::StreamEvent::MessageStart {
                id: "question-message".into(),
                model: "question-model".into(),
            },
            mimir_types::StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "tool_use".into(),
                id: Some("question-call".into()),
                name: Some("ask_user".into()),
                provider_data: serde_json::Value::Null,
            },
            mimir_types::StreamEvent::InputJsonDelta {
                index: 0,
                partial_json:
                    serde_json::json!({"questions":[{"id":"path","prompt":"Which path?"}]})
                        .to_string(),
            },
            mimir_types::StreamEvent::ContentBlockStop { index: 0 },
            mimir_types::StreamEvent::MessageDelta {
                stop_reason: Some(mimir_types::StopReason::ToolUse),
                usage: Some(mimir_types::Usage::default()),
            },
            mimir_types::StreamEvent::MessageStop,
        ] {
            sender.try_send(event).unwrap();
        }
        Ok(mimir_provider::CompletionStream::new(receiver))
    }
}

fn attach_question_agent(fixture: &Fixture, provider: QuestionProvider) {
    fixture.controller.attach_test_agent(Arc::new(
        mimir_agent::Agent::builder()
            .provider(provider)
            .tool_catalog(fixture.controller.tool_catalog.view())
            .session_id(&fixture.controller.session_id)
            .shared_memory(Arc::new(fixture.controller.memory.clone()))
            .tool_runtime(fixture.controller.tool_runtime.clone())
            .tool_extensions(fixture.controller.tool_extensions.clone())
            .agent_interception(fixture.controller.tool_interception.clone())
            .observation_broker(
                fixture.controller.observation_broker.clone(),
                fixture.controller.session_id.clone(),
                None,
            )
            .build()
            .unwrap(),
    ));
    fixture
        .controller
        .updates
        .checkpoint(SessionLeafTarget::Root);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn accepted_answer_and_cleared_waiting_state_arrive_before_provider_continuation_finishes() {
    let fixture = Fixture::new();
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    attach_question_agent(
        &fixture,
        QuestionProvider {
            continuation: Some((entered.clone(), release.clone())),
        },
    );
    let access = fixture.access();
    let mut view = access.open_view(api::ViewDetail::Full).unwrap();
    let request_id = access
        .prompt(
            api::Input {
                references: Vec::new(),
                subagent_mentions: Vec::new(),
                text: "Ask which path".into(),
                images: Vec::new(),
                skills: Vec::new(),
            },
            api::Delivery::Start,
            None,
        )
        .await
        .unwrap();
    let pending = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let api::ViewItem::State(state) = view.next().await.unwrap().item
                && let Some(pending) = state.user_requests.into_iter().next()
            {
                break pending;
            }
        }
    })
    .await
    .unwrap();
    let answers = vec![api::Answer {
        question_id: "path".into(),
        selected_options: Vec::new(),
        freeform_text: Some("accepted during active work".into()),
        none_of_above: false,
    }];
    access.answer(&pending.request.id, answers.clone()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), entered.notified())
        .await
        .unwrap();
    // The provider future is intentionally still held: state/view delivery may
    // not depend on acquiring the active host or on final provider output.
    let state = tokio::time::timeout(std::time::Duration::from_secs(3), access.state())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(state.active_request.as_deref(), Some(request_id.as_str()));
    assert!(state.user_requests.is_empty());
    let expected = serde_json::to_value(api::AcceptedAnswer {
        request_id: request_id.clone(),
        questions: Some(pending.request.questions),
        user_request_id: pending.request.id,
        answers,
    })
    .unwrap();
    let mut cleared = false;
    let mut accepted = false;
    let mut checkpoint = false;
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        while !(cleared && accepted && checkpoint) {
            match view.next().await.unwrap().item {
                api::ViewItem::State(state) => {
                    cleared |= state.active_request.as_deref() == Some(request_id.as_str())
                        && state.user_requests.is_empty();
                }
                api::ViewItem::Observation(observed) => {
                    if let Some(answer) = observed.answer {
                        assert!(!accepted, "the answer is emitted once");
                        assert_eq!(serde_json::to_value(answer).unwrap(), expected);
                        accepted = true;
                    }
                }
                api::ViewItem::Checkpoint(cut) => {
                    // Native commits result blocks before publishing ToolFinished.
                    // Verify the cut contains the receipt instead of assuming a
                    // checkpoint must follow its live observation.
                    let saved = access
                        .read_entries(api::EntrySelection {
                            cut: cut.cut,
                            anchor: api::EntryAnchor::Latest,
                            max_entries: 16,
                            max_bytes: 128 * 1024,
                        })
                        .await
                        .unwrap();
                    checkpoint |= saved.entries.iter().any(|entry| {
                        matches!(entry, api::PageEntry::Entry(entry)
                            if entry.answer.as_ref().is_some_and(|answer|
                                serde_json::to_value(answer).unwrap() == expected))
                    });
                }
                api::ViewItem::Completed(_) => panic!("provider continuation is still held"),
                _ => {}
            }
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "view stalled: cleared={cleared}, accepted={accepted}, durable_checkpoint={checkpoint}"
        )
    });
    let page = fixture.latest(16).await;
    let saved = page
        .entries
        .iter()
        .filter_map(|entry| match entry {
            api::PageEntry::Entry(entry) => entry
                .answer
                .as_ref()
                .map(|answer| serde_json::to_value(answer).unwrap()),
            api::PageEntry::Oversized(_) => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        saved,
        vec![expected],
        "answer is durable before provider final output"
    );
    release.notify_one();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let api::ViewItem::Completed(completed) = view.next().await.unwrap().item
                && completed.request_id == request_id
            {
                break;
            }
        }
    })
    .await
    .unwrap();
    fixture.close().await;
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
)]
async fn accepted_answer_survives_stop_in_post_execution_as_live_saved_and_restored_metadata() {
    let fixture = Fixture::new();
    let entered = Arc::new(tokio::sync::Notify::new());
    let blocked = entered.clone();
    let _listener = fixture
        .controller
        .tool_interception
        .intercept_tool_post_execution(
            mimir_agent::InterceptionOwner::native("blocked-question-post-execution"),
            mimir_agent::InterceptionPlacement::Normal,
            move |completed| {
                let blocked = blocked.clone();
                async move {
                    assert!(
                        !completed.result.is_error,
                        "the native waiter already accepted"
                    );
                    assert!(
                        mimir_tools::ask_user::AskUserResponse::from_details(
                            &completed.result.details()
                        )
                        .is_some()
                    );
                    blocked.notify_one();
                    std::future::pending().await
                }
            },
        );
    attach_question_agent(&fixture, QuestionProvider { continuation: None });
    let access = fixture.access();
    let mut view = access.open_view(api::ViewDetail::Full).unwrap();
    let request_id = access
        .prompt(
            api::Input {
                references: Vec::new(),
                subagent_mentions: Vec::new(),
                text: "Ask which path".into(),
                images: Vec::new(),
                skills: Vec::new(),
            },
            api::Delivery::Start,
            None,
        )
        .await
        .unwrap();
    let pending = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let Some(pending) = access
                .state()
                .await
                .unwrap()
                .user_requests
                .into_iter()
                .next()
            {
                break pending;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let answers = vec![api::Answer {
        question_id: "path".into(),
        selected_options: Vec::new(),
        freeform_text: Some("  acknowledged before Stop  ".into()),
        none_of_above: false,
    }];
    access.answer(&pending.request.id, answers.clone()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), entered.notified())
        .await
        .unwrap();
    assert!(access.state().await.unwrap().user_requests.is_empty());
    assert!(access.answer(&pending.request.id, answers.clone()).is_err());
    assert!(
        fixture.latest(16).await.entries.iter().all(|entry| {
            !matches!(entry, api::PageEntry::Entry(entry) if entry.answer.is_some())
        }),
        "the blocked listener has not committed the answer yet"
    );
    // The published state must clear waiting while the runner is still blocked,
    // not only after terminal cleanup or a subsequent provider response.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let state = match view.next().await.unwrap().item {
                api::ViewItem::State(state) => state,
                api::ViewItem::Start(start) | api::ViewItem::Reset(start) => start.state,
                _ => continue,
            };
            if state.active_request.as_deref() == Some(request_id.as_str())
                && state.user_requests.is_empty()
            {
                break;
            }
        }
    })
    .await
    .unwrap();
    assert!(access.cancel_request(&request_id).await.unwrap());

    let expected = serde_json::to_value(api::AcceptedAnswer {
        request_id: request_id.clone(),
        user_request_id: pending.request.id.clone(),
        answers,
        questions: Some(pending.request.questions.clone()),
    })
    .unwrap();
    let mut live_answers = Vec::new();
    loop {
        let item = tokio::time::timeout(std::time::Duration::from_secs(5), view.next())
            .await
            .unwrap()
            .unwrap()
            .item;
        match item {
            api::ViewItem::Observation(observed) => {
                if let Some(answer) = observed.answer {
                    live_answers.push(serde_json::to_value(answer).unwrap());
                }
            }
            api::ViewItem::Completed(completed) if completed.request_id == request_id => break,
            _ => {}
        }
    }
    assert_eq!(
        live_answers,
        vec![expected.clone()],
        "one live accepted answer, despite downstream cancellation"
    );
    let state = access.state().await.unwrap();
    assert!(state.active_request.is_none() && state.user_requests.is_empty());
    assert!(access.answer(&pending.request.id, Vec::new()).is_err());
    let page = fixture.latest(16).await;
    let saved = page
        .entries
        .iter()
        .filter_map(|entry| match entry {
            api::PageEntry::Entry(entry) => entry
                .answer
                .as_ref()
                .map(|answer| serde_json::to_value(answer).unwrap()),
            api::PageEntry::Oversized(_) => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(saved, vec![expected.clone()], "one saved accepted answer");
    let native = fixture
        .controller
        .memory
        .resume_session(&fixture.controller.session_id)
        .await
        .unwrap();
    let results = native
        .display_items
        .iter()
        .filter_map(|entry| match &entry.item {
            mimir_memory::SessionDisplayItem::Message(Message::ToolResult(result)) => Some(result),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(results.len(), 1, "the question executed exactly once");
    assert!(
        results[0].is_error,
        "the interrupted tool remains a failure separately from its accepted answer"
    );
    assert_eq!(results[0].tool_name, "ask_user");

    let cut = fixture.cut().await;
    let mut config = crate::session::SessionConfig::with_id(fixture.temp.path(), "visible-entries");
    config.dir = fixture.temp.path().join("sessions");
    config.agent_dir = fixture.temp.path().join("agent");
    fixture.controller.retire();
    fixture.controller.shutdown().await.unwrap();
    let reopened = Arc::new(SessionController::new(
        fixture.runtime.clone(),
        SessionHost::for_test(config),
        Arc::new(Mutex::new(CancellationToken::new())),
    ));
    let restored = super::super::super::SessionAccess::Ambient(Arc::downgrade(&reopened))
        .read_entries(api::EntrySelection {
            cut,
            anchor: api::EntryAnchor::Latest,
            max_entries: 16,
            max_bytes: 128 * 1024,
        })
        .await
        .unwrap();
    let restored_answers = restored
        .entries
        .iter()
        .filter_map(|entry| match entry {
            api::PageEntry::Entry(entry) => entry
                .answer
                .as_ref()
                .map(|answer| serde_json::to_value(answer).unwrap()),
            api::PageEntry::Oversized(_) => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        restored_answers,
        vec![expected],
        "one restored accepted answer"
    );
    reopened.retire();
    reopened.shutdown().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}

#[tokio::test]
async fn accepted_answer_survives_native_journal_reopen_as_typed_public_metadata() {
    let fixture = Fixture::new();
    let lease = fixture.controller.acquire_prompt().unwrap();
    let execution = lease.id().to_owned();
    let ctx = fixture.controller.tool_runtime.context(
        lease.cancellation_token(),
        mimir_tools::Extensions::default(),
    );
    let (ready, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    ctx.extensions
        .insert(RequestPublisher(Arc::new(move |_, request| {
            ready.send(request).unwrap();
        })));
    let task = tokio::spawn(async move {
        AskUserQuestionTool
            .execute(
                serde_json::json!({"questions":[{"id":"path","prompt":"Which path?"}]}),
                &ctx,
            )
            .await
    });
    let pending = tokio::time::timeout(std::time::Duration::from_secs(3), receiver.recv())
        .await
        .unwrap()
        .unwrap();
    fixture
        .access()
        .answer(
            &pending.id,
            vec![api::Answer {
                question_id: "path".into(),
                selected_options: Vec::new(),
                freeform_text: Some("  exact accepted answer  ".into()),
                none_of_above: false,
            }],
        )
        .unwrap();
    let result = task.await.unwrap();
    assert!(!result.is_error);
    let mut details = result.metadata.unwrap();
    details["private_runtime"] = serde_json::json!("PRIVATE_SECRET");
    fixture
        .messages(&[Message::tool_result_with_details(
            "call",
            "ask_user",
            mimir_types::ToolResultContent::Text(result.content),
            false,
            details,
        )])
        .await;
    let cut = fixture.cut().await;
    let page = fixture.latest(8).await;
    let api::PageEntry::Entry(entry) = page.entries.last().unwrap() else {
        panic!("saved answer")
    };
    let answer = entry.answer.as_ref().unwrap();
    assert_eq!(answer.request_id, execution);
    assert_eq!(answer.user_request_id, pending.id);
    assert_eq!(
        answer.answers[0].freeform_text.as_deref(),
        Some("  exact accepted answer  ")
    );
    assert!(
        !serde_json::to_string(answer)
            .unwrap()
            .contains("PRIVATE_SECRET")
    );
    let original = serde_json::to_value(answer).unwrap();
    drop(lease);

    // A fresh store and controller reconstruct the same public answer; no plugin
    // receipt or frontend-owned history participates in this read.
    let mut config = crate::session::SessionConfig::with_id(fixture.temp.path(), "visible-entries");
    config.dir = fixture.temp.path().join("sessions");
    config.agent_dir = fixture.temp.path().join("agent");
    fixture.controller.retire();
    fixture.controller.shutdown().await.unwrap();
    let reopened = Arc::new(SessionController::new(
        fixture.runtime.clone(),
        SessionHost::for_test(config),
        Arc::new(Mutex::new(CancellationToken::new())),
    ));
    let access = super::super::super::SessionAccess::Ambient(Arc::downgrade(&reopened));
    let page = access
        .read_entries(api::EntrySelection {
            cut,
            anchor: api::EntryAnchor::Latest,
            max_entries: 8,
            max_bytes: 128 * 1024,
        })
        .await
        .unwrap();
    let api::PageEntry::Entry(entry) = page.entries.last().unwrap() else {
        panic!("restored answer")
    };
    assert_eq!(
        serde_json::to_value(entry.answer.as_ref().unwrap()).unwrap(),
        original
    );
    reopened.retire();
    reopened.shutdown().await.unwrap();
    fixture.runtime.shutdown().await.unwrap();
}
