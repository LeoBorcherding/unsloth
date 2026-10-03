#[tokio::test]
async fn retained_context_keeps_provider_prefix_after_two_actual_tool_iterations() {
    let provider = TwoFastToolsThenEndProvider::default();
    let captured = provider.clone();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Agent::builder()
        .provider(provider)
        .tool(FastTool)
        .memory(memory.clone())
        .session_id("retained-prefix")
        .build()
        .unwrap();
    let output = run_agent(&agent, RunInput::new("perform two tool iterations"))
        .await
        .unwrap();
    assert_eq!(output.turns, 3);
    let requests = captured.requests();
    assert_eq!(requests.len(), 3);
    for pair in requests.windows(2) {
        assert_eq!(pair[0].instructions, pair[1].instructions);
        assert!(pair[1].instructions.request_local.is_none());
        assert_eq!(pair[0].tools, pair[1].tools);
        assert!(
            pair[1].messages.starts_with(&pair[0].messages),
            "an admitted prefix was rewritten"
        );
        assert!(
            pair[1].messages[pair[0].messages.len()..]
                .iter()
                .any(|message| matches!(message, Message::ToolResult(_)))
        );
    }
    let persisted = memory.load("retained-prefix").await.unwrap();
    // Store hydration adds admitted invocation metadata to assistant tool calls;
    // it must not change their model-visible text or any retained host update.
    let persisted_text: Vec<_> = persisted.iter().map(Message::model_text).collect();
    assert_eq!(
        persisted_text,
        agent
            .messages()
            .iter()
            .map(Message::model_text)
            .collect::<Vec<_>>()
    );
    assert!(
        persisted_text.starts_with(
            &requests[2]
                .messages
                .iter()
                .map(Message::model_text)
                .collect::<Vec<_>>()
        )
    );
    assert_eq!(
        crate::runner::retained_context::retained_messages(&persisted),
        crate::runner::retained_context::retained_messages(&agent.messages())
    );
    let updates = crate::runner::retained_context::retained_messages(&persisted);
    // Tool iterations that change no runtime fact add no update.
    assert_eq!(updates.len(), 1);
    assert!(updates[0].model_text().contains("<section name=\"mode\">"));
    for delta in &updates[1..] {
        assert!(
            !delta.model_text().contains("<section name=\"mode\">"),
            "unchanged mode was duplicated"
        );
        assert!(!delta.model_text().contains("current request only"));
    }
}

#[tokio::test(start_paused = true)]
async fn retained_context_retry_reuses_exact_admitted_history() {
    let provider = RetryableStreamErrorProvider::default();
    let captured = provider.clone();
    let agent = Agent::builder().provider(provider).build().unwrap();
    run_agent(&agent, RunInput::new("retry once"))
        .await
        .unwrap();
    let requests = captured.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].messages, requests[1].messages);
    assert_eq!(
        crate::runner::retained_context::retained_messages(&agent.messages()).len(),
        1
    );
}

#[tokio::test]
async fn retained_context_interception_rejection_never_commits_or_opens_provider() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder().provider(provider).build().unwrap();
    let _listener = agent.interception.intercept_model_request(
        crate::InterceptionOwner::native("reject-context"),
        crate::InterceptionPlacement::Normal,
        |_| async { Err("reject staged frame".to_string()) },
    );
    assert!(run_agent(&agent, RunInput::new("rejected")).await.is_err());
    assert!(captured.requests().is_empty());
    assert!(crate::runner::retained_context::retained_messages(&agent.messages()).is_empty());
}

#[tokio::test]
async fn retained_context_interception_persists_effective_value_not_candidate() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder().provider(provider).build().unwrap();
    let _listener = agent.interception.intercept_model_request(
        crate::InterceptionOwner::native("replace-context"),
        crate::InterceptionPlacement::Normal,
        |mut request| async move {
            let Message::System(message) = request.messages.last_mut().unwrap() else {
                panic!("missing staged context")
            };
            let MessageContent::Blocks(blocks) = &mut message.content else {
                panic!("context has model-only blocks")
            };
            let [mimir_types::ContentBlock::ModelContext { text }] = blocks.as_mut_slice() else {
                panic!("context is one model-only block")
            };
            *text = text.replace(
                "<section name=\"mode\">",
                "<section name=\"intercepted_mode\">",
            );
            Ok(crate::ModelRequestOutcome::Continue(request))
        },
    );
    run_agent(&agent, RunInput::new("intercept")).await.unwrap();
    let requests = captured.requests();
    let effective = requests[0].messages.last().unwrap();
    assert!(effective.model_text().contains("intercepted_mode"));
    assert!(agent.messages().contains(effective));
    assert!(
        crate::runner::retained_context::retained_messages(&agent.messages())
            .iter()
            .all(|message| !message.model_text().contains("<section name=\"mode\">"))
    );
}

#[tokio::test]
async fn retained_context_guidance_expires_on_the_next_primary_request() {
    let provider = CapturingProvider::new([
        StopReason::MaxTokens,
        StopReason::EndTurn,
        StopReason::EndTurn,
    ]);
    let captured = provider.clone();
    let agent = Agent::builder().provider(provider).build().unwrap();
    run_agent(&agent, RunInput::new("long answer"))
        .await
        .unwrap();
    run_agent(&agent, RunInput::new("next request"))
        .await
        .unwrap();
    let requests = captured.requests();
    assert_eq!(requests.len(), 3);
    assert!(
        crate::runner::retained_context::text(&requests[1])
            .contains("Continue from exactly where you stopped.")
    );
    assert!(
        !crate::runner::retained_context::text(&requests[2])
            .contains("Continue from exactly where you stopped.")
    );
    assert!(requests[2].messages.starts_with(&requests[1].messages));
    assert!(
        requests[2]
            .messages
            .last()
            .unwrap()
            .model_text()
            .contains("<section name=\"request_local_guidance\" removed=\"true\"/>")
    );
}

#[tokio::test]
async fn retained_context_actual_compaction_and_reopen_require_a_fresh_baseline() {
    use crate::runner::retained_context::{pending_update, retained_messages};
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let mut messages = active_checkpoint_history();
    messages.insert(
        1,
        pending_update(
            &[],
            vec![crate::contract::ContractBlock::new(
                "old_state",
                "superseded",
            )],
        )
        .unwrap(),
    );
    persist_active_checkpoint_history(&memory, "retained-checkpoint", &messages).await;
    let agent = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory.clone())
        .session_id("retained-checkpoint")
        .model("model")
        .with_messages(messages)
        .build()
        .unwrap();
    let outcome = process_active_checkpoint(
        &agent,
        &agent.event_emitter(),
        &CancellationToken::new(),
        &CancellationToken::new(),
        &ExecutionController::new(None),
        "retained context regression",
        false,
    )
    .await
    .unwrap()
    .unwrap();
    let crate::HistoryCompressionOutcome::Applied { projection, .. } = outcome else {
        panic!("checkpoint should apply");
    };
    assert!(retained_messages(&projection.model_messages).is_empty());
    let reopened = Agent::builder()
        .provider(CapturingProvider::new([StopReason::EndTurn]))
        .memory(memory)
        .session_id("retained-checkpoint")
        .model("model")
        .build()
        .unwrap();
    crate::runner::history::load_session_history_silent(&reopened)
        .await
        .unwrap();
    assert!(retained_messages(&reopened.messages()).is_empty());
    let bundle = request::build_completion_request_with_guidance(
        &reopened,
        reopened.messages(),
        Vec::new(),
        SessionMode::Build,
        &ExecutionController::new(None),
    );
    let update = bundle.request.messages.last().unwrap();
    assert!(
        update
            .model_text()
            .starts_with("<runtime_context reset=\"true\">")
    );
    assert!(update.model_text().contains("<section name=\"mode\">"));
    assert!(!update.model_text().contains("old_state"));
}

#[tokio::test]
async fn retained_context_persistence_failure_prevents_provider_open() {
    let temp = tempfile::tempdir().unwrap();
    let blocked = temp.path().join("not-directory");
    std::fs::write(&blocked, "blocked").unwrap();
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .memory(mimir_memory::JsonlSessionStore::with_cwd(
            blocked,
            temp.path(),
        ))
        .session_id("retained-failure")
        .with_messages(vec![Message::user("task")])
        .build()
        .unwrap();
    let run_cancel = CancellationToken::new();
    let (_tx, mut rx) = mpsc::channel(1);
    let result = stream_model_turn(
        &agent,
        &agent.event_emitter(),
        &mut rx,
        &run_cancel,
        1,
        &mut GuidanceQueue::new(),
        &mut ToolExecutionState::new(&agent, run_cancel.clone()),
        &SessionMode::Build,
        &ExecutionController::new(None),
        &CancellationToken::new(),
    )
    .await;
    assert!(result.is_err());
    assert!(captured.requests().is_empty());
    assert_eq!(agent.messages(), vec![Message::user("task")]);
}

#[tokio::test]
async fn retained_context_cancellation_during_interception_does_not_publish() {
    let provider = CapturingProvider::new([StopReason::EndTurn]);
    let captured = provider.clone();
    let agent = Agent::builder()
        .provider(provider)
        .with_messages(vec![Message::user("task")])
        .build()
        .unwrap();
    let run_cancel = CancellationToken::new();
    let cancel = run_cancel.clone();
    let _listener = agent.interception.intercept_model_request(
        crate::InterceptionOwner::native("cancel-context"),
        crate::InterceptionPlacement::Normal,
        move |request| {
            let cancel = cancel.clone();
            async move {
                cancel.cancel();
                Ok(crate::ModelRequestOutcome::Continue(request))
            }
        },
    );
    let (_tx, mut rx) = mpsc::channel(1);
    let result = stream_model_turn(
        &agent,
        &agent.event_emitter(),
        &mut rx,
        &run_cancel,
        1,
        &mut GuidanceQueue::new(),
        &mut ToolExecutionState::new(&agent, run_cancel.clone()),
        &SessionMode::Build,
        &ExecutionController::new(None),
        &CancellationToken::new(),
    )
    .await;
    assert!(matches!(result, Err(MimirError::Cancelled)));
    assert!(captured.requests().is_empty());
    assert_eq!(agent.messages(), vec![Message::user("task")]);
}
