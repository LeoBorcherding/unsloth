#[derive(Clone)]
struct GoalScriptProvider {
    steps: Arc<Mutex<VecDeque<GoalProviderStep>>>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

enum GoalProviderStep {
    Text {
        text: &'static str,
        usage: Usage,
    },
    Tools(Vec<(&'static str, serde_json::Value)>),
    Error(&'static str),
    Pending,
    GatedText {
        release: Arc<tokio::sync::Notify>,
        text: &'static str,
    },
}

impl GoalScriptProvider {
    fn new(steps: impl IntoIterator<Item = GoalProviderStep>) -> Self {
        Self {
            steps: Arc::new(Mutex::new(steps.into_iter().collect())),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests.lock().expect("goal requests mutex").clone()
    }
}

#[async_trait]
impl Provider for GoalScriptProvider {
    fn name(&self) -> &'static str {
        "goal-script"
    }

    fn context_window(&self, _: &str) -> u64 {
        TEST_CONTEXT_WINDOW
    }

    fn capabilities(&self, _: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            ..Default::default()
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        self.requests
            .lock()
            .expect("goal requests mutex")
            .push(request);
        let step = self
            .steps
            .lock()
            .expect("goal steps mutex")
            .pop_front()
            .expect("goal provider script exhausted");
        match step {
            GoalProviderStep::Text { text, usage } => {
                Ok(goal_text_response(text, StopReason::EndTurn, usage))
            }
            GoalProviderStep::Tools(tools) => Ok(goal_tool_response(tools)),
            GoalProviderStep::Error(message) => Err(MimirError::Provider(message.to_string())),
            GoalProviderStep::Pending => pending().await,
            GoalProviderStep::GatedText { release, text } => {
                release.notified().await;
                Ok(goal_text_response(
                    text,
                    StopReason::EndTurn,
                    Usage::default(),
                ))
            }
        }
    }
}

struct GoalMutationTool(Arc<AtomicUsize>);

#[async_trait]
impl mimir_tools::Tool for GoalMutationTool {
    fn name(&self) -> &'static str {
        "goal_mutation"
    }

    fn input_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(
        &self,
        _input: serde_json::Value,
        _ctx: &mimir_tools::ToolContext,
    ) -> mimir_tools::ToolResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        mimir_tools::ToolResult::success("mutated")
    }
}

fn goal_record() -> mimir_types::GoalRecord {
    mimir_types::GoalRecord {
        id: mimir_types::GoalId::new("goal-runtime-test"),
        revision: 1,
        objective: "Deliver the verified change".to_string(),
        phase: mimir_types::GoalPhase::Active,
        cause: mimir_types::GoalCause::Started,
        reason: None,
        check_feedback: None,
        work_rounds_started: 1,
        proposal: None,
        completion: None,
        requested_duration: None,
    }
}

fn goal_input() -> (RunInput, mimir_types::GoalController) {
    let record = goal_record();
    let controller = mimir_types::GoalController::new(record.clone());
    let goal = mimir_types::GoalContext::with_controller(
        record.id,
        record.requested_duration,
        controller.clone(),
    );
    (
        RunInput::new("Deliver the verified change").with_task_intent(TaskIntent::Goal { goal }),
        controller,
    )
}

fn goal_agent(provider: GoalScriptProvider) -> Agent {
    Agent::builder()
        .provider(provider)
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .build()
        .expect("goal agent should build")
}

fn finish_step() -> GoalProviderStep {
    GoalProviderStep::Tools(vec![(
        mimir_tools::tool_names::FINISH_GOAL,
        serde_json::json!({
            "outcome": "Delivered the change",
            "verification": "Focused tests passed",
            "deliverable": {"kind": "final_answer", "text": "ABC"}
        }),
    )])
}

fn verdict_step(verdict: &'static str, reason: &'static str) -> GoalProviderStep {
    GoalProviderStep::Text {
        text: Box::leak(
            serde_json::json!({"verdict": verdict, "reason": reason})
                .to_string()
                .into_boxed_str(),
        ),
        usage: Usage {
            input_tokens: 30,
            output_tokens: 4,
            cache_read_tokens: 20,
            total_tokens: 34,
            ..Default::default()
        },
    }
}

fn goal_text_response(
    text: &'static str,
    stop_reason: StopReason,
    usage: Usage,
) -> CompletionStream {
    let (tx, rx) = mpsc::channel(16);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "goal-message".to_string(),
                model: "goal-script".to_string(),
            })
            .await;
        let _ = tx
            .send(StreamEvent::ContentBlockStart {
                index: 0,
                block_type: "text".to_string(),
                id: None,
                name: None,
                provider_data: serde_json::Value::Null,
            })
            .await;
        let _ = tx
            .send(StreamEvent::TextDelta {
                index: 0,
                text: text.to_string(),
            })
            .await;
        let _ = tx.send(StreamEvent::ContentBlockStop { index: 0 }).await;
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(stop_reason),
                usage: Some(usage),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

fn goal_tool_response(tools: Vec<(&'static str, serde_json::Value)>) -> CompletionStream {
    let (tx, rx) = mpsc::channel(32);
    tokio::spawn(async move {
        let _ = tx
            .send(StreamEvent::MessageStart {
                id: "goal-tools".to_string(),
                model: "goal-script".to_string(),
            })
            .await;
        for (index, (name, arguments)) in tools.into_iter().enumerate() {
            let _ = tx
                .send(StreamEvent::ContentBlockStart {
                    index,
                    block_type: "tool_use".to_string(),
                    id: Some(format!("goal-tool-{index}")),
                    name: Some(name.to_string()),
                    provider_data: serde_json::Value::Null,
                })
                .await;
            let _ = tx
                .send(StreamEvent::InputJsonDelta {
                    index,
                    partial_json: arguments.to_string(),
                })
                .await;
            let _ = tx.send(StreamEvent::ContentBlockStop { index }).await;
        }
        let _ = tx
            .send(StreamEvent::MessageDelta {
                stop_reason: Some(StopReason::ToolUse),
                usage: Some(Usage::default()),
            })
            .await;
        let _ = tx.send(StreamEvent::MessageStop).await;
    });
    CompletionStream::new(rx)
}

#[tokio::test]
async fn goal_runtime_accepts_and_returns_completion() {
    let provider = GoalScriptProvider::new([
        finish_step(),
        verdict_step("accept", "evidence is sufficient"),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    let output = run_agent(&agent, input)
        .await
        .expect("goal should complete");

    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    assert_eq!(
        output.goal_completion.unwrap().outcome,
        "Delivered the change"
    );
    assert_eq!(
        captured.requests().len(),
        2,
        "acceptance must not request another answer"
    );
    assert!(
        captured
            .requests()
            .iter()
            .all(|request| request.model == "claude-sonnet-4-6")
    );
}

#[tokio::test]
async fn goal_runtime_existing_answer_abc_is_retained_once() {
    let provider = GoalScriptProvider::new([
        GoalProviderStep::Text {
            text: "ABC",
            usage: Usage::default(),
        },
        GoalProviderStep::Tools(vec![(
            mimir_tools::tool_names::FINISH_GOAL,
            serde_json::json!({
                "outcome": "Answered the request",
                "verification": "The answer is ABC",
                "deliverable": {"kind": "existing_assistant", "messages_back": 1}
            }),
        )]),
        verdict_step("accept", "the selected answer satisfies the request"),
    ]);
    let captured = provider.clone();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    // Persisted history must keep the original message rather than append an
    // acceptance-generated copy behind the finish tool result.
    let agent = Agent::builder()
        .provider(provider)
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .memory(memory.clone())
        .session_id("existing-answer")
        .build()
        .unwrap();
    let (input, _) = goal_input();
    let output = run_agent(&agent, input).await.unwrap();
    assert_eq!(output.text(), "ABC");
    assert_eq!(captured.requests().len(), 3);
    assert_eq!(output.execution.model_calls, 3);
    let replay = memory.load("existing-answer").await.unwrap();
    let answers = replay
        .iter()
        .filter(|message| message.role() == Role::Assistant && message.display_text() == "ABC")
        .collect::<Vec<_>>();
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0], &output.message);
    assert!(replay.last().unwrap().as_tool_result().is_some());
    assert!(captured.requests()[2].messages[0].display_text().contains(
        "Selected user-facing deliverable (retained or published verbatim on acceptance):\nABC"
    ));
}

#[tokio::test]
async fn goal_runtime_natural_end_turn_starts_another_tagged_work_round() {
    let provider = GoalScriptProvider::new([
        GoalProviderStep::Text {
            text: "I inspected the task but have not finished it yet.",
            usage: Usage::default(),
        },
        finish_step(),
        verdict_step("accept", "the continued work is verified"),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    let output = run_agent(&agent, input)
        .await
        .expect("natural stop should continue until verified completion");
    let record = controller.snapshot().expect("goal state");

    assert_eq!(record.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(record.work_rounds_started, 2);
    assert_eq!(
        output.goal_completion.unwrap().outcome,
        "Delivered the change"
    );
    assert!(captured.requests().iter().any(|request| {
        crate::runner::retained_context::text(request).contains("[GOAL_CONTINUATION]")
    }));
}

#[tokio::test]
async fn goal_runtime_retry_continues_with_tagged_guidance_then_accepts() {
    let provider = GoalScriptProvider::new([
        finish_step(),
        verdict_step("retry", "show the focused regression"),
        GoalProviderStep::Text {
            text: "I will verify the regression",
            usage: Usage::default(),
        },
        finish_step(),
        verdict_step("accept", "regression is now visible"),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    run_agent(&agent, input)
        .await
        .expect("retried goal should complete");

    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    let requests = captured.requests();
    assert_eq!(requests.len(), 5, "retry must not add a closing request");
    assert_eq!(
        agent
            .conversation
            .messages
            .lock()
            .iter()
            .filter(|message| {
                message.role() == Role::Assistant && message.display_text() == "ABC"
            })
            .count(),
        1,
        "rejected held answers must not be published"
    );
    for index in [2, 3] {
        assert!(
            crate::runner::retained_context::text(&requests[index])
                .contains("show the focused regression")
        );
    }
    assert!(
        requests[4].messages[0]
            .display_text()
            .contains("Previous check feedback:\nshow the focused regression")
    );
    assert!(controller.snapshot().unwrap().check_feedback.is_none());
    assert!(captured.requests().iter().any(|request| {
        Some(crate::runner::retained_context::text(request))
            .is_some_and(|text| {
                text.contains("checkFeedback") && text.contains("show the focused regression")
            })
    }));
}

#[tokio::test]
async fn goal_runtime_malformed_verdict_pauses_but_retains_verifier_cache_usage() {
    let verifier_usage = Usage {
        input_tokens: 40,
        output_tokens: 3,
        cache_read_tokens: 31,
        total_tokens: 43,
        ..Default::default()
    };
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::Text {
            text: "not-json",
            usage: verifier_usage,
        },
    ]);
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    let output = run_agent(&agent, input)
        .await
        .expect("malformed verdict should settle");
    let record = controller.snapshot().unwrap();

    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(
        record.cause,
        mimir_types::GoalCause::CompletionCheckUnavailable
    );
    assert_eq!(output.usage.cache_read_tokens, 31);
}

#[tokio::test]
async fn goal_runtime_verifier_cancellation_reports_cancelled_and_pauses() {
    let provider = GoalScriptProvider::new([finish_step(), GoalProviderStep::Pending]);
    let agent = Arc::new(goal_agent(provider));
    let (input, controller) = goal_input();
    let mut stream = agent.run_stream(input);
    wait_for_stream_event(&mut stream, "goal verifier", |event| {
        matches!(event, SessionEvent::Run(RunEvent::Status(status)) if status == "checking goal completion")
    })
    .await;

    stream.control().cancel();
    let output = wait_for_stream_completion(&mut stream, "cancelled goal verifier").await;
    let record = controller.snapshot().unwrap();

    assert_eq!(output.stop_reason, StopReason::Cancelled);
    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(
        record.cause,
        mimir_types::GoalCause::CompletionCheckInterrupted
    );
}

#[tokio::test]
async fn goal_runtime_provider_failure_durably_pauses_active_goal() {
    let provider = GoalScriptProvider::new([GoalProviderStep::Error("provider unavailable")]);
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();

    let error = run_agent(&agent, input)
        .await
        .expect_err("provider failure should remain an error");
    let record = controller.snapshot().unwrap();

    assert!(error.to_string().contains("provider unavailable"));
    assert_eq!(record.phase, mimir_types::GoalPhase::Paused);
    assert_eq!(record.cause, mimir_types::GoalCause::RuntimeFailure);
    assert!(record.reason.unwrap().contains("provider unavailable"));
}

#[tokio::test]
async fn goal_runtime_finish_isolates_companion_calls_in_same_batch() {
    let mutations = Arc::new(AtomicUsize::new(0));
    let provider = GoalScriptProvider::new([
        GoalProviderStep::Tools(vec![
            ("goal_mutation", serde_json::json!({})),
            (
                mimir_tools::tool_names::FINISH_GOAL,
                serde_json::json!({
                    "outcome": "Delivered the change",
                    "verification": "Focused tests passed",
                    "deliverable": {"kind": "final_answer", "text": "ABC"}
                }),
            ),
        ]),
        verdict_step("accept", "verified"),
    ]);
    let agent = Agent::builder()
        .provider(provider)
        .tool(GoalMutationTool(Arc::clone(&mutations)))
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .build()
        .expect("mixed goal agent should build");
    let (input, controller) = goal_input();

    let output = run_agent(&agent, input)
        .await
        .expect("isolated finish should complete");

    assert_eq!(mutations.load(Ordering::SeqCst), 0);
    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    assert!(output.tool_calls.iter().any(|call| {
        call.name == "goal_mutation"
            && call.is_error
            && call
                .result
                .contains("finish_goal must be the only effective call")
    }));
}

#[tokio::test]
async fn goal_runtime_steering_preempts_stale_verifier_acceptance() {
    let release = Arc::new(tokio::sync::Notify::new());
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::GatedText {
            release: Arc::clone(&release),
            text: r#"{"verdict":"accept","reason":"stale"}"#,
        },
        finish_step(),
        verdict_step("accept", "updated guidance is satisfied"),
    ]);
    let captured = provider.clone();
    let agent = Arc::new(goal_agent(provider));
    let (input, controller) = goal_input();
    controller
        .change(1, |record| {
            record.check_feedback = Some("verify the entry point".into());
            Ok(())
        })
        .unwrap();
    let mut stream = agent.run_stream(input);
    wait_for_stream_event(&mut stream, "pending goal verifier", |event| {
        matches!(event, SessionEvent::Run(RunEvent::Status(status)) if status == "checking goal completion")
    })
    .await;

    assert!(
        stream
            .control()
            .steer(crate::RunInput::new("also preserve the public API"))
    );
    release.notify_one();
    let output = wait_for_stream_completion(&mut stream, "steered goal completion").await;

    assert!(output.goal_completion.is_some());
    let requests = captured.requests();
    assert!(
        crate::runner::retained_context::text(&requests[2])
            .contains("verify the entry point")
    );
    let recheck = requests[3].messages[0].display_text();
    assert!(recheck.contains("Previous check feedback:\nverify the entry point"));
    assert!(recheck.contains("also preserve the public API"));
    assert_eq!(
        controller.snapshot().unwrap().objective,
        "Deliver the verified change"
    );
    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    assert!(captured.requests().iter().any(|request| {
        request.messages.iter().any(|message| {
            message.role() == Role::User
                && message.model_text().contains("<real_time_follow_up>")
                && message
                    .display_text()
                    .contains("also preserve the public API")
        })
    }));
}

#[tokio::test]
async fn goal_runtime_held_answer_is_published_once_with_durable_identity() {
    let provider = GoalScriptProvider::new([finish_step(), verdict_step("accept", "verified")]);
    let captured = provider.clone();
    let directory = tempfile::tempdir().unwrap();
    let memory = mimir_memory::JsonlSessionStore::new(directory.path());
    let agent = Arc::new(
        Agent::builder()
            .provider(provider)
            .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
            .memory(memory)
            .session_id("held-answer")
            .build()
            .unwrap(),
    );
    let (input, controller) = goal_input();
    let mut stream = agent.run_stream(input);
    let mut committed_ids = Vec::new();
    let output = loop {
        match stream.next().await.expect("completion should be published") {
            SessionEvent::Run(RunEvent::MessageCommitted { entry_id }) => {
                committed_ids.push(entry_id);
            }
            SessionEvent::Run(RunEvent::Complete(output)) => break output,
            SessionEvent::Run(RunEvent::Error { message: error, .. }) => {
                panic!("unexpected run failure: {error}");
            }
            _ => {}
        }
    };

    assert_eq!(captured.requests().len(), 2);
    assert_eq!(output.execution.model_calls, 2);
    assert_eq!(output.stop_reason, StopReason::EndTurn);
    assert_eq!(output.text(), "ABC");
    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    assert!(captured.requests()[1].messages[0].display_text().contains(
        "Selected user-facing deliverable (retained or published verbatim on acceptance):\nABC"
    ));
    let reopened = mimir_memory::JsonlSessionStore::new(directory.path());
    let transcript = reopened.load_transcript("held-answer").await.unwrap();
    let answers = transcript
        .entries
        .iter()
        .filter(|entry| {
            entry.message().is_some_and(|message| {
                message.role() == Role::Assistant && message.display_text() == "ABC"
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0].message(), Some(&output.message));
    assert_eq!(
        committed_ids
            .iter()
            .filter(|id| id.as_str() == answers[0].id())
            .count(),
        1
    );
    let replay = reopened.load("held-answer").await.unwrap();
    assert_eq!(replay.last(), Some(&output.message));
    let projection = reopened
        .project_session("held-answer", mimir_memory::SessionLeafTarget::Default)
        .await
        .unwrap();
    assert_eq!(
        projection.goal.as_ref().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
}

#[tokio::test]
async fn goal_runtime_repairs_plain_report_then_verifies_and_publishes_it_once() {
    let report = "# Review\n\nAll 10 PRs remain KEEP.\n\n| PR | Verdict |\n|---|---|\n| λ | KEEP |";
    let provider = GoalScriptProvider::new([
        GoalProviderStep::Tools(vec![(
            mimir_tools::tool_names::FINISH_GOAL,
            serde_json::json!({
                "outcome":"reviewed","verification":"observed checks","deliverable":report
            }),
        )]),
        verdict_step("accept", "report and evidence satisfy the goal"),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let (input, controller) = goal_input();
    let output = run_agent(&agent, input).await.unwrap();
    assert_eq!(output.text(), report);
    assert_eq!(
        controller.snapshot().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
    let calls = &output.tool_calls;
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].is_error);
    assert_eq!(
        calls[0]
            .result
            .matches("plain-text deliverable wrapped")
            .count(),
        1
    );
    let requests = captured.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].messages[0].display_text().contains(report));
    let history = agent.conversation.messages.lock();
    assert_eq!(
        history
            .iter()
            .filter(|message| message.role() == Role::Assistant && message.display_text() == report)
            .count(),
        1
    );
    let original = history
        .iter()
        .flat_map(Message::get_tool_call_blocks)
        .find_map(|block| {
            if let mimir_types::ContentBlock::ToolCall {
                name, arguments, ..
            } = block
            {
                (name == mimir_tools::tool_names::FINISH_GOAL).then_some(arguments)
            } else {
                None
            }
        })
        .unwrap();
    assert_eq!(
        original["deliverable"], report,
        "execution repair must not rewrite the accepted provider history"
    );
}

#[tokio::test]
async fn goal_runtime_invalid_answer_selection_returns_concrete_feedback() {
    let provider = GoalScriptProvider::new([
        GoalProviderStep::Tools(vec![(
            mimir_tools::tool_names::FINISH_GOAL,
            serde_json::json!({
                "outcome": "done", "verification": "checked",
                "deliverable": {"kind": "existing_assistant", "messages_back": 0}
            }),
        )]),
        finish_step(),
        verdict_step("accept", "answer now supplied"),
    ]);
    let captured = provider.clone();
    let agent = goal_agent(provider);
    let (input, _) = goal_input();
    let output = run_agent(&agent, input).await.unwrap();
    assert_eq!(output.text(), "ABC");
    let requests = captured.requests();
    assert_eq!(requests.len(), 3);
    assert!(
        crate::runner::retained_context::text(&requests[1])
            .contains("no answer text")
    );
}

#[tokio::test]
async fn goal_runtime_held_answer_append_failure_does_not_publish_or_acknowledge() {
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Agent::builder()
        .provider(GoalScriptProvider::new([]))
        .memory(memory.clone())
        .session_id("answer-append-failure")
        .build()
        .unwrap();
    let record = goal_record();
    let controller = mimir_types::GoalController::new(record.clone());
    let goal = mimir_types::GoalContext::with_controller(record.id, None, controller.clone());
    agent.runtime.tool_extensions.insert(goal.clone());
    controller
        .propose(
            1,
            mimir_types::GoalCompletionProposal {
                outcome: "done".into(),
                verification: "checked".into(),
                deliverable: Some(mimir_types::GoalDeliverable::FinalAnswer { text: "ABC".into() }),
            },
        )
        .unwrap();
    agent.flush_goal_changes().await.unwrap();
    let checking = controller.snapshot().unwrap();
    let path = memory.session_path("answer-append-failure");
    let saved = path.with_extension("saved");
    std::fs::rename(&path, &saved).unwrap();
    std::fs::create_dir(&path).unwrap();
    let answer = Message::assistant("ABC");
    let result = history::commit_goal_completion(
        &agent,
        &agent.event_emitter(),
        &goal,
        checking.revision,
        Some(&answer),
    )
    .await;
    assert!(result.is_err());
    assert!(agent.conversation.messages.lock().is_empty());
    assert!(controller.pending_changes().is_empty());
    assert_eq!(controller.snapshot().unwrap(), checking);
    std::fs::remove_dir(&path).unwrap();
    std::fs::rename(&saved, &path).unwrap();
    assert!(
        history::commit_goal_completion(
            &agent,
            &agent.event_emitter(),
            &goal,
            checking.revision,
            Some(&answer)
        )
        .await
        .unwrap()
    );
    assert_eq!(
        memory.load("answer-append-failure").await.unwrap(),
        vec![answer]
    );
    assert!(controller.pending_changes().is_empty());
}

#[tokio::test]
async fn goal_runtime_stale_accept_is_discarded_after_concurrent_edit() {
    let release = Arc::new(tokio::sync::Notify::new());
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::GatedText {
            release: Arc::clone(&release),
            text: r#"{"verdict":"accept","reason":"stale"}"#,
        },
        finish_step(),
        verdict_step("accept", "fresh proposal verified"),
    ]);
    let agent = Arc::new(goal_agent(provider));
    let (input, controller) = goal_input();
    let mut stream = agent.run_stream(input);
    wait_for_stream_event(&mut stream, "pending stale accept", |event| {
        matches!(event, SessionEvent::Run(RunEvent::Status(status)) if status == "checking goal completion")
    })
    .await;

    let checking = controller.snapshot().unwrap();
    controller
        .edit(checking.revision, "Deliver the revised change".to_string())
        .unwrap();
    release.notify_one();

    let output =
        wait_for_stream_completion(&mut stream, "fresh completion after stale accept").await;
    assert!(output.goal_completion.is_some());
    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(record.objective, "Deliver the revised change");
}

#[tokio::test]
async fn goal_runtime_stale_retry_is_discarded_after_concurrent_edit() {
    let release = Arc::new(tokio::sync::Notify::new());
    let provider = GoalScriptProvider::new([
        finish_step(),
        GoalProviderStep::GatedText {
            release: Arc::clone(&release),
            text: r#"{"verdict":"retry","reason":"stale gap"}"#,
        },
        finish_step(),
        verdict_step("accept", "fresh proposal verified"),
    ]);
    let agent = Arc::new(goal_agent(provider));
    let (input, controller) = goal_input();
    let mut stream = agent.run_stream(input);
    wait_for_stream_event(&mut stream, "pending stale retry", |event| {
        matches!(event, SessionEvent::Run(RunEvent::Status(status)) if status == "checking goal completion")
    })
    .await;

    let checking = controller.snapshot().unwrap();
    controller
        .edit(checking.revision, "Deliver the revised change".to_string())
        .unwrap();
    release.notify_one();

    let output =
        wait_for_stream_completion(&mut stream, "fresh completion after stale retry").await;
    assert!(output.goal_completion.is_some());
    let record = controller.snapshot().unwrap();
    assert_eq!(record.phase, mimir_types::GoalPhase::Complete);
    assert_eq!(record.objective, "Deliver the revised change");
}

#[tokio::test]
async fn hidden_goal_resume_persists_and_completes_with_retained_feedback() {
    let provider = GoalScriptProvider::new([
        finish_step(),
        verdict_step("accept", "entry point verified"),
    ]);
    let captured = provider.clone();
    let memory = mimir_memory::JsonlSessionStore::temporary();
    let agent = Agent::builder()
        .provider(provider)
        .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
        .memory(memory.clone())
        .session_id("hidden-goal-resume")
        .build()
        .unwrap();
    let mut record = goal_record();
    record.phase = mimir_types::GoalPhase::Paused;
    record.check_feedback = Some("verify the entry point".into());
    let controller = mimir_types::GoalController::restored(record.clone());
    controller.resume(1, None).unwrap();
    let input = RunInput::continue_task("").with_task_intent(TaskIntent::Goal {
        goal: mimir_types::GoalContext::with_controller(record.id, None, controller.clone()),
    });
    let output = run_agent(&agent, input)
        .await
        .expect("hidden resume should persist and run");
    assert!(output.goal_completion.is_some());
    assert!(
        crate::runner::retained_context::text(&captured.requests()[0])
            .contains("verify the entry point")
    );
    let projection = memory
        .project_session(
            "hidden-goal-resume",
            mimir_memory::SessionLeafTarget::Default,
        )
        .await
        .unwrap();
    assert_eq!(
        projection.goal.as_ref().unwrap().phase,
        mimir_types::GoalPhase::Complete
    );
}
