/// Answers each run's first request with the next scripted tool call and
/// every other request with the end of the turn.
#[derive(Clone, Default)]
struct ScriptedToolProvider {
    script: Arc<Mutex<VecDeque<(&'static str, serde_json::Value)>>>,
    requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

impl ScriptedToolProvider {
    fn new(tool: &'static str, input: serde_json::Value) -> Self {
        let provider = Self::default();
        provider.next_call(tool, input);
        provider
    }

    fn next_call(&self, tool: &'static str, input: serde_json::Value) {
        self.script
            .lock()
            .expect("script mutex")
            .push_back((tool, input));
    }

    fn requests(&self) -> Vec<CompletionRequest> {
        self.requests.lock().expect("request capture mutex").clone()
    }

    /// The text the model reads for the newest tool call, guidance included.
    fn tool_result_seen_by_model(&self) -> String {
        let requests = self.requests();
        requests
            .last()
            .expect("the model is asked again after the call")
            .messages
            .iter()
            .rev()
            .find_map(|message| message.as_tool_result())
            .expect("the follow-up request carries the tool result")
            .model_content_text()
    }
}

#[async_trait]
impl Provider for ScriptedToolProvider {
    fn name(&self) -> &'static str {
        "scripted-tool"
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
        let answers_a_tool_result = request
            .messages
            .last()
            .is_some_and(|message| message.as_tool_result().is_some());
        let call = {
            let mut requests = self.requests.lock().expect("request capture mutex");
            requests.push(request);
            (!answers_a_tool_result)
                .then(|| self.script.lock().expect("script mutex").pop_front())
                .flatten()
                .map(|call| (format!("call-{}", requests.len()), call))
        };
        Ok(match call {
            Some((id, (tool, input))) => streaming_tool_call_response_with_id(&id, tool, input),
            None => streaming_text_response(StopReason::EndTurn),
        })
    }
}

async fn model_reads_after_refusal(
    provider: &ScriptedToolProvider,
    tool: impl mimir_tools::Tool + 'static,
    interception: crate::AgentInterception,
    answer: Option<mimir_tools::ask_user::AskUserAnswer>,
    input: RunInput,
) -> String {
    let agent = Agent::builder()
        .provider(provider.clone())
        .tool(tool)
        .agent_interception(interception)
        .build()
        .expect("agent should build");
    let runtime = agent.runtime.tools.tool_runtime.clone();
    let _answerer = agent.observation_broker().observe_matching(
        crate::ObservationOwner::native("approval-answerer"),
        |_, event| {
            matches!(
                event,
                SessionEvent::Tool(ToolEvent::ApprovalRequested { .. })
            )
        },
        move |observation| {
            let runtime = runtime.clone();
            let answer = answer.clone();
            async move {
                if let SessionEvent::Tool(ToolEvent::ApprovalRequested { id, .. }) =
                    observation.event
                {
                    let answers = answer.into_iter().collect();
                    runtime.user_requests().answer(
                        &id,
                        None,
                        mimir_tools::ask_user::AskUserResponse { answers },
                    );
                }
                Ok(())
            }
        },
    );
    tokio::time::timeout(
        Duration::from_secs(10),
        run_agent(&agent, input),
    )
    .await
    .expect("the refused call settles")
    .expect("the run completes");
    provider.tool_result_seen_by_model()
}

fn use_the_tool() -> RunInput {
    RunInput::new("use the tool")
}

fn deny(freeform: Option<&str>) -> mimir_tools::ask_user::AskUserAnswer {
    mimir_tools::ask_user::AskUserAnswer {
        question_id: "approve_tool_execution".into(),
        selected_options: vec!["Deny".into()],
        freeform_text: freeform.map(str::to_owned),
        none_of_above: false,
    }
}

fn asking_interception(
    reason: &'static str,
) -> (crate::AgentInterception, crate::InterceptionRegistration) {
    let interception = crate::AgentInterception::default();
    let registration = interception.intercept_tool_pre_execution(
        crate::InterceptionOwner::native("asks"),
        crate::InterceptionPlacement::Normal,
        move |input| async move { Ok(crate::ToolPreExecutionOutcome::Ask(input, reason.into())) },
    );
    (interception, registration)
}

#[tokio::test]
async fn a_call_a_plugin_refuses_reads_as_that_call_refused() {
    let provider = ScriptedToolProvider::new("FastTool", serde_json::json!({}));
    let interception = crate::AgentInterception::default();
    let _deny = interception.intercept_tool_pre_execution(
        crate::InterceptionOwner::native("refuses"),
        crate::InterceptionPlacement::Normal,
        |input| async move {
            Ok(crate::ToolPreExecutionOutcome::Deny(
                input,
                "writes outside the project".into(),
            ))
        },
    );
    let seen = model_reads_after_refusal(&provider, FastTool, interception, None, use_the_tool()).await;
    assert_eq!(seen, "Tool execution denied: writes outside the project");
}

#[tokio::test]
async fn a_deny_without_a_reason_reads_as_the_user_denying_that_call() {
    let provider = ScriptedToolProvider::new("FastTool", serde_json::json!({}));
    let (interception, _ask) = asking_interception("Runs a command");
    let seen = model_reads_after_refusal(
        &provider,
        FastTool,
        interception,
        Some(deny(None)),
        use_the_tool(),
    )
    .await;
    assert_eq!(seen, "The user denied this tool call.");
}

#[tokio::test]
async fn a_deny_with_a_reason_reads_as_the_user_denying_that_call_and_why() {
    let provider = ScriptedToolProvider::new("FastTool", serde_json::json!({}));
    let (interception, _ask) = asking_interception("Runs a command");
    let seen = model_reads_after_refusal(
        &provider,
        FastTool,
        interception,
        Some(deny(Some("Use the staging database instead."))),
        use_the_tool(),
    )
    .await;
    assert_eq!(
        seen,
        "The user denied this tool call and said: Use the staging database instead."
    );
}

#[tokio::test]
async fn a_refused_shell_launch_reads_as_that_launch_refused() {
    let provider = ScriptedToolProvider::new(
        mimir_tools::tool_names::SHELL,
        serde_json::json!({"action": "run", "command": "echo never"}),
    );
    let interception = crate::AgentInterception::default();
    let _launch = interception.intercept_shell_launch(
        crate::InterceptionOwner::native("launcher"),
        crate::InterceptionPlacement::Normal,
        |_| async { Err("network access is off in this mode".to_string()) },
    );
    let seen =
        model_reads_after_refusal(
        &provider,
        mimir_tools::shell::ShellTool,
        interception,
        None,
        use_the_tool(),
    )
    .await;
    assert_eq!(
        seen,
        "Shell launch refused: network access is off in this mode"
    );
}

#[tokio::test]
async fn a_tool_the_mode_forbids_still_reads_as_unavailable() {
    let provider = ScriptedToolProvider::new(
        mimir_tools::tool_names::EDIT_FILE,
        serde_json::json!({"path": "notes.txt", "old_string": "a", "new_string": "b"}),
    );
    let seen = model_reads_after_refusal(
        &provider,
        mimir_tools::file_edit::EditFileTool,
        crate::AgentInterception::default(),
        None,
        use_the_tool().with_task_intent(TaskIntent::Mode {
            mode: SessionMode::Plan,
        }),
    )
    .await;
    assert_eq!(
        seen,
        "Plan mode is read-only: 'edit_file' cannot change files until the user approves the plan.\n\nTool 'edit_file' is unavailable in the current mode or policy. Use a visible allowed tool instead."
    );
}
