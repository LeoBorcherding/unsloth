/// Starts `sleep 30` in the background, runs `between` after that run, then
/// has the model call the shell with `action` on it. Returns what the model
/// reads afterwards: the terminal's execution-state line and that call's result.
#[cfg(unix)]
async fn model_reads_after<F, Fut>(between: F, action: &str) -> (String, String)
where
    F: FnOnce(mimir_tools::ToolRuntimeState, uuid::Uuid) -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    let provider = ScriptedToolProvider::new(
        mimir_tools::tool_names::SHELL,
        serde_json::json!({"action": "run", "command": "sleep 30", "yield_time_ms": 100}),
    );
    let agent = Agent::builder()
        .provider(provider.clone())
        .tool(mimir_tools::shell::ShellTool)
        .build()
        .expect("agent should build");
    run_agent(&agent, RunInput::new("start it"))
        .await
        .expect("the launching run completes");
    let runtime = agent.runtime.tools.tool_runtime.clone();
    let terminal = runtime
        .retained_terminal_snapshots(1)
        .pop()
        .expect("the background launch is retained");
    between(runtime, terminal.launch_id).await;

    provider.next_call(
        mimir_tools::tool_names::SHELL,
        serde_json::json!({"action": action, "session_id": terminal.session_id}),
    );
    run_agent(&agent, RunInput::continue_task("check on it"))
        .await
        .expect("the inspecting run completes");
    let requests = provider.requests();
    let state = crate::runner::retained_context::text(requests.last().expect("requests"));
    let line = state
        .lines()
        .find(|line| line.starts_with(&format!("- session {} ", terminal.session_id)))
        .unwrap_or_else(|| panic!("the execution state lists the terminal: {state}"))
        .replace(&terminal.session_id.to_string(), "N");
    let inspected = provider
        .tool_result_seen_by_model()
        .replace(&terminal.session_id.to_string(), "N");
    let inspected = inspected
        .lines()
        .map(|line| {
            if line.starts_with("- process_duration_ms: ") {
                "- process_duration_ms: <ms>"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    (line, inspected)
}

#[cfg(unix)]
#[tokio::test]
async fn a_terminal_the_user_stopped_reads_as_stopped_by_the_user() {
    let (line, inspected) = model_reads_after(
        |runtime, launch_id| async move {
            let stopped = runtime
                .stop_retained_terminal(launch_id, mimir_tools::TerminationReason::StoppedByUser)
                .await
                .expect("the process tree stops");
            assert_eq!(stopped, Some(true));
        },
        "inspect",
    )
    .await;
    assert_eq!(line, "- session N terminated by the user: sleep 30");
    assert_eq!(
        inspected,
        "Process terminated with session ID N\n(Background terminal terminated with no new output)\n\nRetained terminal status:\n- session_id: Some(N)\n- status: terminated\n- wait_outcome: process_exited\n- requested_yield_time_ms: Some(10000)\n- effective_yield_time_ms: Some(10000)\n- exit_code: None\n- process_duration_ms: <ms>\n- termination_reason: Some(\"stopped_by_user\")\n- has_unread_output: false"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a_terminal_the_agent_terminated_reads_as_stopped_by_the_agent() {
    let (line, terminated) =
        model_reads_after(|_, _| async {}, "terminate").await;
    assert_eq!(line, "- session N terminated: sleep 30");
    assert_eq!(
        terminated,
        "Process terminated with session ID N\n(Background terminal terminated with no new output)\n\nRetained terminal status:\n- session_id: Some(N)\n- status: terminated\n- wait_outcome: process_exited\n- requested_yield_time_ms: None\n- effective_yield_time_ms: None\n- exit_code: None\n- process_duration_ms: <ms>\n- termination_reason: Some(\"stopped_by_agent\")\n- has_unread_output: false"
    );
}
