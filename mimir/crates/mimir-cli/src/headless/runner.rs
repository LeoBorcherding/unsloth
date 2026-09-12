use std::{
    future::Future,
    io::{self, Write},
    path::Path,
};

use color_eyre::eyre::{Result, WrapErr, eyre};
use mimir_agent::{
    ExecutionBudgetSource, ExecutionWindow, RunInput, SessionMode, events::SessionEvent,
};
use serde_json::{Value, json};

use crate::{
    llm::connection::Connection,
    runtime::{
        RuntimeHost, SessionFrontend, SessionHostOpen,
        controller::{SessionController, SessionUpdate},
    },
    session::SessionConfig,
};

use super::{
    args::{OutputFormat, PromptSource, RunArgs},
    events::{RunState, event_record, summary_record},
};

#[expect(
    clippy::too_many_lines,
    reason = "startup keeps interruption, deadlines, and owned-resource cleanup in one lifecycle"
)]
pub(crate) async fn run(runtime: RuntimeHost, args: RunArgs) -> Result<()> {
    let execution_window = args.run_timeout_seconds.map(|seconds| {
        ExecutionWindow::new(
            std::time::Duration::from_secs(seconds),
            ExecutionBudgetSource::ConfiguredRoot,
        )
    });
    let config_store = runtime.config_store();
    let (mut session_config, config_warnings) = SessionConfig::new_with_launch_options(
        config_store,
        args.project_trust_override,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    session_config.trace.enabled = true;
    session_config.trace.dir.clone_from(&args.trace_dir);

    let deadline_session = session_config.clone();
    // Poll this before opening a host, and retain it through close_session so
    // Ctrl+C never bypasses owned-resource cleanup with the OS default action.
    let interrupt = async {
        #[cfg(windows)]
        {
            let mut ctrl_break = tokio::signal::windows::ctrl_break()?;
            tokio::select! {
                result = tokio::signal::ctrl_c() => result,
                _ = ctrl_break.recv() => Ok(()),
            }
        }
        #[cfg(not(windows))]
        tokio::signal::ctrl_c().await
    };
    tokio::pin!(interrupt);
    let prompt = tokio::select! {
        biased;
        signal = &mut interrupt => {
            signal.wrap_err("failed to listen for Ctrl+C")?;
            write_pre_run_stop(args.output, &deadline_session, "prompt input", "user_cancelled", "cancelled", "run cancelled")?;
            return Err(eyre!("run cancelled"));
        }
        () = wait_for_deadline(execution_window.as_ref()) => {
            write_pre_run_deadline(args.output, &deadline_session, "prompt input")?;
            return Err(eyre!("run deadline expired during headless prompt input"));
        }
        prompt = read_prompt(&args.prompt) => prompt?,
    };
    let plugin_warnings = tokio::select! {
        biased;
        signal = &mut interrupt => {
            signal.wrap_err("failed to listen for Ctrl+C")?;
            write_pre_run_stop(args.output, &deadline_session, "plugin startup", "user_cancelled", "cancelled", "run cancelled")?;
            return Err(eyre!("run cancelled during plugin startup"));
        }
        () = wait_for_deadline(execution_window.as_ref()) => {
            write_pre_run_deadline(args.output, &deadline_session, "plugin startup")?;
            return Err(eyre!("run deadline expired during plugin startup"));
        }
        result = runtime.start_plugins(&session_config.cwd) => result?,
    };
    let preparation = async {
        let (attachment, warnings, _) = runtime
            .open_controller(
                SessionHostOpen {
                    session_config,
                    mode: args.mode,

                    frontend: SessionFrontend::Headless,
                    interactive: false,
                    connection: None,

                    resolve_default: true,
                    mcp_servers: Vec::new(),
                    require_trace: true,

                    tool_extensions: mimir_tools::Extensions::default(),
                },
                false,
            )
            .await
            .map_err(|error| eyre!(error))?;
        Ok::<_, color_eyre::Report>((attachment, warnings))
    };
    tokio::pin!(preparation);
    let mut interrupted = false;
    let (attachment, warnings) = tokio::select! {
        biased;
        signal = &mut interrupt => {
            signal.wrap_err("failed to listen for Ctrl+C")?;
            interrupted = true;
            preparation.await?
        }
        () = wait_for_deadline(execution_window.as_ref()) => {
            write_pre_run_deadline(args.output, &deadline_session, "setup")?;
            return Err(eyre!("run deadline expired during headless setup"));
        }
        result = &mut preparation => result?,
    };
    for warning in config_warnings
        .into_iter()
        .chain(plugin_warnings)
        .chain(warnings)
    {
        eprintln!("Config warning: {warning}");
    }

    let mut result = run_prepared_headless(
        &args,
        execution_window.clone(),
        prompt,
        &attachment.controller,
        &mut interrupt,
        &mut interrupted,
    )
    .await;
    // A display-only command can succeed after the monitor consumed Ctrl+C.
    // Do not poll that completed future again or wait for another interruption.
    if result.is_ok() && !interrupted {
        tokio::select! {
            biased;
            signal = &mut interrupt => { signal.wrap_err("failed to listen for Ctrl+C")?; }
            () = wait_for_deadline(execution_window.as_ref()) => {
                result = Err(eyre!("run deadline expired while waiting for plugin services"));
            }
            () = runtime.wait_for_services() => {}
        }
    }
    close_headless_session(attachment, result).await
}

async fn close_headless_session(
    attachment: std::sync::Arc<crate::runtime::session_registry::SessionAttachment>,
    result: Result<()>,
) -> Result<()> {
    match (result, attachment.release().await) {
        (result, Ok(())) => result,
        (Ok(()), Err(error)) => Err(eyre!("headless runtime cleanup did not settle: {error}")),
        (Err(error), Err(cleanup)) => Err(error.wrap_err(format!(
            "headless runtime cleanup did not settle: {cleanup}"
        ))),
    }
}

async fn run_prepared_headless(
    args: &RunArgs,
    execution_window: Option<ExecutionWindow>,
    prompt: String,
    controller: &std::sync::Arc<SessionController>,
    interrupt: &mut (impl Future<Output = io::Result<()>> + Unpin),
    interrupted: &mut bool,
) -> Result<()> {
    let (session, connection) = controller
        .connected_context()
        .await
        .map_err(|error| eyre!(error))?;
    let mut state = RunState::new();
    let mut output = RunOutput::new(args.output, args.mode, &session, &connection);
    let input = RunInput::new(prompt);
    let input = match execution_window {
        Some(window) => input.with_execution_window(window),
        None => input,
    };
    let request = controller
        .prepare_frontend_input(input)
        .map_err(|error| eyre!(error))?;
    let cancel = request.cancellation_token();
    let (sender, mut updates) = tokio::sync::mpsc::unbounded_channel();
    if *interrupted {
        state.request_cancel();
        cancel.cancel();
    }
    let run = request.run(sender);
    tokio::pin!(run);
    let completed = loop {
        tokio::select! {
            biased;
            signal = &mut *interrupt, if !*interrupted => {
                signal.wrap_err("failed to listen for Ctrl+C")?;
                *interrupted = true;
                state.request_cancel();
                cancel.cancel();
            }
            Some(update) = updates.recv() => output.observe_update(controller, update, &mut state).await?,
            result = &mut run => break result,
        }
    }
    .map_err(|error| eyre!(error.to_string()))?;
    while let Ok(update) = updates.try_recv() {
        output
            .observe_update(controller, update, &mut state)
            .await?;
    }
    let request_id = completed.id.clone();
    if let Ok(outcome) = &completed.outcome {
        state.complete(outcome.stop_reason.clone());
    }
    if let Err(error) = &completed.outcome {
        if state.error().is_none() {
            state.observe_event(
                &SessionEvent::Run(mimir_agent::RunEvent::Error(error.to_string())),
                args.mode,
                None,
            );
        }
    } else if (output.displayed || completed.id.is_empty())
        && !output.started
        && completed
            .outcome
            .as_ref()
            .is_ok_and(|outcome| outcome.stop_reason == mimir_types::StopReason::EndTurn)
    {
        return Ok(());
    }
    if args.output != OutputFormat::Text {
        // The outer request includes every integration attempt, including an
        // error before a later RunEvent::Complete can be emitted.
        state.refresh_primary_result();
    }
    let mut summary = summary_record(&session, output.mode, &connection, &state);
    summary["sessionId"] = Value::String(session.id.clone());
    summary["request_id"] = Value::String(request_id);
    let interaction = completed
        .outcome
        .as_ref()
        .ok()
        .and_then(|outcome| outcome.interaction.as_ref())
        .and_then(crate::goal::interaction);
    if let Some((kind, question)) = interaction {
        summary["outcome"] = Value::String("interaction-required".to_string());
        summary["interaction"] =
            json!({ "kind": kind, "question": question, "command": "/goal resume" });
    }
    // Native completion retains admission through presentation. Submitted
    // completion retains the exact controller and records its own receipt result
    // without holding up other session-owned work.
    let trace = completed.record_run_finished(&summary).await;
    if let Err(error) = &trace {
        summary["cleanup_error"] = Value::String(error.to_string());
    }
    output.write_finish(&summary, &state)?;
    trace.wrap_err("failed to write run_finished trace record")?;
    if let Some((_, question)) = interaction {
        if output.format == OutputFormat::Text {
            println!(
                "Interaction required: {}",
                question.unwrap_or("continue with /goal resume")
            );
        }
        Ok(())
    } else {
        validate_terminal_state(&state)
    }
}

fn write_headless_command_display(
    format: OutputFormat,
    session_id: &str,
    message: &str,
) -> Result<()> {
    let mut stdout = io::stdout().lock();
    match format {
        OutputFormat::Text => writeln!(stdout, "{message}")?,
        OutputFormat::Json => {
            serde_json::to_writer_pretty(
                &mut stdout,
                &json!({ "sessionId": session_id, "outcome": "display", "message": message }),
            )?;
            writeln!(stdout)?;
        }
        OutputFormat::Jsonl => {
            serde_json::to_writer(
                &mut stdout,
                &json!({ "sessionId": session_id, "outcome": "display", "message": message }),
            )?;
            writeln!(stdout)?;
        }
    }
    stdout.flush()?;
    Ok(())
}

fn write_headless_goal_outcome(
    format: OutputFormat,
    session_id: &str,
    record: &mimir_types::GoalRecord,
) -> Result<()> {
    let Some((kind, question)) = crate::goal::interaction(record) else {
        return write_headless_goal(format, Some(record));
    };
    let value = json!({
        "sessionId": session_id,
        "outcome": "interaction-required",
        "goal": goal_json(record),
        "interaction": {
            "kind": kind,
            "question": question,
            "command": "/goal resume"
        }
    });
    let mut stdout = io::stdout().lock();
    match format {
        OutputFormat::Text => {
            writeln!(stdout, "{}", crate::goal::render(record))?;
            if let Some(question) = question {
                writeln!(stdout, "Interaction required: {question}")?;
            } else {
                writeln!(stdout, "Interaction required: continue with /goal resume")?;
            }
            writeln!(stdout, "Session: {session_id}")?;
        }
        OutputFormat::Json => {
            serde_json::to_writer_pretty(&mut stdout, &value)?;
            writeln!(stdout)?;
        }
        OutputFormat::Jsonl => {
            serde_json::to_writer(&mut stdout, &value)?;
            writeln!(stdout)?;
        }
    }
    stdout.flush()?;
    Ok(())
}
fn goal_json(record: &mimir_types::GoalRecord) -> Value {
    let timing = record.requested_duration.map_or_else(
        || json!({"kind": "unbounded"}),
        |duration| json!({"kind": "bounded", "requestedSeconds": duration.seconds()}),
    );
    json!({
        "id": record.id.as_str(),
        "objective": record.objective,
        "phase": crate::goal::phase_label(record.phase),
        "cause": crate::goal::cause_label(record.cause),
        "reason": record.reason,
        "checkFeedback": record.check_feedback,
        "workTurns": record.work_rounds_started,
        "timing": timing,
        "proposal": record.proposal,
        "completion": record.completion,
    })
}

fn write_headless_goal(
    format: OutputFormat,
    record: Option<&mimir_types::GoalRecord>,
) -> Result<()> {
    let mut stdout = io::stdout().lock();
    match format {
        OutputFormat::Text => match record {
            Some(record) => writeln!(stdout, "{}", crate::goal::render(record))?,
            None => writeln!(stdout, "No goal")?,
        },
        OutputFormat::Json => {
            serde_json::to_writer_pretty(&mut stdout, &record.map(goal_json))?;
            writeln!(stdout)?;
        }
        OutputFormat::Jsonl => {
            serde_json::to_writer(&mut stdout, &record.map(goal_json))?;
            writeln!(stdout)?;
        }
    }
    stdout.flush()?;
    Ok(())
}

pub(super) fn validate_terminal_state(state: &RunState) -> Result<()> {
    if let Some(error) = state.terminal_error() {
        return Err(eyre!(error.to_string()));
    }
    if !state.is_complete() {
        return Err(eyre!("agent stream ended without completion"));
    }
    Ok(())
}

async fn read_prompt(source: &PromptSource) -> Result<String> {
    let prompt = match source {
        PromptSource::Text(prompt) => prompt.clone(),
        PromptSource::Stdin => {
            // Tokio's stdin uses an uncancellable blocking-pool read, which
            // prevents runtime shutdown after Ctrl+C on an open pipe. This sole
            // input thread owns no session resources and does not hold Tokio open.
            let (send, receive) = tokio::sync::oneshot::channel();
            std::thread::Builder::new()
                .name("headless-stdin".into())
                .spawn(move || {
                    let result = io::read_to_string(io::stdin());
                    let _ = send.send(result);
                })
                .wrap_err("failed to start stdin reader")?;
            receive
                .await
                .wrap_err("stdin reader stopped")??
                .trim_end_matches(['\r', '\n'])
                .to_string()
        }
    };

    if prompt.trim().is_empty() {
        return Err(eyre!("prompt must not be empty"));
    }
    Ok(prompt)
}

async fn wait_for_deadline(window: Option<&ExecutionWindow>) {
    match window {
        Some(window) => tokio::time::sleep_until(window.deadline()).await,
        None => std::future::pending().await,
    }
}

fn write_pre_run_deadline(
    format: OutputFormat,
    session: &SessionConfig,
    stage: &'static str,
) -> Result<()> {
    let message = format!("run deadline expired during headless {stage}");
    write_pre_run_stop(format, session, stage, "deadline", "error", &message)
}

fn write_pre_run_stop(
    format: OutputFormat,
    session: &SessionConfig,
    stage: &'static str,
    cause: &'static str,
    outcome: &'static str,
    message: &str,
) -> Result<()> {
    if format == OutputFormat::Text {
        eprintln!("Error: {message}");
        return Ok(());
    }
    let record = json!({
        "schema": "mimir.run.v2",
        "event": "run_finished",
        "outcome": outcome,
        "session_id": &session.id,
        "trace_path": path_string(session.trace_path()),
        "error": message,
        "execution": {
            "terminal_cause": cause,
            "stage": stage
        }
    });
    let mut stdout = io::stdout().lock();
    if format == OutputFormat::Json {
        serde_json::to_writer_pretty(&mut stdout, &record)?;
    } else {
        serde_json::to_writer(&mut stdout, &record)?;
    }
    writeln!(stdout)?;
    stdout.flush()?;
    Ok(())
}

#[derive(Debug)]
pub(super) struct RunOutput<'a> {
    format: OutputFormat,
    mode: SessionMode,
    session: &'a SessionConfig,
    connection: &'a Connection,

    printed_messages: std::collections::HashSet<String>,
    started: bool,
    displayed: bool,
}

impl<'a> RunOutput<'a> {
    fn new(
        format: OutputFormat,
        mode: SessionMode,
        session: &'a SessionConfig,
        connection: &'a Connection,
    ) -> Self {
        Self {
            format,
            mode,
            session,
            connection,

            printed_messages: std::collections::HashSet::new(),
            started: false,
            displayed: false,
        }
    }

    async fn observe_update(
        &mut self,
        controller: &SessionController,
        update: SessionUpdate,
        state: &mut RunState,
    ) -> Result<()> {
        match update {
            SessionUpdate::Event {
                event,
                plan,
                kind: _,
            } => {
                if self.format == OutputFormat::Text
                    && !state.primary_result_is_pinned()
                    && let SessionEvent::Run(mimir_agent::RunEvent::MessageCommitted { entry_id }) =
                        event.as_ref()
                    && !self.printed_messages.contains(entry_id)
                {
                    let projection = controller
                        .projection_at(mimir_memory::SessionLeafTarget::entry(entry_id))
                        .await
                        .map_err(|error| eyre!(error))?;
                    self.write_committed_message(entry_id, &projection, &mut io::stdout().lock())?;
                }

                state.observe_event(&event, self.mode, plan);
                self.write_event(&event, state)?;
                if matches!(
                    event.as_ref(),
                    SessionEvent::Run(mimir_agent::RunEvent::Complete(_))
                ) {
                    state.pin_primary_result();
                }
            }
            SessionUpdate::Started(_) => {
                if !self.started {
                    self.write_start()?;
                    self.started = true;
                }
            }
            SessionUpdate::Display(message) => {
                write_headless_command_display(self.format, &self.session.id, &message)?;
                self.displayed = true;
            }
            SessionUpdate::Goal(record) => {
                if let Some(record) = &record {
                    write_headless_goal_outcome(self.format, &self.session.id, record)?;
                } else {
                    write_headless_goal(self.format, None)?;
                }
                self.displayed = true;
            }
            SessionUpdate::PlanChanged(_)
            | SessionUpdate::SubagentCompletion(_)
            | SessionUpdate::ShellFinished(_)
            | SessionUpdate::CompressionFinished(_)
            | SessionUpdate::FollowUpAccepted { .. }
            | SessionUpdate::State
            | SessionUpdate::Finished(_)
            | SessionUpdate::ContextWindow(_)
            | SessionUpdate::WorkerCompleted(_)
            | SessionUpdate::WorkersChanged => {}
        }
        Ok(())
    }

    fn write_start(&mut self) -> Result<()> {
        if self.format != OutputFormat::Jsonl {
            return Ok(());
        }

        let record = json!({
            "schema": "mimir.run.v2",
            "event": "run_start",
            "session_id": &self.session.id,
            "mode": mode_name(self.mode),
            "provider": self.connection.display_label(),
            "trace_path": path_string(self.session.trace_path()),
        });
        Self::write_json_line(&record)
    }

    fn write_event(&mut self, event: &SessionEvent, state: &RunState) -> Result<()> {
        match self.format {
            OutputFormat::Text | OutputFormat::Json => Ok(()),
            OutputFormat::Jsonl => {
                let record = event_record(event, state);
                Self::write_json_line(&record)
            }
        }
    }

    fn write_finish(&mut self, summary: &Value, state: &RunState) -> Result<()> {
        match self.format {
            OutputFormat::Text => self.write_text_finish(state, &mut io::stdout().lock()),
            OutputFormat::Json => Self::write_json_finish(summary),
            OutputFormat::Jsonl => Self::write_json_line(summary),
        }
    }

    fn write_committed_message(
        &mut self,
        entry_id: &str,
        projection: &mimir_memory::SessionProjectionSnapshot,
        stdout: &mut impl Write,
    ) -> Result<()> {
        if self.printed_messages.contains(entry_id) {
            return Ok(());
        }
        if let Some(mimir_memory::SessionDisplayEntry {
            item:
                mimir_memory::SessionDisplayItem::Message(message @ mimir_types::Message::Assistant(_)),
            ..
        }) = projection
            .display_items
            .iter()
            .find(|entry| entry.entry_id == entry_id)
        {
            let text = message.display_text();
            if !text.is_empty() {
                stdout.write_all(text.as_bytes())?;
                if !text.ends_with('\n') {
                    writeln!(stdout)?;
                }
                stdout.flush()?;
            }
        }
        self.printed_messages.insert(entry_id.to_string());
        Ok(())
    }

    fn write_text_finish(&self, state: &RunState, stdout: &mut impl Write) -> Result<()> {
        if let Some(path) = state.plan_path() {
            writeln!(stdout, "Plan: {}", path.display())?;
        }
        writeln!(stdout, "Trace: {}", self.session.trace_path().display())?;
        writeln!(stdout, "Session: {}", self.session.id)?;
        let mode = state.mode().unwrap_or(self.mode);
        writeln!(stdout, "Mode: {}", mode_name(mode))?;
        Ok(())
    }

    fn write_json_finish(summary: &Value) -> Result<()> {
        let mut stdout = io::stdout().lock();
        serde_json::to_writer_pretty(&mut stdout, summary)?;
        writeln!(stdout)?;
        Ok(())
    }

    fn write_json_line(record: &Value) -> Result<()> {
        let mut stdout = io::stdout().lock();
        serde_json::to_writer(&mut stdout, record)?;
        writeln!(stdout)?;
        stdout.flush()?;
        Ok(())
    }
}

pub(super) const fn mode_name(mode: SessionMode) -> &'static str {
    match mode {
        SessionMode::Build => "build",
        SessionMode::Plan => "plan",
    }
}

pub(super) fn path_string(path: impl AsRef<Path>) -> String {
    path.as_ref().display().to_string()
}

#[cfg(test)]
mod goal_output_tests;

#[cfg(test)]
mod cancellation_tests {
    use super::*;
    use std::sync::Arc;

    struct PendingProvider(Arc<tokio::sync::Notify>);

    #[async_trait::async_trait]
    impl mimir_provider::Provider for PendingProvider {
        fn name(&self) -> &'static str {
            "pending"
        }
        fn context_window(&self, _: &str) -> u64 {
            32_768
        }
        fn capabilities(&self, _: &str) -> mimir_provider::ProviderCapabilities {
            mimir_provider::ProviderCapabilities::default()
        }
        async fn complete(
            &self,
            _: mimir_provider::CompletionRequest,
        ) -> mimir_types::Result<mimir_provider::CompletionStream> {
            self.0.notify_one();
            std::future::pending().await
        }
    }

    #[tokio::test]
    async fn interruption_drains_real_agent_completion_and_records_one_terminal_before_close() {
        interruption_case(false).await;
    }

    #[tokio::test]
    async fn interrupted_native_command_is_not_reported_as_success() {
        interruption_case(true).await;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "shared real-agent cancellation fixture keeps setup and terminal-trace assertions together"
    )]
    async fn interruption_case(command: bool) {
        use mimir_provider::registry::*;
        let temp = tempfile::tempdir().unwrap();
        let mut config = SessionConfig::with_id(temp.path(), "headless-cancellation");
        config.dir = temp.path().join("sessions");
        config.agent_dir = temp.path().join("agent");
        config.trace.enabled = true;
        let mut host = crate::runtime::SessionHost::for_test(config.clone());
        host.trace_recorder = crate::observability::AgentTraceRecorder::start(&config).unwrap();
        host.connected_provider = Some(
            crate::llm::connection::ConnectionDraft::new(
                ProviderSpec {
                    id: "test".into(),
                    name: "test".into(),
                    base_url: "http://localhost/v1".into(),
                    api_format: ApiFormat::OpenAiChatCompletions,
                    credential_kind: CredentialKind::ApiKey,
                    auth: AuthRequirement::None,
                    env_keys: Vec::new(),
                    headers: Vec::new(),
                    cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
                    cache_hints_configured: false,
                    default_model: "model".into(),
                    models: vec![ModelSpec::new("model")],
                },
                AuthStore::no_credentials(),
            )
            .with_model("model")
            .unwrap(),
        );
        let started = Arc::new(tokio::sync::Notify::new());
        host.session.attach_agent(Arc::new(
            mimir_agent::Agent::builder()
                .provider(PendingProvider(Arc::clone(&started)))
                .session_id(config.id.clone())
                .build()
                .unwrap(),
        ));
        let interrupt = async {
            started.notified().await;
            Ok(())
        };
        tokio::pin!(interrupt);
        let args = RunArgs {
            prompt: PromptSource::Text("wait".into()),
            mode: SessionMode::Build,
            project_trust_override: None,
            output: OutputFormat::Jsonl,
            trace_dir: None,
            run_timeout_seconds: None,
        };
        let runtime = RuntimeHost::new(
            crate::config::ConfigStore::from_agent_dir(temp.path().join("agent")),
            crate::runtime::SessionFrontend::Headless,
        );
        let opening = runtime.sessions.reserve(&config.id).unwrap();
        let controller = Arc::new(SessionController::new(
            runtime.clone(),
            host,
            Arc::new(std::sync::Mutex::new(
                tokio_util::sync::CancellationToken::new(),
            )),
        ));
        let attachment = opening.attach(controller.clone());
        if command {
            let mut command_interrupted = true;
            let command_result = run_prepared_headless(
                &args,
                None,
                "/help".into(),
                &controller,
                &mut std::future::pending(),
                &mut command_interrupted,
            )
            .await;
            assert_eq!(
                command_result.unwrap_err().to_string(),
                "run cancelled",
                "cancelled command is not a successful handled result"
            );
            attachment.release().await.unwrap();
            let records = std::fs::read_to_string(config.trace_path()).unwrap();
            let terminals = records
                .lines()
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .filter(|record| record["event"] == "run_finished")
                .collect::<Vec<_>>();
            assert_eq!(terminals.len(), 1);
            assert_eq!(terminals[0]["payload"]["outcome"], "cancelled");
            return;
        }
        let mut interrupted = false;
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            run_prepared_headless(
                &args,
                None,
                "wait".into(),
                &controller,
                &mut interrupt,
                &mut interrupted,
            ),
        )
        .await
        .unwrap();
        assert_eq!(result.unwrap_err().to_string(), "run cancelled");
        assert!(interrupted);
        assert!(controller.acquire_prompt().is_ok());
        attachment.release().await.unwrap();
        let records: Vec<Value> = std::fs::read_to_string(config.trace_path())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let terminals: Vec<_> = records
            .iter()
            .filter(|record| record["event"] == "run_finished")
            .collect();
        assert_eq!(terminals.len(), 1);
        assert_eq!(terminals[0]["payload"]["outcome"], "cancelled");
        assert_eq!(terminals[0]["payload"]["stop_reason"], "cancelled");
        assert_eq!(
            terminals[0]["payload"]["execution"]["terminalCause"],
            "user_cancelled"
        );
    }

    #[cfg(unix)]
    #[test]
    fn ctrl_c_interrupts_open_stdin_without_holding_runtime_shutdown() {
        use std::io::{BufRead, BufReader};

        const CHILD: &str = "MIMIR_HEADLESS_STDIN_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_some() {
            tokio::runtime::Runtime::new().unwrap().block_on(async {
                let interrupt = tokio::signal::ctrl_c();
                tokio::pin!(interrupt);
                let read = async {
                    println!("stdin-listening");
                    read_prompt(&PromptSource::Stdin).await
                };
                tokio::select! {
                    biased;
                    signal = &mut interrupt => signal.unwrap(),
                    result = read => panic!("stdin unexpectedly completed: {result:?}"),
                }
            });
            return;
        }
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "headless::runner::cancellation_tests::ctrl_c_interrupts_open_stdin_without_holding_runtime_shutdown", "--nocapture"])
            .env(CHILD, "1").stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped())
            .spawn().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        loop {
            let mut line = String::new();
            assert!(
                stdout.read_line(&mut line).unwrap() > 0,
                "child exited before listening"
            );
            if line.contains("stdin-listening") {
                break;
            }
        }
        assert!(
            std::process::Command::new("kill")
                .args(["-INT", &child.id().to_string()])
                .status()
                .unwrap()
                .success()
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success());
                break;
            }
            if std::time::Instant::now() >= deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("stdin cancellation held runtime shutdown open");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}
