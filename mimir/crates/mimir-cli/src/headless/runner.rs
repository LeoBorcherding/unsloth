use std::{
    io::{self, Write},
    path::Path,
    sync::Arc,
};

use cersei_agent::{
    ExecutionBudgetSource, ExecutionWindow, RunInput, SessionMode,
    events::{SessionEvent, StreamEvent},
};
use color_eyre::eyre::{Result, WrapErr, eyre};
use serde_json::{Value, json};
use tokio::{io::AsyncReadExt, sync::mpsc};

use crate::{
    agent,
    llm::connection::{self, Connection},
    observability::AgentTraceRecorder,
    plan::PlanStore,
    session::{MimirSession, SessionConfig},
};

use super::{
    args::{OutputFormat, PromptSource, RunArgs},
    events::{RunState, event_record, summary_record},
};

pub(crate) async fn run(args: RunArgs) -> Result<()> {
    let execution_window = args.run_timeout_seconds.map(|seconds| {
        ExecutionWindow::new(
            std::time::Duration::from_secs(seconds),
            ExecutionBudgetSource::ConfiguredRoot,
        )
    });
    let config_store = crate::config::ConfigStore::from_env();
    let (mut session_config, _) = SessionConfig::new_with_launch_options(
        &config_store,
        args.project_trust_override,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    session_config.trace.enabled = true;
    session_config.trace.dir.clone_from(&args.trace_dir);

    let preparation = prepare_headless_run(&args, &config_store, &mut session_config);
    let prepared = if let Some(window) = execution_window.as_ref() {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(window.deadline()) => {
                write_setup_deadline(args.output, &session_config)?;
                return Err(eyre!("run deadline expired during headless setup"));
            }
            result = preparation => result?,
        }
    } else {
        preparation.await?
    };
    let mcp = prepared.mcp.clone();
    let result = run_prepared_headless(&args, &session_config, execution_window, prepared).await;
    mcp.shutdown().await;
    result
}

#[derive(Debug)]
struct HeadlessPreparation {
    prompt: String,
    connection: Connection,
    trace_recorder: AgentTraceRecorder,
    session_memory: Arc<cersei_memory::JsonlSessionStore>,
    session: MimirSession,
    plan_store: PlanStore,
    subagents: crate::subagents::runs::SubagentRuns,
    mcp: crate::mcp::McpRuntime,
    completion_rx: mpsc::UnboundedReceiver<crate::subagents::runs::SubagentCompletion>,
}

async fn run_prepared_headless(
    args: &RunArgs,
    session_config: &SessionConfig,
    execution_window: Option<ExecutionWindow>,
    prepared: HeadlessPreparation,
) -> Result<()> {
    let HeadlessPreparation {
        prompt,
        connection,
        trace_recorder,
        session_memory,
        mut session,
        plan_store,
        subagents,
        mcp: _,
        mut completion_rx,
    } = prepared;
    let mut state = RunState::new();
    let mut output = RunOutput::new(args.output, args.mode, session_config, &connection);
    output.write_start()?;
    start_headless_session(
        &mut session,
        RunInput::new(prompt),
        execution_window.as_ref(),
        &subagents,
    )?;

    loop {
        drain_session_events(
            &mut session,
            &mut state,
            &mut output,
            session_config,
            &plan_store,
            session_memory.as_ref(),
            args.mode,
        )
        .await?;
        state.pin_primary_result();

        if args.mode == SessionMode::Plan {
            finish_plan_session(
                &mut session,
                &subagents,
                &mut completion_rx,
                &session_config.id,
            )
            .await?;
            break;
        }
        if !continue_after_subagent_work(
            &mut session,
            &subagents,
            &mut completion_rx,
            &session_config.id,
            execution_window.as_ref(),
        )
        .await?
        {
            break;
        }
    }

    let summary = summary_record(session_config, args.mode, &connection, &state);
    trace_recorder.record_run_finished(&summary);
    output.write_finish(&summary, &state)?;
    validate_terminal_state(&state)
}

pub(super) fn validate_terminal_state(state: &RunState) -> Result<()> {
    if let Some(error) = state.error() {
        return Err(eyre!(error.to_string()));
    }
    if !state.is_complete() {
        return Err(eyre!("agent stream ended without completion"));
    }
    Ok(())
}

pub(super) fn start_headless_session(
    session: &mut MimirSession,
    input: RunInput,
    execution_window: Option<&ExecutionWindow>,
    subagents: &crate::subagents::runs::SubagentRuns,
) -> Result<()> {
    let input = match execution_window {
        Some(window) => input.with_execution_window(window.clone()),
        None => input,
    }
    .with_active_subagents(subagents.active_background_presentations());
    session.start(input)
}

async fn drain_session_events(
    session: &mut MimirSession,
    state: &mut RunState,
    output: &mut RunOutput<'_>,
    session_config: &SessionConfig,
    plan_store: &PlanStore,
    session_memory: &cersei_memory::JsonlSessionStore,
    mode: SessionMode,
) -> Result<()> {
    while let Some(event) = session.next_event().await {
        state
            .record_event(&event, session_config, plan_store, session_memory, mode)
            .await?;
        output.write_event(&event, state)?;
    }
    Ok(())
}

async fn finish_plan_session(
    session: &mut MimirSession,
    subagents: &crate::subagents::runs::SubagentRuns,
    completion_rx: &mut mpsc::UnboundedReceiver<crate::subagents::runs::SubagentCompletion>,
    session_id: &str,
) -> Result<()> {
    let completions = ready_plan_completions(subagents, completion_rx, session_id);
    for batch in completions.chunks(crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS) {
        let command_id = format!("prompt-headless-{}", cersei_memory::new_session_id());
        let command = RunInput::subagent_completion_follow_up(batch.to_vec())
            .prompt_command(command_id, cersei_memory::PromptCommandStatus::Started);
        session.append_prompt_command(command).await?;
    }
    for active in subagents.active_background_presentations() {
        let _ = subagents.stop(&active.agent_id);
    }
    Ok(())
}

fn ready_plan_completions(
    subagents: &crate::subagents::runs::SubagentRuns,
    completion_rx: &mut mpsc::UnboundedReceiver<crate::subagents::runs::SubagentCompletion>,
    session_id: &str,
) -> Vec<cersei_agent::PromptCommandSubagentCompletion> {
    let mut completions = Vec::new();
    while let Ok(completion) = completion_rx.try_recv() {
        if let Some(context) = claimed_completion_context(subagents, &completion, session_id) {
            completions.push(context);
        }
    }
    completions
}

fn claimed_completion_context(
    subagents: &crate::subagents::runs::SubagentRuns,
    completion: &crate::subagents::runs::SubagentCompletion,
    session_id: &str,
) -> Option<cersei_agent::PromptCommandSubagentCompletion> {
    if completion.session_id != session_id || !subagents.claim_completion(&completion.run_id) {
        return None;
    }
    subagents
        .outcome(&completion.run_id)
        .ok()
        .flatten()
        .and_then(|outcome| {
            crate::subagents::runs::completion_context(
                &outcome,
                crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
            )
        })
}

async fn continue_after_subagent_work(
    session: &mut MimirSession,
    subagents: &crate::subagents::runs::SubagentRuns,
    completion_rx: &mut mpsc::UnboundedReceiver<crate::subagents::runs::SubagentCompletion>,
    session_id: &str,
    execution_window: Option<&ExecutionWindow>,
) -> Result<bool> {
    match next_subagent_follow_up(subagents, completion_rx, session_id, execution_window).await {
        HeadlessFollowUp::FollowUp(completions) => {
            if !completions.is_empty() {
                start_headless_session(
                    session,
                    RunInput::subagent_completion_follow_up(completions),
                    execution_window,
                    subagents,
                )?;
            }
            Ok(true)
        }
        HeadlessFollowUp::Deferred(completions) => {
            if !completions.is_empty() {
                session
                    .append_prompt_command(queued_subagent_follow_up(completions))
                    .await?;
            }
            Ok(false)
        }
        HeadlessFollowUp::Finished => Ok(false),
    }
}

async fn prepare_headless_run(
    args: &RunArgs,
    config_store: &crate::config::ConfigStore,
    session_config: &mut SessionConfig,
) -> Result<HeadlessPreparation> {
    let prompt = read_prompt(&args.prompt).await?;
    let (credentials, _) = config_store.load_auth();
    let connection =
        default_headless_connection(config_store, session_config, &credentials).await?;
    let classifier_connection =
        match connection::classifier_connection(&connection, session_config, &credentials) {
            Ok(connection) => connection,
            Err(error) => {
                eprintln!("Config warning: classifier disabled: {error}");
                None
            }
        };
    let (mcp, mcp_warnings) = crate::mcp::McpRuntime::load(
        config_store.agent_dir(),
        &session_config.cwd,
        session_config.project_trusted,
    );
    for warning in mcp_warnings {
        eprintln!("MCP configuration warning: {warning}");
    }
    let (builder, summary_warning) =
        agent::MimirAgentBuilder::for_session(session_config.clone(), mcp.clone(), &credentials);
    if let Some(warning) = summary_warning {
        eprintln!("Config warning: {warning}");
    }
    let (completion_tx, completion_rx) = mpsc::unbounded_channel();
    let subagents = crate::subagents::runs::SubagentRuns::new(
        session_config.id.clone(),
        session_config.subagents.max_concurrent,
        move |completion| {
            let _ = completion_tx.send(completion);
        },
    );
    for warning in
        crate::subagents::runtime::configure(&subagents, &connection, &builder, &credentials, false)
    {
        eprintln!("Subagent configuration warning: {warning}");
    }

    let trace_recorder = AgentTraceRecorder::start(session_config)?
        .ok_or_else(|| eyre!("agent trace did not start"))?;
    let session_memory = Arc::new(cersei_memory::JsonlSessionStore::with_cwd(
        session_config.dir.clone(),
        &session_config.cwd,
    ));
    let agent = builder.build_parent(agent::ParentAgentBuild {
        connection: &connection,
        classifier_connection: classifier_connection.as_ref(),
        mode: args.mode,
        trace_recorder: Some(trace_recorder.clone()),
        interactive: false,
        session_memory: session_memory.clone(),
        subagents: Some(subagents.clone()),
    })?;
    let mut session = MimirSession::new();
    session.attach_agent(Arc::new(agent));
    session.set_mode(args.mode);
    let plan_store = PlanStore::for_cwd(&session_config.cwd);
    mcp.start_connecting();

    Ok(HeadlessPreparation {
        prompt,
        connection,
        trace_recorder,
        session_memory,
        session,
        plan_store,
        subagents,
        mcp,
        completion_rx,
    })
}

async fn default_headless_connection(
    store: &crate::config::ConfigStore,
    session: &mut SessionConfig,
    credentials: &std::collections::HashMap<String, cersei_provider::registry::ProviderCredential>,
) -> Result<Connection> {
    if let Ok(connection) = resolve_headless_connection(session, credentials) {
        return Ok(connection);
    }

    let cancellation = tokio_util::sync::CancellationToken::new();
    if let Some(snapshot) = store
        .refresh_models_dev_catalog(&cancellation)
        .await
        .map_err(|error| eyre!(error))?
    {
        let (settings, warnings) =
            store.load_settings_with_snapshot(&session.cwd, session.project_trusted, &snapshot);
        for warning in warnings {
            eprintln!("Config warning: {warning}");
        }
        session.apply_settings(settings);
    }
    resolve_headless_connection(session, credentials).map_err(|error| eyre!(error))
}

fn resolve_headless_connection(
    session: &SessionConfig,
    credentials: &std::collections::HashMap<String, cersei_provider::registry::ProviderCredential>,
) -> Result<Connection, String> {
    connection::saved_default_connection(session, credentials)
        .ok()
        .flatten()
        .or_else(|| connection::first_available_connection(session, credentials))
        .map_or_else(
            || connection::environment_default_connection_for_session(session),
            Ok,
        )
}

#[derive(Debug)]
pub(super) enum HeadlessFollowUp {
    FollowUp(Vec<cersei_agent::PromptCommandSubagentCompletion>),
    Deferred(Vec<cersei_agent::PromptCommandSubagentCompletion>),
    Finished,
}

pub(super) async fn next_subagent_follow_up(
    subagents: &crate::subagents::runs::SubagentRuns,
    completion_rx: &mut mpsc::UnboundedReceiver<crate::subagents::runs::SubagentCompletion>,
    session_id: &str,
    execution_window: Option<&ExecutionWindow>,
) -> HeadlessFollowUp {
    let integration_reserve = crate::subagents::runs::PARENT_INTEGRATION_RESERVE;
    let first = match completion_rx.try_recv() {
        Ok(completion) => completion,
        Err(mpsc::error::TryRecvError::Empty) if subagents.has_background_work() => {
            if let Some(window) = execution_window {
                let wait = window.work_remaining().saturating_sub(integration_reserve);
                if wait.is_zero() {
                    return HeadlessFollowUp::Finished;
                }
                tokio::select! {
                    biased;
                    completion = completion_rx.recv() => {
                        let Some(completion) = completion else {
                            return HeadlessFollowUp::Finished;
                        };
                        completion
                    }
                    () = tokio::time::sleep(wait) => return HeadlessFollowUp::Finished,
                }
            } else {
                let Some(completion) = completion_rx.recv().await else {
                    return HeadlessFollowUp::Finished;
                };
                completion
            }
        }
        Err(mpsc::error::TryRecvError::Empty | mpsc::error::TryRecvError::Disconnected) => {
            return HeadlessFollowUp::Finished;
        }
    };
    let mut completed = vec![first];
    while completed.len() < crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS
        && let Ok(completion) = completion_rx.try_recv()
    {
        completed.push(completion);
    }
    let completions = completed
        .into_iter()
        .filter_map(|completion| {
            (completion.session_id == session_id && subagents.claim_completion(&completion.run_id))
                .then_some(completion)
        })
        .filter_map(|completion| subagents.outcome(&completion.run_id).ok().flatten())
        .filter_map(|outcome| {
            crate::subagents::runs::completion_context(
                &outcome,
                crate::subagents::runs::COMPLETION_PREVIEW_CHARS,
            )
        })
        .collect();
    if execution_window.is_some_and(|window| window.work_remaining() <= integration_reserve) {
        HeadlessFollowUp::Deferred(completions)
    } else {
        HeadlessFollowUp::FollowUp(completions)
    }
}

pub(super) fn queued_subagent_follow_up(
    completions: Vec<cersei_agent::PromptCommandSubagentCompletion>,
) -> cersei_memory::SessionPromptCommand {
    let command_id = format!("prompt-headless-{}", cersei_memory::new_session_id());
    RunInput::subagent_completion_follow_up(completions)
        .with_prompt_command_id(command_id.clone())
        .prompt_command(command_id, cersei_memory::PromptCommandStatus::Queued)
}

async fn read_prompt(source: &PromptSource) -> Result<String> {
    let prompt = match source {
        PromptSource::Text(prompt) => prompt.clone(),
        PromptSource::Stdin => {
            let mut prompt = String::new();
            tokio::io::stdin()
                .read_to_string(&mut prompt)
                .await
                .wrap_err("failed to read prompt from stdin")?;
            prompt.trim_end_matches(['\r', '\n']).to_string()
        }
    };

    if prompt.trim().is_empty() {
        return Err(eyre!("prompt must not be empty"));
    }
    Ok(prompt)
}

fn write_setup_deadline(format: OutputFormat, session: &SessionConfig) -> Result<()> {
    let message = "run deadline expired during headless setup";
    if format == OutputFormat::Text {
        eprintln!("Error: {message}");
        return Ok(());
    }
    let record = json!({
        "schema": "mimir.run.v2",
        "event": "run_finished",
        "outcome": "error",
        "session_id": &session.id,
        "trace_path": path_string(session.trace_path()),
        "error": message,
        "execution": {
            "terminal_cause": "deadline",
            "stage": "setup"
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
}

impl<'a> RunOutput<'a> {
    const fn new(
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
        }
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
            OutputFormat::Text => Self::write_text_event(event, state),
            OutputFormat::Json => Ok(()),
            OutputFormat::Jsonl => {
                let record = event_record(event, state);
                Self::write_json_line(&record)
            }
        }
    }

    fn write_finish(&mut self, summary: &Value, state: &RunState) -> Result<()> {
        match self.format {
            OutputFormat::Text => self.write_text_finish(state),
            OutputFormat::Json => Self::write_json_finish(summary),
            OutputFormat::Jsonl => Self::write_json_line(summary),
        }
    }

    fn write_text_event(event: &SessionEvent, state: &RunState) -> Result<()> {
        if let Some(text) = Self::text_delta(event, state) {
            let mut stdout = io::stdout().lock();
            stdout.write_all(text.as_bytes())?;
            stdout.flush()?;
        }
        Ok(())
    }

    pub(super) fn text_delta<'event>(
        event: &'event SessionEvent,
        state: &RunState,
    ) -> Option<&'event str> {
        if state.primary_result_is_pinned() {
            return None;
        }
        let SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) = event else {
            return None;
        };
        Some(text)
    }

    fn write_text_finish(&self, state: &RunState) -> Result<()> {
        let mut stdout = io::stdout().lock();
        if state.streamed_text().is_empty() {
            let text = state.final_text();
            if !text.is_empty() {
                writeln!(stdout, "{text}")?;
            }
        } else if !state.streamed_text().ends_with('\n') {
            writeln!(stdout)?;
        }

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
