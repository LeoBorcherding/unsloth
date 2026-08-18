use std::{
    io::{self, Write},
    path::Path,
};

use cersei_agent::{
    ExecutionBudgetSource, ExecutionWindow, RunInput, SessionMode,
    events::{SessionEvent, StreamEvent},
};
use color_eyre::eyre::{Result, WrapErr, eyre};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

use crate::{
    llm::connection::Connection,
    runtime::{SessionHost, SessionHostFollowUp, SessionHostOpen},
    session::SessionConfig,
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
    let (mut session_config, config_warnings) = SessionConfig::new_with_launch_options(
        &config_store,
        args.project_trust_override,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    session_config.trace.enabled = true;
    session_config.trace.dir.clone_from(&args.trace_dir);

    let deadline_session = session_config.clone();
    let preparation = async {
        let prompt = read_prompt(&args.prompt).await?;
        let (host, warnings) = SessionHost::open(
            &config_store,
            SessionHostOpen {
                session_config,
                mode: args.mode,
                interactive: false,
                connection: None,
                mcp_servers: Vec::new(),
                require_trace: true,

                tool_extensions: cersei_tools::Extensions::default(),
            },
        )
        .await?;
        Ok::<_, color_eyre::Report>((prompt, host, warnings))
    };
    let (prompt, mut host, warnings) = if let Some(window) = execution_window.as_ref() {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(window.deadline()) => {
                write_setup_deadline(args.output, &deadline_session)?;
                return Err(eyre!("run deadline expired during headless setup"));
            }
            result = preparation => result?,
        }
    } else {
        preparation.await?
    };
    for warning in config_warnings.into_iter().chain(warnings) {
        eprintln!("Config warning: {warning}");
    }

    let result = run_prepared_headless(&args, execution_window, prompt, &mut host).await;
    let mut shutdown = host.shutdown().await;
    if !shutdown.completed() {
        shutdown = host.shutdown().await;
    }
    if shutdown.completed() {
        result
    } else {
        let cleanup_error = eyre!(
            "headless runtime cleanup did not settle: parent={:?}, subagents_settled={}",
            shutdown.parent,
            shutdown.subagents_settled
        );
        match result {
            Ok(()) => Err(cleanup_error),
            Err(error) => Err(error.wrap_err(cleanup_error.to_string())),
        }
    }
}

async fn run_prepared_headless(
    args: &RunArgs,
    execution_window: Option<ExecutionWindow>,
    prompt: String,
    host: &mut SessionHost,
) -> Result<()> {
    let session_config = host.config().clone();
    let connection = host.connection().clone();
    let trace_recorder = host
        .trace_recorder()
        .cloned()
        .ok_or_else(|| eyre!("agent trace did not start"))?;
    let mut state = RunState::new();
    let mut output = RunOutput::new(args.output, args.mode, &session_config, &connection);
    output.write_start()?;
    let (input, use_outer_window) = match crate::commands::parse_session_command(&prompt) {
        Some(Ok(crate::commands::SessionCommand::Goal(command))) => {
            let mut goal = crate::goal::GoalRuntime::default();
            let outer_remaining = execution_window.as_ref().map(ExecutionWindow::remaining);
            match crate::goal::lower(&mut goal, command, outer_remaining)
                .map_err(|message| eyre!(message))?
            {
                crate::goal::GoalAction::Start(goal) => (goal.input(), false),
                crate::goal::GoalAction::Stop(_) => return Err(eyre!("No goal is active")),
            }
        }
        Some(Err(error)) => return Err(eyre!(error.to_string())),
        _ => (RunInput::new(prompt), true),
    };
    host.start(
        input,
        use_outer_window
            .then_some(execution_window.as_ref())
            .flatten(),
    )?;
    let mut subagent_follow_up_started = false;

    loop {
        drain_session_events(host, &mut state, &mut output, args.mode).await?;

        if state
            .output()
            .is_some_and(|output| output.goal_completion.is_some())
        {
            if let Some(completion) = state
                .output()
                .and_then(|output| output.goal_completion.as_ref())
            {
                host.subagents().settle_goal(&completion.goal_id);
            }

            break;
        }
        if subagent_follow_up_started && args.output != OutputFormat::Text {
            state.refresh_primary_result();
        } else {
            state.pin_primary_result();
        }

        if args.mode == SessionMode::Plan {
            host.finish_plan_turn().await?;
            break;
        }
        let Some(started) = continue_after_subagent_work(host, execution_window.as_ref()).await?
        else {
            break;
        };
        subagent_follow_up_started = started;
    }

    let summary = summary_record(&session_config, args.mode, &connection, &state);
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

async fn drain_session_events(
    host: &mut SessionHost,
    state: &mut RunState,
    output: &mut RunOutput<'_>,
    mode: SessionMode,
) -> Result<()> {
    while let Some(event) = host.next_event().await {
        let plan_document = host.record_event(&event).await?;
        state.observe_event(&event, mode, plan_document);
        output.write_event(&event, state)?;
    }
    Ok(())
}

async fn continue_after_subagent_work(
    host: &mut SessionHost,
    execution_window: Option<&ExecutionWindow>,
) -> Result<Option<bool>> {
    match host.next_subagent_follow_up(execution_window).await {
        SessionHostFollowUp::Ready(completions) => {
            let started = !completions.is_empty();
            if started {
                host.start(
                    RunInput::subagent_completion_follow_up(completions),
                    execution_window,
                )?;
            }
            Ok(Some(started))
        }
        SessionHostFollowUp::Deferred(completions) => {
            if !completions.is_empty() {
                host.session()
                    .append_prompt_command(SessionHost::queued_subagent_follow_up(completions))
                    .await?;
            }
            Ok(None)
        }
        SessionHostFollowUp::Finished => Ok(None),
    }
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
        let final_text = state.final_text();
        let goal_summary_is_authoritative = state
            .output()
            .is_some_and(|output| output.goal_completion.is_some());
        if state.streamed_text().is_empty() {
            if !final_text.is_empty() {
                writeln!(stdout, "{final_text}")?;
            }
        } else {
            if !state.streamed_text().ends_with('\n') {
                writeln!(stdout)?;
            }
            if goal_summary_is_authoritative && final_text != state.streamed_text() {
                writeln!(stdout, "{final_text}")?;
            }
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
