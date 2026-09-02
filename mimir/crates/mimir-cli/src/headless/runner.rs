use std::{
    io::{self, Write},
    path::Path,
};

use color_eyre::eyre::{Result, WrapErr, eyre};
use mimir_agent::{
    ExecutionBudgetSource, ExecutionWindow, RunInput, SessionMode,
    events::{SessionEvent, StreamEvent},
};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

use crate::{
    llm::connection::Connection,
    runtime::{RuntimeHost, SessionFrontend, SessionHost, SessionHostFollowUp, SessionHostOpen},
    session::SessionConfig,
};

use super::{
    args::{OutputFormat, PromptSource, RunArgs},
    events::{RunState, event_record, summary_record},
};

pub(crate) async fn run(runtime: RuntimeHost, args: RunArgs) -> Result<()> {
    let execution_window = args.run_timeout_seconds.map(|seconds| {
        ExecutionWindow::new(
            std::time::Duration::from_secs(seconds),
            ExecutionBudgetSource::ConfiguredRoot,
        )
    });
    let config_store = runtime.config_store();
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
        let (host, warnings) = runtime
            .open_session(SessionHostOpen {
                session_config,
                mode: args.mode,

                frontend: SessionFrontend::Headless,
                interactive: false,
                connection: None,

                resolve_default: true,
                completion_callback: None,
                mcp_servers: Vec::new(),
                require_trace: true,

                tool_extensions: mimir_tools::Extensions::default(),
            })
            .await?;
        Ok::<_, color_eyre::Report>((prompt, host, warnings))
    };
    let (prompt, mut host, warnings) = if let Some(window) = execution_window.as_ref() {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(window.deadline()) => {
                write_pre_run_deadline(args.output, &deadline_session, "setup")?;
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
    let shutdown = runtime.close_session(&mut host).await;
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
    let mut state = RunState::new();
    let mut output = RunOutput::new(args.output, args.mode, &session_config, &connection);
    let command_outcome = match host.command_snapshot().accept(&prompt) {
        Some(accepted) => {
            let accepted = accepted.map_err(|error| eyre!(error))?;
            let dispatch = accepted
                .dispatch_with_deadline(execution_window.as_ref().map(ExecutionWindow::deadline));
            let outcome = if let Some(window) = execution_window.as_ref() {
                tokio::select! {
                    biased;
                    () = tokio::time::sleep_until(window.deadline()) => {
                        write_pre_run_deadline(args.output, &session_config, "command dispatch")?;
                        return Err(eyre!("run deadline expired during headless command dispatch"));
                    }
                    outcome = dispatch => outcome.map_err(|error| eyre!(error))?,
                }
            } else {
                dispatch.await.map_err(|error| eyre!(error))?
            };
            Some(outcome)
        }
        None => None,
    };
    let (input, use_outer_window) = match command_outcome {
        Some(crate::commands::CommandOutcome::Display(message)) => {
            write_headless_command_display(args.output, &session_config.id, &message)?;
            return Ok(());
        }
        Some(crate::commands::CommandOutcome::Prompt(prompt)) => {
            let input = host.session().route_goal_prompt(RunInput::new(prompt));
            (input, true)
        }
        Some(crate::commands::CommandOutcome::Native(crate::commands::TuiCommand::Session(
            crate::commands::SessionCommand::Goal(command),
        ))) => {
            let start_input = command.start_objective().map(RunInput::new);
            let outer_remaining = execution_window.as_ref().map(ExecutionWindow::remaining);
            match host
                .session_mut()
                .lower_goal(command, start_input, outer_remaining)
                .map_err(|message| eyre!(message))?
            {
                crate::goal::GoalAction::Start(goal) | crate::goal::GoalAction::Resume(goal) => {
                    let input = goal.input();
                    host.session_mut().commit_goal(goal);
                    (input, false)
                }
                crate::goal::GoalAction::Show(record) => {
                    write_headless_goal(args.output, record.as_ref())?;
                    return Ok(());
                }
                crate::goal::GoalAction::Changed(record)
                | crate::goal::GoalAction::Cleared(record) => {
                    let context = host
                        .session()
                        .goal_context()
                        .ok_or_else(|| eyre!("Goal state is unavailable"))?;
                    crate::goal::persist_changes(host.memory(), &session_config.id, &context)
                        .await?;
                    if crate::goal::phase_stops_children(record.phase) {
                        host.subagents().settle_goal(&record.id);
                    }
                    if record.phase.is_terminal() {
                        host.session_mut().settle_terminal_goal();
                    }
                    write_headless_goal_outcome(args.output, &session_config.id, &record)?;
                    return Ok(());
                }
            }
        }
        Some(crate::commands::CommandOutcome::Native(crate::commands::TuiCommand::Session(
            crate::commands::SessionCommand::Init { focus },
        ))) => (crate::commands::init_run_input(focus.as_deref()), true),
        Some(crate::commands::CommandOutcome::Native(crate::commands::TuiCommand::Session(
            crate::commands::SessionCommand::Plan { task: Some(task) },
        ))) => (RunInput::new(task), true),
        Some(crate::commands::CommandOutcome::Native(crate::commands::TuiCommand::Session(
            crate::commands::SessionCommand::Plan { task: None },
        ))) => return Err(eyre!("/plan requires a task in headless mode")),
        Some(crate::commands::CommandOutcome::Native(crate::commands::TuiCommand::Session(
            crate::commands::SessionCommand::Compress,
        ))) => {
            let token = tokio_util::sync::CancellationToken::new();
            let outcome = host.session().compress_context(&token).await?;
            let message = match outcome {
                mimir_agent::HistoryCompressionOutcome::Applied { .. } => "Context compressed.",
                mimir_agent::HistoryCompressionOutcome::NoCompletedHistory => {
                    "There is no completed history to compress."
                }
                mimir_agent::HistoryCompressionOutcome::TimeUnavailable => {
                    "Not enough execution time remains to compress context."
                }
                mimir_agent::HistoryCompressionOutcome::SessionChanged => {
                    "Session changed while compressing context."
                }
            };
            write_headless_command_display(args.output, &session_config.id, message)?;
            return Ok(());
        }
        Some(crate::commands::CommandOutcome::Native(_)) => {
            return Err(eyre!("frontend-specific command reached headless dispatch"));
        }
        None => {
            let input = host.session().route_goal_prompt(RunInput::new(prompt));
            (input, true)
        }
    };
    let root_goal_id = match input.task_intent() {
        mimir_types::TaskIntent::Goal { goal } => Some(goal.id.clone()),
        _ => None,
    };

    output.write_start()?;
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
            if let Some(goal_id) = host.session_mut().settle_terminal_goal() {
                host.subagents().settle_goal(&goal_id);
            }
            break;
        }

        if let Some(goal_id) = &root_goal_id
            && let Some(record) = host
                .session()
                .goal_record()
                .filter(|record| &record.id == goal_id)
            && record.phase != mimir_types::GoalPhase::Active
        {
            if crate::goal::phase_stops_children(record.phase) {
                host.subagents().settle_goal(&record.id);
            }
            if record.phase.is_terminal() {
                host.session_mut().settle_terminal_goal();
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

    let mut summary = summary_record(&session_config, args.mode, &connection, &state);

    summary["sessionId"] = Value::String(session_config.id.clone());
    let goal_record = host.session().goal_record();
    let interaction = goal_record.as_ref().and_then(crate::goal::interaction);
    let interaction_required = interaction.is_some();
    if let Some((kind, question)) = interaction {
        summary["outcome"] = Value::String("interaction-required".to_string());
        summary["interaction"] = json!({
            "kind": kind,
            "question": question,
            "command": "/goal resume"
        });
    }
    host.record_run_finished(&summary)
        .await
        .wrap_err("failed to write run_finished trace record")?;
    output.write_finish(&summary, &state)?;
    if interaction_required {
        if args.output == OutputFormat::Text {
            if let Some((_, Some(question))) = interaction {
                println!("Interaction required: {question}");
            } else {
                println!("Interaction required: continue with /goal resume");
            }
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

async fn drain_session_events(
    host: &mut SessionHost,
    state: &mut RunState,
    output: &mut RunOutput<'_>,
    mode: SessionMode,
) -> Result<()> {
    while let Some(event) = host.next_event().await {
        let plan_document = match &event {
            SessionEvent::Plan(
                mimir_agent::events::PlanEvent::Submitted { id, .. }
                | mimir_agent::events::PlanEvent::Updated { id, .. },
            ) => host.observed_plan_document(id).await,
            _ => None,
        };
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

fn write_pre_run_deadline(
    format: OutputFormat,
    session: &SessionConfig,
    stage: &'static str,
) -> Result<()> {
    let message = format!("run deadline expired during headless {stage}");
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

    text_attempt: String,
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

            text_attempt: String::new(),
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
            OutputFormat::Text => self.write_text_event(event, state),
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

    fn write_text_event(&mut self, event: &SessionEvent, state: &RunState) -> Result<()> {
        match event {
            SessionEvent::Turn(mimir_agent::TurnEvent::ModelResponseStarted { .. })
            | SessionEvent::Run(
                mimir_agent::RunEvent::ModelAttemptReset(_) | mimir_agent::RunEvent::Error(_),
            ) => self.text_attempt.clear(),
            SessionEvent::Stream(StreamEvent::TextDelta { text, .. })
                if !state.primary_result_is_pinned() =>
            {
                self.text_attempt.push_str(text);
            }
            SessionEvent::Turn(mimir_agent::TurnEvent::Completed { .. })
                if !self.text_attempt.is_empty() =>
            {
                let mut stdout = io::stdout().lock();
                stdout.write_all(self.text_attempt.as_bytes())?;
                stdout.flush()?;
                self.text_attempt.clear();
            }
            _ => {}
        }
        Ok(())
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
