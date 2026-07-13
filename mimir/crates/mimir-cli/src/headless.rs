use std::{
    ffi::OsString,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command as ProcessCommand, Stdio},
    sync::Arc,
};

use cersei_agent::{
    ExecutionBudgetSource, ExecutionWindow, RunInput, SessionMode,
    events::{SessionEvent, StreamEvent},
    turn_mode::{BuildSubmode, ModeSelection, TurnMode},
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

mod events;

use events::{RunState, event_record, summary_record};

const USAGE: &str = "\
Usage:
  mimir [--approve|--no-approve]
  mimir --version
  mimir run [--approve|--no-approve] [--mode build|plan] [--output text|json|jsonl] [--trace-dir <path>] [--run-timeout-seconds <positive>] [PROMPT|-]
  mimir contract dump --mode build|plan [--submode chat|advanced-chat|brainstorm|fast-code|code|run-verify|setup|niche] --provider <provider> [--interactive|--headless] --format json|markdown
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Command {
    Tui {
        project_trust_override: Option<bool>,
    },
    Help,

    Version,
    Run(RunArgs),
    ContractDump(ContractDumpArgs),
    MemoryExitSummary(MemoryExitSummaryArgs),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunArgs {
    prompt: PromptSource,
    mode: SessionMode,
    project_trust_override: Option<bool>,
    output: OutputFormat,
    trace_dir: Option<PathBuf>,
    run_timeout_seconds: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContractDumpArgs {
    mode: SessionMode,
    submode: Option<BuildSubmode>,
    provider: String,
    interactive: bool,
    format: ContractDumpFormat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MemoryExitSummaryArgs {
    session_id: String,
    cwd: PathBuf,
    project_trusted: bool,
    reason: cersei_agent::session_memory::ExitSummaryReason,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PromptSource {
    Text(String),
    Stdin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Text,
    Json,
    Jsonl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContractDumpFormat {
    Json,
    Markdown,
}

pub(crate) fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub(crate) fn usage() -> &'static str {
    USAGE
}

pub(crate) fn parse_env() -> Result<Command> {
    parse_args(std::env::args_os())
}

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

    let input = if let Some(window) = execution_window.clone() {
        RunInput::new(prompt).with_execution_window(window)
    } else {
        RunInput::new(prompt)
    };
    session.start(input)?;
    loop {
        while let Some(event) = session.next_event().await {
            state
                .record_event(
                    &event,
                    session_config,
                    &plan_store,
                    session_memory.as_ref(),
                    args.mode,
                )
                .await?;
            output.write_event(&event, &state)?;
        }
        match next_subagent_follow_up(
            &subagents,
            &mut completion_rx,
            &session_config.id,
            execution_window.as_ref(),
        )
        .await
        {
            HeadlessFollowUp::FollowUp(completions) => {
                if completions.is_empty() {
                    continue;
                }
                let input = if let Some(window) = execution_window.clone() {
                    RunInput::subagent_completion_follow_up(completions)
                        .with_execution_window(window)
                } else {
                    RunInput::subagent_completion_follow_up(completions)
                };
                session.start(input)?;
            }
            HeadlessFollowUp::Deferred(completions) => {
                if !completions.is_empty() {
                    let command = queued_subagent_follow_up(completions);
                    session.append_prompt_command(command).await?;
                }
                break;
            }
            HeadlessFollowUp::Finished => break,
        }
    }

    let summary = summary_record(session_config, args.mode, &connection, &state);
    trace_recorder.record_run_finished(&summary);
    output.write_finish(&summary, &state)?;
    if let Some(error) = state.error() {
        return Err(eyre!(error.to_string()));
    }
    if !state.is_complete() {
        return Err(eyre!("agent stream ended without completion"));
    }

    if let Err(error) = spawn_memory_exit_summary_worker(
        session_config,
        cersei_agent::session_memory::ExitSummaryReason::HeadlessCompletion,
    ) {
        eprintln!("Memory exit summary warning: {error}");
    }
    Ok(())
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
    let mimir_memory = cersei_memory::MimirMemory::for_agent_dir(config_store.agent_dir())?;
    let (mcp, mcp_warnings) = crate::mcp::McpRuntime::load(
        config_store.agent_dir(),
        &session_config.cwd,
        session_config.project_trusted,
    );
    for warning in mcp_warnings {
        eprintln!("MCP configuration warning: {warning}");
    }
    let (builder, summary_warning) = agent::MimirAgentBuilder::for_session(
        session_config.clone(),
        mimir_memory,
        mcp.clone(),
        &credentials,
    );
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
enum HeadlessFollowUp {
    FollowUp(Vec<cersei_agent::PromptCommandSubagentCompletion>),
    Deferred(Vec<cersei_agent::PromptCommandSubagentCompletion>),
    Finished,
}

async fn next_subagent_follow_up(
    subagents: &crate::subagents::runs::SubagentRuns,
    completion_rx: &mut mpsc::UnboundedReceiver<crate::subagents::runs::SubagentCompletion>,
    session_id: &str,
    execution_window: Option<&ExecutionWindow>,
) -> HeadlessFollowUp {
    const MIN_PARENT_TURN: std::time::Duration = std::time::Duration::from_secs(10);
    let first = match completion_rx.try_recv() {
        Ok(completion) => completion,
        Err(mpsc::error::TryRecvError::Empty) if subagents.has_background_work() => {
            if let Some(window) = execution_window {
                let wait = window.remaining().saturating_sub(MIN_PARENT_TURN);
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
    if execution_window.is_some_and(|window| window.remaining() <= MIN_PARENT_TURN) {
        HeadlessFollowUp::Deferred(completions)
    } else {
        HeadlessFollowUp::FollowUp(completions)
    }
}

fn queued_subagent_follow_up(
    completions: Vec<cersei_agent::PromptCommandSubagentCompletion>,
) -> cersei_memory::SessionPromptCommand {
    let command_id = format!("prompt-headless-{}", cersei_memory::new_session_id());
    RunInput::subagent_completion_follow_up(completions)
        .with_prompt_command_id(command_id.clone())
        .prompt_command(command_id, cersei_memory::PromptCommandStatus::Queued)
}

pub(crate) async fn run_memory_exit_summary(args: &MemoryExitSummaryArgs) -> Result<()> {
    if !args.project_trusted {
        return Ok(());
    }
    let config_store = crate::config::ConfigStore::from_env();
    let (mut session_config, _) = SessionConfig::for_cwd_with_launch_options(
        &config_store,
        args.cwd.clone(),
        Some(args.project_trusted),
        crate::trust::ProjectTrustInteraction::Headless,
    );
    session_config.id.clone_from(&args.session_id);

    let (credentials, _) = config_store.load_auth();
    let connection =
        default_headless_connection(&config_store, &mut session_config, &credentials).await?;
    let mimir_memory = cersei_memory::MimirMemory::for_agent_dir(config_store.agent_dir())?;
    let (builder, summary_warning) = agent::MimirAgentBuilder::for_session(
        session_config.clone(),
        mimir_memory,
        crate::mcp::McpRuntime::empty(),
        &credentials,
    );
    if let Some(warning) = summary_warning {
        eprintln!("Config warning: {warning}");
    }
    let agent = builder.build_parent(agent::ParentAgentBuild {
        connection: &connection,
        classifier_connection: None,
        mode: SessionMode::Build,
        trace_recorder: None,
        interactive: false,
        session_memory: Arc::new(cersei_memory::JsonlSessionStore::with_cwd(
            session_config.dir.clone(),
            &session_config.cwd,
        )),
        subagents: None,
    })?;

    let _ =
        cersei_agent::session_memory::generate_and_append_exit_summary(&agent, args.reason).await?;
    Ok(())
}

pub(crate) fn spawn_memory_exit_summary_worker(
    session_config: &SessionConfig,
    reason: cersei_agent::session_memory::ExitSummaryReason,
) -> io::Result<()> {
    if !session_config.project_trusted {
        return Ok(());
    }
    let executable = std::env::current_exe()?;
    ProcessCommand::new(executable)
        .arg("__memory-exit-summary")
        .arg("--session-id")
        .arg(&session_config.id)
        .arg("--cwd")
        .arg(&session_config.cwd)
        .arg("--project-trusted")
        .arg(session_config.project_trusted.to_string())
        .arg("--reason")
        .arg(reason.as_str())
        .current_dir(&session_config.cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(())
}

fn parse_args<I, S>(args: I) -> Result<Command>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut args = args
        .into_iter()
        .map(|arg| string_arg(arg.into()))
        .collect::<Result<Vec<_>>>()?
        .into_iter();
    let _binary = args.next();
    let Some(command) = args.next() else {
        return Ok(Command::Tui {
            project_trust_override: None,
        });
    };

    match command.as_str() {
        "-h" | "--help" => Ok(Command::Help),

        "-V" | "--version" => reject_extra_args(args, &command, Command::Version),
        "--approve" | "--no-approve" => {
            if let Some(extra) = args.next() {
                return Err(eyre!(
                    "unexpected argument after {command}: {extra}\n\n{USAGE}"
                ));
            }
            Ok(Command::Tui {
                project_trust_override: Some(command == "--approve"),
            })
        }
        "run" => {
            let args = args.collect::<Vec<_>>();
            parse_run_args(&args)
        }
        "__memory-exit-summary" => {
            let args = args.collect::<Vec<_>>();
            parse_memory_exit_summary_args(&args)
        }

        "contract" => {
            let args = args.collect::<Vec<_>>();
            parse_contract_args(&args)
        }
        _ => Err(eyre!("unknown command: {command}\n\n{USAGE}")),
    }
}

fn reject_extra_args(
    mut args: impl Iterator<Item = String>,
    command: &str,
    parsed: Command,
) -> Result<Command> {
    if let Some(extra) = args.next() {
        return Err(eyre!(
            "unexpected argument after {command}: {extra}\n\n{USAGE}"
        ));
    }
    Ok(parsed)
}

fn parse_memory_exit_summary_args(args: &[String]) -> Result<Command> {
    let mut session_id = None;
    let mut cwd = None;
    let mut project_trusted = None;
    let mut reason = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--session-id" => {
                index += 1;
                session_id = Some(required_value(args, index, "--session-id")?.to_string());
            }
            "--cwd" => {
                index += 1;
                cwd = Some(PathBuf::from(required_value(args, index, "--cwd")?));
            }
            "--project-trusted" => {
                index += 1;
                project_trusted = Some(parse_bool(required_value(
                    args,
                    index,
                    "--project-trusted",
                )?)?);
            }
            "--reason" => {
                index += 1;
                reason = Some(parse_exit_summary_reason(required_value(
                    args, index, "--reason",
                )?)?);
            }
            other => return Err(eyre!("unexpected __memory-exit-summary argument: {other}")),
        }
        index += 1;
    }
    Ok(Command::MemoryExitSummary(MemoryExitSummaryArgs {
        session_id: session_id.ok_or_else(|| eyre!("missing --session-id"))?,
        cwd: cwd.ok_or_else(|| eyre!("missing --cwd"))?,
        project_trusted: project_trusted.ok_or_else(|| eyre!("missing --project-trusted"))?,
        reason: reason.ok_or_else(|| eyre!("missing --reason"))?,
    }))
}

fn parse_bool(value: &str) -> Result<bool> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(eyre!("expected true or false, got {value}")),
    }
}

fn parse_exit_summary_reason(
    value: &str,
) -> Result<cersei_agent::session_memory::ExitSummaryReason> {
    match value {
        "session-end" => Ok(cersei_agent::session_memory::ExitSummaryReason::SessionEnd),
        "headless-completion" => {
            Ok(cersei_agent::session_memory::ExitSummaryReason::HeadlessCompletion)
        }
        _ => Err(eyre!("unknown exit-summary reason: {value}")),
    }
}

fn parse_contract_args(args: &[String]) -> Result<Command> {
    if args.first().map(String::as_str) != Some("dump") {
        return Err(eyre!("expected `mimir contract dump`\n\n{USAGE}"));
    }

    let mut mode = None;
    let mut submode = None;
    let mut provider = None;
    let mut interactive = true;
    let mut format = ContractDumpFormat::Markdown;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "--mode" => {
                index += 1;
                mode = Some(parse_mode(required_value(args, index, "--mode")?)?);
            }
            "--provider" => {
                index += 1;
                provider = Some(required_value(args, index, "--provider")?.to_string());
            }
            "--submode" => {
                index += 1;
                submode = Some(parse_build_submode(required_value(
                    args,
                    index,
                    "--submode",
                )?)?);
            }
            "--interactive" => {
                interactive = true;
            }
            "--headless" => {
                interactive = false;
            }
            "--format" => {
                index += 1;
                format = parse_contract_format(required_value(args, index, "--format")?)?;
            }
            flag if flag.starts_with('-') => return Err(eyre!("unknown flag: {flag}\n\n{USAGE}")),
            extra => return Err(eyre!("unexpected argument: {extra}\n\n{USAGE}")),
        }
        index += 1;
    }

    let mode = mode.ok_or_else(|| eyre!("--mode is required\n\n{USAGE}"))?;
    if mode == SessionMode::Plan && submode.is_some() {
        return Err(eyre!(
            "--submode is only valid with --mode build\n\n{USAGE}"
        ));
    }

    Ok(Command::ContractDump(ContractDumpArgs {
        mode,
        submode,
        provider: provider.ok_or_else(|| eyre!("--provider is required\n\n{USAGE}"))?,
        interactive,
        format,
    }))
}

fn parse_run_args(args: &[String]) -> Result<Command> {
    let mut mode = SessionMode::Build;
    let mut project_trust_override = None;
    let mut output = OutputFormat::Text;
    let mut trace_dir = None;
    let mut run_timeout_seconds = None;
    let mut prompt_parts = Vec::new();
    let mut read_stdin = false;
    let mut index = 0;

    while index < args.len() {
        let arg = &args[index];
        match arg.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "--mode" => {
                index += 1;
                mode = parse_mode(required_value(args, index, "--mode")?)?;
            }
            "--approve" => {
                set_project_trust_override(&mut project_trust_override, true, "--approve")?;
            }
            "--no-approve" => {
                set_project_trust_override(&mut project_trust_override, false, "--no-approve")?;
            }
            "--output" => {
                index += 1;
                output = parse_output(required_value(args, index, "--output")?)?;
            }
            "--trace-dir" => {
                index += 1;
                trace_dir = Some(PathBuf::from(required_value(args, index, "--trace-dir")?));
            }
            "--run-timeout-seconds" => {
                index += 1;
                let value = required_value(args, index, "--run-timeout-seconds")?;
                let seconds = value
                    .parse::<u64>()
                    .map_err(|_| eyre!("--run-timeout-seconds must be a positive integer"))?;
                if seconds == 0 {
                    return Err(eyre!("--run-timeout-seconds must be positive"));
                }
                if run_timeout_seconds.replace(seconds).is_some() {
                    return Err(eyre!("--run-timeout-seconds may be specified only once"));
                }
            }
            "-" => read_stdin = true,
            flag if flag.starts_with('-') => return Err(eyre!("unknown flag: {flag}\n\n{USAGE}")),
            text => prompt_parts.push(text.to_string()),
        }
        index += 1;
    }

    if read_stdin && !prompt_parts.is_empty() {
        return Err(eyre!(
            "use either a prompt argument or '-', not both\n\n{USAGE}"
        ));
    }

    let prompt = if read_stdin {
        PromptSource::Stdin
    } else if prompt_parts.is_empty() {
        return Err(eyre!("mimir run requires a prompt or '-'\n\n{USAGE}"));
    } else {
        PromptSource::Text(prompt_parts.join(" "))
    };

    Ok(Command::Run(RunArgs {
        prompt,
        mode,
        project_trust_override,
        output,
        trace_dir,
        run_timeout_seconds,
    }))
}

fn set_project_trust_override(current: &mut Option<bool>, trusted: bool, flag: &str) -> Result<()> {
    if current.is_some_and(|existing| existing != trusted) {
        return Err(eyre!("conflicting project trust flags: {flag}\n\n{USAGE}"));
    }
    *current = Some(trusted);
    Ok(())
}

fn required_value<'a>(args: &'a [String], index: usize, flag: &str) -> Result<&'a str> {
    args.get(index)
        .map(String::as_str)
        .filter(|value| !value.starts_with('-'))
        .ok_or_else(|| eyre!("{flag} requires a value\n\n{USAGE}"))
}

fn parse_mode(value: &str) -> Result<SessionMode> {
    match value {
        "build" => Ok(SessionMode::Build),
        "plan" => Ok(SessionMode::Plan),
        _ => Err(eyre!("--mode must be build or plan\n\n{USAGE}")),
    }
}

fn parse_build_submode(value: &str) -> Result<BuildSubmode> {
    match value {
        "chat" => Ok(BuildSubmode::Chat),
        "advanced-chat" | "advanced_chat" => Ok(BuildSubmode::AdvancedChat),
        "brainstorm" => Ok(BuildSubmode::Brainstorm),
        "fast-code" | "fast_code" => Ok(BuildSubmode::FastCode),
        "code" => Ok(BuildSubmode::Code),
        "run-verify" | "run_verify" => Ok(BuildSubmode::RunVerify),
        "setup" => Ok(BuildSubmode::Setup),
        "niche" => Ok(BuildSubmode::Niche),
        _ => Err(eyre!(
            "--submode must be chat, advanced-chat, brainstorm, fast-code, code, run-verify, setup, or niche\n\n{USAGE}"
        )),
    }
}

fn parse_output(value: &str) -> Result<OutputFormat> {
    match value {
        "text" => Ok(OutputFormat::Text),
        "json" => Ok(OutputFormat::Json),
        "jsonl" => Ok(OutputFormat::Jsonl),
        _ => Err(eyre!("--output must be text, json, or jsonl\n\n{USAGE}")),
    }
}

fn parse_contract_format(value: &str) -> Result<ContractDumpFormat> {
    match value {
        "json" => Ok(ContractDumpFormat::Json),
        "markdown" => Ok(ContractDumpFormat::Markdown),
        _ => Err(eyre!("--format must be json or markdown\n\n{USAGE}")),
    }
}

pub(crate) fn dump_contract(args: &ContractDumpArgs) -> Result<()> {
    let cwd = std::env::current_dir().wrap_err("failed to resolve current directory")?;
    let config_store = crate::config::ConfigStore::from_env();
    let (session_config, _) = SessionConfig::for_cwd_with_launch_options(
        &config_store,
        cwd,
        None,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    let tools = contract_dump_tools(&session_config, args.interactive)?;
    let selection = contract_dump_selection(args, &session_config)?;
    let skills = crate::skills::skill_summaries_for_session(&session_config);

    let guideline_context = crate::agent::guideline_context(&session_config.cwd);
    let tool_contracts = tools
        .iter()
        .filter(|tool| crate::agent::tools::mimir_tool_visible(&selection, tool.as_ref()))
        .map(|tool| tool.contract())
        .collect::<Vec<_>>();
    let subordinate_guidelines = if guideline_context.trim().is_empty() {
        Vec::new()
    } else {
        vec![cersei_agent::contract::ContractBlock::new(
            "guidelines",
            guideline_context,
        )]
    };

    let contract = cersei_agent::contract::render_agent_contract(
        &cersei_agent::contract::AgentContractOptions {
            mode_selection: selection,
            provider: Some(args.provider.clone()),
            working_directory: Some(session_config.cwd.display().to_string()),

            subordinate_guidelines,
            available_skills: skills,
            ..Default::default()
        },
        tool_contracts,
    );
    match args.format {
        ContractDumpFormat::Json => {
            print_contract_json(&contract)?;
        }
        ContractDumpFormat::Markdown => {
            println!(
                "# Agent Contract\n\n## System Prompt\n\n{}\n",
                contract.system_prompt
            );
            println!("## Tools");
            for tool in &contract.tools {
                println!("\n### {}\n\n{}", tool.name, tool.description);
                println!(
                    "\n```json\n{}\n```",
                    serde_json::to_string_pretty(&tool.input_schema)?
                );
            }
        }
    }
    Ok(())
}

fn contract_dump_selection(
    args: &ContractDumpArgs,
    session: &SessionConfig,
) -> Result<ModeSelection> {
    if args.mode == SessionMode::Plan && args.submode.is_some() {
        return Err(eyre!("--submode is only valid with --mode build"));
    }
    if args.mode == SessionMode::Build
        && args.submode == Some(BuildSubmode::Brainstorm)
        && (!args.interactive || !session.brainstorm_mode_enabled)
    {
        return Err(eyre!(
            "--submode brainstorm requires --interactive and brainstormModeEnabled=true"
        ));
    }
    let selected = contract_dump_turn_mode(args);
    let selection = match (args.mode, args.submode) {
        (SessionMode::Build, None) => ModeSelection::single(TurnMode::Build(BuildSubmode::Code)),
        _ => ModeSelection::single(selected),
    };
    Ok(selection)
}

fn contract_dump_turn_mode(args: &ContractDumpArgs) -> TurnMode {
    match args.mode {
        SessionMode::Build => TurnMode::Build(args.submode.unwrap_or(BuildSubmode::Code)),
        SessionMode::Plan => TurnMode::Plan,
    }
}

fn print_contract_json(contract: &cersei_agent::contract::AgentContract) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(contract)?);
    Ok(())
}

fn contract_dump_tools(
    session: &crate::session::SessionConfig,
    interactive: bool,
) -> Result<Vec<Box<dyn cersei_tools::Tool>>> {
    let memory = cersei_memory::MimirMemory::for_agent_dir(&session.dir)?;
    let subagents = crate::subagents::runs::SubagentRuns::new(
        session.id.clone(),
        session.subagents.max_concurrent,
        |_| {},
    );
    Ok(crate::agent::tools::mimir_toolset(
        session,
        interactive,
        memory,
        false,
        Some(subagents),
        None,
        Some(crate::mcp::McpTool::new(crate::mcp::McpRuntime::empty())),
    )
    .tools)
}

fn string_arg(arg: OsString) -> Result<String> {
    arg.into_string()
        .map_err(|_| eyre!("arguments must be valid UTF-8"))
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
struct RunOutput<'a> {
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
            OutputFormat::Text => Self::write_text_event(event),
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

    fn write_text_event(event: &SessionEvent) -> Result<()> {
        if let SessionEvent::Stream(StreamEvent::TextDelta { text, .. }) = event {
            let mut stdout = io::stdout().lock();
            stdout.write_all(text.as_bytes())?;
            stdout.flush()?;
        }
        Ok(())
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

const fn mode_name(mode: SessionMode) -> &'static str {
    match mode {
        SessionMode::Build => "build",
        SessionMode::Plan => "plan",
    }
}

fn path_string(path: impl AsRef<Path>) -> String {
    path.as_ref().display().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn headless_batches_ready_subagent_notifications() {
        let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
        let runs = crate::subagents::runs::SubagentRuns::new("headless-session", 2, |_| {});
        let ids = [
            "agent-one",
            "agent-two",
            "agent-three",
            "agent-four",
            "agent-five",
            "agent-six",
        ];
        for id in ids {
            runs.insert_snapshot_for_test(crate::subagents::runs::SubagentSnapshot {
                id: id.to_string(),
                nickname: "Atlas".to_string(),
                agent: "explore".to_string(),
                model: String::new(),
                description: "Inspect code".to_string(),
                status: crate::subagents::runs::SubagentStatus::Completed,
                background: true,
                parent_tool_call_id: None,
                turns: 2,
                timeout: Duration::from_mins(30),
                remaining: Duration::ZERO,
                phase: "reserve".to_string(),
                tool_uses: 1,
                tokens: 512,
                context_percent: 5.0,
                compactions: 0,
                elapsed: Duration::from_secs(1),
                activity: "completed".to_string(),
            });
            completion_tx
                .send(crate::subagents::runs::SubagentCompletion {
                    session_id: "headless-session".to_string(),
                    run_id: id.to_string(),
                })
                .expect("completion receiver should remain open");
        }

        let HeadlessFollowUp::FollowUp(first_batch) =
            next_subagent_follow_up(&runs, &mut completion_rx, "headless-session", None).await
        else {
            panic!("ready completions should produce a follow-up");
        };

        assert_eq!(
            first_batch.len(),
            crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS
        );
        assert_eq!(first_batch[0].agent_id(), "agent-one");
        assert_eq!(first_batch[3].agent_id(), "agent-four");
        let input = RunInput::subagent_completion_follow_up(first_batch);
        assert!(input.visible_text().is_empty());

        assert_eq!(input.prompt_intent(), cersei_types::PromptIntent::Continue);

        assert_eq!(
            input.subagent_completions().len(),
            crate::subagents::runs::COMPLETION_FOLLOW_UP_MAX_ITEMS
        );

        let HeadlessFollowUp::FollowUp(second_batch) =
            next_subagent_follow_up(&runs, &mut completion_rx, "headless-session", None).await
        else {
            panic!("remaining completions should stay queued");
        };
        assert_eq!(second_batch.len(), 2);
        assert_eq!(second_batch[0].agent_id(), "agent-five");
        assert_eq!(second_batch[1].agent_id(), "agent-six");
        let window = ExecutionWindow::new(
            Duration::from_mins(1),
            ExecutionBudgetSource::ConfiguredRoot,
        );
        let initial = RunInput::new("task").with_execution_window(window.clone());
        let follow_up =
            RunInput::subagent_completion_follow_up(Vec::new()).with_execution_window(window);
        assert_eq!(initial.execution_window(), follow_up.execution_window());
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_headless_run_persists_ready_completion_for_restore() {
        let (completion_tx, mut completion_rx) = mpsc::unbounded_channel();
        let runs = crate::subagents::runs::SubagentRuns::new("late-session", 1, |_| {});
        runs.insert_snapshot_for_test(crate::subagents::runs::SubagentSnapshot {
            id: "agent-late".to_string(),
            nickname: "Atlas".to_string(),
            agent: "explore".to_string(),
            model: String::new(),
            description: "Late result".to_string(),
            status: crate::subagents::runs::SubagentStatus::Completed,
            background: true,
            parent_tool_call_id: None,
            turns: 1,
            timeout: Duration::from_mins(1),
            remaining: Duration::ZERO,
            phase: "reserve".to_string(),
            tool_uses: 0,
            tokens: 0,
            context_percent: 0.0,
            compactions: 0,
            elapsed: Duration::from_secs(1),
            activity: "completed".to_string(),
        });
        completion_tx
            .send(crate::subagents::runs::SubagentCompletion {
                session_id: "late-session".to_string(),
                run_id: "agent-late".to_string(),
            })
            .expect("completion receiver remains open");
        let window = ExecutionWindow::new(
            Duration::from_secs(9),
            ExecutionBudgetSource::ConfiguredRoot,
        );

        let HeadlessFollowUp::Deferred(completions) =
            next_subagent_follow_up(&runs, &mut completion_rx, "late-session", Some(&window)).await
        else {
            panic!("ready completion should be deferred");
        };
        assert_eq!(completions.len(), 1);
        assert!(!runs.completion_is_pending("agent-late"));

        let tempdir = tempfile::tempdir().expect("temporary session directory");
        let store = cersei_memory::JsonlSessionStore::with_cwd(tempdir.path(), tempdir.path());
        store
            .append_entries(
                "late-session",
                cersei_memory::SessionAppendParent::Active,
                &[cersei_memory::SessionAppendItem::PromptCommand(
                    queued_subagent_follow_up(completions),
                )],
            )
            .await
            .expect("deferred follow-up should persist");
        let restored = store
            .project_session("late-session", cersei_memory::SessionLeafTarget::Default)
            .await
            .expect("session should restore");
        assert_eq!(restored.pending_prompt_commands.len(), 1);
        let input = RunInput::from_prompt_command(restored.pending_prompt_commands[0].clone());
        assert_eq!(input.subagent_completions().len(), 1);
        assert_eq!(input.subagent_completions()[0].agent_id(), "agent-late");
    }

    #[test]
    fn parse_tui_defaults_to_no_project_trust_override() {
        assert_eq!(
            parse_args(["mimir"]).unwrap(),
            Command::Tui {
                project_trust_override: None
            }
        );
    }

    #[test]
    fn parse_tui_supports_project_trust_overrides() {
        assert_eq!(
            parse_args(["mimir", "--approve"]).unwrap(),
            Command::Tui {
                project_trust_override: Some(true)
            }
        );
        assert_eq!(
            parse_args(["mimir", "--no-approve"]).unwrap(),
            Command::Tui {
                project_trust_override: Some(false)
            }
        );
    }

    #[test]
    fn parse_version_supports_short_and_long_flags() {
        assert_eq!(
            parse_args(["mimir", "--version"]).unwrap(),
            Command::Version
        );
        assert_eq!(parse_args(["mimir", "-V"]).unwrap(), Command::Version);
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn parse_version_rejects_extra_arguments() {
        let error = parse_args(["mimir", "--version", "extra"]).unwrap_err();

        assert!(error.to_string().contains("unexpected argument"));
    }

    #[test]
    fn parse_run_defaults_to_build_text() {
        let command = parse_args(["mimir", "run", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.prompt, PromptSource::Text("hello".to_string()));
        assert_eq!(args.mode, SessionMode::Build);
        assert_eq!(args.project_trust_override, None);
        assert_eq!(args.output, OutputFormat::Text);
        assert_eq!(args.trace_dir, None);
        assert_eq!(args.run_timeout_seconds, None);
    }

    #[test]
    fn parse_run_supports_required_flags_and_stdin() {
        let command = parse_args([
            "mimir",
            "run",
            "--mode",
            "plan",
            "--output",
            "jsonl",
            "--trace-dir",
            "/tmp/traces",
            "-",
        ])
        .unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.prompt, PromptSource::Stdin);
        assert_eq!(args.mode, SessionMode::Plan);
        assert_eq!(args.project_trust_override, None);
        assert_eq!(args.output, OutputFormat::Jsonl);
        assert_eq!(args.trace_dir, Some(PathBuf::from("/tmp/traces")));
    }

    #[test]
    fn parse_run_accepts_positive_timeout() {
        let Command::Run(args) =
            parse_args(["mimir", "run", "--run-timeout-seconds", "900", "hello"])
                .expect("positive timeout should parse")
        else {
            panic!("expected run command");
        };
        assert_eq!(args.run_timeout_seconds, Some(900));
    }

    #[test]
    fn parse_run_rejects_invalid_timeouts() {
        for value in ["0", "-1", "not-a-number"] {
            let error = parse_args(["mimir", "run", "--run-timeout-seconds", value, "hello"])
                .expect_err("invalid timeout should fail");
            assert!(error.to_string().contains("run-timeout-seconds"));
        }
    }

    #[test]
    fn parse_run_supports_project_trust_overrides() {
        let command = parse_args(["mimir", "run", "--approve", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.project_trust_override, Some(true));

        let command = parse_args(["mimir", "run", "--no-approve", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.project_trust_override, Some(false));
    }

    #[test]
    fn parse_run_rejects_conflicting_project_trust_overrides() {
        assert!(parse_args(["mimir", "run", "--approve", "--no-approve", "hello"]).is_err());
    }

    #[test]
    fn parse_run_joins_unquoted_prompt_words() {
        let command = parse_args(["mimir", "run", "hello", "from", "mimir"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(
            args.prompt,
            PromptSource::Text("hello from mimir".to_string())
        );
    }

    #[test]
    fn parse_run_rejects_missing_prompt() {
        let error = parse_args(["mimir", "run"]).unwrap_err();

        assert!(error.to_string().contains("requires a prompt"));
    }

    #[test]
    fn parse_memory_exit_summary_command_uses_minimal_payload() {
        let command = parse_args([
            "mimir",
            "__memory-exit-summary",
            "--session-id",
            "session-a",
            "--cwd",
            "/tmp/project",
            "--project-trusted",
            "true",
            "--reason",
            "session-end",
        ])
        .unwrap();

        let Command::MemoryExitSummary(args) = command else {
            panic!("expected memory exit summary command");
        };
        assert_eq!(args.session_id, "session-a");
        assert_eq!(args.cwd, PathBuf::from("/tmp/project"));
        assert!(args.project_trusted);
        assert_eq!(
            args.reason,
            cersei_agent::session_memory::ExitSummaryReason::SessionEnd
        );
    }

    #[test]
    fn parse_contract_dump_supports_interactivity_flags() {
        let command = parse_args([
            "mimir",
            "contract",
            "dump",
            "--mode",
            "build",
            "--provider",
            "openai",
        ])
        .unwrap();

        let Command::ContractDump(args) = command else {
            panic!("expected contract dump command");
        };
        assert!(args.interactive);
        assert_eq!(args.submode, None);

        let command = parse_args([
            "mimir",
            "contract",
            "dump",
            "--mode",
            "build",
            "--submode",
            "run-verify",
            "--provider",
            "openai",
        ])
        .unwrap();

        let Command::ContractDump(args) = command else {
            panic!("expected contract dump command");
        };
        assert_eq!(args.submode, Some(BuildSubmode::RunVerify));

        let command = parse_args([
            "mimir",
            "contract",
            "dump",
            "--mode",
            "plan",
            "--provider",
            "anthropic",
            "--headless",
            "--format",
            "json",
        ])
        .unwrap();

        let Command::ContractDump(args) = command else {
            panic!("expected contract dump command");
        };
        assert!(!args.interactive);
        assert_eq!(args.mode, SessionMode::Plan);
        assert_eq!(args.format, ContractDumpFormat::Json);
    }

    #[test]
    fn contract_dump_tools_include_ask_user_only_when_interactive() {
        let tempdir = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        let interactive = contract_dump_tools(&session, true).unwrap();
        let headless = contract_dump_tools(&session, false).unwrap();

        assert!(
            interactive
                .iter()
                .any(|tool| tool.name() == cersei_tools::tool_names::ASK_USER)
        );
        assert!(
            !headless
                .iter()
                .any(|tool| tool.name() == cersei_tools::tool_names::ASK_USER)
        );
    }

    #[test]
    fn contract_dump_visibility_exposes_unified_shell() {
        let tempdir = tempfile::tempdir().unwrap();
        let args = ContractDumpArgs {
            mode: SessionMode::Build,
            submode: None,
            provider: "anthropic".to_string(),
            interactive: false,
            format: ContractDumpFormat::Json,
        };
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        let selection = contract_dump_selection(&args, &session).unwrap();
        let visible_names = contract_dump_tools(&session, false)
            .unwrap()
            .iter()
            .filter(|tool| crate::agent::tools::mimir_tool_visible(&selection, tool.as_ref()))
            .map(|tool| tool.name().to_string())
            .collect::<Vec<_>>();

        assert!(visible_names.contains(&cersei_tools::tool_names::SHELL.to_string()));
        assert!(
            !visible_names
                .iter()
                .any(|name| name == "bash" || name == "powershell")
        );
    }

    #[test]
    fn contract_dump_default_build_uses_single_code_mode() {
        let tempdir = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        session.brainstorm_mode_enabled = true;
        let interactive_args = ContractDumpArgs {
            mode: SessionMode::Build,
            submode: None,
            provider: "openai".to_string(),
            interactive: true,
            format: ContractDumpFormat::Json,
        };

        let selection = contract_dump_selection(&interactive_args, &session).unwrap();

        assert_eq!(
            selection,
            ModeSelection::single(TurnMode::Build(BuildSubmode::Code))
        );
    }

    #[test]
    fn contract_dump_renders_each_build_submode() {
        let tempdir = tempfile::tempdir().unwrap();
        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::AdvancedChat,
            BuildSubmode::FastCode,
            BuildSubmode::Code,
            BuildSubmode::RunVerify,
            BuildSubmode::Setup,
            BuildSubmode::Niche,
        ] {
            let args = ContractDumpArgs {
                mode: SessionMode::Build,
                submode: Some(submode),
                provider: "openai".to_string(),
                interactive: false,
                format: ContractDumpFormat::Markdown,
            };
            let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
            let tools = contract_dump_tools(&session, false).unwrap();
            let selection = contract_dump_selection(&args, &session).unwrap();
            let tool_contracts = tools
                .iter()
                .filter(|tool| crate::agent::tools::mimir_tool_visible(&selection, tool.as_ref()))
                .map(|tool| tool.contract())
                .collect::<Vec<_>>();
            let contract = cersei_agent::contract::render_agent_contract(
                &cersei_agent::contract::AgentContractOptions {
                    mode_selection: selection,
                    provider: Some(args.provider.clone()),
                    working_directory: Some(tempdir.path().display().to_string()),
                    available_skills: Vec::new(),
                    request_guidance: Vec::new(),
                    ..Default::default()
                },
                tool_contracts,
            );

            assert!(contract.system_prompt.contains(submode.mode_id()));
        }
    }

    #[test]
    fn contract_dump_renders_plan_contract_and_brave_shell_surface() {
        let tempdir = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump-plan");
        let args = ContractDumpArgs {
            mode: SessionMode::Plan,
            submode: None,
            provider: "openai".to_string(),
            interactive: true,
            format: ContractDumpFormat::Markdown,
        };
        let tools = contract_dump_tools(&session, false).unwrap();
        let selection = contract_dump_selection(&args, &session).unwrap();
        let tool_contracts = tools
            .iter()
            .filter(|tool| crate::agent::tools::mimir_tool_visible(&selection, tool.as_ref()))
            .map(|tool| tool.contract())
            .collect::<Vec<_>>();
        let contract = cersei_agent::contract::render_agent_contract(
            &cersei_agent::contract::AgentContractOptions {
                mode_selection: selection,
                provider: Some(args.provider),
                working_directory: Some(tempdir.path().display().to_string()),
                ..Default::default()
            },
            tool_contracts,
        );

        assert!(
            contract
                .system_prompt
                .contains("You are operating in [PLAN] mode.")
        );
        assert!(
            contract
                .system_prompt
                .contains("## EVIDENCE-LED INVESTIGATION")
        );
        assert!(
            contract
                .system_prompt
                .contains("There are no mandatory question rounds")
        );
        assert!(contract.system_prompt.contains("brave-by-default"));
        assert!(contract.tools.iter().any(|tool| {
            tool.name == cersei_tools::tool_names::SHELL
                && tool.description.contains("no built-in command allowlist")
        }));
        let submit = contract
            .tools
            .iter()
            .find(|tool| tool.name == cersei_tools::tool_names::SUBMIT)
            .expect("Plan contract dump should expose submit");
        assert_eq!(
            submit.input_schema["required"],
            serde_json::json!(["proposal"])
        );
        assert!(submit.input_schema["properties"]["proposal"].is_object());
        assert!(submit.input_schema["properties"]["delivery_plan"].is_object());
        assert!(!contract.system_prompt.contains("<COMMAND>"));
        assert!(!contract.system_prompt.contains("<UPDATE>"));
    }

    #[test]
    fn contract_dump_requires_interactive_brainstorm() {
        let tempdir = tempfile::tempdir().unwrap();
        let mut session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        session.brainstorm_mode_enabled = true;
        let headless_args = ContractDumpArgs {
            mode: SessionMode::Build,
            submode: Some(BuildSubmode::Brainstorm),
            provider: "openai".to_string(),
            interactive: false,
            format: ContractDumpFormat::Markdown,
        };

        let error = contract_dump_selection(&headless_args, &session)
            .expect_err("headless brainstorm dump should be rejected");

        assert!(error.to_string().contains("--interactive"));
    }

    #[test]
    fn contract_dump_rejects_submode_for_plan() {
        let tempdir = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        let args = ContractDumpArgs {
            mode: SessionMode::Plan,
            submode: Some(BuildSubmode::Code),
            provider: "openai".to_string(),
            interactive: true,
            format: ContractDumpFormat::Markdown,
        };

        let error = contract_dump_selection(&args, &session)
            .expect_err("plan mode should not accept build submodes");

        assert!(error.to_string().contains("--mode build"));
    }
}
