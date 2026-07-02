use std::{
    ffi::OsString,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command as ProcessCommand, Stdio},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use cersei_agent::{
    RunInput, SessionMode,
    events::{SessionEvent, StreamEvent},
    turn_mode::{BuildSubmode, ModeSelection, TurnMode},
};
use color_eyre::eyre::{Result, WrapErr, eyre};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

use crate::{
    agent,
    llm::connection::{self, Connection},
    observability::AgentTraceRecorder,
    plan::PlanStore,
    session::{MimirSession, SessionConfig},
};

mod events;

use events::{RunState, event_record, summary_record};

const MEMORY_WORKER_ACK_POLL: Duration = Duration::from_millis(50);

const USAGE: &str = "\
Usage:
  mimir [--approve|--no-approve]
  mimir --version
  mimir run [--approve|--no-approve] [--mode build|plan] [--output text|json|jsonl] [--trace-dir <path>] [PROMPT|-]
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
    MemoryWorker(MemoryWorkerArgs),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunArgs {
    prompt: PromptSource,
    mode: SessionMode,
    project_trust_override: Option<bool>,
    output: OutputFormat,
    trace_dir: Option<PathBuf>,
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
pub(crate) struct MemoryWorkerArgs {
    pub(crate) session_id: String,
    pub(crate) cwd: PathBuf,
    pub(crate) project_trusted: bool,
    pub(crate) job_id: String,
    pub(crate) ack_file: PathBuf,
    pub(crate) provider_id: String,
    pub(crate) model: String,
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
    let prompt = read_prompt(&args.prompt).await?;
    let config_store = crate::config::ConfigStore::from_env();
    let (mut session_config, _) = SessionConfig::new_with_launch_options(
        &config_store,
        args.project_trust_override,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    session_config.trace.enabled = true;
    session_config.trace.dir.clone_from(&args.trace_dir);

    let (credentials, _) = config_store.load_auth();
    let connection = connection::saved_default_connection(&session_config, &credentials)
        .ok()
        .flatten()
        .or_else(|| connection::first_configured_connection(&session_config, &credentials))
        .map_or_else(connection::environment_default_connection, Ok)
        .map_err(|error| eyre!(error))?;
    let classifier_connection =
        match connection::classifier_connection(&connection, &session_config, &credentials) {
            Ok(connection) => connection,
            Err(error) => {
                eprintln!("Config warning: classifier disabled: {error}");
                None
            }
        };
    let mimir_memory = cersei_memory::MimirMemory::for_agent_dir(config_store.agent_dir())?;

    let trace_recorder = AgentTraceRecorder::start(&session_config)?
        .ok_or_else(|| eyre!("agent trace did not start"))?;
    let agent = agent::build_agent(
        &connection,
        classifier_connection.as_ref(),
        &session_config,
        args.mode,
        Some(trace_recorder.clone()),
        false,
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd),
        mimir_memory,
    )
    .await?;

    let mut session = MimirSession::new();
    session.attach_agent(Arc::new(agent));
    session.set_mode(args.mode);

    let plan_store = PlanStore::for_cwd(&session_config.cwd);
    let mut state = RunState::new();
    let mut output = RunOutput::new(args.output, args.mode, &session_config, &connection);
    output.write_start()?;

    session.start(RunInput::new(prompt))?;
    while let Some(event) = session.next_event().await {
        state.record_event(&event, &session_config, &plan_store, args.mode)?;
        output.write_event(&event, &state)?;
    }

    let summary = summary_record(
        "run_complete",
        &session_config,
        args.mode,
        &connection,
        &state,
    );
    trace_recorder.record_run_complete(&summary);
    output.write_finish(&summary, &state)?;
    if let Some(error) = state.error() {
        return Err(eyre!(error.to_string()));
    }
    if !state.is_complete() {
        return Err(eyre!("agent stream ended without completion"));
    }

    if let Some(agent) = session.agent() {
        match cersei_agent::session_memory::enqueue_consolidation(
            &agent,
            cersei_memory::ConsolidationSource::SessionDrain,
            3,
        )
        .await
        {
            Ok(record) if !record.job_id.is_empty() => {
                if let Err(error) =
                    cersei_agent::session_memory::process_consolidation_job(&agent, &record.job_id)
                        .await
                {
                    eprintln!("Memory consolidation drain warning: {error}");
                }
            }
            Ok(_) => {}
            Err(error) => eprintln!("Memory consolidation drain warning: {error}"),
        }
    }
    Ok(())
}

pub(crate) async fn run_memory_worker(args: MemoryWorkerArgs) -> Result<()> {
    let config_store = crate::config::ConfigStore::from_env();
    let (mut session_config, _) = SessionConfig::for_cwd_with_launch_options(
        &config_store,
        args.cwd.clone(),
        Some(args.project_trusted),
        crate::trust::ProjectTrustInteraction::Headless,
    );
    session_config.id.clone_from(&args.session_id);

    let (credentials, _) = config_store.load_auth();
    let connection = connection::connection_for_saved_model(
        &args.provider_id,
        &args.model,
        &session_config.custom_providers,
        &credentials,
    )
    .map_err(|error| eyre!(error))?;
    let mimir_memory = cersei_memory::MimirMemory::for_agent_dir(config_store.agent_dir())?;
    let memory =
        cersei_memory::JsonlSessionStore::with_cwd(session_config.dir.clone(), &session_config.cwd);
    let provider = connection.build_provider()?;
    let agent = cersei_agent::Agent::builder()
        .provider_boxed(provider)
        .model(connection.model().to_string())
        .working_dir(session_config.cwd.clone())
        .memory(memory)
        .mimir_memory(mimir_memory.clone())
        .project_trusted(session_config.project_trusted)
        .session_id(session_config.id.clone())
        .build()
        .await?;

    let Some(job) = mimir_memory.claim_consolidation_job(&args.job_id)? else {
        let _ = write_memory_worker_ack(&args.ack_file);
        return Ok(());
    };
    let _ = write_memory_worker_ack(&args.ack_file);
    cersei_agent::session_memory::process_claimed_consolidation_job(&agent, &job).await?;
    Ok(())
}

pub(crate) async fn spawn_memory_worker(
    args: &MemoryWorkerArgs,
    handoff_timeout: Duration,
) -> Result<()> {
    if let Some(parent) = args.ack_file.parent() {
        fs::create_dir_all(parent)
            .wrap_err_with(|| format!("failed to create {}", parent.display()))?;
    }
    let executable = std::env::current_exe().wrap_err("failed to resolve current executable")?;
    let mut command = ProcessCommand::new(executable);
    command
        .arg("__memory-worker")
        .arg("consolidate")
        .arg("--session-id")
        .arg(&args.session_id)
        .arg("--cwd")
        .arg(&args.cwd)
        .arg("--project-trusted")
        .arg(args.project_trusted.to_string())
        .arg("--job-id")
        .arg(&args.job_id)
        .arg("--ack-file")
        .arg(&args.ack_file)
        .current_dir(&args.cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command
        .arg("--provider-id")
        .arg(&args.provider_id)
        .arg("--model")
        .arg(&args.model);
    let _child = command.spawn().wrap_err("failed to spawn memory worker")?;
    wait_for_memory_worker_ack(&args.ack_file, handoff_timeout).await
}

pub(crate) fn memory_worker_ack_file(session_id: &str, request_id: u64) -> PathBuf {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    std::env::temp_dir().join(format!(
        "mimir-memory-worker-{}-{request_id}-{session_id}-{timestamp}.ack",
        std::process::id()
    ))
}

fn write_memory_worker_ack(path: &Path) -> Result<()> {
    fs::write(path, b"ack\n").wrap_err_with(|| format!("failed to write {}", path.display()))
}

async fn wait_for_memory_worker_ack(path: &Path, timeout: Duration) -> Result<()> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if tokio::fs::metadata(path).await.is_ok() {
            let _ = tokio::fs::remove_file(path).await;
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            return Ok(());
        }
        tokio::time::sleep(MEMORY_WORKER_ACK_POLL).await;
    }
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
        "__memory-worker" => {
            let args = args.collect::<Vec<_>>();
            parse_memory_worker_args(&args)
        }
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

fn parse_memory_worker_args(args: &[String]) -> Result<Command> {
    if args.first().map(String::as_str) != Some("consolidate") {
        return Err(eyre!("expected `mimir __memory-worker consolidate`"));
    }

    let mut session_id = None;
    let mut cwd = None;
    let mut project_trusted = None;
    let mut job_id = None;
    let mut ack_file = None;
    let mut provider_id = None;
    let mut model = None;
    let mut index = 1;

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
                project_trusted = Some(parse_bool(
                    required_value(args, index, "--project-trusted")?,
                    "--project-trusted",
                )?);
            }
            "--job-id" => {
                index += 1;
                job_id = Some(required_value(args, index, "--job-id")?.to_string());
            }
            "--ack-file" => {
                index += 1;
                ack_file = Some(PathBuf::from(required_value(args, index, "--ack-file")?));
            }
            "--provider-id" => {
                index += 1;
                provider_id = Some(required_value(args, index, "--provider-id")?.to_string());
            }
            "--model" => {
                index += 1;
                model = Some(required_value(args, index, "--model")?.to_string());
            }
            flag if flag.starts_with('-') => return Err(eyre!("unknown flag: {flag}")),
            extra => return Err(eyre!("unexpected argument: {extra}")),
        }
        index += 1;
    }

    Ok(Command::MemoryWorker(MemoryWorkerArgs {
        session_id: session_id.ok_or_else(|| eyre!("--session-id is required"))?,
        cwd: cwd.ok_or_else(|| eyre!("--cwd is required"))?,
        project_trusted: project_trusted.ok_or_else(|| eyre!("--project-trusted is required"))?,
        job_id: job_id.ok_or_else(|| eyre!("--job-id is required"))?,
        ack_file: ack_file.ok_or_else(|| eyre!("--ack-file is required"))?,
        provider_id: provider_id.ok_or_else(|| eyre!("--provider-id is required"))?,
        model: model.ok_or_else(|| eyre!("--model is required"))?,
    }))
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

fn parse_bool(value: &str, flag: &str) -> Result<bool> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(eyre!("{flag} must be true or false")),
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
    let mimir_memory = cersei_memory::MimirMemory::for_agent_dir(config_store.agent_dir())?;
    let tools = contract_dump_tools(&session_config, args.interactive, mimir_memory.clone());
    let selection = contract_dump_selection(args, &session_config)?;
    let skills = crate::skills::skill_summaries_for_session(&session_config);

    let guideline_context = crate::agent::guideline_context(&session_config.cwd);
    let memory_snapshot = crate::agent::session_memory_snapshot(&mimir_memory, &session_config)?;
    let tool_contracts = tools
        .iter()
        .filter(|tool| crate::agent::tools::mimir_tool_visible(&selection, tool.as_ref()))
        .map(|tool| tool.contract())
        .collect::<Vec<_>>();
    let contract = cersei_agent::contract::render_agent_contract(
        &cersei_agent::contract::AgentContractOptions {
            mode_selection: selection,
            provider: Some(args.provider.clone()),
            working_directory: Some(session_config.cwd.display().to_string()),

            subordinate_guidelines: (!guideline_context.trim().is_empty())
                .then(|| {
                    vec![cersei_agent::contract::ContractBlock::new(
                        "guidelines",
                        guideline_context,
                    )]
                })
                .unwrap_or_default(),
            memory_snapshot,
            available_skills: skills,
            has_auto_compact: true,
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
        (SessionMode::Build, None) => ModeSelection::code_task(),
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
    mimir_memory: cersei_memory::MimirMemory,
) -> Vec<Box<dyn cersei_tools::Tool>> {
    crate::agent::tools::mimir_toolset(session, interactive, mimir_memory).tools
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
    fn parse_memory_worker_consolidate_command() {
        let command = parse_args([
            "mimir",
            "__memory-worker",
            "consolidate",
            "--session-id",
            "session-a",
            "--cwd",
            "/tmp/work",
            "--project-trusted",
            "true",
            "--job-id",
            "job-a",
            "--ack-file",
            "/tmp/mimir-worker.ack",
            "--provider-id",
            "openai",
            "--model",
            "gpt-4.1",
        ])
        .unwrap();

        let Command::MemoryWorker(args) = command else {
            panic!("expected memory worker command");
        };
        assert_eq!(args.session_id, "session-a");
        assert_eq!(args.cwd, PathBuf::from("/tmp/work"));
        assert!(args.project_trusted);
        assert_eq!(args.job_id, "job-a");
        assert_eq!(args.ack_file, PathBuf::from("/tmp/mimir-worker.ack"));
        assert_eq!(args.provider_id, "openai");
        assert_eq!(args.model, "gpt-4.1");
    }

    #[test]
    fn parse_memory_worker_requires_provider_and_model() {
        let missing_model = parse_args([
            "mimir",
            "__memory-worker",
            "consolidate",
            "--session-id",
            "session-a",
            "--cwd",
            "/tmp/work",
            "--project-trusted",
            "true",
            "--job-id",
            "job-a",
            "--ack-file",
            "/tmp/mimir-worker.ack",
            "--provider-id",
            "openai",
        ])
        .unwrap_err();
        assert!(missing_model.to_string().contains("--model is required"));

        let missing_provider = parse_args([
            "mimir",
            "__memory-worker",
            "consolidate",
            "--session-id",
            "session-a",
            "--cwd",
            "/tmp/work",
            "--project-trusted",
            "true",
            "--job-id",
            "job-a",
            "--ack-file",
            "/tmp/mimir-worker.ack",
            "--model",
            "gpt-4.1",
        ])
        .unwrap_err();
        assert!(
            missing_provider
                .to_string()
                .contains("--provider-id is required")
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
        let interactive = contract_dump_tools(
            &session,
            true,
            cersei_memory::MimirMemory::for_agent_dir(tempdir.path()).unwrap(),
        );
        let headless = contract_dump_tools(
            &session,
            false,
            cersei_memory::MimirMemory::for_agent_dir(tempdir.path()).unwrap(),
        );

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
        let visible_names = contract_dump_tools(
            &session,
            false,
            cersei_memory::MimirMemory::for_agent_dir(tempdir.path()).unwrap(),
        )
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
    fn contract_dump_default_build_uses_code_task_modes() {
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
        let brainstorm = TurnMode::Build(BuildSubmode::Brainstorm);

        let selection = contract_dump_selection(&interactive_args, &session).unwrap();

        assert_eq!(selection, ModeSelection::code_task());
        assert!(!selection.modes().contains(&brainstorm));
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
            let tools = contract_dump_tools(
                &session,
                false,
                cersei_memory::MimirMemory::for_agent_dir(tempdir.path()).unwrap(),
            );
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
                    memory_snapshot: None,
                    available_skills: Vec::new(),
                    status_update: None,
                    nudges: Vec::new(),
                    ..Default::default()
                },
                tool_contracts,
            );

            assert!(contract.system_prompt.contains(submode.mode_id()));
        }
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
