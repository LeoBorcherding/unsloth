use std::{
    ffi::OsString,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use cersei_agent::{
    RunInput, SessionMode,
    events::{SessionEvent, StreamEvent},
    turn_mode::{BuildSubmode, ModeFamily, ModeSelection, TurnMode},
};
use color_eyre::eyre::{Result, WrapErr, eyre};
use serde::Serialize;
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

const USAGE: &str = "\
Usage:
  mimir [--yolo]
  mimir run [--yolo] [--mode build|plan] [--output text|json|jsonl] [--trace-dir <path>] [PROMPT|-]
  mimir contract dump --mode build|plan [--submode chat|analyze|fast-code|code|run-verify|setup|niche] --provider <provider> [--interactive|--headless] --format json|markdown [--stats]
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Command {
    Tui { yolo: bool },
    Help,
    Run(RunArgs),
    ContractDump(ContractDumpArgs),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunArgs {
    prompt: PromptSource,
    mode: SessionMode,
    yolo: bool,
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
    stats: bool,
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
        args.yolo,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    session_config.trace.enabled = true;
    session_config.trace.dir.clone_from(&args.trace_dir);

    let (auth_keys, _) = config_store.load_auth();
    let connection = connection::saved_default_connection(&session_config, &auth_keys)
        .ok()
        .flatten()
        .or_else(|| connection::first_configured_connection(&session_config, &auth_keys))
        .map_or_else(connection::environment_default_connection, Ok)
        .map_err(|error| eyre!(error))?;
    let trace_recorder = AgentTraceRecorder::start(&session_config)?
        .ok_or_else(|| eyre!("agent trace did not start"))?;
    let agent = agent::build_agent(
        &connection,
        &session_config,
        args.mode,
        Some(trace_recorder.clone()),
        None,
        cersei_memory::SessionLeafTarget::Default,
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

    let final_mode = state.mode().unwrap_or(args.mode);
    let summary = summary_record(
        "run_complete",
        &session_config,
        final_mode,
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
        return Ok(Command::Tui { yolo: false });
    };

    match command.as_str() {
        "-h" | "--help" => Ok(Command::Help),
        "--yolo" => {
            if let Some(extra) = args.next() {
                return Err(eyre!(
                    "unexpected argument after --yolo: {extra}\n\n{USAGE}"
                ));
            }
            Ok(Command::Tui { yolo: true })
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

fn parse_contract_args(args: &[String]) -> Result<Command> {
    if args.first().map(String::as_str) != Some("dump") {
        return Err(eyre!("expected `mimir contract dump`\n\n{USAGE}"));
    }

    let mut mode = None;
    let mut submode = None;
    let mut provider = None;
    let mut interactive = true;
    let mut format = ContractDumpFormat::Markdown;
    let mut stats = false;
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
            "--stats" => {
                stats = true;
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
        stats,
    }))
}

fn parse_run_args(args: &[String]) -> Result<Command> {
    let mut mode = SessionMode::Build;
    let mut yolo = false;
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
            "--yolo" => yolo = true,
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
        yolo,
        output,
        trace_dir,
    }))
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
        "analyze" => Ok(BuildSubmode::Analyze),
        "fast-code" | "fast_code" => Ok(BuildSubmode::FastCode),
        "code" => Ok(BuildSubmode::Code),
        "run-verify" | "run_verify" => Ok(BuildSubmode::RunVerify),
        "setup" => Ok(BuildSubmode::Setup),
        "niche" => Ok(BuildSubmode::Niche),
        _ => Err(eyre!(
            "--submode must be chat, analyze, fast-code, code, run-verify, setup, or niche\n\n{USAGE}"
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
        false,
        crate::trust::ProjectTrustInteraction::Headless,
    );
    let tools = contract_dump_tools(&session_config, args.interactive);
    let selection = contract_dump_selection(args);
    let skills = crate::skills::skill_summaries_for_session(&session_config);
    let tool_contracts = tools
        .iter()
        .filter(|tool| contract_dump_tool_visible(selection.selected(), tool.as_ref()))
        .map(|tool| tool.contract())
        .collect::<Vec<_>>();
    let contract = cersei_agent::contract::render_agent_contract(
        &cersei_agent::contract::AgentContractOptions {
            mode_selection: selection,
            provider: Some(args.provider.clone()),
            working_directory: Some(session_config.cwd.display().to_string()),
            memory_content: Some(
                cersei_memory::MemoryStack::new(&session_config.cwd).build_context(),
            ),
            available_skills: skills,
            has_auto_compact: true,
            ..Default::default()
        },
        tool_contracts,
    );
    let stats = args
        .stats
        .then(|| contract_dump_stats(&args.provider, &contract))
        .transpose()?;

    match args.format {
        ContractDumpFormat::Json => {
            print_contract_json(&contract, stats.as_ref())?;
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
            if let Some(stats) = &stats {
                print_contract_stats_markdown(stats);
            }
        }
    }
    Ok(())
}

fn contract_dump_selection(args: &ContractDumpArgs) -> ModeSelection {
    let selected = contract_dump_turn_mode(args);
    match (args.mode, args.submode) {
        (SessionMode::Build, None) => ModeSelection::new(selected, ModeFamily::CodeTask),
        _ => ModeSelection::single(selected),
    }
}

fn contract_dump_turn_mode(args: &ContractDumpArgs) -> TurnMode {
    match args.mode {
        SessionMode::Build => TurnMode::Build(args.submode.unwrap_or(BuildSubmode::Code)),
        SessionMode::Plan => TurnMode::Plan,
    }
}

fn print_contract_json(
    contract: &cersei_agent::contract::AgentContract,
    stats: Option<&ContractDumpStats>,
) -> Result<()> {
    let mut value = serde_json::to_value(contract)?;
    if let Some(stats) = stats {
        let Some(object) = value.as_object_mut() else {
            return Err(eyre!("agent contract did not serialize to a JSON object"));
        };
        object.insert("stats".to_string(), serde_json::to_value(stats)?);
    }
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

fn print_contract_stats_markdown(stats: &ContractDumpStats) {
    println!("\n## Stats");
    println!(
        "- System prompt: {} bytes (~{} tokens)",
        stats.system_prompt_bytes, stats.system_prompt_tokens
    );
    println!(
        "- Provider tool JSON: {} bytes (~{} tokens)",
        stats.provider_tool_json_bytes, stats.provider_tool_json_tokens
    );
    println!("- Tool count: {}", stats.tool_count);
    println!("- Tool names: {}", stats.tool_names.join(", "));
    println!("- Per-tool sizes:");
    for tool in &stats.per_tool {
        println!(
            "  - {}: description {} bytes (~{} tokens), schema {} bytes (~{} tokens)",
            tool.name,
            tool.description_bytes,
            tool.description_tokens,
            tool.schema_bytes,
            tool.schema_tokens
        );
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct ContractDumpStats {
    system_prompt_bytes: usize,
    system_prompt_tokens: u64,
    provider_tool_json_bytes: usize,
    provider_tool_json_tokens: u64,
    tool_count: usize,
    tool_names: Vec<String>,
    per_tool: Vec<ContractDumpToolStats>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct ContractDumpToolStats {
    name: String,
    description_bytes: usize,
    description_tokens: u64,
    schema_bytes: usize,
    schema_tokens: u64,
}

fn contract_dump_stats(
    provider: &str,
    contract: &cersei_agent::contract::AgentContract,
) -> Result<ContractDumpStats> {
    let provider_tool_json =
        serde_json::to_string(&provider_tools_json(provider, &contract.tools))?;
    let per_tool = contract
        .tools
        .iter()
        .map(tool_stats)
        .collect::<Result<Vec<_>>>()?;
    Ok(ContractDumpStats {
        system_prompt_bytes: contract.system_prompt.len(),
        system_prompt_tokens: estimate_tokens(&contract.system_prompt),
        provider_tool_json_bytes: provider_tool_json.len(),
        provider_tool_json_tokens: estimate_tokens(&provider_tool_json),
        tool_count: contract.tools.len(),
        tool_names: contract
            .tools
            .iter()
            .map(|tool| tool.name.clone())
            .collect(),
        per_tool,
    })
}

fn tool_stats(tool: &cersei_types::ToolDefinition) -> Result<ContractDumpToolStats> {
    let schema_json = serde_json::to_string(&tool.input_schema)?;
    Ok(ContractDumpToolStats {
        name: tool.name.clone(),
        description_bytes: tool.description.len(),
        description_tokens: estimate_tokens(&tool.description),
        schema_bytes: schema_json.len(),
        schema_tokens: estimate_tokens(&schema_json),
    })
}

fn provider_tools_json(provider: &str, tools: &[cersei_types::ToolDefinition]) -> Value {
    if tools.is_empty() {
        return Value::Array(Vec::new());
    }

    let provider = provider.to_ascii_lowercase();
    if provider.contains("openai") || provider.contains("gpt") || provider.contains("o1") {
        return Value::Array(
            tools
                .iter()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": &tool.name,
                            "description": &tool.description,
                            "parameters": &tool.input_schema,
                        },
                    })
                })
                .collect(),
        );
    }
    if provider.contains("gemini") || provider.contains("google") {
        let function_declarations = tools
            .iter()
            .map(|tool| {
                json!({
                    "name": &tool.name,
                    "description": &tool.description,
                    "parameters": &tool.input_schema,
                })
            })
            .collect::<Vec<_>>();
        return json!([{ "functionDeclarations": function_declarations }]);
    }

    Value::Array(
        tools
            .iter()
            .map(|tool| {
                json!({
                    "name": &tool.name,
                    "description": &tool.description,
                    "input_schema": &tool.input_schema,
                })
            })
            .collect(),
    )
}

fn estimate_tokens(text: &str) -> u64 {
    u64::try_from(text.len() / 4).unwrap_or(u64::MAX)
}

fn contract_dump_tool_visible(turn_mode: TurnMode, tool: &dyn cersei_tools::Tool) -> bool {
    cersei_agent::turn_mode::tool_policy::model_visible_tool(turn_mode, tool, false)
}

fn contract_dump_tools(
    session: &crate::session::SessionConfig,
    interactive: bool,
) -> Vec<Box<dyn cersei_tools::Tool>> {
    crate::agent::tools::mimir_toolset(session, interactive).tools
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
        if let SessionEvent::Stream(StreamEvent::TextDelta(text)) = event {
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
    fn parse_tui_defaults_yolo_false() {
        assert_eq!(parse_args(["mimir"]).unwrap(), Command::Tui { yolo: false });
    }

    #[test]
    fn parse_tui_supports_yolo() {
        assert_eq!(
            parse_args(["mimir", "--yolo"]).unwrap(),
            Command::Tui { yolo: true }
        );
    }

    #[test]
    fn parse_run_defaults_to_build_text() {
        let command = parse_args(["mimir", "run", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.prompt, PromptSource::Text("hello".to_string()));
        assert_eq!(args.mode, SessionMode::Build);
        assert!(!args.yolo);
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
        assert!(!args.yolo);
        assert_eq!(args.output, OutputFormat::Jsonl);
        assert_eq!(args.trace_dir, Some(PathBuf::from("/tmp/traces")));
    }

    #[test]
    fn parse_run_supports_yolo() {
        let command = parse_args(["mimir", "run", "--yolo", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert!(args.yolo);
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
            "--stats",
        ])
        .unwrap();

        let Command::ContractDump(args) = command else {
            panic!("expected contract dump command");
        };
        assert!(!args.interactive);
        assert_eq!(args.mode, SessionMode::Plan);
        assert_eq!(args.format, ContractDumpFormat::Json);
        assert!(args.stats);
    }

    #[test]
    fn contract_dump_tools_include_ask_user_only_when_interactive() {
        let tempdir = tempfile::tempdir().unwrap();
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        let interactive = contract_dump_tools(&session, true);
        let headless = contract_dump_tools(&session, false);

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
    fn contract_dump_visibility_hides_unavailable_powershell() {
        let tempdir = tempfile::tempdir().unwrap();
        let args = ContractDumpArgs {
            mode: SessionMode::Build,
            submode: None,
            provider: "anthropic".to_string(),
            interactive: false,
            format: ContractDumpFormat::Json,
            stats: false,
        };
        let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
        let visible_names = contract_dump_tools(&session, false)
            .iter()
            .filter(|tool| {
                contract_dump_tool_visible(contract_dump_turn_mode(&args), tool.as_ref())
            })
            .map(|tool| tool.name().to_string())
            .collect::<Vec<_>>();

        assert_eq!(
            visible_names.contains(&cersei_tools::tool_names::POWERSHELL.to_string()),
            cfg!(windows)
        );
    }

    #[test]
    fn contract_dump_renders_each_build_submode() {
        let tempdir = tempfile::tempdir().unwrap();
        for submode in [
            BuildSubmode::Chat,
            BuildSubmode::Analyze,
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
                stats: false,
            };
            let session = SessionConfig::with_id(tempdir.path(), "contract-dump");
            let tools = contract_dump_tools(&session, false);
            let selection = contract_dump_selection(&args);
            let tool_contracts = tools
                .iter()
                .filter(|tool| contract_dump_tool_visible(selection.selected(), tool.as_ref()))
                .map(|tool| tool.contract())
                .collect::<Vec<_>>();
            let contract = cersei_agent::contract::render_agent_contract(
                &cersei_agent::contract::AgentContractOptions {
                    mode_selection: selection,
                    provider: Some(args.provider.clone()),
                    working_directory: Some(tempdir.path().display().to_string()),
                    memory_content: None,
                    available_skills: Vec::new(),
                    status_update: None,
                    nudges: Vec::new(),
                    ..Default::default()
                },
                tool_contracts,
            );

            assert!(contract.system_prompt.contains(submode.mode_id()));
            assert!(
                contract
                    .tools
                    .iter()
                    .any(|tool| tool.name == cersei_agent::turn_mode::SWITCH_MODE_TOOL)
            );
        }
    }

    #[test]
    fn contract_dump_stats_reports_prompt_provider_and_tool_sizes() {
        let contract = cersei_agent::contract::AgentContract {
            system_prompt: "system prompt text".to_string(),
            tools: vec![cersei_types::ToolDefinition {
                name: "read_file".to_string(),
                description: "Read a file".to_string(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "paths": { "type": "array", "items": { "type": "string" } }
                    },
                }),
            }],
            tool_contracts: Vec::new(),
            cache_identity: cersei_agent::contract::ContractCacheIdentity {
                stable_prompt_hash: "stable".to_string(),
                tool_schema_hash: "tools".to_string(),
            },
        };

        let stats = contract_dump_stats("openai", &contract).unwrap();

        assert_eq!(stats.system_prompt_bytes, "system prompt text".len());
        assert_eq!(stats.tool_count, 1);
        assert_eq!(stats.tool_names, vec!["read_file"]);
        assert_eq!(stats.per_tool[0].name, "read_file");
        assert!(stats.per_tool[0].description_bytes > 0);
        assert!(stats.per_tool[0].schema_bytes > 0);
        assert!(stats.provider_tool_json_bytes > stats.per_tool[0].schema_bytes);
        let provider_json = provider_tools_json("openai", &contract.tools);
        assert_eq!(provider_json[0]["type"], "function");
        assert_eq!(provider_json[0]["function"]["name"], "read_file");
    }
}
