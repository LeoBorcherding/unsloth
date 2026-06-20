use std::{
    ffi::OsString,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use cersei::{
    RunInput, SessionMode,
    events::{SessionEvent, StreamEvent},
};
use color_eyre::eyre::{Result, WrapErr, eyre};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

use crate::{
    agent,
    graph::{self, GraphStatus},
    llm::connection::{self, Connection},
    observability::AgentTraceRecorder,
    plan::PlanStore,
    session::{CerseiSession, SessionConfig, ToolProfile},
};

mod events;

use events::{RunState, event_record, summary_record};

const USAGE: &str = "\
Usage:
  mimir [--yolo]
  mimir run [--yolo] [--mode build|plan] [--graph|--no-graph] [--output text|json|jsonl] [--trace-dir <path>] [PROMPT|-]
  mimir contract dump --mode build|plan --tool-profile default|graph --provider <provider> [--interactive|--headless] --format json|markdown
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
    graph_enabled: Option<bool>,
    output: OutputFormat,
    trace_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContractDumpArgs {
    mode: SessionMode,
    tool_profile: ToolProfile,
    provider: String,
    interactive: bool,
    format: ContractDumpFormat,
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
    let mut session_config = SessionConfig::new();
    session_config.yolo = args.yolo;
    if let Some(graph_enabled) = args.graph_enabled {
        session_config.tool_profile = if graph_enabled {
            ToolProfile::Graph
        } else {
            ToolProfile::Default
        };
    }
    session_config.trace.enabled = true;
    session_config.trace.dir.clone_from(&args.trace_dir);

    let (auth_keys, _) = crate::config::load_auth();
    let connection = connection::saved_default_connection(&session_config, &auth_keys)
        .ok()
        .flatten()
        .or_else(|| connection::first_configured_connection(&session_config, &auth_keys))
        .map_or_else(connection::environment_default_connection, Ok)
        .map_err(|error| eyre!(error))?;
    let (graph_status, graph_mcp_manager) = graph::prepare_mcp_manager(
        session_config.tool_profile,
        &session_config.graph,
        &session_config.cwd,
    )
    .await;
    let graph_mcp_manager = graph_mcp_manager?;
    let trace_recorder = AgentTraceRecorder::start(&session_config)?
        .ok_or_else(|| eyre!("agent trace did not start"))?;
    let agent = agent::build_agent(
        &connection,
        &session_config,
        args.mode,
        graph_mcp_manager,
        Some(trace_recorder.clone()),
        None,
    )
    .await?;

    let mut session = CerseiSession::new();
    session.attach_agent(Arc::new(agent));
    session.set_mode(args.mode);

    let plan_store = PlanStore::for_cwd(&session_config.cwd);
    let mut state = RunState::new();
    let mut output = RunOutput::new(
        args.output,
        args.mode,
        &session_config,
        &connection,
        &graph_status,
    );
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
        &graph_status,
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
    let mut tool_profile = None;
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
            "--tool-profile" => {
                index += 1;
                tool_profile = Some(parse_tool_profile(required_value(
                    args,
                    index,
                    "--tool-profile",
                )?)?);
            }
            "--provider" => {
                index += 1;
                provider = Some(required_value(args, index, "--provider")?.to_string());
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

    Ok(Command::ContractDump(ContractDumpArgs {
        mode: mode.ok_or_else(|| eyre!("--mode is required\n\n{USAGE}"))?,
        tool_profile: tool_profile.ok_or_else(|| eyre!("--tool-profile is required\n\n{USAGE}"))?,
        provider: provider.ok_or_else(|| eyre!("--provider is required\n\n{USAGE}"))?,
        interactive,
        format,
    }))
}

fn parse_run_args(args: &[String]) -> Result<Command> {
    let mut mode = SessionMode::Build;
    let mut yolo = false;
    let mut graph_enabled = None;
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
            "--graph" => graph_enabled = Some(true),
            "--no-graph" => graph_enabled = Some(false),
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
        graph_enabled,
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

fn parse_output(value: &str) -> Result<OutputFormat> {
    match value {
        "text" => Ok(OutputFormat::Text),
        "json" => Ok(OutputFormat::Json),
        "jsonl" => Ok(OutputFormat::Jsonl),
        _ => Err(eyre!("--output must be text, json, or jsonl\n\n{USAGE}")),
    }
}

fn parse_tool_profile(value: &str) -> Result<ToolProfile> {
    match value {
        "default" => Ok(ToolProfile::Default),
        "graph" => Ok(ToolProfile::Graph),
        _ => Err(eyre!("--tool-profile must be default or graph\n\n{USAGE}")),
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
    let tools = contract_dump_tools(args.mode, args.tool_profile, &cwd, args.interactive);
    let skills = cersei::tools::skills::discovery::discover_all(Some(&cwd), &[])
        .into_iter()
        .map(|skill| cersei::contract::SkillSummary {
            name: skill.name,
            description: skill.description,
            path: skill.path,
        })
        .collect::<Vec<_>>();
    let mode_contract = cersei::plan_mode::PlanModeContract::new();
    let tool_contracts = tools
        .iter()
        .filter(|tool| contract_dump_tool_visible(args, &mode_contract, tool.as_ref()))
        .map(|tool| tool.contract())
        .collect::<Vec<_>>();
    let contract = cersei::contract::render_agent_contract(
        &cersei::contract::AgentContractOptions {
            mode: args.mode,
            tool_profile: match args.tool_profile {
                ToolProfile::Default => cersei::contract::AgentToolProfile::Default,
                ToolProfile::Graph => cersei::contract::AgentToolProfile::Graph,
            },
            provider: Some(args.provider.clone()),
            working_directory: Some(cwd.display().to_string()),
            memory_content: Some(cersei::memory::MemoryStack::new(&cwd).build_context()),
            graph_available: args.tool_profile.is_graph(),
            available_skills: skills,
            has_auto_compact: true,
            ..Default::default()
        },
        tool_contracts,
    );

    match args.format {
        ContractDumpFormat::Json => {
            println!("{}", serde_json::to_string_pretty(&contract)?);
        }
        ContractDumpFormat::Markdown => {
            println!(
                "# Agent Contract\n\n## System Prompt\n\n{}\n",
                contract.system_prompt
            );
            println!("## Tools");
            for tool in contract.tools {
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

fn contract_dump_tool_visible(
    args: &ContractDumpArgs,
    mode_contract: &cersei::plan_mode::PlanModeContract,
    tool: &dyn cersei::tools::Tool,
) -> bool {
    mode_contract.tool_visible(args.mode, tool)
}

fn contract_dump_tools(
    mode: SessionMode,
    profile: ToolProfile,
    cwd: &Path,
    interactive: bool,
) -> Vec<Box<dyn cersei::tools::Tool>> {
    let mut session = crate::session::SessionConfig::with_id(cwd, "contract-dump");
    session.tool_profile = profile;
    crate::agent::tools::mimir_toolset(&session, mode, interactive).tools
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
    graph_status: &'a GraphStatus,
}

impl<'a> RunOutput<'a> {
    const fn new(
        format: OutputFormat,
        mode: SessionMode,
        session: &'a SessionConfig,
        connection: &'a Connection,
        graph_status: &'a GraphStatus,
    ) -> Self {
        Self {
            format,
            mode,
            session,
            connection,
            graph_status,
        }
    }

    fn write_start(&mut self) -> Result<()> {
        if self.format != OutputFormat::Jsonl {
            return Ok(());
        }

        let record = json!({
            "schema": "mimir.run.v1",
            "event": "run_start",
            "session_id": &self.session.id,
            "mode": mode_name(self.mode),
            "provider": self.connection.display_label(),
            "graph_enabled": self.session.tool_profile.is_graph(),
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
            OutputFormat::Json => self.write_json_finish(state),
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
        writeln!(stdout, "Mode: {}", mode_name(self.mode))?;
        writeln!(
            stdout,
            "Graph: {}",
            if self.session.tool_profile.is_graph() {
                "on"
            } else {
                "off"
            }
        )?;
        Ok(())
    }

    fn write_json_finish(&self, state: &RunState) -> Result<()> {
        let mut stdout = io::stdout().lock();
        serde_json::to_writer_pretty(
            &mut stdout,
            &summary_record(
                "run_complete",
                self.session,
                self.mode,
                self.connection,
                self.graph_status,
                state,
            ),
        )?;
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
    fn parse_run_defaults_to_build_text_without_graph_override() {
        let command = parse_args(["mimir", "run", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.prompt, PromptSource::Text("hello".to_string()));
        assert_eq!(args.mode, SessionMode::Build);
        assert!(!args.yolo);
        assert_eq!(args.graph_enabled, None);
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
            "--graph",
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
        assert_eq!(args.graph_enabled, Some(true));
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
    fn parse_run_supports_no_graph() {
        let command = parse_args(["mimir", "run", "--no-graph", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.graph_enabled, Some(false));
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
            "--tool-profile",
            "default",
            "--provider",
            "openai",
        ])
        .unwrap();

        let Command::ContractDump(args) = command else {
            panic!("expected contract dump command");
        };
        assert!(args.interactive);

        let command = parse_args([
            "mimir",
            "contract",
            "dump",
            "--mode",
            "plan",
            "--tool-profile",
            "graph",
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
        assert_eq!(args.tool_profile, ToolProfile::Graph);
        assert_eq!(args.format, ContractDumpFormat::Json);
    }

    #[test]
    fn contract_dump_tools_include_ask_user_only_when_interactive() {
        let tempdir = tempfile::tempdir().unwrap();
        let interactive = contract_dump_tools(
            SessionMode::Build,
            ToolProfile::Default,
            tempdir.path(),
            true,
        );
        let headless = contract_dump_tools(
            SessionMode::Build,
            ToolProfile::Default,
            tempdir.path(),
            false,
        );

        assert!(
            interactive
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::ASK_USER)
        );
        assert!(
            !headless
                .iter()
                .any(|tool| tool.name() == cersei::tools::tool_names::ASK_USER)
        );
    }

    #[test]
    fn plan_graph_contract_dump_hides_raw_source_tools() {
        let tempdir = tempfile::tempdir().unwrap();
        let mode_contract = cersei::plan_mode::PlanModeContract::new();
        let graph_args = ContractDumpArgs {
            mode: SessionMode::Plan,
            tool_profile: ToolProfile::Graph,
            provider: "anthropic".to_string(),
            interactive: false,
            format: ContractDumpFormat::Json,
        };
        let default_args = ContractDumpArgs {
            mode: SessionMode::Plan,
            tool_profile: ToolProfile::Default,
            provider: "anthropic".to_string(),
            interactive: false,
            format: ContractDumpFormat::Json,
        };

        let graph_tools =
            contract_dump_tools(SessionMode::Plan, ToolProfile::Graph, tempdir.path(), false);
        let default_tools = contract_dump_tools(
            SessionMode::Plan,
            ToolProfile::Default,
            tempdir.path(),
            false,
        );
        let graph_visible = graph_tools
            .iter()
            .filter(|tool| contract_dump_tool_visible(&graph_args, &mode_contract, tool.as_ref()))
            .map(|tool| tool.name().to_string())
            .collect::<Vec<_>>();
        let default_visible = default_tools
            .iter()
            .filter(|tool| contract_dump_tool_visible(&default_args, &mode_contract, tool.as_ref()))
            .map(|tool| tool.name().to_string())
            .collect::<Vec<_>>();

        assert!(!graph_visible.contains(&cersei::tools::tool_names::READ.to_string()));
        assert!(
            graph_visible.contains(&cersei::tools::tool_names::GRAPH_FIND_CODE_CONTEXT.to_string())
        );
        assert!(
            graph_visible.contains(&cersei::tools::tool_names::GRAPH_OPEN_CODE_CONTEXT.to_string())
        );
        assert!(
            graph_visible.contains(&cersei::tools::tool_names::GRAPH_CHECK_CODE_IMPACT.to_string())
        );
        assert!(!graph_visible.contains(&cersei::tools::tool_names::GRAPH_FIND_CODE.to_string()));
        assert!(!graph_visible.contains(&cersei::tools::tool_names::GRAPH_OPEN_SYMBOL.to_string()));
        assert!(!graph_visible.contains(&cersei::tools::tool_names::GRAPH_SEARCH_TEXT.to_string()));
        assert!(default_visible.contains(&cersei::tools::tool_names::READ.to_string()));
    }
}
