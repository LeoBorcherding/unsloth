use std::{ffi::OsString, path::PathBuf};

use color_eyre::eyre::{Result, eyre};
use mimir_agent::{SessionMode, turn_mode::BuildSubmode};

fn string_arg(arg: OsString) -> Result<String> {
    arg.into_string()
        .map_err(|_| eyre!("arguments must be valid UTF-8"))
}
pub(super) const USAGE: &str = "\
Usage:
  mimir [--approve|--no-approve]
  mimir --version
  mimir run [--approve|--no-approve] [--mode build|plan] [--output text|json|jsonl] [--trace-dir <path>] [--run-timeout-seconds <positive>] [PROMPT|-]
  mimir acp [--approve|--no-approve]
  mimir plugin install <directory|https://…tgz|npm:name[@exact]> [--sha256 <digest>]
  mimir plugin check <directory>
  mimir plugin list
  mimir plugin remove <plugin-id>
  mimir plugin-state purge --scope project|global <plugin-id>
  mimir contract dump --mode build|plan [--submode chat|investigate|brainstorm|run-verify|code] --provider <provider> [--interactive|--headless] --format json|markdown

`--approve` and `--no-approve` override project trust only.
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Command {
    Tui {
        project_trust_override: Option<bool>,
    },
    Help,

    Version,

    Acp(AcpArgs),
    Run(RunArgs),
    ContractDump(ContractDumpArgs),
    PluginStatePurge(PluginStatePurgeArgs),
    PluginInstall {
        source: String,
        sha256: Option<String>,
    },
    PluginCheck(PathBuf),
    PluginList,
    PluginRemove(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PluginStatePurgeArgs {
    pub(crate) plugin_id: String,
    pub(crate) scope: mimir_plugin::StateScope,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunArgs {
    pub(super) prompt: PromptSource,
    pub(super) mode: SessionMode,
    pub(super) project_trust_override: Option<bool>,
    pub(super) output: OutputFormat,
    pub(super) trace_dir: Option<PathBuf>,
    pub(super) run_timeout_seconds: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AcpArgs {
    pub(crate) project_trust_override: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContractDumpArgs {
    pub(super) mode: SessionMode,
    pub(super) submode: Option<BuildSubmode>,
    pub(super) provider: String,
    pub(super) interactive: bool,
    pub(super) format: ContractDumpFormat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PromptSource {
    Text(String),
    Stdin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputFormat {
    Text,
    Json,
    Jsonl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ContractDumpFormat {
    Json,
    Markdown,
}

pub(super) fn parse_args<I, S>(args: I) -> Result<Command>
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
        "acp" => {
            let args = args.collect::<Vec<_>>();
            parse_acp_args(&args)
        }
        "run" => {
            let args = args.collect::<Vec<_>>();
            parse_run_args(&args)
        }
        "contract" => {
            let args = args.collect::<Vec<_>>();
            parse_contract_args(&args)
        }
        "plugin" => {
            let args: Vec<_> = args.collect();
            match args.as_slice() {
                [help] if matches!(help.as_str(), "-h" | "--help") => Ok(Command::Help),
                [command, help]
                    if matches!(help.as_str(), "-h" | "--help")
                        && matches!(command.as_str(), "install" | "check" | "list" | "remove") =>
                {
                    Ok(Command::Help)
                }
                [command, source] if command == "install" => Ok(Command::PluginInstall {
                    source: source.clone(),
                    sha256: None,
                }),
                [command, source, flag, digest] if command == "install" && flag == "--sha256" => {
                    Ok(Command::PluginInstall {
                        source: source.clone(),
                        sha256: Some(digest.clone()),
                    })
                }
                [command, directory] if command == "check" => {
                    Ok(Command::PluginCheck(directory.into()))
                }
                [command] if command == "list" => Ok(Command::PluginList),
                [command, id] if command == "remove" => Ok(Command::PluginRemove(id.clone())),
                _ => Err(eyre!(
                    "expected plugin install, check, list, or remove\n\n{USAGE}"
                )),
            }
        }
        "plugin-state" => {
            let args = args.collect::<Vec<_>>();
            parse_plugin_state_args(&args)
        }

        _ => Err(eyre!("unknown command: {command}\n\n{USAGE}")),
    }
}
fn parse_plugin_state_args(args: &[String]) -> Result<Command> {
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        return Ok(Command::Help);
    }
    if args.first().map(String::as_str) != Some("purge") {
        return Err(eyre!("expected `mimir plugin-state purge`\n\n{USAGE}"));
    }

    let mut scope = None;
    let mut plugin_id = None;
    let mut index = 1;
    while index < args.len() {
        match args[index].as_str() {
            "--scope" => {
                index += 1;
                scope = Some(match required_value(args, index, "--scope")? {
                    "project" => mimir_plugin::StateScope::TrustedProject,
                    "global" => mimir_plugin::StateScope::Global,
                    _ => return Err(eyre!("--scope must be project or global\n\n{USAGE}")),
                });
            }
            flag if flag.starts_with('-') => {
                return Err(eyre!("unknown flag: {flag}\n\n{USAGE}"));
            }
            value if plugin_id.is_none() => plugin_id = Some(value.to_string()),
            extra => return Err(eyre!("unexpected argument: {extra}\n\n{USAGE}")),
        }
        index += 1;
    }

    Ok(Command::PluginStatePurge(PluginStatePurgeArgs {
        plugin_id: plugin_id.ok_or_else(|| eyre!("plugin ID is required\n\n{USAGE}"))?,
        scope: scope.ok_or_else(|| eyre!("--scope is required\n\n{USAGE}"))?,
    }))
}

pub(super) fn parse_acp_args(args: &[String]) -> Result<Command> {
    let mut project_trust_override = None;
    for arg in args {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "--approve" => {
                set_project_trust_override(&mut project_trust_override, true, "--approve")?;
            }
            "--no-approve" => {
                set_project_trust_override(&mut project_trust_override, false, "--no-approve")?;
            }
            flag if flag.starts_with('-') => {
                return Err(eyre!("unknown flag: {flag}\n\n{USAGE}"));
            }
            extra => return Err(eyre!("unexpected argument: {extra}\n\n{USAGE}")),
        }
    }
    Ok(Command::Acp(AcpArgs {
        project_trust_override,
    }))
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

pub(super) fn parse_contract_args(args: &[String]) -> Result<Command> {
    if args.first().map(String::as_str) != Some("dump") {
        return Err(eyre!("expected `mimir contract dump`\n\n{USAGE}"));
    }

    let mut parser = ContractArgParser::default();
    let mut index = 1;
    while index < args.len() {
        if parser.parse_next(args, &mut index)? {
            return Ok(Command::Help);
        }
        index += 1;
    }
    parser.finish()
}

struct ContractArgParser {
    mode: Option<SessionMode>,
    submode: Option<BuildSubmode>,
    provider: Option<String>,
    interactive: bool,
    format: ContractDumpFormat,
}

impl Default for ContractArgParser {
    fn default() -> Self {
        Self {
            mode: None,
            submode: None,
            provider: None,
            interactive: true,
            format: ContractDumpFormat::Markdown,
        }
    }
}

impl ContractArgParser {
    fn parse_next(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        let flag = args[*index].as_str();
        match flag {
            "-h" | "--help" => return Ok(true),
            "--interactive" => self.interactive = true,
            "--headless" => self.interactive = false,
            "--mode" | "--provider" | "--submode" | "--format" => {
                *index += 1;
                self.parse_value(flag, required_value(args, *index, flag)?)?;
            }
            flag if flag.starts_with('-') => return Err(eyre!("unknown flag: {flag}\n\n{USAGE}")),
            extra => return Err(eyre!("unexpected argument: {extra}\n\n{USAGE}")),
        }
        Ok(false)
    }

    fn parse_value(&mut self, flag: &str, value: &str) -> Result<()> {
        match flag {
            "--mode" => self.mode = Some(parse_mode(value)?),
            "--provider" => self.provider = Some(value.to_string()),
            "--submode" => self.submode = Some(parse_build_submode(value)?),
            "--format" => self.format = parse_contract_format(value)?,
            _ => unreachable!("value flags are filtered by parse_next"),
        }
        Ok(())
    }

    fn finish(self) -> Result<Command> {
        let mode = self
            .mode
            .ok_or_else(|| eyre!("--mode is required\n\n{USAGE}"))?;
        if mode == SessionMode::Plan && self.submode.is_some() {
            return Err(eyre!(
                "--submode is only valid with --mode build\n\n{USAGE}"
            ));
        }
        Ok(Command::ContractDump(ContractDumpArgs {
            mode,
            submode: self.submode,
            provider: self
                .provider
                .ok_or_else(|| eyre!("--provider is required\n\n{USAGE}"))?,
            interactive: self.interactive,
            format: self.format,
        }))
    }
}

pub(super) fn parse_run_args(args: &[String]) -> Result<Command> {
    let mut parser = RunArgParser::default();
    let mut index = 0;
    while index < args.len() {
        if parser.parse_next(args, &mut index)? {
            return Ok(Command::Help);
        }
        index += 1;
    }
    parser.finish()
}

struct RunArgParser {
    mode: SessionMode,
    project_trust_override: Option<bool>,
    output: OutputFormat,
    trace_dir: Option<PathBuf>,
    run_timeout_seconds: Option<u64>,
    prompt_parts: Vec<String>,
    read_stdin: bool,
}

impl Default for RunArgParser {
    fn default() -> Self {
        Self {
            mode: SessionMode::Build,
            project_trust_override: None,
            output: OutputFormat::Text,
            trace_dir: None,
            run_timeout_seconds: None,
            prompt_parts: Vec::new(),
            read_stdin: false,
        }
    }
}

impl RunArgParser {
    fn parse_next(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        let arg = args[*index].as_str();
        match arg {
            "-h" | "--help" => return Ok(true),
            "--approve" => {
                set_project_trust_override(&mut self.project_trust_override, true, "--approve")?;
            }
            "--no-approve" => {
                set_project_trust_override(
                    &mut self.project_trust_override,
                    false,
                    "--no-approve",
                )?;
            }
            "--mode" | "--output" | "--trace-dir" | "--run-timeout-seconds" => {
                *index += 1;
                self.parse_value(arg, required_value(args, *index, arg)?)?;
            }
            "-" => self.read_stdin = true,
            flag if flag.starts_with('-') => return Err(eyre!("unknown flag: {flag}\n\n{USAGE}")),
            text => self.prompt_parts.push(text.to_string()),
        }
        Ok(false)
    }

    fn parse_value(&mut self, flag: &str, value: &str) -> Result<()> {
        match flag {
            "--mode" => self.mode = parse_mode(value)?,
            "--output" => self.output = parse_output(value)?,
            "--trace-dir" => self.trace_dir = Some(PathBuf::from(value)),
            "--run-timeout-seconds" => self.set_timeout(value)?,
            _ => unreachable!("value flags are filtered by parse_next"),
        }
        Ok(())
    }

    fn set_timeout(&mut self, value: &str) -> Result<()> {
        let seconds = value
            .parse::<u64>()
            .map_err(|_| eyre!("--run-timeout-seconds must be a positive integer"))?;
        if seconds == 0 {
            return Err(eyre!("--run-timeout-seconds must be positive"));
        }
        if self.run_timeout_seconds.replace(seconds).is_some() {
            return Err(eyre!("--run-timeout-seconds may be specified only once"));
        }
        Ok(())
    }

    fn finish(self) -> Result<Command> {
        if self.read_stdin && !self.prompt_parts.is_empty() {
            return Err(eyre!(
                "use either a prompt argument or '-', not both\n\n{USAGE}"
            ));
        }
        let prompt = if self.read_stdin {
            PromptSource::Stdin
        } else if self.prompt_parts.is_empty() {
            return Err(eyre!("mimir run requires a prompt or '-'\n\n{USAGE}"));
        } else {
            PromptSource::Text(self.prompt_parts.join(" "))
        };
        Ok(Command::Run(RunArgs {
            prompt,
            mode: self.mode,
            project_trust_override: self.project_trust_override,
            output: self.output,
            trace_dir: self.trace_dir,
            run_timeout_seconds: self.run_timeout_seconds,
        }))
    }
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
        "investigate" => Ok(BuildSubmode::Investigate),
        "brainstorm" => Ok(BuildSubmode::Brainstorm),
        "run-verify" => Ok(BuildSubmode::RunVerify),
        "code" => Ok(BuildSubmode::Code),
        _ => Err(eyre!(
            "--submode must be chat, investigate, brainstorm, run-verify, or code\n\n{USAGE}"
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
