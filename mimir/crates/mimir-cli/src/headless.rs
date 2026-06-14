use std::{
    ffi::OsString,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use cersei::{
    AgentOutput, RunInput, SessionMode,
    events::{SessionEvent, ToolResultCompactionStage},
    types::{PlanProposal, Usage},
};
use color_eyre::eyre::{Result, WrapErr, eyre};
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

use crate::{
    agent,
    codebase::{self, CodebaseStatus},
    llm::connection::{self, Connection},
    observability::AgentTraceRecorder,
    plan::PlanStore,
    session::{CerseiSession, SessionConfig},
};

const USAGE: &str = "\
Usage:
  mimir
  mimir run [--mode build|plan] [--codebase on|off] [--output text|json|jsonl] [--trace-dir <path>] [PROMPT|-]
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Command {
    Tui,
    Help,
    Run(RunArgs),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunArgs {
    prompt: PromptSource,
    mode: SessionMode,
    codebase_enabled: bool,
    output: OutputFormat,
    trace_dir: Option<PathBuf>,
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

pub(crate) fn usage() -> &'static str {
    USAGE
}

pub(crate) fn parse_env() -> Result<Command> {
    parse_args(std::env::args_os())
}

pub(crate) async fn run(args: RunArgs) -> Result<()> {
    let prompt = read_prompt(&args.prompt).await?;
    let mut session_config = SessionConfig::new();
    session_config.codebase.enabled = args.codebase_enabled;
    session_config.trace.enabled = true;
    session_config.trace.dir.clone_from(&args.trace_dir);

    let connection = connection::environment_default_connection().map_err(|error| eyre!(error))?;
    let (codebase_status, codebase_mcp_manager) =
        codebase::prepare_mcp_manager(&session_config.codebase, &session_config.cwd).await;
    let codebase_mcp_manager = codebase_mcp_manager?;
    let trace_recorder = AgentTraceRecorder::start(&session_config)?
        .ok_or_else(|| eyre!("agent trace did not start"))?;
    let agent = agent::build_agent(
        &connection,
        &session_config,
        codebase_mcp_manager,
        Some(trace_recorder.clone()),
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
        &codebase_status,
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
        &codebase_status,
        &state,
    );
    trace_recorder.record_run_complete(&summary);
    output.write_finish(&summary, &state)?;
    if let Some(error) = state.error {
        return Err(eyre!(error));
    }
    if state.output.is_none() {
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
        return Ok(Command::Tui);
    };

    match command.as_str() {
        "-h" | "--help" => Ok(Command::Help),
        "run" => {
            let args = args.collect::<Vec<_>>();
            parse_run_args(&args)
        }
        _ => Err(eyre!("unknown command: {command}\n\n{USAGE}")),
    }
}

fn parse_run_args(args: &[String]) -> Result<Command> {
    let mut mode = SessionMode::Build;
    let mut codebase_enabled = false;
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
            "--codebase" => {
                index += 1;
                codebase_enabled = parse_codebase(required_value(args, index, "--codebase")?)?;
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
        codebase_enabled,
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

fn parse_codebase(value: &str) -> Result<bool> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(eyre!("--codebase must be on or off\n\n{USAGE}")),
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

#[derive(Debug, Default)]
struct RunState {
    text: String,
    output: Option<AgentOutput>,
    usage: Option<Usage>,
    error: Option<String>,
    plan: Option<PlanProposal>,
    plan_path: Option<PathBuf>,
    tools: Vec<ToolSummary>,
    stats: RunStats,
}

impl RunState {
    fn new() -> Self {
        Self {
            text: String::new(),
            output: None,
            usage: None,
            error: None,
            plan: None,
            plan_path: None,
            tools: Vec::new(),
            stats: RunStats::default(),
        }
    }

    fn record_event(
        &mut self,
        event: &SessionEvent,
        session: &SessionConfig,
        plan_store: &PlanStore,
        mode: SessionMode,
    ) -> Result<()> {
        self.stats.record_event(event);
        match event {
            SessionEvent::TextDelta(text) => self.text.push_str(text),
            SessionEvent::ToolFinished {
                name,
                is_error,
                duration,
                result,
                ..
            } => self.tools.push(ToolSummary {
                name: name.clone(),
                is_error: *is_error,
                duration_ms: millis_u64(duration.as_millis()),
                result_bytes: result.len(),
            }),
            SessionEvent::PlanSubmitted {
                session_id, plan, ..
            }
            | SessionEvent::PlanUpdated {
                session_id, plan, ..
            } if mode == SessionMode::Plan && session_id == &session.id => {
                let document = plan_store.save_submitted(&session.id, plan)?;
                self.plan = Some(plan.clone());
                self.plan_path = Some(document.path);
            }
            SessionEvent::TurnComplete { usage, .. } => {
                self.usage.get_or_insert_with(|| usage.clone());
            }
            SessionEvent::CumulativeUsage {
                cumulative_cost,
                input_tokens,
                output_tokens,
                ..
            } => {
                self.usage = Some(Usage {
                    input_tokens: *input_tokens,
                    output_tokens: *output_tokens,
                    total_tokens: input_tokens.saturating_add(*output_tokens),
                    cost_usd: Some(*cumulative_cost),
                    provider_usage: Value::Null,
                });
            }
            SessionEvent::Error(message) => self.error = Some(message.clone()),
            SessionEvent::Complete(output) => {
                self.usage = Some(output.usage.clone());
                self.output = Some(output.clone());
            }
            _ => {}
        }
        Ok(())
    }

    fn final_text(&self) -> String {
        self.output
            .as_ref()
            .map_or_else(|| self.text.clone(), |output| output.text().to_string())
    }
}

#[derive(Debug, Default)]
struct RunStats {
    observed_turns: Option<u32>,
    max_token_estimate: u64,
    observed_tool_result_bytes: u64,
    original_tool_result_bytes: u64,
    compacted_tool_result_bytes: u64,
    compaction_count: u64,
    plan_nudge_count: u64,
    tool_error_count: u64,
    codebase_tool_usage_count: u64,
    fallback_classic_tool_usage_count: u64,
    evidence_anchor_count: u64,
    largest_tool_result: Option<LargestToolResult>,
    final_output_length: usize,
}

impl RunStats {
    fn record_event(&mut self, event: &SessionEvent) {
        match event {
            SessionEvent::ToolFinished {
                name,
                result,
                is_error,
                details,
                ..
            } => {
                let bytes = result.len();
                self.observed_tool_result_bytes = self
                    .observed_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.original_tool_result_bytes = self
                    .original_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.compacted_tool_result_bytes = self
                    .compacted_tool_result_bytes
                    .saturating_add(usize_to_u64(bytes));
                self.record_largest_tool_result(name, bytes);
                if *is_error {
                    self.tool_error_count = self.tool_error_count.saturating_add(1);
                }
                if cersei::tools::tool_names::is_codebase_tool(name) {
                    self.codebase_tool_usage_count =
                        self.codebase_tool_usage_count.saturating_add(1);
                } else if cersei::tools::tool_names::is_classic_codebase_fallback_tool(name) {
                    self.fallback_classic_tool_usage_count =
                        self.fallback_classic_tool_usage_count.saturating_add(1);
                }
                self.evidence_anchor_count = self
                    .evidence_anchor_count
                    .saturating_add(evidence_anchor_count(details));
            }
            SessionEvent::ToolResultCompacted(compaction) => {
                self.compaction_count = self.compaction_count.saturating_add(1);
                let saved = compaction
                    .original_bytes
                    .saturating_sub(compaction.compacted_bytes);
                match compaction.stage {
                    ToolResultCompactionStage::PreContextCap => {
                        self.original_tool_result_bytes =
                            self.original_tool_result_bytes.saturating_add(saved);
                    }
                    ToolResultCompactionStage::Budget => {
                        self.compacted_tool_result_bytes =
                            self.compacted_tool_result_bytes.saturating_sub(saved);
                    }
                }
            }
            SessionEvent::PlanModeNudged(_) => {
                self.plan_nudge_count = self.plan_nudge_count.saturating_add(1);
            }
            SessionEvent::ModelRequestStart { token_estimate, .. } => {
                self.max_token_estimate = self.max_token_estimate.max(*token_estimate);
                self.record_turn(event_turn(event));
            }
            SessionEvent::ContextSnapshot(snapshot) => {
                self.max_token_estimate = self.max_token_estimate.max(snapshot.token_estimate);
                self.record_turn(Some(snapshot.turn));
            }
            SessionEvent::ContextCompactionStarted(start) => {
                self.max_token_estimate = self.max_token_estimate.max(start.tokens_before);
                self.record_turn(Some(start.turn));
            }
            SessionEvent::ContextCompactionFinished(result) => {
                self.max_token_estimate = self.max_token_estimate.max(result.tokens_before);
                self.record_turn(Some(result.turn));
            }
            SessionEvent::Complete(output) => {
                self.final_output_length = output.text().len();
                self.record_turn(Some(output.turns));
            }
            SessionEvent::TextDelta(_)
            | SessionEvent::ThinkingDelta(_)
            | SessionEvent::ToolStarted { .. }
            | SessionEvent::PlanSubmitted { .. }
            | SessionEvent::PlanUpdated { .. }
            | SessionEvent::TurnStart { .. }
            | SessionEvent::TurnComplete { .. }
            | SessionEvent::ModelResponseStart { .. }
            | SessionEvent::TokenWarning { .. }
            | SessionEvent::SessionLoaded { .. }
            | SessionEvent::SessionSaved { .. }
            | SessionEvent::CumulativeUsage { .. }
            | SessionEvent::Status(_)
            | SessionEvent::Error(_) => {
                self.record_turn(event_turn(event));
            }
        }
    }

    fn finish(&self, final_text: &str) -> RunStatsSummary {
        RunStatsSummary {
            max_token_estimate: self.max_token_estimate,
            observed_tool_result_bytes: self.observed_tool_result_bytes,
            original_tool_result_bytes: self.original_tool_result_bytes,
            compacted_tool_result_bytes: self.compacted_tool_result_bytes,
            compaction_count: self.compaction_count,
            plan_nudge_count: self.plan_nudge_count,
            tool_error_count: self.tool_error_count,
            codebase_tool_usage_count: self.codebase_tool_usage_count,
            fallback_classic_tool_usage_count: self.fallback_classic_tool_usage_count,
            evidence_anchor_count: self.evidence_anchor_count,
            largest_tool_result: self.largest_tool_result.clone(),
            final_output_length: self.final_output_length.max(final_text.len()),
            observed_turns: self.observed_turns,
        }
    }

    fn record_turn(&mut self, turn: Option<u32>) {
        if let Some(turn) = turn {
            self.observed_turns = Some(self.observed_turns.map_or(turn, |last| last.max(turn)));
        }
    }

    fn record_largest_tool_result(&mut self, name: &str, bytes: usize) {
        let bytes = usize_to_u64(bytes);
        if self
            .largest_tool_result
            .as_ref()
            .is_some_and(|largest| largest.bytes >= bytes)
        {
            return;
        }

        self.largest_tool_result = Some(LargestToolResult {
            name: name.to_string(),
            bytes,
        });
    }
}

#[derive(Debug, Clone)]
struct LargestToolResult {
    name: String,
    bytes: u64,
}

#[derive(Debug)]
struct RunStatsSummary {
    observed_turns: Option<u32>,
    max_token_estimate: u64,
    observed_tool_result_bytes: u64,
    original_tool_result_bytes: u64,
    compacted_tool_result_bytes: u64,
    compaction_count: u64,
    plan_nudge_count: u64,
    tool_error_count: u64,
    codebase_tool_usage_count: u64,
    fallback_classic_tool_usage_count: u64,
    evidence_anchor_count: u64,
    largest_tool_result: Option<LargestToolResult>,
    final_output_length: usize,
}

#[derive(Debug)]
struct ToolSummary {
    name: String,
    is_error: bool,
    duration_ms: u64,
    result_bytes: usize,
}

#[derive(Debug)]
struct RunOutput<'a> {
    format: OutputFormat,
    mode: SessionMode,
    session: &'a SessionConfig,
    connection: &'a Connection,
    codebase_status: &'a CodebaseStatus,
}

impl<'a> RunOutput<'a> {
    const fn new(
        format: OutputFormat,
        mode: SessionMode,
        session: &'a SessionConfig,
        connection: &'a Connection,
        codebase_status: &'a CodebaseStatus,
    ) -> Self {
        Self {
            format,
            mode,
            session,
            connection,
            codebase_status,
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
            "codebase_enabled": self.session.codebase.enabled,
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
        if let SessionEvent::TextDelta(text) = event {
            let mut stdout = io::stdout().lock();
            stdout.write_all(text.as_bytes())?;
            stdout.flush()?;
        }
        Ok(())
    }

    fn write_text_finish(&self, state: &RunState) -> Result<()> {
        let mut stdout = io::stdout().lock();
        if state.text.is_empty() {
            let text = state.final_text();
            if !text.is_empty() {
                writeln!(stdout, "{text}")?;
            }
        } else if !state.text.ends_with('\n') {
            writeln!(stdout)?;
        }

        if let Some(path) = &state.plan_path {
            writeln!(stdout, "Plan: {}", path.display())?;
        }
        writeln!(stdout, "Trace: {}", self.session.trace_path().display())?;
        writeln!(stdout, "Session: {}", self.session.id)?;
        writeln!(stdout, "Mode: {}", mode_name(self.mode))?;
        writeln!(
            stdout,
            "Codebase: {}",
            if self.session.codebase.enabled {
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
                self.codebase_status,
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

#[expect(
    clippy::too_many_lines,
    reason = "keeping the event-to-json schema in one exhaustive match is easier to audit"
)]
fn event_record(event: &SessionEvent, state: &RunState) -> Value {
    match event {
        SessionEvent::TextDelta(text) => json!({
            "event": "text_delta",
            "text": text,
        }),
        SessionEvent::ThinkingDelta(text) => json!({
            "event": "thinking_delta",
            "bytes": text.len(),
            "preview": preview(text),
        }),
        SessionEvent::ToolStarted { name, id, .. } => json!({
            "event": "tool_start",
            "name": name,
            "id": id,
        }),
        SessionEvent::ToolFinished {
            name,
            id,
            result,
            is_error,
            details,
            duration,
            ..
        } => json!({
            "event": "tool_end",
            "name": name,
            "id": id,
            "is_error": is_error,
            "duration_ms": millis_u64(duration.as_millis()),
            "result_bytes": result.len(),
            "evidence_anchor_count": evidence_anchor_count(details),
            "result_preview": preview(result),
        }),
        SessionEvent::ToolResultCompacted(compaction) => json!({
            "event": "tool_result_compacted",
            "stage": compaction.stage.as_str(),
            "tool_name": &compaction.tool_name,
            "original_bytes": compaction.original_bytes,
            "compacted_bytes": compaction.compacted_bytes,
            "saved_bytes": compaction.original_bytes.saturating_sub(compaction.compacted_bytes),
            "strategy": &compaction.strategy,
            "profile_kind": &compaction.profile_kind,
            "tool_call_id": &compaction.tool_call_id,
        }),
        SessionEvent::PlanSubmitted { plan, .. } => json!({
            "event": "plan_submitted",
            "name": &plan.name,
            "plan_path": state.plan_path.as_ref().map(path_string),
        }),
        SessionEvent::PlanUpdated { plan, .. } => json!({
            "event": "plan_updated",
            "name": &plan.name,
            "plan_path": state.plan_path.as_ref().map(path_string),
        }),
        SessionEvent::PlanModeNudged(nudge) => json!({
            "event": "plan_mode_nudged",
            "kind": nudge.kind.as_str(),
            "count": nudge.count,
            "max": nudge.max,
        }),
        SessionEvent::TurnStart { turn } => json!({
            "event": "turn_start",
            "turn": turn,
        }),
        SessionEvent::TurnComplete {
            turn,
            stop_reason,
            usage,
        } => json!({
            "event": "turn_complete",
            "turn": turn,
            "stop_reason": stop_reason,
            "usage": usage,
        }),
        SessionEvent::ModelRequestStart {
            turn,
            message_count,
            token_estimate,
        } => json!({
            "event": "model_request_start",
            "turn": turn,
            "message_count": message_count,
            "token_estimate": token_estimate,
        }),
        SessionEvent::ModelResponseStart { turn, model } => json!({
            "event": "model_response_start",
            "turn": turn,
            "model": model,
        }),
        SessionEvent::ContextSnapshot(snapshot) => json!({
            "event": "context_snapshot",
            "turn": snapshot.turn,
            "message_count": snapshot.message_count,
            "token_estimate": snapshot.token_estimate,
            "context_window": snapshot.context_window,
            "tool_result_chars": snapshot.tool_result_chars,
            "tool_result_budget": snapshot.tool_result_budget,
            "compression_level": snapshot.compression_level,
        }),
        SessionEvent::ContextCompactionStarted(start) => json!({
            "event": "context_compaction_started",
            "turn": start.turn,
            "tokens_before": start.tokens_before,
            "messages_before": start.messages_before,
        }),
        SessionEvent::ContextCompactionFinished(result) => json!({
            "event": "context_compaction_finished",
            "turn": result.turn,
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
            "messages_before": result.messages_before,
            "messages_after": result.messages_after,
            "strategy": result.strategy.as_str(),
            "summary_preview": preview(&result.summary),
        }),
        SessionEvent::Status(status) => json!({
            "event": "status",
            "status": status,
        }),
        SessionEvent::Error(message) => json!({
            "event": "error",
            "message": message,
        }),
        SessionEvent::Complete(output) => json!({
            "event": "complete",
            "turns": output.turns,
            "stop_reason": &output.stop_reason,
            "usage": &output.usage,
            "tool_calls": output.tool_calls.len(),
        }),
        _ => json!({
            "event": "diagnostic",
            "kind": format!("{event:?}"),
        }),
    }
}

fn summary_record(
    event: &str,
    session: &SessionConfig,
    mode: SessionMode,
    connection: &Connection,
    codebase_status: &CodebaseStatus,
    state: &RunState,
) -> Value {
    let final_text = state.final_text();
    let run_stats = state.stats.finish(&final_text);
    let turns = state
        .output
        .as_ref()
        .map(|output| {
            run_stats
                .observed_turns
                .map_or(output.turns, |turns| output.turns.max(turns))
        })
        .or(run_stats.observed_turns);
    let tool_call_count = state.output.as_ref().map_or(state.tools.len(), |output| {
        output.tool_calls.len().max(state.tools.len())
    });
    json!({
        "schema": "mimir.run.v1",
        "event": event,
        "session_id": &session.id,
        "mode": mode_name(mode),
        "provider": connection.display_label(),
        "codebase": {
            "enabled": session.codebase.enabled,
            "sidecar": codebase_status.sidecar.to_string(),
            "index": codebase_status.index.to_string(),
            "project": codebase_status.project.as_deref(),
            "repo_root": codebase_status.repo_root.as_ref().map(path_string),
            "error": codebase_status.error.as_deref(),
        },
        "trace_path": path_string(session.trace_path()),
        "plan_path": state.plan_path.as_ref().map(path_string),
        "plan": &state.plan,
        "output_text": final_text,
        "usage": &state.usage,
        "turns": turns,
        "stop_reason": state.output.as_ref().map(|output| &output.stop_reason),
        "tool_calls": tool_call_count,
        "tools": state.tools.iter().map(tool_summary).collect::<Vec<_>>(),
        "max_token_estimate": run_stats.max_token_estimate,
        "observed_tool_result_bytes": run_stats.observed_tool_result_bytes,
        "original_tool_result_bytes": run_stats.original_tool_result_bytes,
        "compacted_tool_result_bytes": run_stats.compacted_tool_result_bytes,
        "compaction_count": run_stats.compaction_count,
        "plan_nudge_count": run_stats.plan_nudge_count,
        "tool_error_count": run_stats.tool_error_count,
        "codebase_tool_usage_count": run_stats.codebase_tool_usage_count,
        "fallback_classic_tool_usage_count": run_stats.fallback_classic_tool_usage_count,
        "evidence_anchor_count": run_stats.evidence_anchor_count,
        "largest_tool_result": run_stats.largest_tool_result.as_ref().map(largest_tool_result),
        "final_output_length": run_stats.final_output_length,
        "error": state.error.as_deref(),
    })
}

fn tool_summary(tool: &ToolSummary) -> Value {
    json!({
        "name": &tool.name,
        "is_error": tool.is_error,
        "duration_ms": tool.duration_ms,
        "result_bytes": tool.result_bytes,
    })
}

fn largest_tool_result(largest: &LargestToolResult) -> Value {
    json!({
        "name": &largest.name,
        "bytes": largest.bytes,
    })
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

fn preview(text: &str) -> String {
    const MAX_PREVIEW_BYTES: usize = 512;
    if text.len() <= MAX_PREVIEW_BYTES {
        return text.to_string();
    }

    let mut end = MAX_PREVIEW_BYTES;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn millis_u64(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn evidence_anchor_count(details: &Value) -> u64 {
    details
        .get("anchor_count")
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

fn event_turn(event: &SessionEvent) -> Option<u32> {
    match event {
        SessionEvent::TurnStart { turn }
        | SessionEvent::TurnComplete { turn, .. }
        | SessionEvent::ModelRequestStart { turn, .. }
        | SessionEvent::ModelResponseStart { turn, .. } => Some(*turn),
        SessionEvent::ContextSnapshot(snapshot) => Some(snapshot.turn),
        SessionEvent::ContextCompactionStarted(start) => Some(start.turn),
        SessionEvent::ContextCompactionFinished(result) => Some(result.turn),
        SessionEvent::Complete(output) => Some(output.turns),
        SessionEvent::TextDelta(_)
        | SessionEvent::ThinkingDelta(_)
        | SessionEvent::ToolStarted { .. }
        | SessionEvent::ToolFinished { .. }
        | SessionEvent::ToolResultCompacted(_)
        | SessionEvent::PlanSubmitted { .. }
        | SessionEvent::PlanUpdated { .. }
        | SessionEvent::PlanModeNudged(_)
        | SessionEvent::TokenWarning { .. }
        | SessionEvent::SessionLoaded { .. }
        | SessionEvent::SessionSaved { .. }
        | SessionEvent::CumulativeUsage { .. }
        | SessionEvent::Status(_)
        | SessionEvent::Error(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn parse_run_defaults_to_build_text_without_codebase() {
        let command = parse_args(["mimir", "run", "hello"]).unwrap();

        let Command::Run(args) = command else {
            panic!("expected run command");
        };
        assert_eq!(args.prompt, PromptSource::Text("hello".to_string()));
        assert_eq!(args.mode, SessionMode::Build);
        assert!(!args.codebase_enabled);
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
            "--codebase",
            "on",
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
        assert!(args.codebase_enabled);
        assert_eq!(args.output, OutputFormat::Jsonl);
        assert_eq!(args.trace_dir, Some(PathBuf::from("/tmp/traces")));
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
    #[expect(
        clippy::too_many_lines,
        reason = "summary fixture covers many metrics in one behavior-level assertion"
    )]
    fn run_summary_exposes_behavior_metrics_from_events() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.trace.enabled = true;
        session.codebase.enabled = true;
        let plan_store = PlanStore::for_cwd(temp.path());
        let mut state = RunState::new();

        let events = vec![
            SessionEvent::ModelRequestStart {
                turn: 1,
                message_count: 3,
                token_estimate: 1_100,
            },
            SessionEvent::ContextSnapshot(cersei::events::ContextSnapshot {
                turn: 1,
                message_count: 3,
                token_estimate: 1_500,
                context_window: 200_000,
                tool_result_chars: 30_000,
                tool_result_budget: 50_000,
                compression_level: "off".to_string(),
                tool_results_by_tool: Vec::new(),
            }),
            SessionEvent::ToolResultCompacted(cersei::events::ToolResultCompaction::new(
                ToolResultCompactionStage::PreContextCap,
                "find_code",
                1_000,
                100,
                "structured-cap-profile",
                "retrieval:search",
            )),
            SessionEvent::ToolFinished {
                name: "find_code".to_string(),
                id: "tool-a".to_string(),
                result: "a".repeat(100),
                is_error: false,
                details: json!({ "anchor_count": 3 }),
                presentation: cersei::tools::ToolPresentation::new(
                    cersei::tools::ToolDisplayKind::for_tool_name("find_code"),
                ),
                duration: Duration::from_millis(12),
            },
            SessionEvent::ToolFinished {
                name: "Bash".to_string(),
                id: "tool-b".to_string(),
                result: "not allowed".to_string(),
                is_error: true,
                details: Value::Null,
                presentation: cersei::tools::ToolPresentation::new(
                    cersei::tools::ToolDisplayKind::for_tool_name("Bash"),
                ),
                duration: Duration::from_millis(2),
            },
            SessionEvent::ToolResultCompacted(cersei::events::ToolResultCompaction::new(
                ToolResultCompactionStage::Budget,
                "find_code",
                100,
                30,
                "structured-budget-profile",
                "retrieval:search",
            )),
            SessionEvent::PlanModeNudged(cersei::events::PlanModeNudgeEvent {
                kind: cersei::events::PlanModeNudgeKind::SubmitPlan,
                count: 1,
                max: 2,
            }),
            SessionEvent::Complete(AgentOutput {
                message: cersei::types::Message::assistant("final"),
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    total_tokens: 15,
                    cost_usd: None,
                    provider_usage: Value::Null,
                },
                stop_reason: cersei::types::StopReason::EndTurn,
                turns: 2,
                tool_calls: Vec::new(),
            }),
        ];

        for event in events {
            state
                .record_event(&event, &session, &plan_store, SessionMode::Plan)
                .expect("event should record");
        }

        let summary = summary_record(
            "run_complete",
            &session,
            SessionMode::Plan,
            &crate::llm::connection::Connection::Registry {
                provider_id: "test".to_string(),
                auth: cersei::provider::router::RegistryAuth::NoAuth,
                model: "model-a".to_string(),
            },
            &CodebaseStatus {
                sidecar: crate::codebase::SidecarState::Connected,
                index: crate::codebase::IndexState::Ready,
                project: Some("project-a".to_string()),
                repo_root: Some(temp.path().to_path_buf()),
                error: None,
            },
            &state,
        );

        assert_eq!(summary["event"], "run_complete");
        assert_eq!(summary["mode"], "plan");
        assert_eq!(summary["provider"], "test/model-a");
        assert_eq!(summary["output_text"], "final");
        assert_eq!(summary["max_token_estimate"], 1_500);
        assert_eq!(summary["observed_tool_result_bytes"], 111);
        assert_eq!(summary["original_tool_result_bytes"], 1_011);
        assert_eq!(summary["compacted_tool_result_bytes"], 41);
        assert_eq!(summary["compaction_count"], 2);
        assert_eq!(summary["plan_nudge_count"], 1);
        assert_eq!(summary["tool_error_count"], 1);
        assert_eq!(summary["codebase_tool_usage_count"], 1);
        assert_eq!(summary["fallback_classic_tool_usage_count"], 1);
        assert_eq!(summary["evidence_anchor_count"], 3);
        assert_eq!(summary["largest_tool_result"]["name"], "find_code");
        assert_eq!(summary["largest_tool_result"]["bytes"], 100);
        assert_eq!(summary["final_output_length"], 5);
        assert_eq!(summary["codebase"]["enabled"], true);
        assert_eq!(summary["codebase"]["project"], "project-a");
        assert_eq!(summary["turns"], 2);
        assert_eq!(summary["tool_calls"], 2);
        assert_eq!(
            summary["tools"]
                .as_array()
                .expect("tools should be an array")
                .len(),
            2
        );
    }

    #[test]
    fn run_summary_uses_observed_metrics_when_run_errors_before_complete() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let mut session = SessionConfig::with_id(temp.path(), "session-a");
        session.trace.enabled = true;
        let plan_store = PlanStore::for_cwd(temp.path());
        let mut state = RunState::new();

        for event in [
            SessionEvent::TurnStart { turn: 3 },
            SessionEvent::CumulativeUsage {
                turn_cost: 0.1,
                cumulative_cost: 1.2,
                input_tokens: 104_000,
                output_tokens: 3_300,
            },
            SessionEvent::ToolFinished {
                name: "Read".to_string(),
                id: "tool-a".to_string(),
                result: "abc".to_string(),
                is_error: false,
                details: Value::Null,
                presentation: cersei::tools::ToolPresentation::new(
                    cersei::tools::ToolDisplayKind::for_tool_name("Read"),
                ),
                duration: Duration::from_millis(1),
            },
            SessionEvent::Error("Plan Mode stopped without SubmitPlan".to_string()),
        ] {
            state
                .record_event(&event, &session, &plan_store, SessionMode::Plan)
                .expect("event should record");
        }

        let summary = summary_record(
            "run_complete",
            &session,
            SessionMode::Plan,
            &crate::llm::connection::Connection::Registry {
                provider_id: "test".to_string(),
                auth: cersei::provider::router::RegistryAuth::NoAuth,
                model: "model-a".to_string(),
            },
            &CodebaseStatus::disabled(),
            &state,
        );

        assert_eq!(summary["turns"], 3);
        assert_eq!(summary["tool_calls"], 1);
        assert_eq!(summary["usage"]["input_tokens"], 104_000);
        assert_eq!(summary["usage"]["output_tokens"], 3_300);
        assert_eq!(summary["usage"]["total_tokens"], 107_300);
        assert_eq!(summary["error"], "Plan Mode stopped without SubmitPlan");
    }
}
