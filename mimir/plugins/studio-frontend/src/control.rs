//! Native command presentation and bounded, metadata-only session diagnostics.
//! Never retain model messages, error reasons, provider payloads or tool arguments.
use crate::{
    projection::MAX_TEXT,
    protocol::{DiagnosticKind, Error},
};
use mimir_plugin_sdk::raw::{
    agent_types as agent, human_commands as commands, session_control as api,
    session_observation as observed,
};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};

const MAX_COMMANDS: usize = 128;
const MAX_RETRIES: usize = 8;
pub const CONTEXT_MESSAGES: u32 = 32;
pub const CONTEXT_BYTES: u32 = 64 * 1024;

fn text(value: &str, max: usize) -> (&str, bool) {
    let mut end = value.len().min(max);
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    (&value[..end], end < value.len())
}

pub fn catalog(id: &str, descriptors: &[commands::Descriptor]) -> Result<Value, Error> {
    // Do not silently omit an effective command or alter its executable identity.
    if descriptors.len() > MAX_COMMANDS {
        return Err(Error::limit());
    }
    let mut clipped = false;
    let mut rows = Vec::new();
    for d in descriptors {
        if d.name.len() > 256 || d.aliases.len() > 16 || d.aliases.iter().any(|a| a.len() > 256) {
            return Err(Error::limit());
        }
        let (description, truncated) = text(&d.description, 1024);
        clipped |= truncated;
        let argument = match &d.argument {
            commands::Argument::None => None,
            commands::Argument::Optional(label) => {
                let (label, truncated) = text(label, 256);
                clipped |= truncated;
                Some(label)
            }
        };
        rows.push(json!({"name":d.name,"aliases":d.aliases,"description":description,"argument":argument,
            "availability":match d.availability { commands::Availability::Any => "any", commands::Availability::IdleOnly => "idle-only" }}));
    }
    Ok(json!({"conversation_id":id,"commands":rows,"clipped":clipped}))
}

pub fn outcome(id: &str, result: &api::CommandResult) -> Value {
    match result {
        api::CommandResult::Handled => json!({"conversation_id":id,"outcome":"handled"}),
        api::CommandResult::Submitted(request) => {
            json!({"conversation_id":id,"outcome":"submitted","request_id":request})
        }
        api::CommandResult::Display(value) => {
            let (value, clipped) = text(value, MAX_TEXT);
            json!({"conversation_id":id,"outcome":"display","text":value,"clipped":clipped})
        }
    }
}

/// Volatile delivery receipts only. Never replay an action or evict an identity
/// that could later be reused while this conversation attachment is retained.
#[derive(Default)]
pub struct Receipts {
    values: HashMap<String, Option<Result<Value, Error>>>,
}
impl Receipts {
    /// Covers retained invocations before native admission and until their exact
    /// completion is reconciled, including a reply that has not been delivered.
    pub fn has_pending(&self) -> bool {
        self.values.values().any(Option::is_none)
    }
    pub fn reserve(&mut self, operation: &str) -> Result<(), Error> {
        if self.values.contains_key(operation) {
            return Err(Error {
                code: "conflict",
                message: "Command operation ID was already used. Inspect its receipt; do not replay the command.".into(),
                overlap: None,
            });
        }
        if self.values.len() >= MAX_COMMANDS {
            return Err(Error::limit());
        }
        self.values.insert(operation.to_string(), None);
        Ok(())
    }
    pub fn settle(&mut self, operation: &str, result: &Result<Value, Error>) {
        *self
            .values
            .get_mut(operation)
            .expect("receipt was reserved before native dispatch") = Some(result.clone());
    }
    pub fn read(&self, conversation: &str, operation: &str) -> Result<Value, Error> {
        let receipt = self.values.get(operation).ok_or(Error { code: "not_found", message: "Command receipt is unavailable. Its outcome is unknown; do not retry automatically.".into(), overlap: None })?;
        Ok(match receipt {
            None => {
                json!({"conversation_id":conversation,"operation_id":operation,"status":"pending"})
            }
            Some(Ok(result)) => {
                json!({"conversation_id":conversation,"operation_id":operation,"status":"completed","result":result})
            }
            Some(Err(error)) => {
                json!({"conversation_id":conversation,"operation_id":operation,"status":"failed","error":error})
            }
        })
    }
}

pub fn context(snapshot: &api::ContextSnapshot) -> Value {
    // Structural roles only: no strings derived from content, IDs or provider data.
    let roles: Vec<_> = snapshot
        .messages
        .iter()
        .take(CONTEXT_MESSAGES as usize)
        .map(|m| match m {
            agent::Message::User(_) => "user",
            agent::Message::Assistant(_) => "assistant",
            agent::Message::ToolResult(_) => "tool_result",
            agent::Message::System(_) => "system",
        })
        .collect();
    json!({"revision":{"generation":snapshot.revision.generation},"selected_messages":roles.len(),
        "omitted_messages":snapshot.omitted_messages,"incomplete_messages":snapshot.incomplete_messages,
        "selected_bytes":snapshot.bytes,"roles":roles,"content_exposed":false,
        "max_messages":CONTEXT_MESSAGES,"max_bytes":CONTEXT_BYTES})
}

#[derive(Default)]
pub struct Diagnostics {
    prompt: Option<Value>,
    context_window: Option<u64>,
    tokens: Option<Value>,
    request_usage: Option<Value>,
    retries: VecDeque<Value>,
    omitted_retries: u64,
    execution: Option<Value>,
    compression: Option<Value>,
    // Native root observation sequence deduplicates multiple attached views.
    sequence: Option<u64>,
    stale: bool,
}
impl Diagnostics {
    pub fn usage(&self) -> Value {
        json!({"prompt_tokens":self.prompt,"context_window":self.context_window,
            "request_usage":self.request_usage,"stale":self.stale})
    }
    pub fn compression(&self) -> &Option<Value> {
        &self.compression
    }
    pub fn read(&self, kind: DiagnosticKind) -> Value {
        match kind {
            DiagnosticKind::Tokens => {
                json!({"available":self.tokens.is_some() || self.prompt.is_some(),
                "prompt_tokens":self.prompt,"context_window":self.context_window,"breakdown":self.tokens,"stale":self.stale})
            }
            DiagnosticKind::Retry => {
                json!({"available":self.sequence.is_some(),"attempts":self.retries,
                "omitted_attempts":self.omitted_retries,"max_attempts_retained":MAX_RETRIES,"reasons_exposed":false,"stale":self.stale})
            }
            DiagnosticKind::Execution => {
                json!({"available":self.execution.is_some(),"latest":self.execution,
                "compression":self.compression,"stale":self.stale})
            }
            DiagnosticKind::Context => {
                unreachable!("context requires an explicitly requested native snapshot")
            }
        }
    }
    pub fn compression_started(&mut self, request: &str) {
        self.compression = Some(json!({"request_id":request,"status":"running","phase":null}));
    }
    pub fn reconcile(&mut self, state: &api::ViewState) {
        let Some(value) = self.compression.as_mut() else {
            return;
        };
        let Some(id) = value["request_id"].as_str() else {
            return;
        };
        if let Some(request) = state.requests.iter().find(|r| r.id == id) {
            // Terminal journal status alone does not establish terminal cleanup.
            if state.active_request.as_deref() == Some(id) {
                value["status"] = json!("running");
                return;
            }
            value["status"] = json!(match request.status {
                api::RequestStatus::Queued | api::RequestStatus::Running => "running",
                api::RequestStatus::Completed => "completed",
                api::RequestStatus::Cancelled => "cancelled",
                api::RequestStatus::Failed => "failed",
                api::RequestStatus::Interrupted => "interrupted",
            });
        }
    }
    /// Update shared aggregates once; return whether this view must publish the
    /// safe diagnostic projection, even when another view already aggregated it.
    pub fn event(&mut self, event: &api::ViewEvent) -> bool {
        match &event.item {
            api::ViewItem::Start(start) | api::ViewItem::Reset(start) => {
                self.stale |= start.recovering || matches!(event.item, api::ViewItem::Reset(_));
                self.reconcile(&start.state);
                return false;
            }
            api::ViewItem::State(state) => {
                self.reconcile(state);
                return false;
            }
            api::ViewItem::Completed(completion) => {
                if let Some(value) = self.compression.as_mut()
                    && value["request_id"] == completion.request_id
                {
                    value["status"] = json!(if completion.error.is_some() {
                        "failed"
                    } else {
                        match completion.stop_reason.as_str() {
                            "cancelled" => "cancelled",
                            "error" | "deadline" => "failed",
                            _ => "completed",
                        }
                    });
                    return true;
                }
                return false;
            }
            _ => {}
        }
        let api::ViewItem::Observation(value) = &event.item else {
            return false;
        };
        if value.child_attempt.is_some() || value.observation.source.parent_agent_id.is_some() {
            return false;
        }
        use observed::Event;
        let publish = matches!(
            value.observation.event,
            Event::InputAccepted(_)
                | Event::ContextProjection(_)
                | Event::ContextSnapshot(_)
                | Event::ModelRequestStarted(_)
                | Event::CumulativeUsage(_)
                | Event::TurnCompleted(_)
                | Event::RunComplete(_)
                | Event::ModelRetryScheduled(_)
                | Event::ExecutionStarted(_)
                | Event::ExecutionFinished(_)
                | Event::HistoryCheckpoint(_)
                | Event::HistoryCheckpointMeasurement(_)
        );
        let sequence = value.observation.sequence;
        if self.sequence.is_some_and(|previous| sequence <= previous) {
            return publish;
        }
        self.sequence = Some(sequence);
        match &value.observation.event {
            Event::InputAccepted(_) => {
                self.retries.clear();
                self.omitted_retries = 0;
                self.execution = None;
                self.tokens = None;
                self.request_usage = None;
                // Prior prompt measurement is not the newly admitted request's size.
                self.stale = self.prompt.is_some();
            }
            Event::ContextProjection(v) => {
                self.prompt = Some(json!(v.prompt_usage));
                self.context_window = Some(v.context_window);
                self.stale = false;
            }
            Event::ContextSnapshot(v) => {
                self.prompt = Some(
                    json!({"used_prompt_tokens":v.used_prompt_tokens,"confirmed_prompt_tokens":v.confirmed_prompt_tokens,
                    "estimated_tail_tokens":v.estimated_tail_tokens,"provider_confirmed":v.provider_confirmed}),
                );
                self.context_window = Some(v.context_window);
                self.tokens = Some(
                    json!({"system_prompt_tokens":v.system_prompt_tokens,"tool_definitions_tokens":v.tool_definitions_tokens,
                    "conversation_history_tokens":v.conversation_history_tokens,"tool_results_tokens":v.tool_results_tokens,"attachments_tokens":v.attachments_tokens,
                    "message_count":v.message_count,"tool_result_chars":v.tool_result_chars}),
                );
                self.stale = false;
            }
            Event::ModelRequestStarted(v) => {
                self.tokens = Some(
                    json!({"token_estimate":v.token_estimate,"message_count":v.message_count,
                    "system_prompt_tokens":v.system_prompt_tokens,"tool_definitions_tokens":v.tool_definitions_tokens,
                    "conversation_history_tokens":v.conversation_history_tokens,"tool_results_tokens":v.tool_results_tokens,"attachments_tokens":v.attachments_tokens,
                    "estimated":true}),
                );
            }
            Event::CumulativeUsage(v) => self.request_usage = Some(usage(&v.request)),
            Event::TurnCompleted(v) => self.request_usage = Some(usage(&v.usage)),
            Event::RunComplete(v) => {
                self.request_usage = Some(usage(&v.usage));
                self.execution = Some(json!({"phase":"finished","summary":v.execution}));
            }
            Event::ModelRetryScheduled(v) => {
                if self.retries.len() == MAX_RETRIES {
                    self.retries.pop_front();
                    self.omitted_retries += 1;
                }
                self.retries.push_back(json!({"attempt":v.attempt,"max_attempts":v.max_attempts,"delay_ms":v.delay_ms,"retry_after_ms":v.retry_after_ms}));
            }
            Event::ExecutionStarted(v) => {
                self.execution = Some(json!({"phase":"running","snapshot":v}))
            }
            Event::ExecutionFinished(v) => {
                self.execution = Some(json!({"phase":"finished","summary":v}))
            }
            Event::HistoryCheckpoint(v) => {
                if let Some(execution) = &v.execution {
                    self.execution = Some(json!({"phase":"checkpoint","snapshot":execution}));
                }
                if v.trigger == "manual"
                    && let Some(compression) = self.compression.as_mut()
                {
                    compression["phase"] = json!(match v.phase.as_str() {
                        "running" => "running",
                        "applied" => "applied",
                        "skipped" => "skipped",
                        "failed" => "failed",
                        _ => "unknown",
                    });
                    compression["duration_ms"] = json!(v.duration_ms);
                }
            }
            Event::HistoryCheckpointMeasurement(v) => {
                self.execution = Some(json!({"phase":"checkpoint","snapshot":v.execution}));
                if v.trigger == "manual"
                    && let Some(compression) = self.compression.as_mut()
                {
                    compression["before_tokens"] = json!(v.before_request_tokens);
                    compression["after_tokens"] = json!(v.after_request_tokens);
                }
            }
            _ => return false,
        }
        true
    }
}
fn usage(value: &agent::Usage) -> Value {
    json!({"input_tokens":value.input_tokens,"output_tokens":value.output_tokens})
}

#[cfg(test)]
mod tests;
