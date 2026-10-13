//! Public presentation allowlist. Transient accumulators are view-local, never history.
use mimir_plugin_sdk::raw::{
    agent_types as agent, presentation, session_control as api, session_observation as observed,
};
use serde_json::{Value, json};
use std::collections::HashMap;

pub const MAX_TEXT: usize = 16 * 1024;
const MAX_LIVE_BLOCKS: usize = 128;
const MAX_ENTRY_ROWS: usize = 16;
const MAX_ENTRY_BYTES: usize = 4096;

fn prefix(text: &str, limit: usize) -> (&str, bool) {
    let mut end = text.len().min(limit);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], end < text.len())
}

#[derive(Default)]
struct Text {
    value: String,
    clipped: bool,
}
impl Text {
    fn append(&mut self, text: &str) {
        let (part, clipped) = prefix(text, MAX_TEXT.saturating_sub(self.value.len()));
        self.value.push_str(part);
        self.clipped |= clipped;
    }
    fn line(&mut self, text: &str) {
        if !self.value.is_empty() {
            self.append("\n");
        }
        self.append(text);
    }
}

fn row(id: &str, kind: &str, text: &str, entry: Option<&str>, request: Option<&str>) -> Value {
    let (text, clipped) = prefix(text, MAX_TEXT);
    json!({"id":id,"entry_id":entry,"request_id":request,"kind":kind,"text":text,"clipped":clipped})
}

pub fn state(state: &api::ViewState) -> Value {
    json!({
        "info": state.info,
        "configuration": state.configuration,
        "active_request": state.active_request,
        "requests": state.requests.iter().map(|request| json!({
            "id": request.id, "status": request.status, "submission_key":request.submission_key
        })).collect::<Vec<_>>(),
        "plan": state.plan.as_ref().map(|plan| json!({"id": plan.id, "status": plan.status})),
        "goal": state.goal.as_ref().map(|goal| json!({
            "id": goal.id, "phase": goal.phase, "cause": goal.cause, "work_turns": goal.work_turns
        })),
        "pending_user_request": state.user_request.is_some(),
        "user_request": state.user_request,
    })
}

// Public display_content is authoritative even if it contains only binary metadata.
// No fallback to model_output/details/output_profile when public content exists.
fn output(content: &[presentation::DisplayContent], fallback: &str) -> Text {
    let mut text = Text::default();
    if content.is_empty() {
        text.append(fallback);
        return text;
    }
    for item in content {
        match item {
            presentation::DisplayContent::Text(value) => text.line(value),
            presentation::DisplayContent::ResourceText(value) => text.line(&value.text),
            presentation::DisplayContent::ResourceLink(value) => {
                text.line(value.title.as_deref().unwrap_or(&value.name));
                text.line(&value.uri);
            }
            presentation::DisplayContent::Image(value) => text.line(&format!(
                "[Image: {}]",
                value.media_type.as_deref().unwrap_or("unknown media type")
            )),
            presentation::DisplayContent::Audio(value) => {
                text.line(&format!("[Audio: {}]", value.mime_type))
            }
            presentation::DisplayContent::ResourceBlob(value) => {
                text.line("[Binary resource]");
                text.line(&value.uri);
            }
        }
    }
    text
}

/// Preserve provider call and host invocation identities together; never retarget by name.
struct ToolIdentity<'a> {
    invocation: Option<&'a str>,
    call: &'a str,
    name: &'a str,
}
fn tool_row(
    id: &str,
    entry: Option<&str>,
    request: Option<&str>,
    identity: ToolIdentity<'_>,
    style: Option<&presentation::ToolPresentation>,
    status: &str,
    output: Text,
) -> Value {
    let (title, _) = prefix(
        style
            .map(|p| {
                if status == "running" {
                    p.running_title.as_deref().unwrap_or(&p.title)
                } else {
                    &p.title
                }
            })
            .unwrap_or(identity.name),
        256,
    );
    let group = style.and_then(|p| p.group.as_ref()).map(|g| {
        json!({
            "key":prefix(&g.key,128).0,"label":prefix(&g.label,256).0,"item":prefix(&g.item,256).0
        })
    });
    json!({"id":id,"entry_id":entry,"request_id":request,"kind":"tool","tool":{
        "invocation_id":identity.invocation,"call_id":identity.call,"request_id":request,"name":identity.name,"title":title,
        "status":status,"output":output.value,"clipped":output.clipped,
        "quiet":style.is_some_and(|p| p.quiet),"row_group":group,
        "semantic_content":style.and_then(|p| p.semantic_content),
        "display_kind":style.map(|p| p.display_kind)
    }})
}

fn public_blocks(blocks: &[agent::ContentBlock]) -> Text {
    let mut text = Text::default();
    for block in blocks {
        match block {
            agent::ContentBlock::Text(value) => text.line(&value.text),
            agent::ContentBlock::DisplayText(value) => text.line(value),
            agent::ContentBlock::Image(value) => text.line(&format!(
                "[Image: {}]",
                value.media_type.as_deref().unwrap_or("unknown media type")
            )),
            // Thinking, model context, signatures, arguments and provider metadata are private.
            _ => {}
        }
    }
    text
}
fn message_text(content: &agent::MessageContent) -> Text {
    match content {
        agent::MessageContent::Text(value) => {
            let mut text = Text::default();
            text.append(value);
            text
        }
        agent::MessageContent::Blocks(blocks) => public_blocks(blocks),
    }
}
fn text_row(id: &str, kind: &str, text: Text, entry: Option<&str>, request: Option<&str>) -> Value {
    let mut row = row(id, kind, &text.value, entry, request);
    row["clipped"] = json!(text.clipped);
    row
}
fn message(
    id: &str,
    entry: Option<&str>,
    request: Option<&str>,
    message: &agent::Message,
) -> Vec<Value> {
    match message {
        agent::Message::User(value) => vec![text_row(
            id,
            "user",
            message_text(&value.content),
            entry,
            request,
        )],
        agent::Message::Assistant(value) => {
            let agent::MessageContent::Blocks(blocks) = &value.content else {
                return vec![text_row(
                    id,
                    "assistant",
                    message_text(&value.content),
                    entry,
                    request,
                )];
            };
            let mut rows = Vec::new();
            for (index, block) in blocks.iter().enumerate() {
                let block_id = format!("{id}:{index}");
                let next = if let agent::ContentBlock::ToolCall(call) = block {
                    let invocation = call.invocation.as_ref();
                    Some(tool_row(
                        &block_id,
                        entry,
                        request,
                        ToolIdentity {
                            invocation: invocation.map(|v| v.id.as_str()),
                            call: &call.id,
                            name: &call.name,
                        },
                        invocation.map(|v| &v.start),
                        "saved",
                        Text::default(),
                    ))
                } else {
                    let text = public_blocks(std::slice::from_ref(block));
                    if text.value.is_empty() {
                        None
                    } else {
                        Some(text_row(&block_id, "assistant", text, entry, request))
                    }
                };
                if let Some(next) = next {
                    if rows.len() == MAX_ENTRY_ROWS {
                        let mut notice = row(
                            &format!("{id}:clipped"),
                            "notice",
                            "Additional public blocks omitted by the display bound.",
                            entry,
                            request,
                        );
                        notice["clipped"] = json!(true);
                        rows[MAX_ENTRY_ROWS - 1] = notice;
                        break;
                    }
                    rows.push(next);
                }
            }
            rows
        }
        agent::Message::ToolResult(value) => {
            let fallback = match &value.content {
                agent::ToolResultContent::Text(value) => {
                    let mut text = Text::default();
                    text.append(value);
                    text
                }
                agent::ToolResultContent::Blocks(blocks) => public_blocks(blocks),
            };
            let public = if value.display_content.is_empty() {
                fallback
            } else {
                output(&value.display_content, "")
            };
            vec![tool_row(
                id,
                entry,
                request,
                ToolIdentity {
                    invocation: value.invocation_id.as_deref(),
                    call: &value.tool_call_id,
                    name: &value.tool_name,
                },
                value.presentation.as_ref(),
                if value.is_error {
                    "failed"
                } else {
                    "completed"
                },
                public,
            )]
        }
        agent::Message::System(_) => Vec::new(),
    }
}

pub fn oversized(id: &str) -> Vec<Value> {
    let mut row = row(
        id,
        "notice",
        "Saved entry exceeds the bounded public read; output not loaded.",
        Some(id),
        None,
    );
    row["clipped"] = json!(true);
    vec![row]
}
/// A user-facing projection of the native receipt, not a second history entry.
/// Its durable origin is the tool-result journal entry; live rows stay provisional.
fn answer_row(origin: &str, entry: Option<&str>, answer: &api::AcceptedAnswer) -> Value {
    let mut text = Text::default();
    for response in &answer.answers {
        if response.none_of_above {
            text.line("None of the above");
        } else if !response.selected_options.is_empty() {
            text.line(&response.selected_options.join(", "));
        }
        if let Some(freeform) = &response.freeform_text {
            text.line(freeform);
        }
    }
    let mut row = text_row(
        &format!("answer:{origin}"),
        "user",
        text,
        entry,
        Some(&answer.request_id),
    );
    row["answer"] = json!(answer);
    row
}

pub fn entry(entry: &api::DisplayEntry) -> Vec<Value> {
    let id = &entry.id;
    let mut rows = match &entry.item {
        api::DisplayItem::Message(value) => message(id, Some(id), None, value),
        api::DisplayItem::BranchSummary(value) => vec![row(id, "notice", value, Some(id), None)],
        api::DisplayItem::PluginSnapshot(value) => {
            vec![row(id, "notice", &value.fallback, Some(id), None)]
        }
        api::DisplayItem::PlanLifecycle(value) => vec![row(
            id,
            "notice",
            &format!(
                "Plan {}: {}",
                value.name,
                serde_json::to_value(value.status)
                    .unwrap()
                    .as_str()
                    .unwrap()
            ),
            Some(id),
            None,
        )],
        // Compaction's messages are model context, not public output.
        api::DisplayItem::Compaction(_) => vec![row(
            id,
            "notice",
            "Conversation context compacted.",
            Some(id),
            None,
        )],
        api::DisplayItem::SubagentCompletions(values) => values
            .iter()
            .take(MAX_ENTRY_ROWS)
            .enumerate()
            .map(|(index, value)| {
                let mut row = row(
                    &format!("{id}:{index}"),
                    "notice",
                    &value.result_preview,
                    Some(id),
                    None,
                );
                row["clipped"] = json!(
                    value.result_truncated
                        || values.len() > MAX_ENTRY_ROWS
                        || row["clipped"] == true
                );
                row
            })
            .collect(),
    };
    if let Some(answer) = &entry.answer {
        rows.push(answer_row(id, Some(id), answer));
    }
    // Bound each entry's JSON representation, including worst-case escaped text.
    // Paging still advances over every native entry; omitted output is explicit.
    // Answer metadata is lossless within Studio's bounded three-answer controls.
    let entry_bound = if entry.answer.is_some() {
        384 * 1024
    } else {
        MAX_ENTRY_BYTES
    };
    if serde_json::to_vec(&rows).unwrap().len() > entry_bound {
        for row in &mut rows {
            for (field, container) in [("text", false), ("output", true)] {
                if container && row.get("tool").is_none() {
                    continue;
                }
                let target = if container {
                    &mut row["tool"]
                } else {
                    &mut *row
                };
                if let Some(value) = target.get(field).and_then(Value::as_str) {
                    let (value, clipped) = prefix(value, 512);
                    let value = value.to_string();
                    target[field] = json!(value);
                    if clipped {
                        target["clipped"] = json!(true);
                    }
                }
            }
        }
        if serde_json::to_vec(&rows).unwrap().len() > entry_bound {
            return oversized(id);
        }
    }
    rows
}

#[derive(Default)]
pub struct Projection {
    // Ephemeral identity captured by this native view, not another request store.
    answer_target: Option<(String, String, String)>,
    blocks: HashMap<String, Text>,
    // Only running tool presentation: native identity and final output remain authoritative.
    tools: HashMap<String, (Value, String)>,
}
impl Projection {
    pub fn matches_answer(&self, conversation: &str, request: &str, question: &str) -> bool {
        self.answer_target
            .as_ref()
            .is_some_and(|(c, r, q)| c == conversation && r == request && q == question)
    }
    fn capture_answer(&mut self, state: &api::ViewState) {
        self.answer_target = state
            .active_request
            .as_ref()
            .zip(state.user_request.as_ref())
            .map(|(request, question)| {
                (state.info.id.clone(), request.clone(), question.id.clone())
            });
    }
    pub fn event(&mut self, event: &api::ViewEvent) -> Option<Value> {
        match &event.item {
            api::ViewItem::Start(start) | api::ViewItem::Reset(start) => {
                self.capture_answer(&start.state);
                self.blocks.clear();
                self.tools.clear();
                Some(
                    json!({"type":if matches!(event.item,api::ViewItem::Start(_)) {"start"} else {"reset"},"state":state(&start.state),"recovering":start.recovering,"root":start.root}),
                )
            }
            api::ViewItem::Checkpoint(checkpoint) => {
                if !matches!(checkpoint.cut.journal, api::JournalRef::Root) {
                    return None;
                }
                self.blocks.clear();
                self.tools.retain(|_, (row, _)| {
                    row["tool"]["invocation_id"]
                        .as_str()
                        .is_some_and(|id| checkpoint.live_invocations.iter().any(|live| live == id))
                });
                Some(
                    json!({"type":"checkpoint","cut":checkpoint.cut,"live_invocations":checkpoint.live_invocations}),
                )
            }
            api::ViewItem::State(value) => {
                self.capture_answer(value);
                Some(json!({"type":"state","state":state(value)}))
            }
            api::ViewItem::Completed(value) => {
                if self
                    .answer_target
                    .as_ref()
                    .is_some_and(|(_, request, _)| request == &value.request_id)
                {
                    self.answer_target = None;
                }
                let failed = value.error.is_some()
                    || matches!(
                        value.stop_reason.as_str(),
                        "error" | "deadline" | "content_filter"
                    );
                Some(
                    json!({"type":"completed","request_id":value.request_id,"stop_reason":value.stop_reason,"failed":failed,
                    "error":if failed {Some("Mimir request or terminal cleanup failed. Check host runtime diagnostics; work may not have stopped cleanly.")} else {None}}),
                )
            }
            api::ViewItem::Observation(value) => self.observation(event.position, value),
            // Child controls/payloads and transient command displays are later slices.
            _ => None,
        }
    }
    fn observation(&mut self, position: u64, value: &api::ViewObservation) -> Option<Value> {
        let source = &value.observation.source;
        if source.parent_agent_id.is_some() || value.child_attempt.is_some() {
            return None;
        }
        let request = value.request_id.as_deref();
        let id = format!("live:{position}");
        let rows = match &value.observation.event {
            observed::Event::InputAccepted(value) => {
                vec![row(&id, "user", &value.text, None, request)]
            }
            observed::Event::TextDelta(value) => {
                let id = format!(
                    "assistant:{}:{}:{}:{}",
                    source.run_id,
                    source.turn.unwrap_or(0),
                    source.model_attempt.unwrap_or(0),
                    value.index
                );
                if !self.blocks.contains_key(&id) && self.blocks.len() >= MAX_LIVE_BLOCKS {
                    let mut notice = row(
                        "live:clipped",
                        "notice",
                        "Live text limit reached; saved output follows at the next checkpoint.",
                        None,
                        request,
                    );
                    notice["clipped"] = json!(true);
                    vec![notice]
                } else {
                    let text = self.blocks.entry(id.clone()).or_default();
                    text.append(&value.value);
                    vec![row_with_clipping(&id, text, None, request)]
                }
            }
            observed::Event::ToolStarted(value) => {
                let public = tool_row(
                    &format!("tool:{}", value.invocation_id),
                    None,
                    request,
                    ToolIdentity {
                        invocation: Some(&value.invocation_id),
                        call: &value.id,
                        name: &value.name,
                    },
                    Some(&value.presentation),
                    "running",
                    Text::default(),
                );
                if self.tools.len() < MAX_LIVE_BLOCKS {
                    self.tools.insert(
                        tool_key(source, &value.id),
                        (
                            public.clone(),
                            prefix(&value.presentation.title, 256).0.to_owned(),
                        ),
                    );
                    vec![public]
                } else {
                    let mut notice = row(
                        "live:tool-style-limit",
                        "notice",
                        "Live tool styling limit reached; final public results remain available.",
                        None,
                        request,
                    );
                    notice["clipped"] = json!(true);
                    vec![public, notice]
                }
            }
            observed::Event::ToolFinished(value) => {
                self.tools.remove(&tool_key(source, &value.id));
                vec![tool_row(
                    &format!("tool:{}", value.invocation_id),
                    None,
                    request,
                    ToolIdentity {
                        invocation: Some(&value.invocation_id),
                        call: &value.id,
                        name: &value.name,
                    },
                    Some(&value.presentation),
                    if value.is_error {
                        "failed"
                    } else {
                        "completed"
                    },
                    output(&value.display_content, &value.output),
                )]
            }
            observed::Event::ToolStyled(value) => {
                let (row, base_title) = self.tools.get_mut(&tool_key(source, &value.id))?;
                row["tool"]["title"] =
                    json!(prefix(value.style.title.as_deref().unwrap_or(base_title), 256).0);
                row["tool"]["quiet"] = json!(value.style.quiet);
                row["tool"]["row_group"] = json!(value.style.group.as_ref().map(|group|json!({"key":prefix(&group.key,128).0,"label":prefix(&group.label,256).0,"item":prefix(&group.item,256).0})));
                vec![row.clone()]
            }
            observed::Event::RunError(_) => vec![row(
                &id,
                "notice",
                "Mimir reported a runtime interruption. Awaiting terminal cleanup.",
                None,
                request,
            )],
            // Tool output deltas have no display_content authority; wait for ToolFinished.
            // Thinking, context projections, provider data and error diagnostics never leak.
            _ => return None,
        };
        let mut rows = rows;
        if let Some(answer) = &value.answer {
            rows.push(answer_row(&id, None, answer));
        }
        Some(json!({"type":"activity","rows":rows}))
    }
}
fn tool_key(source: &observed::Source, call: &str) -> String {
    format!(
        "{}:{}:{}:{call}",
        source.run_id,
        source.turn.unwrap_or(0),
        source.model_attempt.unwrap_or(0)
    )
}
fn row_with_clipping(id: &str, text: &Text, entry: Option<&str>, request: Option<&str>) -> Value {
    let mut row = row(id, "assistant", &text.value, entry, request);
    row["clipped"] = json!(text.clipped);
    row
}

#[cfg(test)]
mod tests;
