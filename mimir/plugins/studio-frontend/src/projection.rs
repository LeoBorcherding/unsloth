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

mod output_profile;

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

const MAX_PLAN_TEXT: usize = 64 * 1024;
fn revision(status: api::PlanStatus, fingerprint: &str) -> String {
    format!(
        "{}:{fingerprint}",
        serde_json::to_value(status).unwrap().as_str().unwrap()
    )
}
fn plan(value: &api::PlanArtifact) -> Value {
    let (markdown, clipped) = prefix(&value.markdown, MAX_PLAN_TEXT);
    json!({"id":value.id,"name":value.name,"path":value.path,"markdown":markdown,
        "status":value.status,"revision":revision(value.status,&value.fingerprint),
        "sections":if clipped {Vec::new()} else {value.sections.clone()},
        "stages":if clipped {Vec::new()} else {value.stages.clone()}, "clipped":clipped,
        "action_disabled_reason":if clipped {Some("plan_content_clipped")} else {value.action_disabled_reason.as_deref()}})
}
fn plan_row(id: &str, value: &api::PlanLifecycle) -> Value {
    let (markdown, clipped) = prefix(value.markdown.as_deref().unwrap_or(""), MAX_PLAN_TEXT);
    let unavailable = value.markdown.is_none();
    let mut row = row(
        id,
        "plan",
        if unavailable {
            "Saved plan content unavailable."
        } else {
            ""
        },
        Some(id),
        None,
    );
    row["clipped"] = json!(clipped);
    row["plan"] = json!({"id":value.plan_id,"name":value.name,"path":"","markdown":markdown,
        "status":value.status,"revision":revision(value.status,&value.fingerprint),"clipped":clipped,"content_unavailable":unavailable});
    row
}

// JSON escaping can expand each byte sixfold. This aggregate text budget plus
// bounded checklist cardinality leaves room for native state and view envelopes.
const MAX_GOAL_TEXT: usize = 64 * 1024;
const MAX_GOAL_REQUIREMENTS: usize = 128;

fn goal_text(value: &mut Value, remaining: &mut usize, clipped: &mut bool) {
    if let Some(text) = value.as_str() {
        let (shown, omitted) = prefix(text, MAX_TEXT.min(*remaining));
        *remaining -= shown.len();
        *clipped |= omitted;
        if omitted {
            *value = Value::String(shown.to_string());
        }
    }
}

fn goal(goal: &api::GoalInfo) -> Value {
    let mut value = serde_json::to_value(goal).expect("native goal serializes");
    let mut remaining = MAX_GOAL_TEXT;
    let mut clipped = false;
    for field in ["objective", "reason", "review_gap"] {
        goal_text(&mut value[field], &mut remaining, &mut clipped);
    }
    if let Some(completion) = value["completion"].as_object_mut() {
        let checklist = completion["checklist"]
            .as_array_mut()
            .expect("native checklist");
        let omitted = checklist.len().saturating_sub(MAX_GOAL_REQUIREMENTS);
        checklist.truncate(MAX_GOAL_REQUIREMENTS);
        clipped |= omitted > 0;
        for entry in checklist {
            for field in ["requirement", "evidence"] {
                goal_text(&mut entry[field], &mut remaining, &mut clipped);
            }
        }
        goal_text(&mut completion["limitations"], &mut remaining, &mut clipped);
        if omitted > 0 {
            completion.insert("omitted_checklist_entries".into(), json!(omitted));
        }
    }
    if clipped {
        value["display_clipped"] = json!(true);
    }
    value
}

pub fn state(state: &api::ViewState) -> Value {
    json!({
        "info": state.info,
        "configuration": state.configuration,
        "selection_unavailable": state.selection_unavailable,
        "running_configuration": state.running_configuration,
        "execution_preparation": state.execution_preparation.as_ref().map(|preparation| json!({
            "request_id": preparation.request_id,
            "configuration": preparation.configuration,
            "phase": match preparation.phase {
                api::ExecutionPreparationPhase::Loading => "loading",
                api::ExecutionPreparationPhase::Busy => "busy",
                api::ExecutionPreparationPhase::Failed => "failed",
                api::ExecutionPreparationPhase::CleanupPending => "cleanup_pending",
            },
            "error_code": preparation.error_code,
            "message": preparation.message,
            "retryable": preparation.retryable,
        })),
        "active_request": state.active_request,
        "requests": state.requests.iter().map(|request| json!({
            "id": request.id, "status": request.status, "submission_key":request.submission_key
        })).collect::<Vec<_>>(),
        "plan": state.plan.as_ref().map(plan),
        "action_disabled_reason": if state.active_request.is_some() || state.requests.iter().any(|request| matches!(request.status,api::RequestStatus::Queued)) {Some("busy")} else {None},

        "goal": state.goal.as_ref().map(goal),
        "goal_controls": state.goal_controls,
        "pending_user_request": state.user_request.is_some(),
        "user_request": state.user_request,
    })
}

/// Existing native skill catalog, without private descriptions, paths or bodies.
pub fn skills(effective: Vec<api::SkillDescription>) -> (Vec<Value>, usize) {
    let omitted = effective.len().saturating_sub(128);
    let summaries = effective
        .into_iter()
        .take(128)
        .map(|skill| {
            json!({"name":prefix(&skill.name, 512).0,"bundled":skill.bundled,
            "source":if skill.path.is_some() { "native" } else { "plugin" }})
        })
        .collect();
    (summaries, omitted)
}

/// Bound public child details without ever truncating an identity or inventing a cut.
fn run(value: &presentation::SubagentRunPresentation, historical: bool) -> Value {
    let mut result = json!(value);
    let mut clipped = false;
    for field in ["agent", "description", "model", "phase"] {
        if let Some(text) = result[field].as_str() {
            let (text, cut) = prefix(text, 512);
            let text = text.to_owned();
            result[field] = json!(text);
            clipped |= cut;
        }
    }
    result["clipped"] = json!(clipped);
    result["historical"] = json!(historical);
    result
}

pub fn child(value: &api::ViewChild) -> Value {
    match value {
        api::ViewChild::Child(info) => {
            let presentation = run(&info.presentation, false);
            let (profile, pc) = prefix(&info.profile, 512);
            let (description, dc) = prefix(&info.description, 512);
            let model = info.model.as_deref().map(|model| prefix(model, 512));
            json!({"handle":info.handle,"attempt":info.attempt,"status":info.status,
                "completion_pending":info.completion_pending,"cut":info.cut,
                "profile":profile,"description":description,"model":model.map(|m|m.0),
                "background":info.background,"clipped":pc || dc || model.is_some_and(|m|m.1) || presentation["clipped"] == true,
                "presentation":presentation})
        }
        api::ViewChild::Oversized(header) => json!({
            "handle":header.handle,"attempt":header.attempt,"status":header.status,
            "completion_pending":header.completion_pending,"cut":header.cut,"oversized":true
        }),
    }
}

pub fn child_detail(
    children: &[api::ChildInfo],
    outcome: Option<&api::ChildOutcome>,
    handle: &str,
    attempt: u32,
) -> Value {
    let info = children
        .iter()
        .find(|info| info.handle == handle && info.attempt == attempt)
        .map(|info| child(&api::ViewChild::Child(info.clone())));
    let outcome = outcome
        .filter(|o| o.handle == handle && o.attempt == attempt)
        .map(|o| {
            let result = o.result.as_deref().map(|text| prefix(text, MAX_TEXT));
            let error = o.error.as_deref().map(|text| prefix(text, MAX_TEXT));
            json!({"handle":o.handle,"attempt":o.attempt,"status":o.status,
            "result":result.map(|p|p.0),"error":error.map(|p|p.0),
            "result_clipped":result.is_some_and(|p|p.1),"error_clipped":error.is_some_and(|p|p.1)})
        });
    json!({"child":info,"outcome":outcome})
}

// Public display_content is authoritative even if it contains only binary metadata.
// No fallback to model_output/details when public content exists.
// Typed output profiles are a separate immutable inspection record, not public text.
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
        "historical":entry.is_some(),"output_profile":null,
        "quiet":style.is_some_and(|p| p.quiet),"row_group":group,
        "semantic_content":style.and_then(|p| p.semantic_content),
        "display_kind":style.map(|p| p.display_kind),
        "subagent":style.and_then(|p| p.subagent.as_ref()).map(|value| run(value, entry.is_some()))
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
        agent::Message::User(value) => {
            let mut row = text_row(id, "user", message_text(&value.content), entry, request);
            // Count actual public native image blocks, never guessed labels or
            // request-local previews. The SDK does not expose typed skill
            // selections here; private user details/model context stay private.
            let image_count = match &value.content {
                agent::MessageContent::Text(_) => 0,
                agent::MessageContent::Blocks(blocks) => blocks
                    .iter()
                    .filter(|block| matches!(block, agent::ContentBlock::Image(_)))
                    .count(),
            };
            row["image_count"] = json!(image_count);
            vec![row]
        }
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
                } else if let agent::ContentBlock::Thinking(value) = block {
                    if matches!(
                        value.kind,
                        agent::ThinkingKind::Summary | agent::ThinkingKind::Full
                    ) && !value.thinking.is_empty()
                    {
                        let mut text = Text::default();
                        text.append(&value.thinking);
                        Some(text_row(&block_id, "reasoning", text, entry, request))
                    } else {
                        None
                    }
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
            let mut row = tool_row(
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
            );
            output_profile::finish(&mut row, value.output_profile.as_ref());
            vec![row]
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
        api::DisplayItem::PlanLifecycle(value) => return vec![plan_row(id, value)],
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
                // A completion row is a compact link, not the child's result in
                // the root transcript. Older native data without an attempt cannot
                // safely name an inspector target.
                if let Some(attempt) = value.run.attempt {
                    json!({"id":format!("{id}:{index}"),"entry_id":id,"request_id":null,"kind":"child",
                        "child":{"handle":value.run.agent_id,"attempt":attempt,"status":value.run.status,
                            "completion_pending":false,"cut":null,"historical":true,
                            "presentation":run(&value.run, true)}})
                } else {
                    row(&format!("{id}:{index}"), "notice", "Delegated work completed (attempt identity unavailable).", Some(id), None)
                }
            })
            .collect(),
    };
    if let Some(answer) = &entry.answer {
        rows.push(answer_row(id, Some(id), answer));
    }
    // Completed results already use the shared live/history budget. Append their
    // accepted answer receipt before bypassing any history-only fallback that
    // would discard the exact tool identities, output profile or receipt.
    if matches!(
        &entry.item,
        api::DisplayItem::Message(agent::Message::ToolResult(_))
    ) {
        return rows;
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
            if let Some(child) = row.get_mut("child").and_then(Value::as_object_mut) {
                // Keep historical inspector targets even when a completion batch's
                // descriptive presentation would exceed this page's display bound.
                child.remove("presentation");
                child.insert("clipped".into(), json!(true));
            }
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
    tools: HashMap<String, (Value, String, String)>,
    // Native checkpoints name the child journal; ordered child items supply
    // its exact attempt. This is view-local routing, not lifecycle ownership.
    children: HashMap<String, u32>,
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
                self.children.clear();
                let children = start
                    .children
                    .iter()
                    .map(|value| self.capture_child(value))
                    .collect::<Vec<_>>();
                Some(
                    json!({"type":if matches!(event.item,api::ViewItem::Start(_)) {"start"} else {"reset"},"state":state(&start.state),"recovering":start.recovering,"root":start.root,"children":children}),
                )
            }
            api::ViewItem::Checkpoint(checkpoint) => {
                let (scope, identity) = match &checkpoint.cut.journal {
                    api::JournalRef::Root => ("root".to_owned(), None),
                    api::JournalRef::Child(handle) => {
                        let attempt = *self.children.get(handle)?;
                        (
                            format!("child:{handle}:{attempt}"),
                            Some(json!({"handle":handle,"attempt":attempt})),
                        )
                    }
                };
                self.blocks
                    .retain(|id, _| !id.starts_with(&format!("{scope}:")));
                self.tools.retain(|_, (row, _, journal)| {
                    journal != &scope
                        || row["tool"]["invocation_id"].as_str().is_some_and(|id| {
                            checkpoint.live_invocations.iter().any(|live| live == id)
                        })
                });
                let mut event = json!({"type":"checkpoint","cut":checkpoint.cut,"live_invocations":checkpoint.live_invocations});
                if let Some(identity) = identity {
                    event["child"] = identity;
                }
                Some(event)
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
            api::ViewItem::Child(value) => {
                Some(json!({"type":"child","child":self.capture_child(value)}))
            }
            // Transient command displays are not part of this slice.
            _ => None,
        }
    }
    fn capture_child(&mut self, value: &api::ViewChild) -> Value {
        let public = child(value);
        let (handle, attempt) = match value {
            api::ViewChild::Child(info) => (&info.handle, info.attempt),
            api::ViewChild::Oversized(header) => (&header.handle, header.attempt),
        };
        if let Some(previous) = self.children.insert(handle.clone(), attempt)
            && previous != attempt
        {
            let scope = format!("child:{handle}:{previous}");
            self.blocks
                .retain(|id, _| !id.starts_with(&format!("{scope}:")));
            self.tools.retain(|_, (_, _, journal)| journal != &scope);
        }
        public
    }
    fn observation(&mut self, position: u64, value: &api::ViewObservation) -> Option<Value> {
        let source = &value.observation.source;
        let identity = match (source.parent_agent_id.as_ref(), value.child_attempt) {
            (Some(_), Some(attempt)) => Some(json!({"handle":source.agent_id,"attempt":attempt})),
            (None, None) => None,
            // Never route an incompletely identified child's activity to root.
            _ => return None,
        };
        let scope = value.child_attempt.map_or_else(
            || "root".to_owned(),
            |attempt| format!("child:{}:{attempt}", source.agent_id),
        );
        let public_prefix = if identity.is_some() {
            format!("{scope}:")
        } else {
            String::new()
        };
        let request = value.request_id.as_deref();
        let id = format!("{public_prefix}live:{position}");
        let rows = match &value.observation.event {
            observed::Event::InputAccepted(value) => {
                vec![row(&id, "user", &value.text, None, request)]
            }
            observed::Event::TextDelta(_) | observed::Event::ThinkingDelta(_) => {
                let (index, delta, kind) = match &value.observation.event {
                    observed::Event::TextDelta(value) => {
                        (value.index, value.value.as_str(), "assistant")
                    }
                    observed::Event::ThinkingDelta(value)
                        if matches!(
                            value.kind,
                            agent::ThinkingKind::Summary | agent::ThinkingKind::Full
                        ) =>
                    {
                        (value.index, value.value.as_str(), "reasoning")
                    }
                    _ => return None,
                };
                let id = format!(
                    "{public_prefix}{kind}:{}:{}:{}:{index}",
                    source.run_id,
                    source.turn.unwrap_or(0),
                    source.model_attempt.unwrap_or(0),
                );
                let key = format!("{scope}:{id}");
                if !self.blocks.contains_key(&key) && self.blocks.len() >= MAX_LIVE_BLOCKS {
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
                    let text = self.blocks.entry(key).or_default();
                    text.append(delta);
                    vec![row_with_clipping(&id, kind, text, None, request)]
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
                            scope.clone(),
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
                let mut row = tool_row(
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
                );
                output_profile::finish(&mut row, Some(&value.output_profile));
                vec![row]
            }
            observed::Event::ToolStyled(value) => {
                let (row, base_title, _) = self.tools.get_mut(&tool_key(source, &value.id))?;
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
            // Hidden thinking, context, provider data and error diagnostics never leak.
            _ => return None,
        };
        let mut rows = rows;
        if let Some(answer) = &value.answer {
            rows.push(answer_row(&id, None, answer));
        }
        let mut event = json!({"type":"activity","rows":rows});
        if let Some(identity) = identity {
            event["child"] = identity;
        }
        Some(event)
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
fn row_with_clipping(
    id: &str,
    kind: &str,
    text: &Text,
    entry: Option<&str>,
    request: Option<&str>,
) -> Value {
    let mut row = row(id, kind, &text.value, entry, request);
    row["clipped"] = json!(text.clipped);
    row
}

#[cfg(test)]
mod children_tests;
#[cfg(test)]
mod output_profile_tests;
#[cfg(test)]
mod tests;
