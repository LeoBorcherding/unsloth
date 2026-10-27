//! Bounded transport and command DTOs. No public SDK model context is accepted.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, Write};

pub const MAX_FRAME: usize = 32 * 1024 * 1024;
pub const MAX_ID: usize = 128;
pub const MAX_PATH: usize = 16 * 1024;
pub const MAX_SESSIONS: usize = 32;
pub const MAX_VIEWS: usize = 64;
pub type RequestId = u64;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub id: RequestId,
    pub method: String,
    #[serde(default = "empty_params")]
    pub params: Value,
}

fn empty_params() -> Value {
    json!({})
}

#[derive(Clone, Debug, Serialize)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlap: Option<crate::admission::Overlap>,
}

impl Error {
    pub fn invalid() -> Self {
        Self {
            code: "invalid",
            message: "Invalid request.".into(),
            overlap: None,
        }
    }
    pub fn limit() -> Self {
        Self {
            code: "limit",
            message: "Frontend resource or response limit exceeded.".into(),
            overlap: None,
        }
    }
    pub fn not_found() -> Self {
        Self {
            code: "not_found",
            message: "Conversation or view is not open.".into(),
            overlap: None,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigurationChange {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub reasoning: Option<String>,
    pub mode: Option<Mode>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Build,
    Plan,
}

pub enum Command {
    Ping,
    PrepareRestart,
    Shutdown,
    MaintenanceStatus,
    Catalog(String),
    Models(String),
    RefreshModels(String),
    Create {
        cwd: String,
        configuration: ConfigurationChange,
    },
    List {
        cwd: Option<String>,
        cursor: Option<String>,
    },
    Open(String),
    State(String),
    SetMode {
        conversation_id: String,
        mode: Mode,
    },
    DecidePlan {
        conversation_id: String,
        plan_id: String,
        plan_fingerprint: String,
        plan_status: mimir_plugin_sdk::raw::session_control::PlanStatus,
        decision: mimir_plugin_sdk::raw::session_control::PlanDecision,
    },
    Commands(String),
    Invoke {
        conversation_id: String,
        operation_id: String,
        name: String,
        tail: String,
    },
    Receipt {
        conversation_id: String,
        operation_id: String,
    },
    Diagnostics {
        conversation_id: String,
        kind: DiagnosticKind,
    },
    Configure {
        conversation_id: String,
        configuration: ConfigurationChange,
    },
    InspectExtensions {
        conversation_id: String,
        operation_id: Option<String>,
    },
    ReloadPlugins {
        conversation_id: String,
        operation_id: String,
    },
    Overlap(String),
    Skills(String),
    Files {
        conversation_id: String,
        query: String,
        max_results: u32,
    },
    Subagents(String),
    View(String),
    CloseView(String),
    Close(String),
    McpInventory(String),
    McpRun {
        conversation_id: String,
        operation_id: String,
        name: Option<String>,
        reconnect: bool,
    },
    McpInspectOperation {
        conversation_id: String,
        operation_id: String,
    },
    McpEdit {
        conversation_id: String,
        source: String,
        name: String,
    },
    McpSave {
        conversation_id: String,
        edit_id: String,
        revision: String,
        json: String,
    },
    McpRelease {
        conversation_id: String,
        edit_id: String,
    },
    #[cfg(feature = "retirement-fixtures")]
    RetentionFixture {
        advance_ns: u64,
    },
    Prompt {
        conversation_id: String,
        submission_key: String,
        input: mimir_plugin_sdk::raw::input::Input,
        overlap_confirmed: bool,
    },
    Cancel {
        conversation_id: String,
        request_id: String,
    },
    ChangeGoal {
        conversation_id: String,
        revision: String,
        change: mimir_plugin_sdk::raw::session_control::GoalChange,
    },
    Answer {
        conversation_id: String,
        subscription: String,
        request_id: String,
        user_request_id: String,
        answers: Vec<mimir_plugin_sdk::raw::session_control::Answer>,
    },
    ReadEntries {
        conversation_id: String,
        selection: mimir_plugin_sdk::raw::session_control::EntrySelection,
    },
    OpenPublicEntry {
        conversation_id: String,
        transfer_id: String,
        cut: mimir_plugin_sdk::raw::session_control::JournalCut,
        entry_id: String,
    },
    ReadPublicEntry {
        conversation_id: String,
        transfer_id: String,
        max_bytes: u32,
    },
    ClosePublicEntry {
        conversation_id: String,
        transfer_id: String,
    },
    ChildDetail {
        conversation_id: String,
        handle: String,
        attempt: u32,
    },
}

// A command may contain raw configuration secrets. Never derive field Debug.
impl std::fmt::Debug for Command {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Command(<redacted>)")
    }
}
impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("id", &self.id)
            .field("method", &self.method)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Folder {
    cwd: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    cwd: String,
    #[serde(default)]
    configuration: ConfigurationChange,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct List {
    cwd: Option<String>,
    cursor: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Conversation {
    conversation_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SetMode {
    conversation_id: String,
    mode: Mode,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecidePlan {
    conversation_id: String,
    plan_id: String,
    revision: String,
    decision: mimir_plugin_sdk::raw::session_control::PlanDecision,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Configure {
    conversation_id: String,
    configuration: ConfigurationChange,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Subscription {
    subscription: String,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticKind {
    Context,
    Tokens,
    Retry,
    Execution,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Diagnostics {
    conversation_id: String,
    kind: DiagnosticKind,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeCommand {
    conversation_id: String,
    operation_id: String,
    name: String,
    #[serde(default)]
    tail: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommandReceipt {
    conversation_id: String,
    operation_id: String,
}
#[cfg(feature = "retirement-fixtures")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RetentionFixture {
    advance_ns: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpReconnect {
    conversation_id: String,
    operation_id: String,
    name: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpEdit {
    conversation_id: String,
    source: String,
    name: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpSave {
    conversation_id: String,
    edit_id: String,
    revision: String,
    json: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct McpRelease {
    conversation_id: String,
    edit_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Files {
    conversation_id: String,
    #[serde(default)]
    query: String,
    #[serde(default = "file_limit")]
    max_results: u32,
}
fn file_limit() -> u32 {
    40
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    conversation_id: String,
    submission_key: String,
    text: String,
    #[serde(default)]
    overlap_confirmed: bool,
    #[serde(default)]
    skill_mentions: Vec<crate::inputs::SkillMention>,
    #[serde(default)]
    subagent_mentions: Vec<crate::inputs::SubagentMention>,
    #[serde(default)]
    file_mentions: Vec<crate::inputs::FileMention>,
    #[serde(default)]
    images: Vec<crate::inputs::Image>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cancel {
    conversation_id: String,
    request_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChangeGoal {
    conversation_id: String,
    revision: String,
    action: mimir_plugin_sdk::raw::session_control::GoalAction,
    objective: Option<String>,
    duration_seconds: Option<u64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    conversation_id: String,
    subscription: String,
    request_id: String,
    user_request_id: String,
    answers: Vec<QuestionAnswer>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QuestionAnswer {
    question_id: String,
    selected_options: Vec<String>,
    freeform_text: Option<String>,
    #[serde(default)]
    none_of_above: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cut {
    journal: mimir_plugin_sdk::raw::session_control::JournalRef,
    leaf: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChildDetail {
    conversation_id: String,
    handle: String,
    attempt: u32,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadEntries {
    conversation_id: String,
    cut: Cut,
    anchor: Option<mimir_plugin_sdk::raw::session_control::EntryAnchor>,
    max_entries: Option<u32>,
    max_bytes: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenPublicEntry {
    conversation_id: String,
    transfer_id: String,
    cut: Cut,
    entry_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadPublicEntry {
    conversation_id: String,
    transfer_id: String,
    max_bytes: Option<u32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClosePublicEntry {
    conversation_id: String,
    transfer_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InspectExtensions {
    conversation_id: String,
    operation_id: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReloadPlugins {
    conversation_id: String,
    operation_id: String,
}

fn operation_id(value: &str) -> Result<(), Error> {
    if value.len() != 36
        || !value.bytes().enumerate().all(|(index, byte)| {
            if [8, 13, 18, 23].contains(&index) {
                byte == b'-'
            } else {
                byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
            }
        })
    {
        return Err(Error::invalid());
    }
    Ok(())
}

fn bounded(value: &str, max: usize) -> Result<(), Error> {
    if value.is_empty() || value.len() > max || value.contains('\0') {
        Err(Error::invalid())
    } else {
        Ok(())
    }
}

fn decode<T: serde::de::DeserializeOwned>(value: Value) -> Result<T, Error> {
    serde_json::from_value(value).map_err(|_| Error::invalid())
}

impl Request {
    pub fn command(self) -> Result<(RequestId, Command), (RequestId, Error)> {
        let id = self.id;
        let parsed = (|| {
            if self.id > 9_007_199_254_740_991 {
                return Err(Error::invalid());
            }
            let command = match self.method.as_str() {
                "ping" => {
                    decode::<Empty>(self.params)?;
                    Command::Ping
                }
                "maintenance_status" => {
                    decode::<Empty>(self.params)?;
                    Command::MaintenanceStatus
                }
                "prepare_restart" | "shutdown" => {
                    decode::<Empty>(self.params)?;
                    if self.method == "prepare_restart" {
                        Command::PrepareRestart
                    } else {
                        Command::Shutdown
                    }
                }
                #[cfg(feature = "retirement-fixtures")]
                "retention_fixture" => {
                    let params: RetentionFixture = decode(self.params)?;
                    if params.advance_ns > 9_007_199_254_740_991 {
                        return Err(Error::invalid());
                    }
                    Command::RetentionFixture {
                        advance_ns: params.advance_ns,
                    }
                }
                "catalog" => {
                    let params: Folder = decode(self.params)?;
                    bounded(&params.cwd, MAX_PATH)?;
                    Command::Catalog(params.cwd)
                }
                "create" => {
                    let params: Create = decode(self.params)?;
                    bounded(&params.cwd, MAX_PATH)?;
                    for field in [
                        &params.configuration.provider,
                        &params.configuration.model,
                        &params.configuration.reasoning,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        bounded(field, 1024)?;
                    }
                    Command::Create {
                        cwd: params.cwd,
                        configuration: params.configuration,
                    }
                }
                "list" => {
                    let params: List = decode(self.params)?;
                    if let Some(cwd) = &params.cwd {
                        bounded(cwd, MAX_PATH)?;
                    }
                    if let Some(cursor) = &params.cursor {
                        bounded(cursor, MAX_PATH)?;
                    }
                    Command::List {
                        cwd: params.cwd,
                        cursor: params.cursor,
                    }
                }
                "mcp_apply" | "mcp_inspect_operation" => {
                    let p: ReloadPlugins = decode(self.params)?;
                    bounded(&p.conversation_id, MAX_ID)?;
                    operation_id(&p.operation_id)?;
                    if self.method == "mcp_apply" {
                        Command::McpRun {
                            conversation_id: p.conversation_id,
                            operation_id: p.operation_id,
                            name: None,
                            reconnect: false,
                        }
                    } else {
                        Command::McpInspectOperation {
                            conversation_id: p.conversation_id,
                            operation_id: p.operation_id,
                        }
                    }
                }
                "mcp_reconnect" => {
                    let p: McpReconnect = decode(self.params)?;
                    bounded(&p.conversation_id, MAX_ID)?;
                    operation_id(&p.operation_id)?;
                    if let Some(name) = &p.name {
                        bounded(name, MAX_ID)?;
                    }
                    Command::McpRun {
                        conversation_id: p.conversation_id,
                        operation_id: p.operation_id,
                        name: p.name,
                        reconnect: true,
                    }
                }
                "mcp_release_edit" => {
                    let p: McpRelease = decode(self.params)?;
                    bounded(&p.conversation_id, MAX_ID)?;
                    bounded(&p.edit_id, MAX_ID)?;
                    Command::McpRelease {
                        conversation_id: p.conversation_id,
                        edit_id: p.edit_id,
                    }
                }
                "mcp_edit" => {
                    let p: McpEdit = decode(self.params)?;
                    bounded(&p.conversation_id, MAX_ID)?;
                    bounded(&p.source, MAX_ID)?;
                    bounded(&p.name, MAX_ID)?;
                    Command::McpEdit {
                        conversation_id: p.conversation_id,
                        source: p.source,
                        name: p.name,
                    }
                }
                "mcp_save" => {
                    let p: McpSave = decode(self.params)?;
                    bounded(&p.conversation_id, MAX_ID)?;
                    bounded(&p.edit_id, MAX_ID)?;
                    bounded(&p.revision, MAX_ID)?;
                    bounded(&p.json, 512 * 1024)?;
                    Command::McpSave {
                        conversation_id: p.conversation_id,
                        edit_id: p.edit_id,
                        revision: p.revision,
                        json: p.json,
                    }
                }
                "command" => {
                    let params: NativeCommand = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.operation_id, MAX_ID)?;
                    bounded(&params.name, 256)?;
                    if params.name.starts_with('/')
                        || params.name.contains(char::is_whitespace)
                        || params.tail.len() > 16 * 1024
                        || params.tail.contains('\0')
                    {
                        return Err(Error::invalid());
                    }
                    Command::Invoke {
                        conversation_id: params.conversation_id,
                        operation_id: params.operation_id,
                        name: params.name,
                        tail: params.tail,
                    }
                }
                "command_receipt" => {
                    let params: CommandReceipt = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.operation_id, MAX_ID)?;
                    Command::Receipt {
                        conversation_id: params.conversation_id,
                        operation_id: params.operation_id,
                    }
                }
                "diagnostics" => {
                    let params: Diagnostics = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    Command::Diagnostics {
                        conversation_id: params.conversation_id,
                        kind: params.kind,
                    }
                }
                "files" => {
                    let params: Files = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    if params.query.len() > 1024
                        || params.query.chars().any(char::is_control)
                        || !(1..=40).contains(&params.max_results)
                    {
                        return Err(Error::invalid());
                    }
                    Command::Files {
                        conversation_id: params.conversation_id,
                        query: params.query,
                        max_results: params.max_results,
                    }
                }
                "open" | "state" | "overlap" | "skills" | "subagents" | "view" | "close"
                | "commands" | "mcp_inventory" | "models" | "models.refresh" => {
                    let params: Conversation = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    match self.method.as_str() {
                        "open" => Command::Open(params.conversation_id),
                        "state" => Command::State(params.conversation_id),
                        "models" => Command::Models(params.conversation_id),
                        "models.refresh" => Command::RefreshModels(params.conversation_id),
                        "overlap" => Command::Overlap(params.conversation_id),
                        "skills" => Command::Skills(params.conversation_id),
                        "subagents" => Command::Subagents(params.conversation_id),
                        "view" => Command::View(params.conversation_id),
                        "mcp_inventory" => Command::McpInventory(params.conversation_id),
                        "commands" => Command::Commands(params.conversation_id),
                        _ => Command::Close(params.conversation_id),
                    }
                }
                "change_goal" => {
                    use mimir_plugin_sdk::raw::session_control::{
                        GoalAction, GoalChange, GoalStart,
                    };
                    let params: ChangeGoal = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.revision, MAX_ID)?;
                    if let Some(objective) = &params.objective {
                        bounded(objective, 64 * 1024)?;
                        if objective.trim().is_empty() {
                            return Err(Error::invalid());
                        }
                    }
                    if params
                        .duration_seconds
                        .is_some_and(|seconds| !(1800..=9_007_199_254_740_991).contains(&seconds))
                    {
                        return Err(Error::invalid());
                    }
                    let change = match (params.action, params.objective, params.duration_seconds) {
                        (GoalAction::Start, Some(objective), duration_seconds) => {
                            GoalChange::Start(GoalStart {
                                objective,
                                duration_seconds,
                            })
                        }
                        (GoalAction::Edit, Some(objective), None) => GoalChange::Edit(objective),
                        (GoalAction::Pause, None, None) => GoalChange::Pause,
                        (GoalAction::Resume, None, duration) => GoalChange::Resume(duration),
                        (GoalAction::Clear, None, None) => GoalChange::Clear,
                        _ => return Err(Error::invalid()),
                    };
                    Command::ChangeGoal {
                        conversation_id: params.conversation_id,
                        revision: params.revision,
                        change,
                    }
                }
                "configure" => {
                    let params: Configure = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    for field in [
                        &params.configuration.provider,
                        &params.configuration.model,
                        &params.configuration.reasoning,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        bounded(field, 1024)?;
                    }
                    Command::Configure {
                        conversation_id: params.conversation_id,
                        configuration: params.configuration,
                    }
                }
                "extensions.inspect" => {
                    let params: InspectExtensions = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    if let Some(id) = &params.operation_id {
                        operation_id(id)?;
                    }
                    Command::InspectExtensions {
                        conversation_id: params.conversation_id,
                        operation_id: params.operation_id,
                    }
                }
                "plugins.reload" => {
                    let params: ReloadPlugins = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    operation_id(&params.operation_id)?;
                    Command::ReloadPlugins {
                        conversation_id: params.conversation_id,
                        operation_id: params.operation_id,
                    }
                }
                "prompt" => {
                    let params: Prompt = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.submission_key, MAX_ID)?;
                    bounded(&params.text, 64 * 1024)?;
                    if params.text.trim().is_empty() {
                        return Err(Error::invalid());
                    }
                    if params.text.trim_start().starts_with('/') {
                        return Err(Error {
                            code: "command_required",
                            message: "Slash commands must use native command dispatch, not model prompts.".into(),
                            overlap: None,
                        });
                    }
                    Command::Prompt {
                        conversation_id: params.conversation_id,
                        submission_key: params.submission_key,
                        overlap_confirmed: params.overlap_confirmed,
                        input: crate::inputs::native_input(
                            params.text,
                            params.skill_mentions,
                            params.subagent_mentions,
                            params.images,
                            params.file_mentions,
                        )?,
                    }
                }
                "cancel" => {
                    let params: Cancel = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.request_id, MAX_ID)?;
                    Command::Cancel {
                        conversation_id: params.conversation_id,
                        request_id: params.request_id,
                    }
                }
                "set_mode" => {
                    let params: SetMode = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    Command::SetMode {
                        conversation_id: params.conversation_id,
                        mode: params.mode,
                    }
                }
                "decide_plan" => {
                    let params: DecidePlan = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.plan_id, MAX_ID)?;
                    bounded(&params.revision, MAX_ID)?;
                    let (status, fingerprint) =
                        params.revision.split_once(':').ok_or_else(Error::invalid)?;
                    let plan_status = decode(json!(status))?;
                    if fingerprint.len() != 64
                        || !fingerprint
                            .bytes()
                            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                    {
                        return Err(Error::invalid());
                    }
                    Command::DecidePlan {
                        conversation_id: params.conversation_id,
                        plan_id: params.plan_id,
                        plan_fingerprint: fingerprint.to_string(),
                        plan_status,
                        decision: params.decision,
                    }
                }
                "answer" => {
                    let params: Answer = decode(self.params)?;
                    for identity in [
                        &params.conversation_id,
                        &params.subscription,
                        &params.request_id,
                        &params.user_request_id,
                    ] {
                        bounded(identity, MAX_ID)?;
                    }
                    if !(1..=3).contains(&params.answers.len()) {
                        return Err(Error::invalid());
                    }
                    let mut answers = Vec::new();
                    for answer in params.answers {
                        if answer.selected_options.len() > 4 {
                            return Err(Error::invalid());
                        }
                        // Native question IDs/labels and verbatim freeform text
                        // have no smaller field-length limits. The frame bounds
                        // transport size; native validates the exact live controls.
                        answers.push(mimir_plugin_sdk::raw::session_control::Answer {
                            question_id: answer.question_id,
                            selected_options: answer.selected_options,
                            freeform_text: answer.freeform_text,
                            none_of_above: answer.none_of_above,
                        });
                    }
                    Command::Answer {
                        conversation_id: params.conversation_id,
                        subscription: params.subscription,
                        request_id: params.request_id,
                        user_request_id: params.user_request_id,
                        answers,
                    }
                }
                "open_public_entry" => {
                    use mimir_plugin_sdk::raw::session_control as api;
                    let params: OpenPublicEntry = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.transfer_id, MAX_ID)?;
                    bounded(&params.entry_id, MAX_ID)?;
                    if let api::JournalRef::Child(handle) = &params.cut.journal {
                        bounded(handle, MAX_ID)?;
                    }
                    if let Some(leaf) = &params.cut.leaf {
                        bounded(leaf, MAX_ID)?;
                    }
                    Command::OpenPublicEntry {
                        conversation_id: params.conversation_id,
                        transfer_id: params.transfer_id,
                        cut: api::JournalCut {
                            journal: params.cut.journal,
                            leaf: params.cut.leaf,
                        },
                        entry_id: params.entry_id,
                    }
                }
                "read_public_entry" => {
                    let params: ReadPublicEntry = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.transfer_id, MAX_ID)?;
                    let max_bytes = params.max_bytes.unwrap_or(65536);
                    if !(1024..=262144).contains(&max_bytes) {
                        return Err(Error::invalid());
                    }
                    Command::ReadPublicEntry {
                        conversation_id: params.conversation_id,
                        transfer_id: params.transfer_id,
                        max_bytes,
                    }
                }
                "close_public_entry" => {
                    let params: ClosePublicEntry = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.transfer_id, MAX_ID)?;
                    Command::ClosePublicEntry {
                        conversation_id: params.conversation_id,
                        transfer_id: params.transfer_id,
                    }
                }
                "read_entries" => {
                    use mimir_plugin_sdk::raw::session_control as api;
                    let params: ReadEntries = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    if let api::JournalRef::Child(handle) = &params.cut.journal {
                        bounded(handle, MAX_ID)?;
                    }
                    if let Some(leaf) = &params.cut.leaf {
                        bounded(leaf, MAX_ID)?;
                    }
                    let anchor = params.anchor.unwrap_or(api::EntryAnchor::Latest);
                    if let api::EntryAnchor::Before(id) | api::EntryAnchor::After(id) = &anchor {
                        bounded(id, MAX_ID)?;
                    }
                    let max_entries = params.max_entries.unwrap_or(32);
                    let max_bytes = params.max_bytes.unwrap_or(128 * 1024);
                    if !(1..=128).contains(&max_entries)
                        || !(1024..=256 * 1024).contains(&max_bytes)
                    {
                        return Err(Error::invalid());
                    }
                    Command::ReadEntries {
                        conversation_id: params.conversation_id,
                        selection: api::EntrySelection {
                            cut: api::JournalCut {
                                journal: params.cut.journal,
                                leaf: params.cut.leaf,
                            },
                            anchor,
                            max_entries,
                            max_bytes,
                        },
                    }
                }
                "child_detail" => {
                    let params: ChildDetail = decode(self.params)?;
                    bounded(&params.conversation_id, MAX_ID)?;
                    bounded(&params.handle, MAX_ID)?;
                    if params.attempt == 0 {
                        return Err(Error::invalid());
                    }
                    Command::ChildDetail {
                        conversation_id: params.conversation_id,
                        handle: params.handle,
                        attempt: params.attempt,
                    }
                }
                "close_view" => {
                    let params: Subscription = decode(self.params)?;
                    bounded(&params.subscription, MAX_ID)?;
                    Command::CloseView(params.subscription)
                }
                _ => return Err(Error::invalid()),
            };
            Ok(command)
        })();
        parsed
            .map(|command| (id, command))
            .map_err(|error| (id, error))
    }
}

/// The buffer holds at most one maximum frame plus a single native read chunk.
#[derive(Default)]
pub struct Decoder {
    bytes: Vec<u8>,
}
impl Decoder {
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), String> {
        if self.bytes.len().saturating_add(chunk.len()) > MAX_FRAME + 4 + 8192 {
            return Err("frontend input buffer exceeded its bound".into());
        }
        self.bytes.extend_from_slice(chunk);
        Ok(())
    }
    pub fn take(&mut self) -> Result<Option<Vec<u8>>, String> {
        if self.bytes.len() < 4 {
            return Ok(None);
        }
        let len =
            u32::from_be_bytes(self.bytes[..4].try_into().expect("four-byte header")) as usize;
        if len == 0 || len > MAX_FRAME {
            return Err("invalid frontend frame length".into());
        }
        if self.bytes.len() < 4 + len {
            return Ok(None);
        }
        let body = self.bytes[4..4 + len].to_vec();
        self.bytes.drain(..4 + len);
        Ok(Some(body))
    }
    pub fn finish(&self) -> Result<(), String> {
        if self.bytes.is_empty() {
            Ok(())
        } else {
            Err("incomplete frontend frame at EOF".into())
        }
    }
}

struct BoundedWriter(Vec<u8>);
impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.0.len().saturating_add(bytes.len()) > MAX_FRAME {
            return Err(io::Error::other("frontend response exceeded frame bound"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, Error> {
    let mut writer = BoundedWriter(Vec::new());
    serde_json::to_writer(&mut writer, value).map_err(|_| Error::limit())?;
    let mut frame = (writer.0.len() as u32).to_be_bytes().to_vec();
    frame.extend(writer.0);
    Ok(frame)
}

/// Inventory is optional after native persistence has committed its exact draft.
pub fn saved_result(
    draft: Value,
    configured_state: Value,
    inventory: Result<Value, Error>,
) -> Value {
    let (inventory, inventory_error) = match inventory {
        Ok(value) => (value, Value::Null),
        Err(_) => (
            Value::Null,
            json!(
                "Configuration saved, but MCP inventory is unavailable. Reduce oversized configuration metadata or refresh after the native read is available."
            ),
        ),
    };
    let mut result = json!({"draft":draft,"configured_state":configured_state,"inventory":inventory,"inventory_error":inventory_error});
    // Use the largest permitted request ID so every actual response envelope fits.
    if encode(&json!({"id":9_007_199_254_740_991u64,"result":&result})).is_err() {
        result["inventory"] = Value::Null;
        result["inventory_error"] = json!(
            "Configuration saved, but MCP inventory exceeds the response limit. Refresh after reducing oversized configuration metadata."
        );
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_save_ack_survives_oversized_inventory_without_clipping_draft() {
        let draft = json!({"edit_id":"e".repeat(MAX_ID),"source":"s".repeat(MAX_ID),"name":"n".repeat(MAX_ID),"revision":"r".repeat(MAX_ID),"json":"\\\"".repeat(100_000)});
        assert!(serde_json::to_vec(&draft["json"]).unwrap().len() <= 512 * 1024);
        let normal = saved_result(draft.clone(), json!("disabled"), Ok(json!({"entries":[]})));
        assert!(normal["inventory_error"].is_null());
        assert!(normal["inventory"].is_object());
        let oversized = saved_result(
            draft.clone(),
            json!("disabled"),
            Ok(json!({"entries":[{"definition_json":"x".repeat(MAX_FRAME)}]})),
        );
        assert_eq!(oversized["draft"], draft);
        assert_eq!(oversized["configured_state"], "disabled");
        assert!(oversized["inventory"].is_null());
        assert!(
            oversized["inventory_error"]
                .as_str()
                .unwrap()
                .contains("saved")
        );
        assert!(
            !oversized["inventory_error"]
                .as_str()
                .unwrap()
                .contains(&"x".repeat(100))
        );
        let frame = encode(&json!({"id":9_007_199_254_740_991u64,"result":oversized})).unwrap();
        assert!(frame.len() <= MAX_FRAME + 4);
    }
    #[test]
    fn committed_save_ack_preserves_revision_when_native_inventory_is_unavailable() {
        let draft = json!({"edit_id":"edit-1","revision":"committed","json":"{\"enabled\":false}"});
        let result = saved_result(draft.clone(), json!("disabled"), Err(Error::limit()));
        assert_eq!(result["draft"], draft);
        assert_eq!(result["configured_state"], "disabled");
        assert!(result["inventory"].is_null());
        assert!(
            result["inventory_error"]
                .as_str()
                .unwrap()
                .contains("saved")
        );
    }

    #[test]
    fn retirement_clock_is_compile_gated_not_a_production_control() {
        let request: Request = serde_json::from_value(
            json!({"id":1,"method":"retention_fixture","params":{"advance_ns":1800000000000u64}}),
        )
        .unwrap();
        #[cfg(not(feature = "retirement-fixtures"))]
        assert_eq!(request.command().unwrap_err().1.code, "invalid");
        #[cfg(feature = "retirement-fixtures")]
        assert!(matches!(
            request.command().unwrap().1,
            Command::RetentionFixture {
                advance_ns: 1800000000000
            }
        ));
    }
    #[test]
    fn partial_and_multiple_frames_round_trip() {
        let first = encode(&json!({"id":1,"method":"ping","params":{}})).unwrap();
        let second = encode(&json!({"id":2,"method":"list","params":{}})).unwrap();
        let mut decoder = Decoder::default();
        decoder.push(&first[..2]).unwrap();
        assert!(decoder.take().unwrap().is_none());
        decoder.push(&first[2..]).unwrap();
        decoder.push(&second).unwrap();
        let request: Request = serde_json::from_slice(&decoder.take().unwrap().unwrap()).unwrap();
        assert!(matches!(request.command().unwrap().1, Command::Ping));
        let request: Request = serde_json::from_slice(&decoder.take().unwrap().unwrap()).unwrap();
        assert!(matches!(request.command().unwrap().1, Command::List { .. }));
        assert!(decoder.take().unwrap().is_none());
        decoder.finish().unwrap();
    }
    #[test]
    fn invalid_lengths_and_partial_eof_fail() {
        for len in [0, (MAX_FRAME + 1) as u32, u32::MAX] {
            let mut decoder = Decoder::default();
            decoder.push(&len.to_be_bytes()).unwrap();
            assert!(decoder.take().is_err());
        }
        for bytes in [&[0, 0][..], &[0, 0, 0, 2, b'{'][..]] {
            let mut decoder = Decoder::default();
            decoder.push(bytes).unwrap();
            assert!(decoder.finish().is_err());
        }
    }
    #[test]
    fn resource_bounds_do_not_clip_output() {
        assert!(encode(&json!({"data":"x".repeat(MAX_FRAME)})).is_err());
        let mut decoder = Decoder::default();
        assert!(decoder.push(&vec![0; MAX_FRAME + 8197]).is_err());
    }
    #[test]
    fn only_public_methods_and_exact_fields_are_accepted() {
        for value in [
            json!({"id":1,"method":"prompt","params":{"input":"secret"}}),
            json!({"id":1,"method":"prompt","params":{"conversation_id":"c","submission_key":"k","text":"  "}}),
            json!({"id":1,"method":"prompt","params":{"conversation_id":"c","submission_key":"k","text":"x".repeat(65537)}}),
            json!({"id":1,"method":"cancel","params":{"conversation_id":"c","request_id":"r","cancel_all":true}}),
            json!({"id":1,"method":"read_entries","params":{"conversation_id":"c","cut":{"journal":"child","leaf":null}}}),
            json!({"id":1,"method":"read_entries","params":{"conversation_id":"c","cut":{"journal":"root","leaf":null},"max_entries":129}}),
            json!({"id":1,"method":"read_entries","params":{"conversation_id":"c","cut":{"journal":"root","leaf":null},"max_bytes":262145}}),
            json!({"id":1,"method":"read_entries","params":{"conversation_id":"c","cut":{"journal":"root","leaf":null,"private":true}}}),
            json!({"id":1,"method":"create","params":{"cwd":"/p","trust":true}}),
            json!({"id":1,"method":"create","params":{"cwd":"/p","configuration":{"api_key":"secret"}}}),
            json!({"id":1,"method":"configure","params":{"conversation_id":"c","configuration":{"api_key":"secret"}}}),
            json!({"id":1,"method":"models.refresh","params":{"conversation_id":"c","cwd":"/other"}}),
            json!({"id":1,"method":"models.refresh","params":{"conversation_id":"c","api_key":"secret"}}),
            json!({"id":1,"method":"models","params":{"conversation_id":""}}),
            json!({"id":1,"method":"configure","params":{"conversation_id":"c","configuration":{"model":""}}}),
            json!({"id":1,"method":"configure","params":{"conversation_id":"c","configuration":{"model":"x".repeat(1025)}}}),
            json!({"id":1,"method":"configure","params":{"conversation_id":"c","configuration":{"mode":"fast"}}}),
            json!({"id":1,"method":"prompt","params":{"conversation_id":"c","submission_key":"k","text":"x","configuration":{"model":"snapshot"}}}),
            json!({"id":9_007_199_254_740_992u64,"method":"ping","params":{}}),
            json!({"id":1,"method":"state","params":{"conversation_id":"x".repeat(129)}}),
            json!({"id":1,"method":"catalog","params":{"cwd":"/p\0"}}),
            json!({"id":1,"method":"ping","params":null}),
        ] {
            let request: Request = serde_json::from_value(value).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
        assert!(
            serde_json::from_value::<Request>(json!({"id":1,"method":"ping","extra":true}))
                .is_err()
        );
    }
    #[test]
    fn maintenance_is_explicit_whole_runtime_and_has_no_per_conversation_params() {
        for method in ["prepare_restart", "shutdown", "maintenance_status"] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":method})).unwrap();
            assert!(matches!(
                request.command().unwrap().1,
                Command::PrepareRestart | Command::Shutdown | Command::MaintenanceStatus
            ));
            let request: Request = serde_json::from_value(
                json!({"id":1,"method":method,"params":{"conversation_id":"c"}}),
            )
            .unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }

    #[test]
    fn mcp_operation_contract_requires_exact_native_identity_and_target() {
        let op = "46550724-37e6-494e-895d-cfb10f1f55a9";
        for method in ["mcp_apply", "mcp_reconnect", "mcp_inspect_operation"] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":method,"params":{"conversation_id":"native","operation_id":op}})).unwrap();
            assert!(request.command().is_ok());
            for params in [
                json!({"conversation_id":"native","operation_id":"not-a-uuid"}),
                json!({"conversation_id":"native","operation_id":op,"restart":true}),
                json!({"conversation_id":"native","operation_id":op,"cancel_all":true}),
            ] {
                let request: Request =
                    serde_json::from_value(json!({"id":1,"method":method,"params":params}))
                        .unwrap();
                assert_eq!(request.command().unwrap_err().1.code, "invalid");
            }
        }
        for name in [None, Some("configured")] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":"mcp_reconnect","params":{"conversation_id":"native","operation_id":op,"name":name}})).unwrap();
            assert!(matches!(
                request.command().unwrap().1,
                Command::McpRun {
                    reconnect: true,
                    ..
                }
            ));
        }
        let request: Request = serde_json::from_value(json!({"id":1,"method":"mcp_apply","params":{"conversation_id":"native","operation_id":op,"name":"configured"}})).unwrap();
        assert!(request.command().is_err());
    }

    #[test]
    fn mode_and_plan_commands_require_exact_native_selection() {
        use mimir_plugin_sdk::raw::session_control as api;
        for mode in ["build", "plan"] {
            let request: Request = serde_json::from_value(
                json!({"id":1,"method":"set_mode","params":{"conversation_id":"c","mode":mode}}),
            )
            .unwrap();
            let Command::SetMode {
                conversation_id,
                mode: selected,
            } = request.command().unwrap().1
            else {
                panic!("mode")
            };
            assert_eq!(conversation_id, "c");
            assert!(matches!(
                (mode, selected),
                ("build", Mode::Build) | ("plan", Mode::Plan)
            ));
        }
        for decision in ["implement", "implement_fresh", "save_and_stop"] {
            let request: Request = serde_json::from_value(json!({"id":2,"method":"decide_plan","params":{"conversation_id":"c","plan_id":"native-id","revision":format!("review_pending:{}", "a".repeat(64)),"decision":decision}})).unwrap();
            let Command::DecidePlan {
                conversation_id,
                plan_id,
                plan_status,
                plan_fingerprint,
                decision: selected,
            } = request.command().unwrap().1
            else {
                panic!("plan")
            };
            assert_eq!(conversation_id, "c");
            assert_eq!(serde_json::to_value(selected).unwrap(), json!(decision));
            assert_eq!(plan_id, "native-id");
            assert_eq!(plan_status, api::PlanStatus::ReviewPending);
            assert_eq!(plan_fingerprint, "a".repeat(64));
        }
        for revision in [
            "a".repeat(64),
            format!("review_pending:{}", "A".repeat(64)),
            "review_pending:abc".into(),
            format!("unknown:{}", "a".repeat(64)),
        ] {
            let request: Request = serde_json::from_value(json!({"id":2,"method":"decide_plan","params":{"conversation_id":"c","plan_id":"native-id","revision":revision,"decision":"implement"}})).unwrap();
            assert!(request.command().is_err());
        }
        for (method, params) in [
            ("set_mode", json!({"conversation_id":"c","mode":"auto"})),
            (
                "set_mode",
                json!({"conversation_id":"c","mode":"plan","accept":true}),
            ),
            (
                "decide_plan",
                json!({"conversation_id":"c","plan_id":"native-id","decision":"implement"}),
            ),
            (
                "decide_plan",
                json!({"conversation_id":"c","plan_id":"native-id","revision":format!("review_pending:{}","a".repeat(64)),"decision":"retry"}),
            ),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":2,"method":method,"params":params})).unwrap();
            assert!(request.command().is_err());
        }
    }

    #[test]
    fn goal_controls_require_exact_revision_and_action_inputs() {
        use mimir_plugin_sdk::raw::session_control::GoalChange;
        for (action, extra) in [
            (
                "start",
                json!({"objective":"deliver","duration_seconds":1800}),
            ),
            ("edit", json!({"objective":"changed"})),
            ("pause", json!({})),
            ("resume", json!({"duration_seconds":3600})),
            ("clear", json!({})),
        ] {
            let mut params =
                json!({"conversation_id":"c","revision":"native-revision","action":action});
            params
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":"change_goal","params":params}))
                    .unwrap();
            let Command::ChangeGoal {
                conversation_id,
                revision,
                change,
            } = request.command().unwrap().1
            else {
                panic!("goal command")
            };
            assert_eq!(conversation_id, "c");
            assert_eq!(revision, "native-revision");
            match (action, change) {
                ("start", GoalChange::Start(value)) => {
                    assert_eq!(value.objective, "deliver");
                    assert_eq!(value.duration_seconds, Some(1800));
                }
                ("edit", GoalChange::Edit(value)) => assert_eq!(value, "changed"),
                ("pause", GoalChange::Pause) | ("clear", GoalChange::Clear) => {}
                ("resume", GoalChange::Resume(value)) => assert_eq!(value, Some(3600)),
                _ => panic!("action payload changed"),
            }
        }
        for params in [
            json!({"conversation_id":"c","action":"pause"}),
            json!({"conversation_id":"c","revision":"","action":"pause"}),
            json!({"conversation_id":"c","revision":"r","action":"start"}),
            json!({"conversation_id":"c","revision":"r","action":"edit","objective":"  "}),
            json!({"conversation_id":"c","revision":"r","action":"pause","objective":"hidden"}),
            json!({"conversation_id":"c","revision":"r","action":"clear","duration_seconds":1800}),
            json!({"conversation_id":"c","revision":"r","action":"resume","duration_seconds":1799}),
            json!({"conversation_id":"c","revision":"r","action":"resume","duration_seconds":9_007_199_254_740_992_u64}),
            json!({"conversation_id":"c","revision":"r","action":"complete"}),
            json!({"conversation_id":"c","revision":"r","action":"pause","force":true}),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":"change_goal","params":params}))
                    .unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }

    #[test]
    fn answer_preserves_native_control_lengths_within_transport_envelope() {
        for (id_bytes, label_bytes, text_bytes) in [
            (128, 1024, 16 * 1024),
            (129, 1025, 16 * 1024 + 1),
            (4096, 8192, 32 * 1024),
        ] {
            let question = "q".repeat(id_bytes);
            let label = "l".repeat(label_bytes);
            let text = "t".repeat(text_bytes);
            let wire = json!({"id":1,"method":"answer","params":{
                "conversation_id":"conversation","subscription":"view-1",
                "request_id":"request","user_request_id":"question",
                "answers":[{"question_id":question,"selected_options":[label],"freeform_text":text}]
            }});
            let frame = encode(&wire).unwrap();
            let mut decoder = Decoder::default();
            decoder.push(&frame).unwrap();
            let request: Request =
                serde_json::from_slice(&decoder.take().unwrap().unwrap()).unwrap();
            let Command::Answer { answers, .. } = request.command().unwrap().1 else {
                panic!("expected exact answer");
            };
            assert_eq!(answers[0].question_id, question);
            assert_eq!(answers[0].selected_options, vec![label]);
            assert_eq!(answers[0].freeform_text.as_deref(), Some(text.as_str()));
        }
        assert!(encode(&json!({"id":1,"method":"answer","params":{
            "conversation_id":"conversation","subscription":"view-1",
            "request_id":"request","user_request_id":"question",
            "answers":[{"question_id":"path","selected_options":[],"freeform_text":"x".repeat(MAX_FRAME)}]
        }})).is_err(), "the transport envelope remains bounded");
    }

    #[test]
    fn answer_requires_exact_bounded_target_and_controls() {
        let valid = json!({"conversation_id":"conversation","subscription":"view-1","request_id":"request","user_request_id":"question","answers":[{"question_id":"path","selected_options":[],"freeform_text":"src"}]});
        let decode = |params| {
            serde_json::from_value::<Request>(json!({"id":1,"method":"answer","params":params}))
                .unwrap()
                .command()
        };
        assert!(decode(valid.clone()).is_ok());
        for field in [
            "conversation_id",
            "subscription",
            "request_id",
            "user_request_id",
            "answers",
        ] {
            let mut params = valid.clone();
            params.as_object_mut().unwrap().remove(field);
            assert!(decode(params).is_err(), "missing {field}");
        }
        let mut unknown = valid.clone();
        unknown["answers"][0]["private_details"] = json!(true);
        assert!(decode(unknown).is_err());
        let mut too_many_selections = valid.clone();
        too_many_selections["answers"][0]["selected_options"] = json!(["a", "b", "c", "d", "e"]);
        assert!(decode(too_many_selections).is_err());
        let mut no_questions = valid;
        no_questions["answers"] = json!([]);
        assert!(decode(no_questions).is_err());
    }

    #[test]
    fn mcp_contract_is_bounded_exact_and_debug_redacted() {
        let request: Request = serde_json::from_value(json!({"id":1,"method":"mcp_save","params":{"conversation_id":"native","edit_id":"edit-1","revision":"r","json":"raw-secret"}})).unwrap();
        assert!(!format!("{request:?}").contains("raw-secret"));
        let (_, command) = request.command().unwrap();
        assert!(!format!("{command:?}").contains("raw-secret"));
        assert!(matches!(command, Command::McpSave { .. }));
        for (method, params) in [
            (
                "mcp_inventory",
                json!({"conversation_id":"native","path":"arbitrary"}),
            ),
            (
                "mcp_edit",
                json!({"conversation_id":"native","source":"s","name":"docs","scope":"workspace"}),
            ),
            (
                "mcp_save",
                json!({"conversation_id":"native","edit_id":"e","revision":"r","json":"x".repeat(512*1024+1)}),
            ),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":method,"params":params})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }

    #[test]
    fn native_commands_and_diagnostics_have_exact_bounded_inputs() {
        for (method, params) in [
            ("commands", json!({"conversation_id":"c"})),
            (
                "command_receipt",
                json!({"conversation_id":"c","operation_id":"operation"}),
            ),
            (
                "command",
                json!({"conversation_id":"c","operation_id":"operation","name":"qualified:command","tail":"arguments"}),
            ),
            (
                "diagnostics",
                json!({"conversation_id":"c","kind":"context"}),
            ),
            (
                "diagnostics",
                json!({"conversation_id":"c","kind":"tokens"}),
            ),
            ("diagnostics", json!({"conversation_id":"c","kind":"retry"})),
            (
                "diagnostics",
                json!({"conversation_id":"c","kind":"execution"}),
            ),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":method,"params":params})).unwrap();
            match request.command().unwrap().1 {
                Command::Commands(id) => assert_eq!(id, "c"),
                Command::Invoke {
                    conversation_id,
                    operation_id,
                    name,
                    tail,
                } => {
                    assert_eq!(conversation_id, "c");
                    assert_eq!(operation_id, "operation");
                    assert_eq!(name, "qualified:command");
                    assert_eq!(tail, "arguments");
                }
                Command::Diagnostics {
                    conversation_id,
                    kind,
                } => {
                    assert_eq!(conversation_id, "c");
                    assert!(matches!(
                        kind,
                        DiagnosticKind::Context
                            | DiagnosticKind::Tokens
                            | DiagnosticKind::Retry
                            | DiagnosticKind::Execution
                    ));
                }
                Command::Receipt {
                    conversation_id,
                    operation_id,
                } => {
                    assert_eq!(conversation_id, "c");
                    assert_eq!(operation_id, "operation");
                }
                _ => panic!("expected a control method"),
            }
        }
        for params in [
            json!({"conversation_id":"c","operation_id":"operation","name":"/compress"}),
            json!({"conversation_id":"c","operation_id":"operation","name":"two words"}),
            json!({"conversation_id":"c","operation_id":"operation","name":"compress","tail":"x".repeat(16385)}),
            json!({"conversation_id":"c","operation_id":"operation","name":"compress","tail":"\0"}),
            json!({"conversation_id":"c","operation_id":"operation","name":"compress","retry":true}),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":"command","params":params})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
        for text in ["/unknown", "  /quit", "\n/compress"] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":"prompt","params":{"conversation_id":"c","submission_key":"k","text":text}})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "command_required");
        }
        for kind in ["history", "settings", "raw_context"] {
            let request: Request = serde_json::from_value(
                json!({"id":1,"method":"diagnostics","params":{"conversation_id":"c","kind":kind}}),
            )
            .unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }
    #[test]
    fn maintenance_commands_have_exact_scope_and_canonical_operation_identity() {
        let operation = "84c1b18e-61dc-4bc1-b366-dc80e6db9c37";
        for params in [
            json!({"conversation_id":"target"}),
            json!({"conversation_id":"target","operation_id":operation}),
        ] {
            let request: Request = serde_json::from_value(
                json!({"id":1,"method":"extensions.inspect","params":params}),
            )
            .unwrap();
            assert!(
                matches!(request.command().unwrap().1, Command::InspectExtensions { conversation_id, .. } if conversation_id == "target")
            );
        }
        let request: Request = serde_json::from_value(json!({"id":1,"method":"plugins.reload","params":{"conversation_id":"target","operation_id":operation}})).unwrap();
        assert!(
            matches!(request.command().unwrap().1, Command::ReloadPlugins { conversation_id, operation_id } if conversation_id == "target" && operation_id == operation)
        );
        for params in [
            json!({"conversation_id":"target"}),
            json!({"conversation_id":"target","operation_id":"not-a-uuid"}),
            json!({"conversation_id":"target","operation_id":operation,"all_sessions":true}),
            json!({"conversation_id":"target","operation_id":operation.to_uppercase()}),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":"plugins.reload","params":params}))
                    .unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }

    #[test]
    fn overlap_confirmation_is_a_strict_optional_boolean() {
        for confirmed in [false, true] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":"prompt","params":{
                "conversation_id":"c","submission_key":"k","text":"work","overlap_confirmed":confirmed
            }})).unwrap();
            assert!(
                matches!(request.command().unwrap().1, Command::Prompt { overlap_confirmed, .. } if overlap_confirmed == confirmed)
            );
        }
        for invalid in [json!(null), json!("true"), json!(1)] {
            let request: Request = serde_json::from_value(json!({"id":1,"method":"prompt","params":{
                "conversation_id":"c","submission_key":"k","text":"work","overlap_confirmed":invalid
            }})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
        assert!(
            serde_json::to_value(Error::invalid())
                .unwrap()
                .get("overlap")
                .is_none()
        );
    }

    #[test]
    fn create_without_configuration_uses_native_defaults() {
        let request: Request =
            serde_json::from_value(json!({"id":1,"method":"create","params":{"cwd":"/project"}}))
                .unwrap();
        let (_, Command::Create { configuration, .. }) = request.command().unwrap() else {
            panic!("create")
        };
        assert!(configuration.provider.is_none());
        assert!(configuration.mode.is_none());
    }

    #[test]
    fn public_entry_reads_validate_exact_ids_offsets_and_encoded_budgets() {
        let base = json!({"conversation_id":"conversation","transfer_id":"transfer"});
        for budget in [1024, 65536, 262144] {
            let mut params = base.clone();
            params["max_bytes"] = json!(budget);
            let request: Request = serde_json::from_value(
                json!({"id":1,"method":"read_public_entry","params":params}),
            )
            .unwrap();
            let (_, Command::ReadPublicEntry { max_bytes, .. }) = request.command().unwrap() else {
                panic!("public entry")
            };
            assert_eq!(max_bytes, budget);
        }
        for (key, value) in [
            ("offset", json!(-1)),
            ("offset", json!(1.5)),
            ("offset", json!(9_007_199_254_740_992u64)),
            ("max_bytes", json!(1023)),
            ("max_bytes", json!(262145)),
            ("entry_id", json!("")),
            ("conversation_id", json!("")),
            ("extra", json!(true)),
            ("cut", json!({"journal":{"child":""},"leaf":"cut"})),
        ] {
            let mut params = base.clone();
            params[key] = value;
            let request: Request = serde_json::from_value(
                json!({"id":1,"method":"read_public_entry","params":params}),
            )
            .unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }

    fn assert_decoded_fields(command: Command, expected: &str) {
        match command {
            Command::Catalog(value)
            | Command::Models(value)
            | Command::RefreshModels(value)
            | Command::Open(value)
            | Command::State(value)
            | Command::Overlap(value)
            | Command::Skills(value)
            | Command::Subagents(value)
            | Command::View(value)
            | Command::Close(value)
            | Command::CloseView(value) => assert_eq!(value, expected),
            Command::Create { cwd, .. } => assert_eq!(cwd, expected),
            Command::Files {
                conversation_id,
                query,
                max_results,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(query, "path with spaces");
                assert_eq!(max_results, 40);
            }
            Command::Configure {
                conversation_id,
                configuration,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(configuration.provider.as_deref(), Some("p"));
                assert_eq!(configuration.model.as_deref(), Some("alias/path"));
                assert_eq!(configuration.reasoning.as_deref(), Some("high"));
            }
            Command::InspectExtensions {
                conversation_id,
                operation_id,
            } => {
                assert_eq!(conversation_id, expected);
                assert!(operation_id.is_none());
            }
            Command::ReloadPlugins {
                conversation_id,
                operation_id,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(operation_id, "84c1b18e-61dc-4bc1-b366-dc80e6db9c37");
            }
            Command::List { cwd, cursor } => {
                assert_eq!(cwd.as_deref(), Some(expected));
                assert_eq!(cursor.as_deref(), Some("page-2"));
            }
            Command::Prompt {
                conversation_id,
                submission_key,
                input,
                overlap_confirmed,
            } => {
                assert!(!overlap_confirmed);
                assert_eq!(conversation_id, expected);
                assert_eq!(submission_key, "submission");
                assert_eq!(input.text, "write a file");
                assert!(input.skills.is_empty() && input.images.is_empty());
            }
            Command::Cancel {
                conversation_id,
                request_id,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(request_id, "request");
            }
            Command::Answer {
                conversation_id,
                subscription,
                request_id,
                user_request_id,
                answers,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(subscription, "view-1");
                assert_eq!(request_id, "request");
                assert_eq!(user_request_id, "question");
                assert_eq!(answers[0].freeform_text.as_deref(), Some("src"));
                assert!(!answers[0].none_of_above);
            }
            Command::ReadEntries {
                conversation_id,
                selection,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(selection.max_entries, 32);
                assert_eq!(selection.max_bytes, 128 * 1024);
            }
            Command::OpenPublicEntry {
                conversation_id,
                transfer_id,
                cut,
                entry_id,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(transfer_id, "transfer");
                assert_eq!(cut.leaf.as_deref(), Some("cut"));
                assert_eq!(entry_id, "entry");
            }
            Command::ReadPublicEntry {
                conversation_id,
                transfer_id,
                max_bytes,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(transfer_id, "transfer");
                assert_eq!(max_bytes, 65536);
            }
            Command::ClosePublicEntry {
                conversation_id,
                transfer_id,
            } => {
                assert_eq!(conversation_id, expected);
                assert_eq!(transfer_id, "transfer");
            }
            Command::Ping
            | Command::PrepareRestart
            | Command::Shutdown
            | Command::MaintenanceStatus
            | Command::SetMode { .. }
            | Command::DecidePlan { .. }
            | Command::ChangeGoal { .. }
            | Command::McpInventory(_)
            | Command::McpRun { .. }
            | Command::McpInspectOperation { .. }
            | Command::McpEdit { .. }
            | Command::McpSave { .. }
            | Command::McpRelease { .. }
            | Command::Commands(_)
            | Command::Invoke { .. }
            | Command::Receipt { .. }
            | Command::Diagnostics { .. }
            | Command::ChildDetail { .. } => panic!("unexpected method"),
            #[cfg(feature = "retirement-fixtures")]
            Command::RetentionFixture { .. } => panic!("fixture is not a public command"),
        }
    }

    #[test]
    fn all_public_methods_decode_exact_fields_and_numeric_ids() {
        assert_eq!(MAX_SESSIONS, 32);
        assert_eq!(MAX_VIEWS, 64);
        assert_eq!(Error::not_found().code, "not_found");
        for (method, params, expected) in [
            ("catalog", json!({"cwd":"/project"}), "/project"),
            ("create", json!({"cwd":"/project"}), "/project"),
            (
                "list",
                json!({"cwd":"/project","cursor":"page-2"}),
                "/project",
            ),
            ("open", json!({"conversation_id":"native-id"}), "native-id"),
            ("state", json!({"conversation_id":"native-id"}), "native-id"),
            (
                "open_public_entry",
                json!({"conversation_id":"native-id","transfer_id":"transfer","cut":{"journal":"root","leaf":"cut"},"entry_id":"entry"}),
                "native-id",
            ),
            (
                "read_public_entry",
                json!({"conversation_id":"native-id","transfer_id":"transfer"}),
                "native-id",
            ),
            (
                "close_public_entry",
                json!({"conversation_id":"native-id","transfer_id":"transfer"}),
                "native-id",
            ),
            (
                "files",
                json!({"conversation_id":"native-id","query":"path with spaces","max_results":40}),
                "native-id",
            ),
            (
                "models",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            (
                "models.refresh",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            (
                "configure",
                json!({"conversation_id":"native-id","configuration":{"provider":"p","model":"alias/path","reasoning":"high"}}),
                "native-id",
            ),
            (
                "extensions.inspect",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            (
                "overlap",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            (
                "plugins.reload",
                json!({"conversation_id":"native-id","operation_id":"84c1b18e-61dc-4bc1-b366-dc80e6db9c37"}),
                "native-id",
            ),
            (
                "skills",
                json!({"conversation_id":"native-id"}),
                "native-id",
            ),
            ("view", json!({"conversation_id":"native-id"}), "native-id"),
            ("close", json!({"conversation_id":"native-id"}), "native-id"),
            ("close_view", json!({"subscription":"view-1"}), "view-1"),
            (
                "prompt",
                json!({"conversation_id":"native-id","submission_key":"submission","text":"write a file"}),
                "native-id",
            ),
            (
                "cancel",
                json!({"conversation_id":"native-id","request_id":"request"}),
                "native-id",
            ),
            (
                "answer",
                json!({"conversation_id":"native-id","subscription":"view-1","request_id":"request","user_request_id":"question","answers":[{"question_id":"path","selected_options":[],"freeform_text":"src"}]}),
                "native-id",
            ),
            (
                "read_entries",
                json!({"conversation_id":"native-id","cut":{"journal":"root","leaf":null}}),
                "native-id",
            ),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":method,"params":params})).unwrap();
            let (id, command) = request.command().unwrap();
            assert_eq!(id, 1);
            assert_decoded_fields(command, expected);
        }
        for id in [json!("1"), json!(-1), json!(1.5), json!(null), json!(true)] {
            assert!(serde_json::from_value::<Request>(json!({"id":id,"method":"ping"})).is_err());
        }
        let request: Request = serde_json::from_value(
            json!({"id":1,"method":"catalog","params":{"cwd":"/project","project_trust":true}}),
        )
        .unwrap();
        assert_eq!(request.command().unwrap_err().1.code, "invalid");
    }

    #[test]
    fn child_reads_keep_native_journal_and_positive_exact_attempt_only() {
        let request: Request =
            serde_json::from_value(json!({"id":1,"method":"read_entries","params":{
                "conversation_id":"c","cut":{"journal":{"child":"agent-exact"},"leaf":"captured"}
            }}))
            .unwrap();
        let (_, Command::ReadEntries { selection, .. }) = request.command().unwrap() else {
            panic!("read")
        };
        assert_eq!(
            serde_json::to_value(selection.cut).unwrap(),
            json!({"journal":{"child":"agent-exact"},"leaf":"captured"})
        );
        let request: Request =
            serde_json::from_value(json!({"id":1,"method":"child_detail","params":{
                "conversation_id":"c","handle":"agent-exact","attempt":1
            }}))
            .unwrap();
        let (
            _,
            Command::ChildDetail {
                conversation_id,
                handle,
                attempt,
            },
        ) = request.command().unwrap()
        else {
            panic!("detail")
        };
        assert_eq!(conversation_id, "c");
        assert_eq!(handle, "agent-exact");
        assert_eq!(attempt, 1);
        for (method, params) in [
            (
                "child_detail",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":0}),
            ),
            (
                "child_detail",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":4294967296u64}),
            ),
            (
                "child_detail",
                json!({"conversation_id":"c","handle":"agent-exact","attempt":1,"claim":true}),
            ),
            (
                "child_detail",
                json!({"conversation_id":"c","handle":"agent-exact"}),
            ),
            (
                "read_entries",
                json!({"conversation_id":"c","cut":{"journal":{"child":""},"leaf":null}}),
            ),
            ("launch_child", json!({})),
            ("continue_child", json!({})),
            ("steer_child", json!({})),
            ("stop_child", json!({})),
        ] {
            let request: Request =
                serde_json::from_value(json!({"id":1,"method":method,"params":params})).unwrap();
            assert_eq!(request.command().unwrap_err().1.code, "invalid");
        }
    }
}
