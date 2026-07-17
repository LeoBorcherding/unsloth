use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use cersei_agent::events::ToolResultCompaction;
use cersei_agent::{RestoredToolDisplaySource, ToolOutputProjection};
use cersei_memory::{PlanLifecycleStatus, SessionDisplayItem, SessionPlanLifecycle};
#[cfg(test)]
use cersei_memory::{SessionLeafTarget, SessionProjectionSnapshot, SessionTranscript};
use cersei_tools::ask_user::{AskUserQuestion, AskUserResponse};
use cersei_tools::status_update::StatusItem;
use cersei_tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use cersei_types::{ContentBlock, Message, Role, ThinkingKind};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::plan::{PlanArtifactSnapshot, PlanDocument, PlanStore};

use super::HistoryCheckpointNotice;

mod tool_input;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    pub role: TurnRole,
    pub parts: Vec<TurnPart>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "transcript state keeps tool calls inline for straightforward mutation and matching"
)]
pub enum TurnPart {
    Text(String),
    SubagentCompletion(cersei_types::PromptCommandSubagentCompletion),
    Thinking(ThinkingPart),
    Tool(ToolCall),
    PlanReady(PlanReadyPreview),
    WorkDuration(Duration),
    Shell(ShellTranscript),
    Checkpoint(HistoryCheckpointNotice),
    BranchSummary(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingPart {
    pub content: String,
    pub kind: ThinkingKind,
}

impl ThinkingPart {
    pub fn new(content: impl Into<String>, kind: ThinkingKind) -> Self {
        Self {
            content: content.into(),
            kind,
        }
    }

    pub fn hidden(content: impl Into<String>) -> Self {
        Self::new(content, ThinkingKind::Hidden)
    }

    pub fn summary(content: impl Into<String>) -> Self {
        Self::new(content, ThinkingKind::Summary)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellTranscript {
    pub command: String,
    pub output: String,
    pub is_error: bool,
    pub duration_ms: Option<u64>,
}

const DIRECT_SHELL_DETAILS_KEY: &str = "direct_shell";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DirectShellMessageDetails {
    command: String,
    is_error: bool,
    duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bounded_output: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    terminal_status: Option<String>,
}

impl DirectShellMessageDetails {
    pub(crate) fn new(
        command: impl Into<String>,
        is_error: bool,
        duration_ms: Option<u64>,
        bounded_output: impl Into<String>,
        terminal_status: Option<&str>,
    ) -> Self {
        Self {
            command: command.into(),
            is_error,
            duration_ms,
            bounded_output: Some(bounded_output.into()),
            terminal_status: terminal_status.map(ToString::to_string),
        }
    }

    pub(crate) fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(self)
        {
            map.insert(DIRECT_SHELL_DETAILS_KEY.to_string(), value);
        }
    }

    fn from_details(details: &Value) -> Option<Self> {
        let persisted: Self =
            serde_json::from_value(details.get(DIRECT_SHELL_DETAILS_KEY)?.clone()).ok()?;
        (!persisted.command.trim().is_empty()).then_some(persisted)
    }
}

pub(crate) fn shell_transcript_output(output: &str, terminal_status: Option<&str>) -> String {
    let Some(terminal_status) = terminal_status.filter(|status| !status.trim().is_empty()) else {
        return output.to_string();
    };
    if output.trim().is_empty() {
        terminal_status.to_string()
    } else {
        format!("{}\n\n{}", output.trim_end(), terminal_status)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanReadyPreview {
    pub name: String,
    pub section: PlanPreviewSection,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanPreviewSection {
    pub title: String,
    pub body: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub input: ToolInput,
    pub status: ToolStatus,
    pub output_full: Option<String>,
    pub output_profile: Option<ToolOutputProfile>,
    pub presentation: ToolPresentation,
    pub ask_user_response: Option<AskUserResponse>,
    pub model_compactions: Vec<ToolResultCompaction>,
    pub duration_ms: Option<u64>,
    pub transcript_group_id: Option<String>,
    pub context_visibility: Option<ToolContextVisibility>,

    pub output_projection: Option<ToolOutputProjection>,
    pub restored_display_source: Option<RestoredToolDisplaySource>,
    pub restored_artifact_path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolContextVisibility {
    pub state: ToolContextVisibilityState,
    pub source_spans: Vec<ToolContextSourceSpan>,
    pub anchors_available: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolContextVisibilityState {
    Full,
    Hidden,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolContextSourceSpan {
    pub path: String,
    pub start_line: Option<u64>,
    pub end_line: Option<u64>,
    pub anchors_available: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolInput {
    pub summary: String,
    pub command: Option<String>,
    pub question: Option<String>,
    pub ask_questions: Vec<AskUserQuestion>,
    pub path: Option<String>,
    pub file_paths: Vec<String>,
    pub search_path: Option<String>,
    pub glob: Option<String>,
    pub pattern: Option<String>,
    pub query: Option<String>,
    pub url: Option<String>,
    pub patch: Option<String>,
    pub patch_paths: Vec<String>,
    pub status_items: Option<Vec<StatusItem>>,
    pub plan_name: Option<String>,
    pub subagent: Option<SubagentToolInput>,
    pub mcp_invocation: Option<McpInvocation>,
    pub offset: Option<usize>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpInvocation {
    pub server: String,
    pub tool: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubagentToolInput {
    Launch {
        agent: Option<String>,
        description: Option<String>,
    },
    Result {
        wait: bool,
    },
    Message,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolStartedUpdate {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) input: ToolInput,
    pub(crate) presentation: ToolPresentation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolFinishedUpdate {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) output: String,
    pub(crate) status: ToolStatus,
    pub(crate) output_profile: Option<ToolOutputProfile>,
    pub(crate) presentation: ToolPresentation,
    pub(crate) ask_user_response: Option<AskUserResponse>,
    pub(crate) duration_ms: Option<u64>,
    pub(crate) transcript_group_id: Option<String>,
    pub(crate) context_visibility: Option<ToolContextVisibility>,

    pub(crate) output_projection: Option<ToolOutputProjection>,
    pub(crate) restored_display_source: Option<RestoredToolDisplaySource>,
    pub(crate) restored_artifact_path: Option<PathBuf>,
    pub(crate) model_compactions: Vec<ToolResultCompaction>,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ToolStatus {
    Preparing,
    Running,
    Done,
    Error,
    Interrupted,
    MetadataUnavailable,
}

impl ToolStatus {
    pub(crate) const fn is_error(self) -> bool {
        matches!(
            self,
            Self::Error | Self::Interrupted | Self::MetadataUnavailable
        )
    }

    pub(crate) const fn is_finished(self) -> bool {
        matches!(
            self,
            Self::Done | Self::Error | Self::Interrupted | Self::MetadataUnavailable
        )
    }
}

impl Turn {
    pub fn text_content(&self) -> String {
        let mut content = String::new();
        for part in &self.parts {
            match part {
                TurnPart::Text(text) => content.push_str(text),
                TurnPart::SubagentCompletion(completion) => {
                    content.push_str(&crate::subagents::notice::completion_text(completion));
                }
                TurnPart::Thinking(_)
                | TurnPart::Tool(_)
                | TurnPart::PlanReady(_)
                | TurnPart::WorkDuration(_)
                | TurnPart::Shell(_)
                | TurnPart::Checkpoint(_)
                | TurnPart::BranchSummary(_) => {}
            }
        }
        content
    }

    pub fn tool_count(&self) -> usize {
        self.parts
            .iter()
            .filter(|part| matches!(part, TurnPart::Tool(_)))
            .count()
    }

    pub(crate) fn text(role: TurnRole, content: impl Into<String>) -> Self {
        Self {
            role,
            parts: vec![TurnPart::Text(content.into())],
        }
    }
}

impl PlanReadyPreview {
    pub(crate) fn from_document(document: &PlanDocument) -> Self {
        let section = document
            .sections
            .iter()
            .find(|section| is_delivery_preview_section(&section.title))
            .or_else(|| document.final_section())
            .map_or_else(
                || PlanPreviewSection {
                    title: "Plan".to_string(),
                    body: document.markdown.clone(),
                },
                |section| PlanPreviewSection {
                    title: section.title.clone(),
                    body: section.body.clone(),
                },
            );

        Self {
            name: document.display_name(),
            section,
        }
    }
}

fn is_delivery_preview_section(title: &str) -> bool {
    matches!(
        title.trim().to_ascii_lowercase().as_str(),
        "delivery plan" | "delivery steps" | "delivery_plan"
    )
}

impl ToolCall {
    pub(crate) fn preparing(
        id: impl Into<String>,
        name: impl Into<String>,
        presentation: ToolPresentation,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            input: ToolInput::default(),
            status: ToolStatus::Preparing,
            output_full: None,
            output_profile: None,
            presentation,
            ask_user_response: None,
            model_compactions: Vec::new(),
            duration_ms: None,
            transcript_group_id: None,
            context_visibility: None,

            output_projection: None,
            restored_display_source: None,
            restored_artifact_path: None,
        }
    }

    pub(crate) fn running(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) -> Self {
        Self::from_started(ToolStartedUpdate::from_arguments(
            id,
            name,
            arguments,
            presentation,
        ))
    }

    pub(crate) fn from_started(update: ToolStartedUpdate) -> Self {
        Self {
            id: update.id,
            name: update.name,
            input: update.input,
            status: ToolStatus::Running,
            output_full: None,
            output_profile: None,
            presentation: update.presentation,
            ask_user_response: None,
            model_compactions: Vec::new(),
            duration_ms: None,
            transcript_group_id: None,
            context_visibility: None,

            output_projection: None,
            restored_display_source: None,
            restored_artifact_path: None,
        }
    }

    pub(crate) fn start(&mut self, update: ToolStartedUpdate) {
        self.id = update.id;
        self.name = update.name;
        self.input = update.input;
        self.status = ToolStatus::Running;
        self.presentation = update.presentation;
    }

    pub(crate) fn finish(&mut self, update: &ToolFinishedUpdate) {
        self.status = update.status;
        self.output_full = Some(update.output.clone());
        self.output_profile.clone_from(&update.output_profile);
        self.presentation.clone_from(&update.presentation);
        if let Some(response) = &update.ask_user_response {
            self.ask_user_response = Some(response.clone());
        }
        self.duration_ms = update.duration_ms;
        self.transcript_group_id
            .clone_from(&update.transcript_group_id);
        self.context_visibility
            .clone_from(&update.context_visibility);

        self.output_projection.clone_from(&update.output_projection);
        self.restored_display_source = update.restored_display_source;
        self.restored_artifact_path
            .clone_from(&update.restored_artifact_path);
        for compaction in &update.model_compactions {
            self.add_model_compaction(compaction.clone());
        }
    }

    pub(crate) fn update_partial_arguments(&mut self, partial_json: &str) -> bool {
        let Ok(arguments) = serde_json::from_str(partial_json) else {
            return false;
        };
        let input = ToolInput::from_arguments(&arguments);
        if self.input == input {
            return false;
        }
        self.input = input;
        true
    }

    pub(crate) fn add_model_compaction(&mut self, compaction: ToolResultCompaction) {
        if !self.model_compactions.contains(&compaction) {
            self.model_compactions.push(compaction);
        }
    }

    pub(crate) fn complete_user_request(&mut self, response: AskUserResponse) {
        self.status = ToolStatus::Done;
        self.ask_user_response = Some(response);
    }

    pub(crate) fn set_live_output(&mut self, output: String) -> bool {
        if self.output_full.as_ref() == Some(&output) {
            return false;
        }
        self.output_full = Some(output);
        true
    }

    pub fn output_full(&self) -> Option<&str> {
        self.output_full.as_deref()
    }
}

impl ToolStartedUpdate {
    pub(crate) fn from_arguments(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: &Value,
        presentation: ToolPresentation,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            input: ToolInput::from_arguments(arguments),
            presentation,
        }
    }

    pub(crate) const fn display_kind(&self) -> ToolDisplayKind {
        self.presentation.display_kind
    }
}

impl ToolFinishedUpdate {
    pub(crate) fn from_event(
        id: impl Into<String>,
        name: impl Into<String>,
        output: impl Into<String>,
        is_error: bool,
        output_profile: ToolOutputProfile,
        presentation: ToolPresentation,
        duration: Option<Duration>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            output: output.into(),
            status: if is_error {
                ToolStatus::Error
            } else {
                ToolStatus::Done
            },
            output_profile: Some(output_profile),
            presentation,
            ask_user_response: None,
            duration_ms: duration.map(duration_millis),
            transcript_group_id: None,
            context_visibility: None,

            output_projection: None,
            restored_display_source: None,
            restored_artifact_path: None,
            model_compactions: Vec::new(),
        }
    }

    pub(crate) fn with_persisted_details(
        mut self,
        details: &Value,
        model_text: impl Into<String>,
        artifact_root: Option<&Path>,
    ) -> Self {
        self.transcript_group_id = transcript_group_id_from_details(details);
        self.context_visibility = context_visibility_from_details(details);
        self.ask_user_response = AskUserResponse::from_details(details);

        if let Some(projection) = ToolOutputProjection::from_details(details, model_text) {
            self.restored_artifact_path = projection
                .restored_display_text(artifact_root)
                .artifact_path;
            self.model_compactions = projection
                .reductions
                .iter()
                .map(|reduction| {
                    ToolResultCompaction::from_reduction(
                        &self.id,
                        &self.name,
                        self.output_profile
                            .as_ref()
                            .map_or("generic", ToolOutputProfile::diagnostic_kind),
                        reduction,
                        projection.raw_artifact.as_ref(),
                    )
                })
                .collect();
            self.output_projection = Some(projection);
        }
        self
    }
}

pub(crate) fn turns_from_messages(messages: &[Message]) -> Vec<Turn> {
    turns_from_messages_with_artifact_root(messages, None)
}

fn turns_from_messages_with_artifact_root(
    messages: &[Message],
    artifact_root: Option<&Path>,
) -> Vec<Turn> {
    let mut turns = Vec::new();
    let mut tool_locations = HashMap::new();

    for message in messages {
        match message.role() {
            Role::User => push_user_message_turn(&mut turns, message, artifact_root),
            Role::System => push_text_message_turn(&mut turns, TurnRole::System, message),
            Role::Assistant => {
                let parts = assistant_parts_from_message(message);
                if parts.is_empty() {
                    continue;
                }

                let turn_index = turns.len();
                for (part_index, part) in parts.iter().enumerate() {
                    if let TurnPart::Tool(tool) = part {
                        tool_locations.insert(tool.id.clone(), (turn_index, part_index));
                    }
                }
                turns.push(Turn {
                    role: TurnRole::Assistant,
                    parts,
                });
            }
            Role::ToolResult => {
                apply_tool_result_message(message, &mut turns, &tool_locations, artifact_root);
            }
        }
    }

    mark_interrupted_tools(&mut turns);
    turns
}

#[cfg(test)]
pub(crate) fn turns_from_transcript(
    transcript: &SessionTranscript,
) -> cersei_types::Result<Vec<Turn>> {
    turns_from_transcript_target(transcript, &SessionLeafTarget::Default)
}

#[cfg(test)]
pub(crate) fn turns_from_transcript_target(
    transcript: &SessionTranscript,
    target: &SessionLeafTarget,
) -> cersei_types::Result<Vec<Turn>> {
    let session_id = transcript
        .header
        .as_ref()
        .map_or_else(String::new, |header| header.id.clone());
    let projection = SessionProjectionSnapshot::from_transcript(session_id, 0, transcript, target)?;
    let artifact_root = transcript
        .path
        .as_deref()
        .and_then(Path::parent)
        .and_then(|session_dir| {
            crate::session::tool_output_artifact_dir(session_dir, &projection.session_id).ok()
        });
    Ok(turns_from_display_items_with_artifact_root(
        &projection.session_id,
        &projection.display_items,
        artifact_root.as_deref(),
        None,
    ))
}

pub(crate) fn turns_from_display_items(
    session_id: &str,
    items: &[SessionDisplayItem],
) -> Vec<Turn> {
    turns_from_display_items_with_artifact_root(session_id, items, None, None)
}

pub(crate) fn turns_from_display_items_with_artifact_root(
    session_id: &str,
    items: &[SessionDisplayItem],
    artifact_root: Option<&Path>,
    plan_root: Option<&Path>,
) -> Vec<Turn> {
    let items = items
        .iter()
        .filter_map(|item| transcript_item_from_display_item(session_id, item, plan_root))
        .collect::<Vec<_>>();
    turns_from_transcript_items(&items, artifact_root)
}

#[derive(Debug, Clone)]
enum TranscriptItem {
    Message(Message),
    SubagentCompletions(Vec<cersei_types::PromptCommandSubagentCompletion>),
    PlanReady(PlanReadyPreview),

    PlanArtifactError(String),
    Checkpoint(HistoryCheckpointNotice),
    BranchSummary(String),
}

fn transcript_item_from_display_item(
    session_id: &str,
    item: &SessionDisplayItem,
    plan_root: Option<&Path>,
) -> Option<TranscriptItem> {
    match item {
        SessionDisplayItem::Message(message) => Some(TranscriptItem::Message(message.clone())),
        SessionDisplayItem::SubagentCompletions(completions) => {
            Some(TranscriptItem::SubagentCompletions(completions.clone()))
        }
        SessionDisplayItem::PlanLifecycle(lifecycle) => {
            plan_ready_item_from_lifecycle(session_id, lifecycle, plan_root)
        }
        SessionDisplayItem::Compaction(compaction)
            if compaction.trigger != cersei_memory::SessionCompactionTrigger::Automatic =>
        {
            Some(TranscriptItem::Checkpoint(
                HistoryCheckpointNotice::from_compaction(compaction),
            ))
        }
        SessionDisplayItem::Compaction(_) => None,
        SessionDisplayItem::BranchSummary(summary) => {
            Some(TranscriptItem::BranchSummary(summary.clone()))
        }
    }
}

fn plan_ready_item_from_lifecycle(
    session_id: &str,
    lifecycle: &SessionPlanLifecycle,
    plan_root: Option<&Path>,
) -> Option<TranscriptItem> {
    if lifecycle.status != PlanLifecycleStatus::ReviewPending {
        return None;
    }
    let Some(plan_root) = plan_root else {
        return Some(TranscriptItem::PlanArtifactError(format!(
            "Plan unavailable · {} · session working directory is unavailable",
            lifecycle.artifact.display_name
        )));
    };
    let snapshot = PlanArtifactSnapshot::from_identity(session_id, plan_root, &lifecycle.artifact);
    let item = match PlanStore::load_artifact(&snapshot) {
        Ok(Some(document)) => {
            let mut preview = PlanReadyPreview::from_document(&document);
            if !lifecycle.artifact.display_name.trim().is_empty() {
                preview.name.clone_from(&lifecycle.artifact.display_name);
            }
            TranscriptItem::PlanReady(preview)
        }
        Ok(None) => TranscriptItem::PlanArtifactError(format!(
            "Plan unavailable · {} · file is missing",
            lifecycle.artifact.display_name
        )),
        Err(error) => TranscriptItem::PlanArtifactError(format!(
            "Plan unavailable · {} · {error}",
            lifecycle.artifact.display_name
        )),
    };
    Some(item)
}

fn turns_from_transcript_items(
    items: &[TranscriptItem],
    artifact_root: Option<&Path>,
) -> Vec<Turn> {
    let mut turns = Vec::new();
    let mut messages = Vec::new();

    for item in items {
        match item {
            TranscriptItem::Message(message) => messages.push(message.clone()),
            TranscriptItem::SubagentCompletions(completions) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));

                reconcile_subagent_completions(&mut turns, completions);
                messages.clear();
                turns.extend(completions.iter().map(|completion| Turn {
                    role: TurnRole::System,
                    parts: vec![TurnPart::SubagentCompletion(completion.clone())],
                }));
            }
            TranscriptItem::PlanReady(preview) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));
                messages.clear();
                turns.push(Turn {
                    role: TurnRole::Assistant,
                    parts: vec![TurnPart::PlanReady(preview.clone())],
                });
            }

            TranscriptItem::PlanArtifactError(message) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));
                messages.clear();
                turns.push(Turn::text(TurnRole::System, message.clone()));
            }
            TranscriptItem::Checkpoint(notice) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));
                messages.clear();
                turns.push(Turn {
                    role: TurnRole::System,
                    parts: vec![TurnPart::Checkpoint(notice.clone())],
                });
            }
            TranscriptItem::BranchSummary(summary) => {
                turns.extend(turns_from_messages_with_artifact_root(
                    &messages,
                    artifact_root,
                ));
                messages.clear();
                turns.push(Turn {
                    role: TurnRole::System,
                    parts: vec![TurnPart::BranchSummary(summary.clone())],
                });
            }
        }
    }

    turns.extend(turns_from_messages_with_artifact_root(
        &messages,
        artifact_root,
    ));
    turns
}

fn reconcile_subagent_completions(
    turns: &mut [Turn],
    completions: &[cersei_types::PromptCommandSubagentCompletion],
) {
    for completion in completions {
        let Some(tool) = turns.iter_mut().rev().find_map(|turn| {
            turn.parts.iter_mut().rev().find_map(|part| match part {
                TurnPart::Tool(tool)
                    if matches!(tool.input.subagent, Some(SubagentToolInput::Launch { .. }))
                        && tool
                            .presentation
                            .subagent
                            .as_ref()
                            .is_some_and(|run| run.agent_id == completion.run.agent_id) =>
                {
                    Some(tool)
                }
                _ => None,
            })
        }) else {
            continue;
        };
        tool.presentation.subagent = Some(completion.run.clone());
    }
}

pub(crate) fn push_text_part(parts: &mut Vec<TurnPart>, text: &str) {
    if text.is_empty() {
        return;
    }

    match parts.last_mut() {
        Some(TurnPart::Text(existing)) => existing.push_str(text),
        Some(
            TurnPart::SubagentCompletion(_)
            | TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::Shell(_)
            | TurnPart::Checkpoint(_)
            | TurnPart::BranchSummary(_),
        )
        | None => {
            parts.push(TurnPart::Text(text.to_string()));
        }
    }
}

pub(crate) fn push_thinking_part(parts: &mut Vec<TurnPart>, text: &str, kind: ThinkingKind) {
    if text.is_empty() {
        return;
    }

    match parts.last_mut() {
        Some(TurnPart::Thinking(existing)) if existing.kind == kind => {
            existing.content.push_str(text);
        }
        Some(
            TurnPart::SubagentCompletion(_)
            | TurnPart::Thinking(_)
            | TurnPart::Text(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::Shell(_)
            | TurnPart::Checkpoint(_)
            | TurnPart::BranchSummary(_),
        )
        | None => {
            parts.push(TurnPart::Thinking(ThinkingPart::new(text, kind)));
        }
    }
}

pub(crate) fn find_tool_mut<'a>(
    parts: &'a mut [TurnPart],
    id: &str,
    name: &str,
) -> Option<&'a mut ToolCall> {
    if id.is_empty() {
        return find_tool_matching_first_mut(parts, |tool| {
            tool.name == name && matches!(tool.status, ToolStatus::Preparing | ToolStatus::Running)
        });
    }
    find_tool_matching_mut(parts, |tool| tool.id == id)
}

pub(crate) fn find_preparing_tool_mut<'a>(
    parts: &'a mut [TurnPart],
    id: &str,
    name: &str,
) -> Option<&'a mut ToolCall> {
    find_tool_matching_mut(parts, |tool| {
        tool.status == ToolStatus::Preparing
            && ((!id.is_empty() && tool.id == id) || (tool.id.is_empty() && tool.name == name))
    })
}

pub(crate) fn find_tool_by_id_mut<'a>(
    parts: &'a mut [TurnPart],
    id: &str,
) -> Option<&'a mut ToolCall> {
    find_tool_matching_mut(parts, |tool| tool.id == id)
}

fn find_tool_matching_mut(
    parts: &mut [TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<&mut ToolCall> {
    let index = find_tool_index_rev(parts, matches_tool)?;
    tool_at_mut(parts, index)
}

fn find_tool_matching_first_mut(
    parts: &mut [TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<&mut ToolCall> {
    let index = find_tool_index(parts, matches_tool)?;
    tool_at_mut(parts, index)
}

fn find_tool_index(parts: &[TurnPart], matches_tool: impl Fn(&ToolCall) -> bool) -> Option<usize> {
    parts.iter().position(|part| match part {
        TurnPart::Tool(tool) => matches_tool(tool),
        TurnPart::Text(_)
        | TurnPart::SubagentCompletion(_)
        | TurnPart::Thinking(_)
        | TurnPart::PlanReady(_)
        | TurnPart::WorkDuration(_)
        | TurnPart::Shell(_)
        | TurnPart::Checkpoint(_)
        | TurnPart::BranchSummary(_) => false,
    })
}

fn find_tool_index_rev(
    parts: &[TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<usize> {
    parts.iter().rposition(|part| match part {
        TurnPart::Tool(tool) => matches_tool(tool),
        TurnPart::Text(_)
        | TurnPart::SubagentCompletion(_)
        | TurnPart::Thinking(_)
        | TurnPart::PlanReady(_)
        | TurnPart::WorkDuration(_)
        | TurnPart::Shell(_)
        | TurnPart::Checkpoint(_)
        | TurnPart::BranchSummary(_) => false,
    })
}

fn tool_at_mut(parts: &mut [TurnPart], index: usize) -> Option<&mut ToolCall> {
    match parts.get_mut(index) {
        Some(TurnPart::Tool(tool)) => Some(tool),
        Some(
            TurnPart::Text(_)
            | TurnPart::SubagentCompletion(_)
            | TurnPart::Thinking(_)
            | TurnPart::PlanReady(_)
            | TurnPart::WorkDuration(_)
            | TurnPart::Shell(_)
            | TurnPart::Checkpoint(_)
            | TurnPart::BranchSummary(_),
        )
        | None => None,
    }
}

fn push_user_message_turn(turns: &mut Vec<Turn>, message: &Message, artifact_root: Option<&Path>) {
    let Message::User(user) = message else {
        return;
    };
    let Some(details) = DirectShellMessageDetails::from_details(&user.details) else {
        push_text_message_turn(turns, TurnRole::User, message);
        return;
    };

    let canonical_model_text = message.display_text();
    let fallback = details
        .bounded_output
        .as_deref()
        .unwrap_or(canonical_model_text.as_str());
    let restored = ToolOutputProjection::from_details(&user.details, fallback)
        .map(|projection| projection.restored_display_text(artifact_root));
    let (output, needs_terminal_status) = if let Some(restored) = restored {
        let canonical_only = details.bounded_output.is_none()
            && restored.source == RestoredToolDisplaySource::ModelProjection;
        (restored.text, !canonical_only)
    } else if let Some(bounded_output) = details.bounded_output {
        (bounded_output, true)
    } else {
        (canonical_model_text, false)
    };
    let output = if needs_terminal_status {
        shell_transcript_output(&output, details.terminal_status.as_deref())
    } else {
        output
    };
    turns.push(Turn {
        role: TurnRole::User,
        parts: vec![TurnPart::Shell(ShellTranscript {
            command: details.command,
            output,
            is_error: details.is_error,
            duration_ms: details.duration_ms,
        })],
    });
}

fn push_text_message_turn(turns: &mut Vec<Turn>, role: TurnRole, message: &Message) {
    let content = message.display_text();
    if !content.is_empty() {
        turns.push(Turn::text(role, content));
    }
}

fn assistant_parts_from_message(message: &Message) -> Vec<TurnPart> {
    let mut parts = Vec::new();
    for block in message.content_blocks() {
        match block {
            ContentBlock::Text { text, .. } => push_text_part(&mut parts, &text),
            ContentBlock::Thinking {
                thinking,
                signature,
                kind,
                ..
            } => {
                if thinking.is_empty() && !signature.is_empty() {
                    parts.push(TurnPart::Thinking(ThinkingPart::new(String::new(), kind)));
                } else {
                    push_thinking_part(&mut parts, &thinking, kind);
                }
            }
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } => parts.push(TurnPart::Tool(ToolCall::running(
                id,
                &name,
                &arguments,
                if name == crate::mcp::TOOL_NAME {
                    crate::mcp::McpTool::presentation_for_input(&arguments)
                } else {
                    ToolPresentation::default()
                },
            ))),
            ContentBlock::Image { .. }
            | ContentBlock::DisplayText { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Unknown { .. } => {}
        }
    }
    parts
}

fn apply_tool_result_message(
    message: &Message,
    turns: &mut [Turn],
    tool_locations: &HashMap<String, (usize, usize)>,

    artifact_root: Option<&Path>,
) {
    let Some(tool_result) = message.as_tool_result() else {
        return;
    };
    let Some((turn_index, part_index)) = tool_locations.get(&tool_result.tool_call_id) else {
        return;
    };
    let Some(part) = turns
        .get_mut(*turn_index)
        .and_then(|turn| turn.parts.get_mut(*part_index))
    else {
        return;
    };

    let TurnPart::Tool(tool) = part else {
        return;
    };

    let status = if tool_result.is_error {
        ToolStatus::Error
    } else {
        ToolStatus::Done
    };
    let presentation = ToolPresentation::from_details(&tool_result.details);
    let status = match presentation {
        Some(_) => status,
        None => ToolStatus::MetadataUnavailable,
    };
    // Restored results without typed presentation metadata are explicit failures.

    let output_profile = ToolOutputProfile::from_details(&tool_result.details);
    let projection = ToolOutputProjection::from_details(
        &tool_result.details,
        tool_result.display_content_text(),
    );
    let restored = projection
        .as_ref()
        .map(|projection| projection.restored_display_text(artifact_root));
    let output = restored
        .as_ref()
        .map_or_else(|| message.display_text(), |display| display.text.clone());
    let restored_display_source = restored.as_ref().map(|display| display.source);
    let restored_artifact_path = restored
        .as_ref()
        .and_then(|display| display.artifact_path.clone());
    tool.finish(&ToolFinishedUpdate {
        id: tool_result.tool_call_id.clone(),
        name: tool.name.clone(),
        output,
        status,
        output_profile: output_profile.clone(),
        presentation: presentation.unwrap_or_else(metadata_unavailable_presentation),
        ask_user_response: AskUserResponse::from_details(&tool_result.details),
        duration_ms: duration_ms_from_details(&tool_result.details),
        transcript_group_id: transcript_group_id_from_details(&tool_result.details),
        context_visibility: context_visibility_from_details(&tool_result.details),

        model_compactions: projection.as_ref().map_or_else(Vec::new, |projection| {
            projection
                .reductions
                .iter()
                .map(|reduction| {
                    ToolResultCompaction::from_reduction(
                        &tool_result.tool_call_id,
                        &tool.name,
                        output_profile
                            .as_ref()
                            .map_or("generic", ToolOutputProfile::diagnostic_kind),
                        reduction,
                        projection.raw_artifact.as_ref(),
                    )
                })
                .collect()
        }),
        output_projection: projection,
        restored_display_source,
        restored_artifact_path,
    });
}

fn metadata_unavailable_presentation() -> ToolPresentation {
    ToolPresentation::new(ToolDisplayKind::Generic)
        .with_labels(cersei_tools::ToolDisplayLabels::new().error("Tool metadata unavailable"))
}

fn mark_interrupted_tools(turns: &mut [Turn]) {
    for tool in turns
        .iter_mut()
        .flat_map(|turn| turn.parts.iter_mut())
        .filter_map(|part| match part {
            TurnPart::Tool(tool) => Some(tool),
            _ => None,
        })
        .filter(|tool| matches!(tool.status, ToolStatus::Preparing | ToolStatus::Running))
    {
        tool.status = ToolStatus::Interrupted;
        tool.output_full = Some("Tool interrupted before completion.".to_string());
    }
}

fn duration_ms_from_details(details: &Value) -> Option<u64> {
    details.get("duration_ms").and_then(Value::as_u64)
}

fn transcript_group_id_from_details(details: &Value) -> Option<String> {
    details
        .get("transcript_group_id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(ToString::to_string)
}

fn context_visibility_from_details(details: &Value) -> Option<ToolContextVisibility> {
    let visibility = details.get("context_visibility")?;
    let state = match visibility.get("state")?.as_str()? {
        "full" => ToolContextVisibilityState::Full,
        "hidden" => ToolContextVisibilityState::Hidden,
        _ => return None,
    };
    let source_spans = visibility
        .get("source_spans")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(context_source_span_from_value)
        .collect();
    Some(ToolContextVisibility {
        state,
        source_spans,
        anchors_available: visibility
            .get("anchors_available")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

fn context_source_span_from_value(value: &Value) -> Option<ToolContextSourceSpan> {
    Some(ToolContextSourceSpan {
        path: value.get("path")?.as_str()?.to_string(),
        start_line: value.get("start_line").and_then(Value::as_u64),
        end_line: value.get("end_line").and_then(Value::as_u64),
        anchors_available: value
            .get("anchors_available")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests;
