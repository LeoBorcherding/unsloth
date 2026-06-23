use std::collections::HashMap;
use std::time::Duration;

use cersei::ContextCompactionStatus;
use cersei::events::{ContextCompactionOutcome, ToolResultCompaction};
use cersei::memory::{ProjectedSessionEntry, SessionCompaction, SessionTranscript};
use cersei::prelude::{ContentBlock, Message, Role};
use cersei::tools::ask_user::{AskUserOption, AskUserQuestion};
use cersei::tools::status_update::StatusItem;
use cersei::tools::tool_names::SUBMIT_PLAN;
use cersei::tools::{ToolDisplayKind, ToolOutputProfile, ToolPresentation};
use cersei::types::PlanProposal;
use serde_json::Value;

use crate::plan::{PlanDocument, sections_from_proposal};

const TOOL_INPUT_PREVIEW_CHARS: usize = 80;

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
    Thinking(String),
    Tool(ToolCall),
    PlanReady(PlanReadyPreview),
    Bash(BashTranscript),
    Compaction(ContextCompactionOutcome),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnRole {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BashTranscript {
    pub command: String,
    pub output: String,
    pub is_error: bool,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanReadyPreview {
    pub name: String,
    pub section_title: String,
    pub section_body: String,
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
    pub model_compactions: Vec<ToolResultCompaction>,
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolInput {
    pub summary: String,
    pub question: Option<String>,
    pub ask_questions: Vec<AskUserQuestion>,
    pub path: Option<String>,
    pub search_path: Option<String>,
    pub glob: Option<String>,
    pub pattern: Option<String>,
    pub query: Option<String>,
    pub url: Option<String>,
    pub patch: Option<String>,
    pub patch_paths: Vec<String>,
    pub status_items: Option<Vec<StatusItem>>,
    pub plan_name: Option<String>,
    pub offset: Option<usize>,
    pub limit: Option<usize>,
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
    pub(crate) duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ToolStatus {
    Running,
    Done,
    Error,
}

impl Turn {
    pub fn text_content(&self) -> String {
        self.parts
            .iter()
            .filter_map(|part| match part {
                TurnPart::Text(text) => Some(text.as_str()),
                TurnPart::Thinking(_)
                | TurnPart::Tool(_)
                | TurnPart::PlanReady(_)
                | TurnPart::Bash(_)
                | TurnPart::Compaction(_) => None,
            })
            .collect::<Vec<_>>()
            .join("")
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
        let Some(section) = document.final_section() else {
            return Self {
                name: document.display_name(),
                section_title: "Plan".to_string(),
                section_body: document.markdown.clone(),
            };
        };

        Self {
            name: document.display_name(),
            section_title: section.title.clone(),
            section_body: section.body.clone(),
        }
    }

    pub(crate) fn from_proposal(proposal: &PlanProposal) -> Self {
        let name = proposal.name.trim();
        let name = if name.is_empty() { "plan" } else { name }.to_string();
        let sections = sections_from_proposal(proposal);
        let Some(section) = sections.last() else {
            return Self {
                name,
                section_title: "Plan".to_string(),
                section_body: String::new(),
            };
        };

        Self {
            name,
            section_title: section.title.clone(),
            section_body: section.body.clone(),
        }
    }
}

impl ToolCall {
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
            model_compactions: Vec::new(),
            duration_ms: None,
        }
    }

    pub(crate) fn finish(&mut self, update: &ToolFinishedUpdate) {
        self.status = update.status;
        self.output_full = Some(update.output.clone());
        self.output_profile.clone_from(&update.output_profile);
        self.presentation.clone_from(&update.presentation);
        self.duration_ms = update.duration_ms;
    }

    pub(crate) fn add_model_compaction(&mut self, compaction: ToolResultCompaction) {
        self.model_compactions.push(compaction);
    }

    pub fn output_full(&self) -> Option<&str> {
        self.output_full.as_deref()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveRequest {
    tool: ToolCall,
    current_question_index: usize,
    highlighted_option_indices: Vec<usize>,
    selected_option_indices: Vec<Vec<usize>>,
    answer_committed: Vec<bool>,
    freeform_answers: Vec<String>,
    notes_visible: bool,
}

impl ActiveRequest {
    pub(crate) fn from_tool_start(update: ToolStartedUpdate) -> Self {
        let tool = ToolCall::from_started(update);
        let question_count = tool.input.ask_questions.len();
        Self {
            tool,
            current_question_index: 0,
            highlighted_option_indices: vec![0; question_count],
            selected_option_indices: vec![Vec::new(); question_count],
            answer_committed: vec![false; question_count],
            freeform_answers: vec![String::new(); question_count],
            notes_visible: false,
        }
    }

    pub fn id(&self) -> &str {
        &self.tool.id
    }

    pub fn tool(&self) -> &ToolCall {
        &self.tool
    }

    pub fn title(&self) -> String {
        let questions = &self.tool.input.ask_questions;
        match questions.as_slice() {
            [] => self
                .tool
                .input
                .question
                .clone()
                .unwrap_or_else(|| "Reply to the model".to_string()),
            [question] => question.prompt.clone(),
            _ => format!("Answer {} questions", questions.len()),
        }
    }

    pub fn current_title(&self) -> String {
        let question_count = self.question_count();
        if question_count <= 1 {
            return self.title();
        }
        format!(
            "Question {}/{}",
            self.current_question_index.saturating_add(1),
            question_count
        )
    }

    pub fn current_question_prompt(&self) -> Option<&str> {
        self.current_question()
            .map(|question| question.prompt.as_str())
    }

    pub fn current_question(&self) -> Option<&AskUserQuestion> {
        self.tool
            .input
            .ask_questions
            .get(self.current_question_index)
    }

    pub fn question_count(&self) -> usize {
        self.tool.input.ask_questions.len()
    }

    pub fn current_choices(&self) -> &[AskUserOption] {
        self.current_question()
            .map_or(&[], |question| question.options.as_slice())
    }

    pub fn current_option_count(&self) -> usize {
        self.current_question()
            .map_or(0, |question| question.options.len())
    }

    pub fn current_display_option_count(&self) -> usize {
        let option_count = self.current_option_count();
        if option_count == 0 {
            0
        } else {
            option_count.saturating_add(1)
        }
    }

    pub fn highlighted_option_index(&self) -> usize {
        self.highlighted_option_indices
            .get(self.current_question_index)
            .copied()
            .unwrap_or_default()
    }

    pub fn selected_current_option_indices(&self) -> &[usize] {
        self.selected_option_indices
            .get(self.current_question_index)
            .map_or(&[], Vec::as_slice)
    }

    pub fn highlight_current_option(&mut self, index: usize) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let index = index.min(choice_count.saturating_sub(1));
        if let Some(highlighted) = self
            .highlighted_option_indices
            .get_mut(self.current_question_index)
        {
            if *highlighted == index {
                return false;
            }
            *highlighted = index;
            return true;
        }
        false
    }

    pub fn select_current_option(&mut self, index: usize) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let index = index.min(choice_count.saturating_sub(1));
        let mut changed = self.highlight_current_option(index);

        let allow_multiple = self
            .current_question()
            .is_some_and(|question| question.allow_multiple);
        let option_count = self.current_option_count();
        if let Some(selected) = self
            .selected_option_indices
            .get_mut(self.current_question_index)
        {
            if index >= option_count {
                if !selected.is_empty() {
                    selected.clear();
                    changed = true;
                }
                return changed;
            }
            if allow_multiple {
                if let Some(existing) = selected.iter().position(|selected| *selected == index) {
                    selected.remove(existing);
                } else {
                    selected.push(index);
                    selected.sort_unstable();
                }
                changed = true;
            } else if selected.as_slice() != [index] {
                selected.clear();
                selected.push(index);
                changed = true;
            }
        }
        changed
    }

    pub fn select_highlighted_option(&mut self) -> bool {
        self.select_current_option(self.highlighted_option_index())
    }

    pub fn select_next_current_option(&mut self) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        self.highlight_current_option((self.highlighted_option_index() + 1) % choice_count)
    }

    pub fn select_previous_current_option(&mut self) -> bool {
        let choice_count = self.current_display_option_count();
        if choice_count == 0 {
            return false;
        }
        let next = if self.highlighted_option_index() == 0 {
            choice_count.saturating_sub(1)
        } else {
            self.highlighted_option_index().saturating_sub(1)
        };
        self.highlight_current_option(next)
    }

    pub fn current_question_index(&self) -> usize {
        self.current_question_index
    }

    pub fn move_to_next_question(&mut self) -> bool {
        if self.current_question_index + 1 >= self.question_count() {
            return false;
        }
        self.current_question_index += 1;
        self.notes_visible = false;
        true
    }

    pub fn move_to_previous_question(&mut self) -> bool {
        if self.current_question_index == 0 {
            return false;
        }
        self.current_question_index -= 1;
        self.notes_visible = false;
        true
    }

    pub fn is_on_last_question(&self) -> bool {
        self.current_question_index + 1 >= self.question_count()
    }

    pub fn set_current_freeform_answer(&mut self, answer: String) {
        if let Some(stored) = self.freeform_answers.get_mut(self.current_question_index) {
            *stored = answer;
        }
    }

    pub fn current_freeform_answer(&self) -> &str {
        self.freeform_answers
            .get(self.current_question_index)
            .map_or("", String::as_str)
    }

    pub const fn notes_visible(&self) -> bool {
        self.notes_visible
    }

    pub fn show_notes(&mut self) -> bool {
        if self.notes_visible {
            return false;
        }
        self.notes_visible = true;
        true
    }

    pub fn clear_notes_view(&mut self) -> bool {
        if !self.notes_visible {
            return false;
        }
        self.notes_visible = false;
        true
    }

    pub fn commit_current_answer(&mut self) -> bool {
        let Some(question) = self.current_question() else {
            return false;
        };
        if !question.options.is_empty()
            && self
                .selected_option_indices
                .get(self.current_question_index)
                .is_some_and(Vec::is_empty)
        {
            let highlighted = self.highlighted_option_index();
            if highlighted < question.options.len()
                && let Some(selected) = self
                    .selected_option_indices
                    .get_mut(self.current_question_index)
            {
                selected.push(highlighted);
            }
        }
        let was_committed = self
            .answer_committed
            .get(self.current_question_index)
            .copied()
            .unwrap_or_default();
        if let Some(committed) = self.answer_committed.get_mut(self.current_question_index) {
            *committed = true;
        }
        self.notes_visible = false;
        !was_committed
    }

    pub fn unanswered_count(&self) -> usize {
        self.answer_committed
            .iter()
            .filter(|committed| !**committed)
            .count()
    }

    pub fn all_answers_committed(&self) -> bool {
        self.unanswered_count() == 0
    }

    pub fn first_unanswered_question_index(&self) -> Option<usize> {
        self.answer_committed
            .iter()
            .position(|committed| !*committed)
    }

    pub fn move_to_question(&mut self, index: usize) -> bool {
        if index >= self.question_count() || self.current_question_index == index {
            return false;
        }
        self.current_question_index = index;
        self.notes_visible = false;
        true
    }

    pub fn selected_response(&self) -> Option<String> {
        if self.question_count() == 0 {
            return None;
        }

        let mut lines = Vec::new();
        for (question_index, question) in self.tool.input.ask_questions.iter().enumerate() {
            let mut answers = self
                .selected_option_indices
                .get(question_index)
                .into_iter()
                .flatten()
                .filter_map(|option_index| question.options.get(*option_index))
                .map(|option| option.label.clone())
                .collect::<Vec<_>>();
            if let Some(freeform) = self.freeform_answers.get(question_index) {
                let freeform = freeform.trim();
                if !freeform.is_empty() {
                    answers.push(freeform.to_string());
                }
            }
            if answers.is_empty()
                && self
                    .answer_committed
                    .get(question_index)
                    .copied()
                    .unwrap_or_default()
                && !question.options.is_empty()
            {
                lines.push(format!("{}: None of the above", question.id));
            } else if answers.is_empty() {
                lines.push(format!("{}: ", question.id));
            } else {
                lines.push(format!("{}: {}", question.id, answers.join(", ")));
            }
        }

        Some(lines.join("\n"))
    }
}

impl ToolInput {
    pub(crate) fn from_arguments(arguments: &Value) -> Self {
        let patch = string_argument(arguments, "patch");
        let ask_questions = ask_questions_argument(arguments);
        let question = string_argument(arguments, "question").or_else(|| {
            ask_questions
                .first()
                .map(|question| question.prompt.clone())
        });
        let file_paths = file_paths_argument(arguments);
        let tool_path_arg = string_argument(arguments, "file_path")
            .or_else(|| string_argument(arguments, "path"))
            .or_else(|| single_file_path(&file_paths));
        let search_path = string_argument(arguments, "path");
        let glob = string_argument(arguments, "glob");
        let pattern = string_argument(arguments, "pattern");
        let query = string_argument(arguments, "query");
        let url = string_argument(arguments, "url");
        let plan_name = string_argument(arguments, "name");
        let status_items = status_items_argument(arguments);
        let summary = patch
            .as_deref()
            .and_then(summarize_patch_input)
            .or_else(|| summarize_file_paths(&file_paths))
            .or_else(|| {
                [
                    "command",
                    "file_path",
                    "path",
                    "pattern",
                    "query",
                    "qualified_name",
                    "function_name",
                    "name_pattern",
                    "url",
                    "glob",
                    "name",
                    "question",
                ]
                .iter()
                .find_map(|key| string_argument(arguments, key))
                .map(|value| truncate_chars(&value, TOOL_INPUT_PREVIEW_CHARS))
            })
            .unwrap_or_else(|| truncate_chars(&arguments.to_string(), TOOL_INPUT_PREVIEW_CHARS));
        let patch_paths = patch.as_deref().map(patch_paths).unwrap_or_default();

        Self {
            summary,
            question,
            ask_questions,
            path: tool_path_arg,
            search_path,
            glob,
            pattern,
            query,
            url,
            patch,
            patch_paths,
            status_items,
            plan_name,
            offset: usize_argument(arguments, "offset"),
            limit: usize_argument(arguments, "limit"),
        }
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
            duration_ms: duration.map(duration_millis),
        }
    }

    pub(crate) const fn display_kind(&self) -> ToolDisplayKind {
        self.presentation.display_kind
    }
}

pub(crate) fn turns_from_messages(messages: &[Message]) -> Vec<Turn> {
    let mut turns = Vec::new();
    let mut tool_locations = HashMap::new();

    for message in messages {
        match message.role() {
            Role::User => push_text_message_turn(&mut turns, TurnRole::User, message),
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
            Role::ToolResult => apply_tool_result_message(message, &mut turns, &tool_locations),
        }
    }

    turns
}

pub(crate) fn turns_from_transcript(
    transcript: &SessionTranscript,
) -> cersei::prelude::Result<Vec<Turn>> {
    let projected = transcript.active_projected_entries(None)?;
    let items = projected
        .into_iter()
        .map(|entry| match entry {
            ProjectedSessionEntry::Message(message) => Ok(TranscriptItem::Message(message.message)),
            ProjectedSessionEntry::Compaction(compaction) => Ok(TranscriptItem::Compaction(
                compaction_outcome(&compaction.compaction),
            )),
        })
        .collect::<cersei::prelude::Result<Vec<_>>>()?;
    Ok(turns_from_transcript_items(&items))
}

#[derive(Debug, Clone)]
enum TranscriptItem {
    Message(Message),
    Compaction(ContextCompactionOutcome),
}

fn turns_from_transcript_items(items: &[TranscriptItem]) -> Vec<Turn> {
    let mut turns = Vec::new();
    let mut messages = Vec::new();

    for item in items {
        match item {
            TranscriptItem::Message(message) => messages.push(message.clone()),
            TranscriptItem::Compaction(outcome) => {
                turns.extend(turns_from_messages(&messages));
                messages.clear();
                turns.push(Turn {
                    role: TurnRole::System,
                    parts: vec![TurnPart::Compaction(outcome.clone())],
                });
            }
        }
    }

    turns.extend(turns_from_messages(&messages));
    turns
}

fn compaction_outcome(compaction: &SessionCompaction) -> ContextCompactionOutcome {
    let details = compaction.details.as_ref();
    ContextCompactionOutcome {
        turn: details.and_then(|details| details.turn).unwrap_or_default(),
        tokens_before: compaction.tokens_before,
        tokens_after: details
            .and_then(|details| details.tokens_after)
            .unwrap_or(compaction.tokens_before),
        input_token_estimate: details
            .and_then(|details| details.input_token_estimate)
            .unwrap_or_default(),
        output_token_estimate: details
            .and_then(|details| details.output_token_estimate)
            .unwrap_or_default(),
        messages_before: details
            .and_then(|details| details.messages_before)
            .unwrap_or_default(),
        messages_after: details
            .and_then(|details| details.messages_after)
            .unwrap_or_default(),
        context_window: details
            .and_then(|details| details.context_window)
            .unwrap_or_default(),
        target_tokens_after: details
            .and_then(|details| details.target_tokens_after)
            .unwrap_or_default(),
        retained_message_count: details
            .and_then(|details| details.retained_message_count)
            .unwrap_or(compaction.retained_user_context.len()),
        retained_token_estimate: details
            .and_then(|details| details.retained_token_estimate)
            .unwrap_or_default(),
        status: details
            .and_then(|details| details.status)
            .unwrap_or(ContextCompactionStatus::Succeeded),
        reason: details.and_then(|details| details.reason),
        strategy: details.and_then(|details| details.strategy),
        before_breakdown: details
            .and_then(|details| details.before_breakdown)
            .unwrap_or_default(),
        after_breakdown: details
            .and_then(|details| details.after_breakdown)
            .unwrap_or_default(),
        summary: compaction.summary.clone(),
    }
}

pub(crate) fn push_text_part(parts: &mut Vec<TurnPart>, text: &str) {
    if text.is_empty() {
        return;
    }

    match parts.last_mut() {
        Some(TurnPart::Text(existing)) => existing.push_str(text),
        Some(
            TurnPart::Thinking(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::Bash(_)
            | TurnPart::Compaction(_),
        )
        | None => {
            parts.push(TurnPart::Text(text.to_string()));
        }
    }
}

pub(crate) fn push_thinking_part(parts: &mut Vec<TurnPart>, text: &str) {
    if text.is_empty() {
        return;
    }

    match parts.last_mut() {
        Some(TurnPart::Thinking(existing)) => existing.push_str(text),
        Some(
            TurnPart::Text(_)
            | TurnPart::Tool(_)
            | TurnPart::PlanReady(_)
            | TurnPart::Bash(_)
            | TurnPart::Compaction(_),
        )
        | None => {
            parts.push(TurnPart::Thinking(text.to_string()));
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
            tool.name == name && tool.status == ToolStatus::Running
        });
    }
    find_tool_matching_mut(parts, |tool| tool.id == id)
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
        | TurnPart::Thinking(_)
        | TurnPart::PlanReady(_)
        | TurnPart::Bash(_)
        | TurnPart::Compaction(_) => false,
    })
}

fn find_tool_index_rev(
    parts: &[TurnPart],
    matches_tool: impl Fn(&ToolCall) -> bool,
) -> Option<usize> {
    parts.iter().rposition(|part| match part {
        TurnPart::Tool(tool) => matches_tool(tool),
        TurnPart::Text(_)
        | TurnPart::Thinking(_)
        | TurnPart::PlanReady(_)
        | TurnPart::Bash(_)
        | TurnPart::Compaction(_) => false,
    })
}

fn tool_at_mut(parts: &mut [TurnPart], index: usize) -> Option<&mut ToolCall> {
    match parts.get_mut(index) {
        Some(TurnPart::Tool(tool)) => Some(tool),
        Some(
            TurnPart::Text(_)
            | TurnPart::Thinking(_)
            | TurnPart::PlanReady(_)
            | TurnPart::Bash(_)
            | TurnPart::Compaction(_),
        )
        | None => None,
    }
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
            ContentBlock::Text { text } => push_text_part(&mut parts, &text),
            ContentBlock::Thinking { thinking, .. } => push_thinking_part(&mut parts, &thinking),
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } => parts.push(TurnPart::Tool(ToolCall::running(
                id,
                name,
                &arguments,
                ToolPresentation::default(),
            ))),
            ContentBlock::Image { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::Unknown { .. } => {}
        }
    }
    parts
}

fn apply_tool_result_message(
    message: &Message,
    turns: &mut [Turn],
    tool_locations: &HashMap<String, (usize, usize)>,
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

    let preview = match part {
        TurnPart::Tool(tool)
            if tool.name == SUBMIT_PLAN
                && tool_result.tool_name == SUBMIT_PLAN
                && !tool_result.is_error =>
        {
            plan_ready_preview_from_details(&tool_result.details)
        }
        TurnPart::Tool(_) => None,
        TurnPart::Text(_)
        | TurnPart::Thinking(_)
        | TurnPart::PlanReady(_)
        | TurnPart::Bash(_)
        | TurnPart::Compaction(_) => return,
    };
    if let Some(preview) = preview {
        *part = TurnPart::PlanReady(preview);
        return;
    }

    let TurnPart::Tool(tool) = part else {
        return;
    };

    let status = if tool_result.is_error {
        ToolStatus::Error
    } else {
        ToolStatus::Done
    };
    tool.finish(&ToolFinishedUpdate {
        id: tool_result.tool_call_id.clone(),
        name: tool.name.clone(),
        output: message.display_text(),
        status,
        output_profile: ToolOutputProfile::from_details(&tool_result.details),
        presentation: ToolPresentation::from_details(&tool_result.details).unwrap_or_default(),
        duration_ms: duration_ms_from_details(&tool_result.details),
    });
}

fn plan_ready_preview_from_details(details: &Value) -> Option<PlanReadyPreview> {
    cersei::tools::submit_plan::proposal_from_details(details)
        .map(|proposal| PlanReadyPreview::from_proposal(&proposal))
}

fn duration_ms_from_details(details: &Value) -> Option<u64> {
    const DURATION_KEYS: &[&str] = &["duration_ms", "durationMs"];

    DURATION_KEYS
        .iter()
        .find_map(|key| details.get(*key).and_then(Value::as_u64))
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn summarize_patch_input(patch: &str) -> Option<String> {
    patch_paths(patch)
        .into_iter()
        .next()
        .or_else(|| Some("unified diff".to_string()))
}

fn patch_paths(patch: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch.lines() {
        let Some(file_path) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
            .or_else(|| line.strip_prefix("*** Update File: "))
            .or_else(|| line.strip_prefix("*** Add File: "))
            .or_else(|| line.strip_prefix("*** Delete File: "))
            .map(clean_patch_path)
            .filter(|path| !path.is_empty() && *path != "/dev/null")
        else {
            continue;
        };
        if !paths.iter().any(|existing| existing == file_path) {
            paths.push(file_path.to_string());
        }
    }
    paths
}

fn clean_patch_path(path: &str) -> &str {
    let path = path.split('\t').next().unwrap_or(path);
    path.strip_prefix("b/")
        .or_else(|| path.strip_prefix("a/"))
        .unwrap_or(path)
}

fn file_paths_argument(arguments: &Value) -> Vec<String> {
    arguments
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|file| file.get("path").and_then(Value::as_str))
        .filter(|path| !path.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn single_file_path(paths: &[String]) -> Option<String> {
    match paths {
        [path] => Some(path.clone()),
        [] | [_, ..] => None,
    }
}

fn summarize_file_paths(paths: &[String]) -> Option<String> {
    match paths {
        [] => None,
        [path] => Some(path.clone()),
        paths => Some(format!("{} files", paths.len())),
    }
}

fn string_argument(arguments: &Value, key: &str) -> Option<String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn usize_argument(arguments: &Value, key: &str) -> Option<usize> {
    arguments
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn status_items_argument(arguments: &Value) -> Option<Vec<StatusItem>> {
    serde_json::from_value(arguments.get("items")?.clone()).ok()
}

fn ask_questions_argument(arguments: &Value) -> Vec<AskUserQuestion> {
    serde_json::from_value(arguments.get("questions").cloned().unwrap_or(Value::Null))
        .unwrap_or_default()
}

fn truncate_chars(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cersei::types::{PlanDeliveryStage, PlanTab, ToolResultContent};

    fn tool_part(part: &TurnPart) -> &ToolCall {
        match part {
            TurnPart::Tool(tool) => tool,
            TurnPart::Text(_)
            | TurnPart::Thinking(_)
            | TurnPart::PlanReady(_)
            | TurnPart::Bash(_)
            | TurnPart::Compaction(_) => {
                panic!("expected tool part");
            }
        }
    }

    fn submitted_plan(name: &str) -> PlanProposal {
        PlanProposal {
            name: name.to_string(),
            tabs: vec![
                PlanTab {
                    title: "Requirements".to_string(),
                    body: "Show the restored plan preview.".to_string(),
                },
                PlanTab {
                    title: "Testing".to_string(),
                    body: "Reload the transcript.".to_string(),
                },
            ],
            delivery_steps: vec![PlanDeliveryStage {
                title: "Replay preview".to_string(),
                body: "Project structured history into the inline preview.".to_string(),
            }],
        }
    }

    fn submitted_plan_details(name: &str) -> Value {
        let plan = submitted_plan(name);
        let proposal_tabs = plan.tabs.len();
        let delivery_stages = plan.delivery_steps.len();
        serde_json::json!({
            "tool": SUBMIT_PLAN,
            "plan": plan,
            "proposal_tabs": proposal_tabs,
            "delivery_stages": delivery_stages
        })
    }

    #[test]
    fn turns_from_messages_pairs_tool_result_to_original_tool_call() {
        let turns = turns_from_messages(&[
            Message::assistant_blocks(vec![
                ContentBlock::Text {
                    text: "before".to_string(),
                },
                ContentBlock::ToolCall {
                    id: "tool-1".to_string(),
                    name: "Bash".to_string(),
                    arguments: serde_json::json!({ "command": "echo ok" }),
                    provider_data: serde_json::Value::Null,
                },
                ContentBlock::Text {
                    text: "after".to_string(),
                },
            ]),
            Message::tool_result("tool-1", "Bash", "ok", false),
        ]);

        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].parts.len(), 3);
        assert!(matches!(turns[0].parts[0], TurnPart::Text(_)));
        let tool = tool_part(&turns[0].parts[1]);
        assert_eq!(tool.input.summary, "echo ok");
        assert_eq!(tool.status, ToolStatus::Done);
        assert_eq!(tool.output_full(), Some("ok"));
        assert!(matches!(turns[0].parts[2], TurnPart::Text(_)));
    }

    #[test]
    fn turns_from_messages_projects_structured_submit_plan_to_preview() {
        let turns = turns_from_messages(&[
            Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "plan-1".to_string(),
                name: SUBMIT_PLAN.to_string(),
                arguments: serde_json::json!({ "name": "Reloaded plan" }),
                provider_data: serde_json::Value::Null,
            }]),
            Message::tool_result_with_details(
                "plan-1",
                SUBMIT_PLAN,
                ToolResultContent::Text("Plan submitted".to_string()),
                false,
                submitted_plan_details("Reloaded plan"),
            ),
        ]);

        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].parts.len(), 1);
        let TurnPart::PlanReady(preview) = &turns[0].parts[0] else {
            panic!("structured submit_plan history should render a plan preview");
        };
        assert_eq!(preview.name, "Reloaded plan");
        assert_eq!(preview.section_title, "Delivery Plan");
        assert!(preview.section_body.contains("1. Replay preview"));
    }

    #[test]
    fn tool_input_keeps_structured_status_preview() {
        let turns =
            turns_from_messages(&[Message::assistant_blocks(vec![ContentBlock::ToolCall {
                id: "status-1".to_string(),
                name: cersei::tools::tool_names::UPDATE_STATUS.to_string(),
                arguments: serde_json::json!({
                    "items": [
                        {"step": "Inspect Python package", "status": "in_progress"}
                    ]
                }),
                provider_data: serde_json::Value::Null,
            }])]);

        let tool = tool_part(&turns[0].parts[0]);
        let items = tool
            .input
            .status_items
            .as_ref()
            .expect("status input should be parsed");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].step, "Inspect Python package");
    }

    #[test]
    fn tool_input_summarizes_files_array_paths() {
        let input = ToolInput::from_arguments(&serde_json::json!({
            "files": [{
                "path": "sample.txt",
                "edits": [{
                    "edit_type": "replace",
                    "anchor": "Anchor§old",
                    "end_anchor": "Anchor§old",
                    "text": "new"
                }]
            }]
        }));

        assert_eq!(input.summary, "sample.txt");
        assert_eq!(input.path.as_deref(), Some("sample.txt"));
    }

    #[test]
    fn tool_input_summarizes_multiple_files_array_paths() {
        let input = ToolInput::from_arguments(&serde_json::json!({
            "files": [
                {"path": "a.txt", "edits": []},
                {"path": "b.txt", "edits": []}
            ]
        }));

        assert_eq!(input.summary, "2 files");
        assert!(input.path.is_none());
    }

    #[test]
    fn user_messages_replay_verbatim() {
        let turns = turns_from_messages(&[Message::user(
            "tell me about this\n\n[system hint: old polluted analysis guidance]",
        )]);

        assert_eq!(
            turns[0].text_content(),
            "tell me about this\n\n[system hint: old polluted analysis guidance]"
        );
    }

    #[test]
    fn turns_from_transcript_renders_projected_compaction_entry() {
        let transcript = SessionTranscript {
            entries: vec![
                cersei::memory::SessionEntry::new_message(
                    "old".to_string(),
                    None,
                    "2026-06-02T08:23:49.000Z".to_string(),
                    Message::user("old request"),
                ),
                cersei::memory::SessionEntry::new_message(
                    "kept".to_string(),
                    Some("old".to_string()),
                    "2026-06-02T08:23:50.000Z".to_string(),
                    Message::assistant("kept answer"),
                ),
                cersei::memory::SessionEntry::new_compaction(
                    "compact".to_string(),
                    Some("kept".to_string()),
                    "2026-06-02T08:23:51.000Z".to_string(),
                    SessionCompaction {
                        summary: "latest summary".to_string(),
                        retained_user_context: vec![Message::user("kept request")],
                        tokens_before: 120,
                        details: Some(cersei::memory::SessionCompactionDetails {
                            status: Some(ContextCompactionStatus::Succeeded),
                            messages_before: Some(3),
                            messages_after: Some(2),
                            file_ledger: Some("- Read: crates/lib.rs:1-5".to_string()),
                            ..Default::default()
                        }),
                    },
                ),
            ],
            ..Default::default()
        };

        let turns = turns_from_transcript(&transcript).expect("transcript should render");

        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].role, TurnRole::User);
        assert_eq!(turns[0].text_content(), "kept request");
        let TurnPart::Compaction(outcome) = &turns[1].parts[0] else {
            panic!("second turn should be compaction");
        };
        assert_eq!(turns[1].role, TurnRole::System);
        assert_eq!(outcome.summary, "latest summary");
        assert_eq!(outcome.tokens_before, 120);
        assert_eq!(outcome.messages_after, 2);
    }
}
