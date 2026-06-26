use std::collections::{HashMap, HashSet};

use cersei_tools::{FileChangeProfile, FileReadEntry, ToolOutputProfile};
use cersei_types::{ContentBlock, Message, ToolResultContent};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    Agent,
    context_analyzer::ContextAnalysis,
    contract::ContractNudge,
    events::{ToolResultCompaction, ToolResultCompactionStage},
    turn_mode::ModeSelection,
};

use super::{context_events::request_context_analysis, request, tool_output};

pub(super) const CONTEXT_VISIBILITY_DETAILS_KEY: &str = "context_visibility";
pub(super) const TRANSCRIPT_GROUP_ID_DETAILS_KEY: &str = "transcript_group_id";
pub(super) const DURATION_MS_DETAILS_KEY: &str = "duration_ms";

const SOURCE_CONTEXT_PERCENT: u64 = 6;
const CHARS_PER_TOKEN: u64 = 4;
const PERCENT_SCALE: u64 = 100;
const MIN_SOURCE_VISIBLE_CHARS: usize = 64_000;
const MAX_SOURCE_VISIBLE_CHARS: usize = 256_000;
const SMALL_RANGED_READ_CHARS: usize = 32 * 1024;
const SOURCE_PREVIEW_HEAD_LINES: usize = 80;
const SOURCE_PREVIEW_TAIL_LINES: usize = 80;
const GENERIC_VISIBLE_CHARS: usize = 20_000;
const GENERIC_HEAD_PERCENT: usize = 70;
const GENERIC_TAIL_PERCENT: usize = 20;
const PROTECTED_ANCHORED_PATHS: usize = 8;
const HARD_TOOL_RESULT_CONTEXT_PERCENT: u64 = 50;

pub(super) struct ContextManager<'a> {
    agent: &'a Agent,
}

pub(super) struct ContextRequestFrame {
    pub(super) request_bundle: request::CompletionRequestBundle,
    pub(super) analysis: ContextAnalysis,
    pub(super) outcome: ContextFrameOutcome,
}

#[derive(Debug, Clone, Default)]
pub(super) struct ContextFrameOutcome {
    pub(super) compactions: Vec<ToolResultCompaction>,
    pub(super) visible_anchored_reads: Vec<VisibleAnchoredRead>,
    pub(super) tool_rounds: Vec<ContextToolRound>,
    pub(super) visibility_updates: Vec<ContextVisibilityUpdate>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ContextToolRound {
    pub(super) assistant_index: usize,
    pub(super) result_indices: Vec<usize>,
    pub(super) tool_call_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VisibleAnchoredRead {
    pub(super) path: String,
    pub(super) tool_call_id: String,
    pub(super) content_fingerprint: String,
    pub(super) visible_fingerprint: String,
    pub(super) anchor_words: HashSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ContextVisibilityUpdate {
    pub(super) tool_call_id: String,
    pub(super) visibility: ContextVisibility,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum ContextVisibilityState {
    Full,
    Preview,
    Hidden,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct ContextVisibility {
    pub state: ContextVisibilityState,
    pub source_spans: Vec<VisibleSourceSpan>,
    pub anchors_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visible_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted_ranges: Vec<OmittedSourceRange>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct VisibleSourceSpan {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
    pub anchors_available: bool,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct OmittedSourceRange {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
}

struct ContextLedger {
    protected_indices: HashSet<usize>,
    visible_anchored_reads: Vec<VisibleAnchoredRead>,
}

struct SourceVisibilityPolicy {
    visible_chars: usize,
}

impl<'a> ContextManager<'a> {
    pub(super) const fn new(agent: &'a Agent) -> Self {
        Self { agent }
    }

    pub(super) fn build_request(
        &self,
        nudges: &[ContractNudge],
        selection: &ModeSelection,
    ) -> ContextRequestFrame {
        let transcript_messages = self.agent.conversation.messages.lock().clone();
        let preliminary = request::build_completion_request_with_nudges(
            self.agent,
            transcript_messages,
            nudges.to_vec(),
            selection,
        );
        let context_window = self.agent.provider.context_window(&preliminary.model);
        let (messages, outcome) = self.frame_messages(preliminary.request.messages, context_window);
        self.persist_visibility_updates(&outcome.visibility_updates);
        let request_bundle = request::build_completion_request_with_nudges(
            self.agent,
            messages,
            nudges.to_vec(),
            selection,
        );
        let analysis = request_context_analysis(&request_bundle.request);

        ContextRequestFrame {
            request_bundle,
            analysis,
            outcome,
        }
    }

    fn frame_messages(
        &self,
        mut messages: Vec<Message>,
        context_window: u64,
    ) -> (Vec<Message>, ContextFrameOutcome) {
        let mut outcome = ContextFrameOutcome::default();
        let mut rounds = ContextToolRound::from_messages(&messages);
        outcome.tool_rounds.clone_from(&rounds);

        let protected_round_indices = protected_tool_round_result_indices(&rounds);
        let policy = SourceVisibilityPolicy::new(context_window);
        outcome
            .compactions
            .extend(policy.apply_source_visibility(&mut messages));

        let ledger = ContextLedger::from_messages(&messages, &protected_round_indices);
        outcome.compactions.extend(self.apply_value_pruning(
            &mut messages,
            &ledger,
            context_window,
        ));

        let repair = ensure_tool_results_follow_tool_use(&mut messages);
        if repair.repaired {
            outcome.compactions.push(repair_compaction());
        }
        rounds = ContextToolRound::from_messages(&messages);
        let final_ledger =
            ContextLedger::from_messages(&messages, &protected_tool_round_result_indices(&rounds));
        outcome
            .visible_anchored_reads
            .clone_from(&final_ledger.visible_anchored_reads);
        outcome.tool_rounds = rounds;
        outcome.visibility_updates = context_visibility_updates_from_messages(&messages);
        (messages, outcome)
    }

    fn persist_visibility_updates(&self, updates: &[ContextVisibilityUpdate]) {
        if updates.is_empty() {
            return;
        }
        let updates = updates
            .iter()
            .map(|update| (update.tool_call_id.as_str(), &update.visibility))
            .collect::<HashMap<_, _>>();
        let mut messages = self.agent.conversation.messages.lock();
        for message in messages.iter_mut() {
            let Message::ToolResult(result) = message else {
                continue;
            };
            let Some(visibility) = updates.get(result.tool_call_id.as_str()) else {
                continue;
            };
            write_context_visibility(&mut result.details, (*visibility).clone());
        }
    }

    fn apply_value_pruning(
        &self,
        messages: &mut [Message],
        ledger: &ContextLedger,
        context_window: u64,
    ) -> Vec<ToolResultCompaction> {
        let total = tool_result_chars(messages);
        let mut compactions = Vec::new();
        if total > self.agent.runtime.tool_result_budget {
            let mut freed = 0usize;
            let target = total.saturating_sub(self.agent.runtime.tool_result_budget);
            for tier in [PruneTier::Generic, PruneTier::Retrieval, PruneTier::Source] {
                for (index, message) in messages.iter_mut().enumerate() {
                    if freed >= target {
                        break;
                    }
                    if ledger.protected_indices.contains(&index) {
                        continue;
                    }
                    let Some(compaction) = compact_tool_result_for_pruning(message, tier, false)
                    else {
                        continue;
                    };
                    freed = freed.saturating_add(compaction.saved_bytes());
                    compactions.push(compaction);
                }
            }
            if freed < target {
                for tier in [PruneTier::Generic, PruneTier::Retrieval, PruneTier::Source] {
                    for (index, message) in messages.iter_mut().enumerate() {
                        if freed >= target {
                            break;
                        }
                        if ledger.protected_indices.contains(&index) {
                            continue;
                        }
                        let Some(compaction) = compact_tool_result_for_pruning(message, tier, true)
                        else {
                            continue;
                        };
                        freed = freed.saturating_add(compaction.saved_bytes());
                        compactions.push(compaction);
                    }
                }
            }
        }
        if context_window > 0 {
            compactions.extend(apply_hard_pressure_pruning(
                messages,
                hard_tool_result_budget_chars(context_window),
                &ledger.protected_indices,
            ));
        }
        compactions
    }
}

impl ContextToolRound {
    fn from_messages(messages: &[Message]) -> Vec<Self> {
        let mut rounds = Vec::new();
        let mut index = 0usize;
        while index < messages.len() {
            let tool_call_ids = assistant_tool_call_ids(&messages[index]);
            if tool_call_ids.is_empty() {
                index = index.saturating_add(1);
                continue;
            }

            let assistant_index = index;
            index = index.saturating_add(1);
            let mut result_indices = Vec::new();
            while matches!(messages.get(index), Some(Message::ToolResult(_))) {
                result_indices.push(index);
                index = index.saturating_add(1);
            }
            rounds.push(Self {
                assistant_index,
                result_indices,
                tool_call_ids,
            });
        }
        rounds
    }
}

impl ContextLedger {
    fn from_messages(messages: &[Message], protected_round_indices: &HashSet<usize>) -> Self {
        let mut protected_indices = protected_round_indices.clone();
        let mut visible_anchored_reads = Vec::new();
        let mut seen_paths = HashSet::new();

        for (index, message) in messages.iter().enumerate().rev() {
            let Message::ToolResult(result) = message else {
                continue;
            };
            if result.is_error {
                continue;
            }

            for read in visible_anchor_reads_from_result(result) {
                if !seen_paths.insert(read.path.clone()) {
                    continue;
                }
                protected_indices.insert(index);
                visible_anchored_reads.push(read);
                if visible_anchored_reads.len() >= PROTECTED_ANCHORED_PATHS {
                    return Self {
                        protected_indices,
                        visible_anchored_reads,
                    };
                }
            }
        }

        Self {
            protected_indices,
            visible_anchored_reads,
        }
    }
}

fn visible_anchor_reads_from_result(
    result: &cersei_types::ToolResultMessage,
) -> Vec<VisibleAnchoredRead> {
    match ToolOutputProfile::from_details(&result.details) {
        Some(ToolOutputProfile::FileRead(_))
            if result.tool_name == cersei_tools::tool_names::READ_FILE =>
        {
            visible_anchor_reads_from_file_read(result)
        }
        Some(ToolOutputProfile::FileChange(profile)) => {
            visible_anchor_reads_from_file_change(result, &profile)
        }
        Some(
            ToolOutputProfile::Generic
            | ToolOutputProfile::Retrieval(_)
            | ToolOutputProfile::FileRead(_),
        )
        | None => Vec::new(),
    }
}

fn visible_anchor_reads_from_file_read(
    result: &cersei_types::ToolResultMessage,
) -> Vec<VisibleAnchoredRead> {
    let Some(visibility) = context_visibility_from_details(&result.details) else {
        return Vec::new();
    };
    if !visibility.anchors_available {
        return Vec::new();
    }
    let anchor_words_by_path =
        visible_anchor_words_by_path(&tool_result_content_text(&result.content));
    visibility
        .source_spans
        .iter()
        .filter(|span| span.anchors_available)
        .filter_map(|span| {
            let anchor_words = anchor_words_by_path.get(&span.path).cloned().or_else(|| {
                (visibility.source_spans.len() == 1)
                    .then(|| unsectioned_anchor_words(&tool_result_content_text(&result.content)))
            })?;
            if anchor_words.is_empty() {
                return None;
            }
            Some(VisibleAnchoredRead {
                path: span.path.clone(),
                tool_call_id: result.tool_call_id.clone(),
                content_fingerprint: visibility
                    .content_fingerprint
                    .clone()
                    .unwrap_or_else(|| span.content_fingerprint.clone()),
                visible_fingerprint: visibility
                    .visible_fingerprint
                    .clone()
                    .unwrap_or_else(|| span.content_fingerprint.clone()),
                anchor_words,
            })
        })
        .collect()
}

fn visible_anchor_reads_from_file_change(
    result: &cersei_types::ToolResultMessage,
    profile: &FileChangeProfile,
) -> Vec<VisibleAnchoredRead> {
    let content = tool_result_content_text(&result.content);
    let visible_fingerprint = sha256_hex(content.as_bytes());
    visible_anchor_words_for_file_change(profile, &content)
        .into_iter()
        .filter(|(_path, anchor_words)| !anchor_words.is_empty())
        .map(|(path, anchor_words)| VisibleAnchoredRead {
            path,
            tool_call_id: result.tool_call_id.clone(),
            content_fingerprint: visible_fingerprint.clone(),
            visible_fingerprint: visible_fingerprint.clone(),
            anchor_words,
        })
        .collect()
}

impl SourceVisibilityPolicy {
    fn new(context_window: u64) -> Self {
        if context_window == 0 {
            return Self {
                visible_chars: usize::MAX,
            };
        }
        let budget = context_window
            .saturating_mul(CHARS_PER_TOKEN)
            .saturating_mul(SOURCE_CONTEXT_PERCENT)
            / PERCENT_SCALE;
        let visible_chars = usize::try_from(budget)
            .unwrap_or(usize::MAX)
            .clamp(MIN_SOURCE_VISIBLE_CHARS, MAX_SOURCE_VISIBLE_CHARS);
        Self { visible_chars }
    }

    fn apply_source_visibility(&self, messages: &mut [Message]) -> Vec<ToolResultCompaction> {
        messages
            .iter_mut()
            .filter_map(|message| self.apply_source_visibility_to_message(message))
            .collect()
    }

    fn apply_source_visibility_to_message(
        &self,
        message: &mut Message,
    ) -> Option<ToolResultCompaction> {
        let Message::ToolResult(tool_result) = message else {
            return None;
        };
        if tool_result.tool_name != cersei_tools::tool_names::READ_FILE || tool_result.is_error {
            return None;
        }
        let Some(ToolOutputProfile::FileRead(profile)) =
            ToolOutputProfile::from_details(&tool_result.details)
        else {
            return None;
        };

        let text = tool_result_content_text(&tool_result.content);
        if sha256_hex(text.as_bytes()) != profile.content_fingerprint {
            if context_visibility_from_details(&tool_result.details)
                .is_none_or(|visibility| visibility.state == ContextVisibilityState::Full)
            {
                write_context_visibility(
                    &mut tool_result.details,
                    preview_source_visibility(&profile, &text),
                );
            }
            return None;
        }
        if text.len() <= self.visible_chars || is_small_ranged_read(&profile, text.len()) {
            write_context_visibility(
                &mut tool_result.details,
                full_source_visibility(&profile, &text),
            );
            return None;
        }

        let preview = source_preview(&profile, &text);
        let original_len = text.len();
        let preview_len = preview.content.len();
        if preview_len >= original_len {
            write_context_visibility(
                &mut tool_result.details,
                full_source_visibility(&profile, &text),
            );
            return None;
        }

        tool_result.content = ToolResultContent::Text(preview.content);
        write_context_visibility(&mut tool_result.details, preview.visibility);
        tool_output::log_tool_result_compaction(
            &tool_result.tool_name,
            original_len,
            preview_len,
            "source-preview-cap",
            "file_read",
        );
        Some(
            ToolResultCompaction::new(
                ToolResultCompactionStage::ContextFrame,
                &tool_result.tool_name,
                original_len,
                preview_len,
                "source-preview-cap",
                "file_read",
            )
            .with_tool_call_id(&tool_result.tool_call_id),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PruneTier {
    Generic,
    Retrieval,
    Source,
}

fn compact_tool_result_for_pruning(
    message: &mut Message,
    tier: PruneTier,
    aggressive: bool,
) -> Option<ToolResultCompaction> {
    let Message::ToolResult(tool_result) = message else {
        return None;
    };
    let current = tool_result_content_text(&tool_result.content);
    if current.len() <= GENERIC_VISIBLE_CHARS && !aggressive {
        return None;
    }
    let profile = ToolOutputProfile::from_details(&tool_result.details).unwrap_or_default();
    if !prune_tier_matches(tier, &profile) {
        return None;
    }

    let (replacement, strategy) = match &profile {
        ToolOutputProfile::Generic if aggressive => (
            generic_hidden_replacement(&tool_result.tool_name),
            "tool-round-budget",
        ),
        ToolOutputProfile::Generic => (generic_preview(&current), "tool-round-budget"),
        ToolOutputProfile::Retrieval(_) | ToolOutputProfile::FileChange(_) => profile
            .compact_replacement(&tool_result.tool_name, 4)
            .map(|replacement| (replacement, "tool-round-budget"))?,
        ToolOutputProfile::FileRead(_) => profile
            .compact_replacement(&tool_result.tool_name, 4)
            .map(|replacement| (replacement, "source-visible-budget"))?,
    };
    if replacement.len() >= current.len() {
        return None;
    }

    let original_len = current.len();
    let replacement_len = replacement.len();
    let profile_kind = profile.diagnostic_kind();
    tool_result.content = ToolResultContent::Text(replacement);
    if matches!(
        profile,
        ToolOutputProfile::FileRead(_) | ToolOutputProfile::FileChange(_)
    ) {
        write_context_visibility(&mut tool_result.details, hidden_source_visibility(&profile));
    }
    tool_output::log_tool_result_compaction(
        &tool_result.tool_name,
        original_len,
        replacement_len,
        strategy,
        profile_kind,
    );
    Some(
        ToolResultCompaction::new(
            ToolResultCompactionStage::ContextFrame,
            &tool_result.tool_name,
            original_len,
            replacement_len,
            strategy,
            profile_kind,
        )
        .with_tool_call_id(&tool_result.tool_call_id),
    )
}

fn apply_hard_pressure_pruning(
    messages: &mut [Message],
    hard_budget_chars: usize,
    protected_indices: &HashSet<usize>,
) -> Vec<ToolResultCompaction> {
    let mut current_total = tool_result_chars(messages);
    if current_total <= hard_budget_chars {
        return Vec::new();
    }

    let mut compactions = Vec::new();
    for tier in [PruneTier::Generic, PruneTier::Retrieval, PruneTier::Source] {
        for (index, message) in messages.iter_mut().enumerate() {
            if current_total <= hard_budget_chars {
                return compactions;
            }
            if protected_indices.contains(&index) {
                continue;
            }
            let Some(compaction) = compact_tool_result_for_pruning(message, tier, false) else {
                continue;
            };
            current_total = current_total.saturating_sub(compaction.saved_bytes());
            compactions.push(compaction);
        }
    }
    for tier in [PruneTier::Generic, PruneTier::Retrieval, PruneTier::Source] {
        for (index, message) in messages.iter_mut().enumerate() {
            if current_total <= hard_budget_chars {
                return compactions;
            }
            if protected_indices.contains(&index) {
                continue;
            }
            let Some(compaction) = compact_tool_result_for_pruning(message, tier, true) else {
                continue;
            };
            current_total = current_total.saturating_sub(compaction.saved_bytes());
            compactions.push(compaction);
        }
    }
    compactions
}

fn hard_tool_result_budget_chars(context_window: u64) -> usize {
    let budget = context_window
        .saturating_mul(CHARS_PER_TOKEN)
        .saturating_mul(HARD_TOOL_RESULT_CONTEXT_PERCENT)
        / PERCENT_SCALE;
    usize::try_from(budget).unwrap_or(usize::MAX)
}

fn prune_tier_matches(tier: PruneTier, profile: &ToolOutputProfile) -> bool {
    matches!(
        (tier, profile),
        (PruneTier::Generic, ToolOutputProfile::Generic)
            | (PruneTier::Retrieval, ToolOutputProfile::Retrieval(_))
            | (
                PruneTier::Source,
                ToolOutputProfile::FileRead(_) | ToolOutputProfile::FileChange(_),
            )
    )
}

#[derive(Debug, Default)]
struct RepairOutcome {
    repaired: bool,
}

fn ensure_tool_results_follow_tool_use(messages: &mut Vec<Message>) -> RepairOutcome {
    let mut repaired = false;
    let original = std::mem::take(messages);
    let mut repaired_messages = Vec::with_capacity(original.len());
    let mut original = original.into_iter().peekable();

    while let Some(message) = original.next() {
        let tool_calls = assistant_tool_calls(&message);
        if tool_calls.is_empty() {
            if matches!(message, Message::ToolResult(_)) {
                repaired = true;
            } else {
                repaired_messages.push(message);
            }
            continue;
        }

        repaired_messages.push(message);

        let mut following_results = Vec::new();
        while matches!(original.peek(), Some(Message::ToolResult(_))) {
            let Some(Message::ToolResult(result)) = original.next() else {
                break;
            };
            following_results.push(result);
        }

        let mut by_id = following_results
            .into_iter()
            .map(|result| (result.tool_call_id.clone(), result))
            .collect::<HashMap<_, _>>();
        for (tool_call_id, tool_name) in tool_calls {
            if let Some(result) = by_id.remove(&tool_call_id) {
                repaired_messages.push(Message::ToolResult(result));
            } else {
                repaired = true;
                repaired_messages.push(Message::tool_result(
                    tool_call_id,
                    tool_name,
                    "Tool result unavailable after context repair.",
                    true,
                ));
            }
        }
        if !by_id.is_empty() {
            repaired = true;
        }
    }

    *messages = repaired_messages;
    RepairOutcome { repaired }
}

fn repair_compaction() -> ToolResultCompaction {
    ToolResultCompaction::new(
        ToolResultCompactionStage::ContextFrame,
        "context",
        0,
        0,
        "tool-round-repaired",
        "repair",
    )
}

fn protected_tool_round_result_indices(rounds: &[ContextToolRound]) -> HashSet<usize> {
    rounds
        .iter()
        .rev()
        .take(2)
        .flat_map(|round| round.result_indices.iter().copied())
        .collect()
}

fn assistant_tool_call_ids(message: &Message) -> Vec<String> {
    assistant_tool_calls(message)
        .into_iter()
        .map(|(id, _name)| id)
        .collect()
}

fn assistant_tool_calls(message: &Message) -> Vec<(String, String)> {
    message
        .get_tool_call_blocks()
        .into_iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall { id, name, .. } => Some((id.clone(), name.clone())),
            ContentBlock::Text { .. }
            | ContentBlock::ModelContext { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::Unknown { .. } => None,
        })
        .collect()
}

fn tool_result_chars(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .map(|result| tool_result_content_len(&result.content))
        .sum()
}

fn tool_result_content_len(content: &ToolResultContent) -> usize {
    match content {
        ToolResultContent::Text(text) => text.len(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text } | ContentBlock::ModelContext { text } => text.len(),
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => 0,
            })
            .sum(),
    }
}

fn tool_result_content_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } | ContentBlock::ModelContext { text } => {
                    Some(text.as_str())
                }
                ContentBlock::Image { .. }
                | ContentBlock::ToolCall { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::Unknown { .. } => None,
            })
            .collect::<Vec<_>>()
            .join(""),
    }
}

fn context_visibility_updates_from_messages(messages: &[Message]) -> Vec<ContextVisibilityUpdate> {
    messages
        .iter()
        .filter_map(Message::as_tool_result)
        .filter_map(|result| {
            Some(ContextVisibilityUpdate {
                tool_call_id: result.tool_call_id.clone(),
                visibility: context_visibility_from_details(&result.details)?,
            })
        })
        .collect()
}

fn is_small_ranged_read(profile: &cersei_tools::FileReadProfile, size: usize) -> bool {
    size <= SMALL_RANGED_READ_CHARS
        && profile
            .files
            .iter()
            .any(|file| file.requested_start_line.is_some() || file.requested_end_line.is_some())
}

fn full_source_visibility(
    profile: &cersei_tools::FileReadProfile,
    visible_text: &str,
) -> ContextVisibility {
    ContextVisibility {
        state: ContextVisibilityState::Full,
        source_spans: profile.files.iter().map(visible_span_from_entry).collect(),
        anchors_available: profile.includes_anchors(),
        content_fingerprint: Some(profile.content_fingerprint.clone()),
        visible_fingerprint: Some(sha256_hex(visible_text.as_bytes())),
        omitted_ranges: Vec::new(),
    }
}

fn hidden_source_visibility(profile: &ToolOutputProfile) -> ContextVisibility {
    match profile {
        ToolOutputProfile::FileRead(profile) => ContextVisibility {
            state: ContextVisibilityState::Hidden,
            source_spans: Vec::new(),
            anchors_available: false,
            content_fingerprint: Some(profile.content_fingerprint.clone()),
            visible_fingerprint: None,
            omitted_ranges: profile.files.iter().map(omitted_range_from_entry).collect(),
        },
        ToolOutputProfile::FileChange(_)
        | ToolOutputProfile::Retrieval(_)
        | ToolOutputProfile::Generic => ContextVisibility {
            state: ContextVisibilityState::Hidden,
            source_spans: Vec::new(),
            anchors_available: false,
            content_fingerprint: None,
            visible_fingerprint: None,
            omitted_ranges: Vec::new(),
        },
    }
}

struct SourcePreview {
    content: String,
    visibility: ContextVisibility,
}

fn source_preview(profile: &cersei_tools::FileReadProfile, content: &str) -> SourcePreview {
    let lines = content.lines().collect::<Vec<_>>();
    let total_lines = lines.len();
    let head_end = SOURCE_PREVIEW_HEAD_LINES.min(total_lines);
    let tail_start = total_lines
        .saturating_sub(SOURCE_PREVIEW_TAIL_LINES)
        .max(head_end);
    let omitted = tail_start.saturating_sub(head_end);

    let mut preview = lines[..head_end].join("\n");
    if omitted > 0 {
        if !preview.is_empty() {
            preview.push_str("\n\n");
        }
        preview.push_str(&source_reread_instructions(profile, omitted));
        let tail = lines[tail_start..].join("\n");
        if !tail.is_empty() {
            preview.push_str("\n\n");
            preview.push_str(&tail);
        }
    }

    SourcePreview {
        visibility: preview_visibility(
            profile,
            &lines,
            &[(0, head_end), (tail_start, total_lines)],
            &preview,
        ),
        content: preview,
    }
}

fn preview_source_visibility(
    profile: &cersei_tools::FileReadProfile,
    visible_content: &str,
) -> ContextVisibility {
    let lines = visible_content.lines().collect::<Vec<_>>();
    preview_visibility(profile, &lines, &[(0, lines.len())], visible_content)
}

fn preview_visibility(
    profile: &cersei_tools::FileReadProfile,
    lines: &[&str],
    retained_ranges: &[(usize, usize)],
    visible_content: &str,
) -> ContextVisibility {
    let source_spans = retained_source_spans(profile, lines, retained_ranges);
    ContextVisibility {
        state: ContextVisibilityState::Preview,
        anchors_available: source_spans.iter().any(|span| span.anchors_available),
        content_fingerprint: Some(profile.content_fingerprint.clone()),
        visible_fingerprint: Some(sha256_hex(visible_content.as_bytes())),
        omitted_ranges: omitted_ranges_from_visible_spans(profile, &source_spans),
        source_spans,
    }
}

fn source_reread_instructions(profile: &cersei_tools::FileReadProfile, omitted: usize) -> String {
    let hints = profile
        .files
        .iter()
        .map(reread_hint)
        .collect::<Vec<_>>()
        .join("; ");
    format!(
        "[... {omitted} source lines omitted for context. Rerun read_file for the exact needed range: {hints} ...]"
    )
}

fn reread_hint(file: &FileReadEntry) -> String {
    let start = file.start_line.or(file.requested_start_line).unwrap_or(1);
    let end = file
        .end_line
        .or(file.requested_end_line)
        .unwrap_or(file.total_lines);
    if file.include_anchors {
        format!(
            "{{\"paths\":[\"{}\"],\"start_line\":{start},\"end_line\":{end},\"include_anchors\":true}}",
            file.path
        )
    } else {
        format!(
            "{{\"paths\":[\"{}\"],\"start_line\":{start},\"end_line\":{end}}}",
            file.path
        )
    }
}

fn visible_span_from_entry(file: &FileReadEntry) -> VisibleSourceSpan {
    visible_span(file, file.start_line, file.end_line, file.include_anchors)
}

#[derive(Debug, Clone)]
struct SourceLineContext {
    path: String,
    line: u64,
    anchors_available: bool,
    content_fingerprint: String,
}

fn retained_source_spans(
    profile: &cersei_tools::FileReadProfile,
    lines: &[&str],
    retained_ranges: &[(usize, usize)],
) -> Vec<VisibleSourceSpan> {
    let contexts = source_line_contexts(profile, lines);
    let mut spans = Vec::<VisibleSourceSpan>::new();
    for &(start, end) in retained_ranges {
        for context in contexts
            .iter()
            .skip(start)
            .take(end.saturating_sub(start))
            .flatten()
        {
            if let Some(last) = spans.last_mut()
                && last.path == context.path
                && last.anchors_available == context.anchors_available
                && last.content_fingerprint == context.content_fingerprint
                && last
                    .end_line
                    .is_some_and(|line| line.saturating_add(1) == context.line)
            {
                last.end_line = Some(context.line);
                continue;
            }
            spans.push(VisibleSourceSpan {
                path: context.path.clone(),
                start_line: Some(context.line),
                end_line: Some(context.line),
                anchors_available: context.anchors_available,
                content_fingerprint: context.content_fingerprint.clone(),
            });
        }
    }
    spans
}

fn source_line_contexts(
    profile: &cersei_tools::FileReadProfile,
    lines: &[&str],
) -> Vec<Option<SourceLineContext>> {
    let files_by_path = profile
        .files
        .iter()
        .map(|file| (file.path.as_str(), file))
        .collect::<HashMap<_, _>>();
    let has_section_headers = lines.iter().any(|line| file_section_path(line).is_some());
    let mut current_file = (!has_section_headers && profile.files.len() == 1)
        .then(|| profile.files.first())
        .flatten();
    let mut next_line = current_file.and_then(|file| file.start_line).unwrap_or(1);
    let mut contexts = Vec::with_capacity(lines.len());

    for line in lines {
        if let Some(path) = file_section_path(line) {
            current_file = files_by_path.get(path).copied();
            next_line = current_file.and_then(|file| file.start_line).unwrap_or(1);
            contexts.push(None);
            continue;
        }
        if line.starts_with("[Read Hash:") || line.starts_with("[Lines:") {
            contexts.push(None);
            continue;
        }
        let Some(file) = current_file else {
            contexts.push(None);
            continue;
        };
        contexts.push(Some(SourceLineContext {
            path: file.path.clone(),
            line: next_line,
            anchors_available: file.include_anchors,
            content_fingerprint: file.content_fingerprint.clone(),
        }));
        next_line = next_line.saturating_add(1);
    }

    contexts
}

fn omitted_ranges_from_visible_spans(
    profile: &cersei_tools::FileReadProfile,
    visible_spans: &[VisibleSourceSpan],
) -> Vec<OmittedSourceRange> {
    let mut omitted = Vec::new();
    for file in &profile.files {
        let (Some(start), Some(end)) = (file.start_line, file.end_line) else {
            omitted.push(omitted_range_from_entry(file));
            continue;
        };
        let mut cursor = start;
        let mut spans = visible_spans
            .iter()
            .filter(|span| span.path == file.path)
            .filter_map(|span| Some((span.start_line?, span.end_line?)))
            .collect::<Vec<_>>();
        spans.sort_unstable();
        for (span_start, span_end) in spans {
            if cursor < span_start {
                omitted.push(OmittedSourceRange {
                    path: file.path.clone(),
                    start_line: Some(cursor),
                    end_line: Some(span_start.saturating_sub(1)),
                });
            }
            cursor = cursor.max(span_end.saturating_add(1));
        }
        if cursor <= end {
            omitted.push(OmittedSourceRange {
                path: file.path.clone(),
                start_line: Some(cursor),
                end_line: Some(end),
            });
        }
    }
    omitted
}

fn visible_span(
    file: &FileReadEntry,
    start_line: Option<u64>,
    end_line: Option<u64>,
    anchors_available: bool,
) -> VisibleSourceSpan {
    VisibleSourceSpan {
        path: file.path.clone(),
        start_line,
        end_line,
        anchors_available,
        content_fingerprint: file.content_fingerprint.clone(),
    }
}

fn omitted_range_from_entry(file: &FileReadEntry) -> OmittedSourceRange {
    OmittedSourceRange {
        path: file.path.clone(),
        start_line: file.start_line,
        end_line: file.end_line,
    }
}

fn generic_preview(content: &str) -> String {
    let head_chars = GENERIC_VISIBLE_CHARS * GENERIC_HEAD_PERCENT / 100;
    let tail_chars = GENERIC_VISIBLE_CHARS * GENERIC_TAIL_PERCENT / 100;
    let head_end = char_boundary_at_or_before(content, head_chars);
    let tail_start = char_boundary_at_or_after(content, content.len().saturating_sub(tail_chars));
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n\n[... {omitted} chars omitted for context ...]\n\n{}",
        &content[..head_end],
        &content[tail_start..]
    )
}

fn generic_hidden_replacement(tool_name: &str) -> String {
    format!(
        "Tool output from {tool_name} was hidden by context-frame budget pressure. Rerun the tool if this exact output is needed again."
    )
}

fn char_boundary_at_or_before(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index > 0 && !content.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn char_boundary_at_or_after(content: &str, mut index: usize) -> usize {
    index = index.min(content.len());
    while index < content.len() && !content.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn write_context_visibility(details: &mut serde_json::Value, visibility: ContextVisibility) {
    write_detail(details, CONTEXT_VISIBILITY_DETAILS_KEY, visibility);
}

pub(super) fn context_visibility_from_details(
    details: &serde_json::Value,
) -> Option<ContextVisibility> {
    serde_json::from_value(details.get(CONTEXT_VISIBILITY_DETAILS_KEY)?.clone()).ok()
}

pub(super) fn write_canonical_tool_metadata(
    details: &mut serde_json::Value,
    duration_ms: u64,
    transcript_group_id: &str,
) {
    write_detail(details, DURATION_MS_DETAILS_KEY, duration_ms);
    write_detail(
        details,
        TRANSCRIPT_GROUP_ID_DETAILS_KEY,
        transcript_group_id.to_string(),
    );
}

pub(super) fn write_context_visibility_for_result(
    details: &mut serde_json::Value,
    visible_content: &str,
) {
    let visibility = match ToolOutputProfile::from_details(details) {
        Some(ToolOutputProfile::FileRead(profile)) => {
            if sha256_hex(visible_content.as_bytes()) == profile.content_fingerprint {
                full_source_visibility(&profile, visible_content)
            } else {
                preview_source_visibility(&profile, visible_content)
            }
        }
        Some(ToolOutputProfile::FileChange(profile)) => {
            file_change_context_visibility(&profile, visible_content)
        }
        Some(ToolOutputProfile::Retrieval(_) | ToolOutputProfile::Generic) | None => {
            hidden_context_visibility(visible_content)
        }
    };
    write_context_visibility(details, visibility);
}

fn file_change_context_visibility(
    profile: &FileChangeProfile,
    visible_content: &str,
) -> ContextVisibility {
    let anchor_words_by_path = visible_anchor_words_for_file_change(profile, visible_content);
    let visible_fingerprint = sha256_hex(visible_content.as_bytes());
    let source_spans = profile
        .files
        .iter()
        .filter(|file| {
            anchor_words_by_path
                .get(&file.path)
                .is_some_and(|words| !words.is_empty())
        })
        .map(|file| VisibleSourceSpan {
            path: file.path.clone(),
            start_line: None,
            end_line: None,
            anchors_available: true,
            content_fingerprint: visible_fingerprint.clone(),
        })
        .collect::<Vec<_>>();
    let anchors_available = !source_spans.is_empty();
    ContextVisibility {
        state: if anchors_available {
            ContextVisibilityState::Full
        } else {
            ContextVisibilityState::Hidden
        },
        source_spans,
        anchors_available,
        content_fingerprint: Some(visible_fingerprint.clone()),
        visible_fingerprint: Some(visible_fingerprint),
        omitted_ranges: Vec::new(),
    }
}

fn hidden_context_visibility(visible_content: &str) -> ContextVisibility {
    ContextVisibility {
        state: ContextVisibilityState::Hidden,
        source_spans: Vec::new(),
        anchors_available: false,
        content_fingerprint: None,
        visible_fingerprint: Some(sha256_hex(visible_content.as_bytes())),
        omitted_ranges: Vec::new(),
    }
}

pub(super) fn visible_anchor_words_by_path(content: &str) -> HashMap<String, HashSet<String>> {
    let mut anchors = HashMap::<String, HashSet<String>>::new();
    let mut current_path = None::<String>;
    for line in content.lines() {
        if let Some(path) = file_section_path(line) {
            current_path = Some(path.to_string());
            continue;
        }
        let Some(path) = current_path.as_ref() else {
            continue;
        };
        let Ok(parsed) = cersei_tools::line_anchors::parse_raw_anchor(line) else {
            continue;
        };
        anchors.entry(path.clone()).or_default().insert(parsed.word);
    }
    anchors
}

fn file_section_path(line: &str) -> Option<&str> {
    line.strip_prefix("--- ")?.strip_suffix(" ---")
}

fn unsectioned_anchor_words(content: &str) -> HashSet<String> {
    content
        .lines()
        .filter_map(|line| cersei_tools::line_anchors::parse_raw_anchor(line).ok())
        .map(|parsed| parsed.word)
        .collect()
}

pub(super) fn visible_anchor_words_for_file_change(
    profile: &FileChangeProfile,
    content: &str,
) -> HashMap<String, HashSet<String>> {
    let known_paths = profile
        .files
        .iter()
        .map(|file| file.path.as_str())
        .collect::<HashSet<_>>();
    let mut anchors = HashMap::<String, HashSet<String>>::new();
    let mut current_path = None::<String>;
    let mut in_text_block = false;
    for line in content.lines() {
        if known_paths.contains(line) {
            current_path = Some(line.to_string());
            in_text_block = false;
            continue;
        }
        if current_path.is_some() && line.trim() == "```text" {
            in_text_block = true;
            continue;
        }
        if in_text_block && line.trim() == "```" {
            current_path = None;
            in_text_block = false;
            continue;
        }
        if !in_text_block {
            continue;
        }
        let Some(path) = current_path.as_ref() else {
            continue;
        };
        let Ok(parsed) = cersei_tools::line_anchors::parse_raw_anchor(line) else {
            continue;
        };
        anchors.entry(path.clone()).or_default().insert(parsed.word);
    }
    anchors
}

fn write_detail<T: Serialize>(details: &mut serde_json::Value, key: &str, value: T) {
    if !details.is_object() {
        *details = serde_json::json!({});
    }
    if let Some(map) = details.as_object_mut()
        && let Ok(value) = serde_json::to_value(value)
    {
        map.insert(key.to_string(), value);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_tools::{
        FileChangeFile, FileChangeStatus, FileReadProfile, RetrievalAnchor, RetrievalProfile,
    };

    struct NoopProvider {
        context_window: u64,
    }

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            self.context_window
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            unreachable!("context tests never call the provider")
        }
    }

    fn agent(context_window: u64, tool_result_budget: usize) -> Agent {
        Agent::builder()
            .provider(NoopProvider { context_window })
            .tool_result_budget(tool_result_budget)
            .build_sync()
            .expect("agent should build")
    }

    fn frame(agent: &Agent, messages: Vec<Message>) -> (Vec<Message>, ContextFrameOutcome) {
        ContextManager::new(agent).frame_messages(messages, agent.provider.context_window("noop"))
    }

    fn source_lines(line_count: u64) -> String {
        (1..=line_count)
            .map(|line| format!("Anchor§line {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn read_message(
        tool_call_id: &str,
        path: &str,
        start_line: u64,
        end_line: u64,
        include_anchors: bool,
        content: String,
    ) -> Message {
        let mut details = serde_json::Value::Null;
        ToolOutputProfile::FileRead(FileReadProfile {
            files: vec![FileReadEntry {
                path: path.to_string(),
                include_anchors,
                start_line: Some(start_line),
                end_line: Some(end_line),
                total_lines: end_line,
                lines_returned: end_line.saturating_sub(start_line).saturating_add(1),
                requested_start_line: Some(start_line),
                requested_end_line: Some(end_line),
                content_fingerprint: sha256_hex(content.as_bytes()),
            }],
            content_fingerprint: sha256_hex(content.as_bytes()),
        })
        .write_to_details(&mut details);
        Message::tool_result_with_details(
            tool_call_id,
            cersei_tools::tool_names::READ_FILE,
            ToolResultContent::Text(content),
            false,
            details,
        )
    }

    fn read_message_with_profile_content(
        tool_call_id: &str,
        path: &str,
        start_line: u64,
        end_line: u64,
        include_anchors: bool,
        profile_content: &str,
        visible_content: String,
    ) -> Message {
        let mut details = serde_json::Value::Null;
        ToolOutputProfile::FileRead(FileReadProfile {
            files: vec![FileReadEntry {
                path: path.to_string(),
                include_anchors,
                start_line: Some(start_line),
                end_line: Some(end_line),
                total_lines: end_line,
                lines_returned: end_line.saturating_sub(start_line).saturating_add(1),
                requested_start_line: Some(start_line),
                requested_end_line: Some(end_line),
                content_fingerprint: sha256_hex(profile_content.as_bytes()),
            }],
            content_fingerprint: sha256_hex(profile_content.as_bytes()),
        })
        .write_to_details(&mut details);
        Message::tool_result_with_details(
            tool_call_id,
            cersei_tools::tool_names::READ_FILE,
            ToolResultContent::Text(visible_content),
            false,
            details,
        )
    }

    fn tool_call_message(id: &str, name: &str) -> Message {
        Message::assistant_blocks(vec![ContentBlock::ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: serde_json::json!({}),
            provider_data: serde_json::Value::Null,
        }])
    }

    #[test]
    fn generic_results_persist_hidden_context_visibility() {
        let mut details = serde_json::Value::Null;

        write_context_visibility_for_result(&mut details, "plain shell output");

        let visibility = context_visibility_from_details(&details)
            .expect("context visibility should be written");
        assert_eq!(visibility.state, ContextVisibilityState::Hidden);
        assert!(visibility.source_spans.is_empty());
        assert!(!visibility.anchors_available);
        assert_eq!(
            visibility.visible_fingerprint,
            Some(sha256_hex("plain shell output".as_bytes()))
        );
    }

    #[test]
    fn file_change_results_persist_visible_anchor_spans() {
        let mut details = serde_json::Value::Null;
        ToolOutputProfile::FileChange(FileChangeProfile {
            files: vec![FileChangeFile {
                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: 1,
                deletions: 1,
                replacements: Some(1),
                hunks: Vec::new(),
            }],
        })
        .write_to_details(&mut details);
        let content = "Applied 1/1 edit(s) successfully (+1, -1 lines). NOTE the UPDATED anchors below.\n\nsrc/lib.rs\n```text\nAnchor§new\n```";

        write_context_visibility_for_result(&mut details, content);

        let visibility = context_visibility_from_details(&details)
            .expect("context visibility should be written");
        assert_eq!(visibility.state, ContextVisibilityState::Full);
        assert!(visibility.anchors_available);
        assert_eq!(visibility.source_spans.len(), 1);
        assert_eq!(visibility.source_spans[0].path, "src/lib.rs");
        assert!(visibility.source_spans[0].anchors_available);
    }

    #[test]
    fn compacted_file_change_results_persist_hidden_context_visibility() {
        let mut details = serde_json::Value::Null;
        ToolOutputProfile::FileChange(FileChangeProfile {
            files: vec![FileChangeFile {
                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: 1,
                deletions: 1,
                replacements: Some(1),
                hunks: Vec::new(),
            }],
        })
        .write_to_details(&mut details);
        let content = "File changes compacted: 1 file(s), src/lib.rs.\nRecovery: inspect the changed file paths if the contents are needed again.";

        write_context_visibility_for_result(&mut details, content);

        let visibility = context_visibility_from_details(&details)
            .expect("context visibility should be written");
        assert_eq!(visibility.state, ContextVisibilityState::Hidden);
        assert!(visibility.source_spans.is_empty());
        assert!(!visibility.anchors_available);
    }

    #[test]
    fn ranged_reads_up_to_500_lines_remain_visible() {
        let agent = agent(128_000, usize::MAX);
        let content = source_lines(500);
        let messages = vec![
            tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
            read_message("read-1", "src/lib.rs", 1, 500, true, content.clone()),
        ];

        let (framed, outcome) = frame(&agent, messages);

        let result = find_tool_result(&framed, "read-1");
        assert_eq!(result.display_content_text(), content);
        assert!(outcome.compactions.is_empty());
        assert_eq!(outcome.visible_anchored_reads.len(), 1);
    }

    #[test]
    fn source_cap_scales_by_context_window() {
        let content = source_lines(5_000);
        let small_agent = agent(128_000, usize::MAX);
        let large_agent = agent(1_000_000, usize::MAX);

        let (small_frame, small_outcome) = frame(
            &small_agent,
            vec![
                tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
                read_message("read-1", "src/lib.rs", 1, 5_000, true, content.clone()),
            ],
        );
        let (large_frame, large_outcome) = frame(
            &large_agent,
            vec![
                tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
                read_message("read-1", "src/lib.rs", 1, 5_000, true, content.clone()),
            ],
        );

        assert!(
            find_tool_result(&small_frame, "read-1")
                .display_content_text()
                .contains("source lines omitted for context")
        );
        assert!(
            small_outcome
                .compactions
                .iter()
                .any(|compaction| compaction.strategy == "source-preview-cap")
        );
        assert_eq!(
            find_tool_result(&large_frame, "read-1").display_content_text(),
            content
        );
        assert!(large_outcome.compactions.is_empty());
    }

    #[test]
    fn oversized_source_preview_records_visible_spans_and_omissions() {
        let agent = agent(128_000, usize::MAX);
        let content = source_lines(5_000);

        let (framed, _outcome) = frame(
            &agent,
            vec![
                tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
                read_message("read-1", "src/lib.rs", 1, 5_000, true, content),
            ],
        );

        let result = find_tool_result(&framed, "read-1");
        let visibility =
            context_visibility_from_details(&result.details).expect("context visibility");
        assert_eq!(visibility.state, ContextVisibilityState::Preview);
        assert!(visibility.anchors_available);
        assert_eq!(visibility.source_spans.len(), 2);
        assert_eq!(visibility.omitted_ranges.len(), 1);
        assert_eq!(visibility.omitted_ranges[0].start_line, Some(81));
        assert_eq!(visibility.omitted_ranges[0].end_line, Some(4_920));
        assert!(
            result
                .display_content_text()
                .contains("\"include_anchors\":true")
        );
    }

    #[test]
    fn framed_visibility_updates_persist_without_rewriting_tool_content() {
        let agent = agent(128_000, usize::MAX);
        let content = source_lines(5_000);
        let messages = vec![
            tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
            read_message("read-1", "src/lib.rs", 1, 5_000, true, content.clone()),
        ];
        *agent.conversation.messages.lock() = messages.clone();

        let manager = ContextManager::new(&agent);
        let (_framed, outcome) = manager.frame_messages(messages, 128_000);
        manager.persist_visibility_updates(&outcome.visibility_updates);

        let persisted = agent.conversation.messages.lock();
        let result = find_tool_result(&persisted, "read-1");
        assert_eq!(result.display_content_text(), content);
        let visibility =
            context_visibility_from_details(&result.details).expect("context visibility");
        assert_eq!(visibility.state, ContextVisibilityState::Preview);
        assert!(visibility.anchors_available);
        assert_eq!(visibility.omitted_ranges[0].start_line, Some(81));
        assert_eq!(visibility.omitted_ranges[0].end_line, Some(4_920));
    }

    #[test]
    fn previewed_source_exposes_only_visible_anchor_words() {
        let agent = agent(128_000, usize::MAX);
        let full_content = source_lines(500);
        let preview_content = source_lines(10);

        let (framed, outcome) = frame(
            &agent,
            vec![
                tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
                read_message_with_profile_content(
                    "read-1",
                    "src/lib.rs",
                    1,
                    500,
                    true,
                    &full_content,
                    preview_content,
                ),
            ],
        );

        let result = find_tool_result(&framed, "read-1");
        let visibility =
            context_visibility_from_details(&result.details).expect("context visibility");
        assert_eq!(visibility.state, ContextVisibilityState::Preview);
        assert!(visibility.anchors_available);
        assert_eq!(visibility.source_spans.len(), 1);
        assert_eq!(visibility.source_spans[0].start_line, Some(1));
        assert_eq!(visibility.source_spans[0].end_line, Some(10));
        assert_eq!(outcome.visible_anchored_reads.len(), 1);
        assert!(
            outcome.visible_anchored_reads[0]
                .anchor_words
                .contains("Anchor")
        );
    }

    #[test]
    fn latest_two_tool_rounds_survive_pruning_with_parallel_results() {
        let agent = agent(128_000, 1_000);
        let mut messages = vec![
            tool_call_message("old-shell", cersei_tools::tool_names::BASH),
            Message::tool_result(
                "old-shell",
                cersei_tools::tool_names::BASH,
                "old output ".repeat(2_000),
                false,
            ),
        ];
        messages.push(tool_call_message(
            "round-1-read",
            cersei_tools::tool_names::READ_FILE,
        ));
        messages.push(read_message(
            "round-1-read",
            "src/one.rs",
            1,
            2_000,
            true,
            source_lines(2_000),
        ));
        messages.push(Message::assistant_blocks(vec![
            ContentBlock::ToolCall {
                id: "round-2-a".to_string(),
                name: cersei_tools::tool_names::READ_FILE.to_string(),
                arguments: serde_json::json!({}),
                provider_data: serde_json::Value::Null,
            },
            ContentBlock::ToolCall {
                id: "round-2-b".to_string(),
                name: cersei_tools::tool_names::READ_FILE.to_string(),
                arguments: serde_json::json!({}),
                provider_data: serde_json::Value::Null,
            },
        ]));
        messages.push(read_message(
            "round-2-a",
            "src/two.rs",
            1,
            100,
            true,
            source_lines(100),
        ));
        messages.push(read_message(
            "round-2-b",
            "src/three.rs",
            1,
            100,
            true,
            source_lines(100),
        ));

        let (framed, _outcome) = frame(&agent, messages);

        let old = find_tool_result(&framed, "old-shell");
        assert!(
            old.display_content_text()
                .contains("hidden by context-frame budget pressure")
        );
        assert!(
            find_tool_result(&framed, "round-1-read")
                .display_content_text()
                .contains("line 2000")
        );
        assert!(
            find_tool_result(&framed, "round-2-a")
                .display_content_text()
                .contains("line 100")
        );
        assert!(
            find_tool_result(&framed, "round-2-b")
                .display_content_text()
                .contains("line 100")
        );
    }

    #[test]
    fn hard_pressure_preserves_protected_visible_anchor() {
        let agent = agent(1, usize::MAX);
        let messages = vec![
            tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
            read_message("read-1", "src/lib.rs", 1, 3_000, true, source_lines(3_000)),
        ];

        let (framed, outcome) = frame(&agent, messages);

        let result = find_tool_result(&framed, "read-1");
        let visibility =
            context_visibility_from_details(&result.details).expect("context visibility");
        assert_eq!(visibility.state, ContextVisibilityState::Full);
        assert_eq!(outcome.visible_anchored_reads.len(), 1);
        assert!(outcome.compactions.is_empty());
    }

    #[test]
    fn hard_pressure_preserves_latest_anchored_read_outside_latest_rounds() {
        let agent = agent(1, usize::MAX);
        let messages = vec![
            tool_call_message("read-1", cersei_tools::tool_names::READ_FILE),
            read_message("read-1", "src/lib.rs", 1, 2_000, true, source_lines(2_000)),
            tool_call_message("shell-1", cersei_tools::tool_names::BASH),
            Message::tool_result("shell-1", cersei_tools::tool_names::BASH, "ok", false),
            tool_call_message("shell-2", cersei_tools::tool_names::BASH),
            Message::tool_result("shell-2", cersei_tools::tool_names::BASH, "ok", false),
        ];

        let (framed, outcome) = frame(&agent, messages);

        let result = find_tool_result(&framed, "read-1");
        let visibility =
            context_visibility_from_details(&result.details).expect("context visibility");
        assert_eq!(visibility.state, ContextVisibilityState::Full);
        assert_eq!(outcome.visible_anchored_reads.len(), 1);
    }

    #[test]
    fn aggregate_pressure_hides_older_medium_generic_output() {
        let agent = agent(128_000, 50_000);
        let medium_output = "x".repeat(19_000);
        let messages = vec![
            tool_call_message("shell-1", cersei_tools::tool_names::BASH),
            Message::tool_result(
                "shell-1",
                cersei_tools::tool_names::BASH,
                medium_output.clone(),
                false,
            ),
            tool_call_message("shell-2", cersei_tools::tool_names::BASH),
            Message::tool_result(
                "shell-2",
                cersei_tools::tool_names::BASH,
                medium_output.clone(),
                false,
            ),
            tool_call_message("shell-3", cersei_tools::tool_names::BASH),
            Message::tool_result(
                "shell-3",
                cersei_tools::tool_names::BASH,
                medium_output,
                false,
            ),
        ];

        let (framed, outcome) = frame(&agent, messages);

        assert!(
            find_tool_result(&framed, "shell-1")
                .display_content_text()
                .contains("hidden by context-frame budget pressure")
        );
        assert_eq!(
            find_tool_result(&framed, "shell-2")
                .display_content_text()
                .len(),
            19_000
        );
        assert!(
            outcome
                .compactions
                .iter()
                .any(|compaction| compaction.tool_call_id.as_deref() == Some("shell-1"))
        );
    }

    #[test]
    fn hard_pressure_hides_older_medium_generic_output() {
        let agent = agent(100, usize::MAX);
        let medium_output = "x".repeat(10_000);
        let messages = vec![
            tool_call_message("shell-1", cersei_tools::tool_names::BASH),
            Message::tool_result(
                "shell-1",
                cersei_tools::tool_names::BASH,
                medium_output,
                false,
            ),
            tool_call_message("shell-2", cersei_tools::tool_names::BASH),
            Message::tool_result("shell-2", cersei_tools::tool_names::BASH, "ok", false),
            tool_call_message("shell-3", cersei_tools::tool_names::BASH),
            Message::tool_result("shell-3", cersei_tools::tool_names::BASH, "ok", false),
        ];

        let (framed, outcome) = frame(&agent, messages);

        assert!(
            find_tool_result(&framed, "shell-1")
                .display_content_text()
                .contains("hidden by context-frame budget pressure")
        );
        assert!(
            outcome
                .compactions
                .iter()
                .any(|compaction| compaction.tool_call_id.as_deref() == Some("shell-1"))
        );
    }

    #[test]
    fn pruned_file_change_visibility_is_hidden() {
        let agent = agent(128_000, 1_000);
        let mut details = serde_json::Value::Null;
        ToolOutputProfile::FileChange(FileChangeProfile {
            files: vec![FileChangeFile {
                path: "src/lib.rs".to_string(),
                status: FileChangeStatus::Updated,
                additions: 1,
                deletions: 1,
                replacements: Some(1),
                hunks: Vec::new(),
            }],
        })
        .write_to_details(&mut details);
        write_context_visibility_for_result(
            &mut details,
            "src/lib.rs\n```text\nAnchor§updated line\n```",
        );
        let messages = vec![
            tool_call_message("edit-1", cersei_tools::tool_names::EDIT_FILE),
            Message::tool_result_with_details(
                "edit-1",
                cersei_tools::tool_names::EDIT_FILE,
                ToolResultContent::Text("large edit output\n".repeat(500)),
                false,
                details,
            ),
            tool_call_message("shell-1", cersei_tools::tool_names::BASH),
            Message::tool_result("shell-1", cersei_tools::tool_names::BASH, "ok", false),
            tool_call_message("shell-2", cersei_tools::tool_names::BASH),
            Message::tool_result("shell-2", cersei_tools::tool_names::BASH, "ok", false),
        ];

        let (framed, _outcome) = frame(&agent, messages);

        let result = find_tool_result(&framed, "edit-1");
        let visibility =
            context_visibility_from_details(&result.details).expect("context visibility");
        assert_eq!(visibility.state, ContextVisibilityState::Hidden);
        assert!(!visibility.anchors_available);
        assert!(visibility.source_spans.is_empty());
    }

    #[test]
    fn corrupt_history_is_repaired_before_provider_request() {
        let agent = agent(128_000, usize::MAX);
        let messages = vec![
            Message::tool_result("orphan", "bash", "orphaned", false),
            tool_call_message("missing", "bash"),
        ];

        let (framed, outcome) = frame(&agent, messages);

        assert!(
            framed
                .iter()
                .filter_map(Message::as_tool_result)
                .all(|result| result.tool_call_id != "orphan")
        );
        let repaired = find_tool_result(&framed, "missing");
        assert!(repaired.is_error);
        assert!(
            outcome
                .compactions
                .iter()
                .any(|compaction| compaction.strategy == "tool-round-repaired")
        );
    }

    #[test]
    fn retrieval_pruning_keeps_structured_anchors() {
        let agent = agent(128_000, 500);
        let mut details = serde_json::Value::Null;
        ToolOutputProfile::Retrieval(RetrievalProfile {
            subject: "pattern=\"ContextManager\"".to_string(),
            total: Some(20),
            shown: Some(10),
            anchors: vec![RetrievalAnchor {
                label: Some("ContextManager src/context.rs:10".to_string()),
                read_path: Some("src/context.rs".to_string()),
                start_line: Some(10),
                end_line: None,
            }],
        })
        .write_to_details(&mut details);
        let messages = vec![Message::tool_result_with_details(
            "search",
            cersei_tools::tool_names::GREP,
            ToolResultContent::Text("search result\n".repeat(2_000)),
            false,
            details,
        )];

        let (framed, _outcome) = frame(
            &agent,
            vec![
                tool_call_message("search", cersei_tools::tool_names::GREP),
                messages.into_iter().next().expect("search result"),
                tool_call_message("read-a", cersei_tools::tool_names::READ_FILE),
                read_message("read-a", "src/a.rs", 1, 20, true, source_lines(20)),
                tool_call_message("read-b", cersei_tools::tool_names::READ_FILE),
                read_message("read-b", "src/b.rs", 1, 20, true, source_lines(20)),
            ],
        );

        let search = find_tool_result(&framed, "search");
        assert!(search.display_content_text().contains("ContextManager"));
        assert!(
            search
                .display_content_text()
                .contains("read_file: src/context.rs:10")
        );
    }

    fn find_tool_result<'a>(
        messages: &'a [Message],
        tool_call_id: &str,
    ) -> &'a cersei_types::ToolResultMessage {
        messages
            .iter()
            .filter_map(Message::as_tool_result)
            .find(|result| result.tool_call_id == tool_call_id)
            .expect("tool result should exist")
    }
}
