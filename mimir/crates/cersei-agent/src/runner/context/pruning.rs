use std::collections::HashSet;

use cersei_tools::ToolOutputProfile;
use cersei_types::{Message, ToolResultContent};

use crate::events::{ToolResultCompaction, ToolResultCompactionStage};

use super::super::tool_output;
use super::ledger::ContextLedger;
use super::source_visibility::hidden_source_visibility;
use super::visibility::{tool_result_chars, tool_result_content_text, write_context_visibility};
use super::{CHARS_PER_TOKEN, PERCENT_SCALE};

const GENERIC_VISIBLE_CHARS: usize = 20_000;
const GENERIC_HEAD_PERCENT: usize = 70;
const GENERIC_TAIL_PERCENT: usize = 20;
const HARD_TOOL_RESULT_CONTEXT_PERCENT: u64 = 50;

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

pub(super) fn apply_value_pruning(
    messages: &mut [Message],
    ledger: &ContextLedger,
    context_window: u64,
    tool_result_budget: usize,
) -> Vec<ToolResultCompaction> {
    let total = tool_result_chars(messages);
    let mut compactions = Vec::new();
    if total > tool_result_budget {
        let mut freed = 0usize;
        let target = total.saturating_sub(tool_result_budget);
        for tier in [PruneTier::Generic, PruneTier::Retrieval, PruneTier::Source] {
            for (index, message) in messages.iter_mut().enumerate() {
                if freed >= target {
                    break;
                }
                if ledger.protected_indices.contains(&index) {
                    continue;
                }
                let Some(compaction) = compact_tool_result_for_pruning(message, tier, false) else {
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
