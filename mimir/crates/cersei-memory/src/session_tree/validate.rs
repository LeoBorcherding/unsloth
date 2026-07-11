//! Canonical session transcript validation.

use cersei_types::{CerseiError, Result};
use std::collections::{HashMap, HashSet};

use super::leaf::{SessionLeafTarget, SessionRevisionLeaf};
use super::schema::{
    CompressionIntentStatus, SessionBranchSummaryRef, SessionCompactionRef,
    SessionCompressionIntent, SessionEntry, SessionFileContextRecord, SessionPlanLifecycle,
    SessionPromptCommand, SessionRunLifecycle,
};
use super::transcript::SessionTranscript;

pub(super) fn validate_canonical_transcript(transcript: &SessionTranscript) -> Result<()> {
    let mut validator = CanonicalEntryValidator::default();
    for entry in &transcript.entries {
        validator.push(entry)?;
    }
    Ok(())
}

#[derive(Debug, Default)]
pub(crate) struct CanonicalEntryValidator {
    seen: HashSet<String>,
    seen_compaction_boundaries: HashSet<String>,
    seen_branch_entries: HashSet<String>,
    parent_by_id: HashMap<String, Option<String>>,
    compression_intent_states: HashMap<String, HashMap<String, CompressionIntentStatus>>,
}

impl CanonicalEntryValidator {
    pub(crate) fn push(&mut self, entry: &SessionEntry) -> Result<()> {
        let id = entry.id().trim();
        validate_entry_basics(
            entry,
            id,
            &mut self.seen,
            &mut self.seen_compaction_boundaries,
            &mut self.seen_branch_entries,
        )?;
        validate_parent(entry, id, &self.seen_branch_entries)?;
        let mut compression_intent_states = entry
            .parent_id()
            .and_then(|parent_id| self.compression_intent_states.get(parent_id))
            .cloned()
            .unwrap_or_default();
        if let Some(intent) = entry.compression_intent() {
            validate_compression_intent(id, intent)?;

            validate_compression_intent_source(id, entry.parent_id(), intent)?;
            validate_compression_intent_transition(id, &compression_intent_states, intent)?;
            compression_intent_states.insert(intent.intent_id.clone(), intent.status);
        }

        if entry.is_branch_entry() {
            self.parent_by_id.insert(
                id.to_string(),
                entry.parent_id().map(str::trim).map(ToString::to_string),
            );
        }
        if entry.is_branch_entry() {
            self.compression_intent_states
                .insert(id.to_string(), compression_intent_states);
        }

        if let Some(summary) = entry.branch_summary() {
            validate_branch_summary(id, summary)?;
        }
        if let Some(compaction) = entry.compaction() {
            validate_compaction(
                id,
                entry.parent_id().map(str::trim),
                compaction,
                &self.seen,
                &self.seen_compaction_boundaries,
                &self.parent_by_id,
            )?;
        }
        if let Some(context) = entry.file_context() {
            validate_file_context(id, context)?;
        }
        if let Some(selection) = entry.mode_selection()
            && let Err(message) = selection.validate()
        {
            return Err(CerseiError::Config(format!(
                "Mode selection entry '{id}' is invalid: {message}"
            )));
        }
        if let Some(command) = entry.prompt_command() {
            validate_prompt_command(id, command)?;
        }
        if let Some(lifecycle) = entry.run_lifecycle() {
            validate_run_lifecycle(id, lifecycle)?;
        }
        if let Some(lifecycle) = entry.plan_lifecycle() {
            validate_plan_lifecycle(id, lifecycle)?;
        }
        if let Some(active_leaf) = entry.active_leaf_target() {
            validate_active_leaf(id, &active_leaf, &self.seen_branch_entries)?;
        }
        Ok(())
    }
}

fn validate_entry_basics(
    entry: &SessionEntry,
    id: &str,
    seen: &mut HashSet<String>,
    seen_compaction_boundaries: &mut HashSet<String>,
    seen_branch_entries: &mut HashSet<String>,
) -> Result<()> {
    if id.is_empty() {
        return Err(CerseiError::Config(
            "Session transcript contains an entry with an empty id".to_string(),
        ));
    }
    if !seen.insert(id.to_string()) {
        return Err(CerseiError::Config(format!(
            "Session transcript contains duplicate entry id '{id}'"
        )));
    }
    if entry.can_start_compaction_suffix() {
        seen_compaction_boundaries.insert(id.to_string());
    }
    if entry.is_branch_entry() {
        seen_branch_entries.insert(id.to_string());
    }
    if entry.timestamp().trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Session transcript entry '{id}' has an empty timestamp"
        )));
    }
    Ok(())
}

fn validate_parent(
    entry: &SessionEntry,
    id: &str,
    seen_branch_entries: &HashSet<String>,
) -> Result<()> {
    let Some(parent_id) = entry.parent_id().map(str::trim) else {
        return Ok(());
    };
    if parent_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Session transcript entry '{id}' has an empty parentId"
        )));
    }
    if !seen_branch_entries.contains(parent_id) {
        return Err(CerseiError::Config(format!(
            "Session transcript entry '{id}' references unknown or later parentId \
             '{parent_id}'"
        )));
    }
    Ok(())
}

pub(crate) fn validate_branch_summary(
    id: &str,
    summary: SessionBranchSummaryRef<'_>,
) -> Result<()> {
    if summary.summary.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Branch summary entry '{id}' has an empty summary"
        )));
    }
    let source_leaf_id = summary.source_leaf_id.trim();
    if source_leaf_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Branch summary entry '{id}' has an empty sourceLeafId"
        )));
    }
    if let Some(target_leaf_id) = summary.target_leaf_id {
        validate_branch_summary_target(id, target_leaf_id)?;
    }
    Ok(())
}

fn validate_branch_summary_target(id: &str, target_leaf_id: &str) -> Result<()> {
    let target_leaf_id = target_leaf_id.trim();
    if target_leaf_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Branch summary entry '{id}' has an empty targetLeafId"
        )));
    }
    Ok(())
}

pub(crate) fn validate_file_context(id: &str, context: &SessionFileContextRecord) -> Result<()> {
    if context.path.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "File context entry '{id}' has an empty path"
        )));
    }
    if context.content_fingerprint.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "File context entry '{id}' has an empty contentFingerprint"
        )));
    }
    if context.observed_at.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "File context entry '{id}' has an empty observedAt"
        )));
    }
    Ok(())
}

pub(crate) fn validate_prompt_command(id: &str, command: &SessionPromptCommand) -> Result<()> {
    if command.command_id.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Prompt command entry '{id}' has an empty commandId"
        )));
    }
    if command.text.trim().is_empty() && command.subagent_completions.is_empty() {
        return Err(CerseiError::Config(format!(
            "Prompt command entry '{id}' has empty text"
        )));
    }
    for reference in &command.references {
        if reference.visible_text.trim().is_empty() {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has an empty reference visibleText"
            )));
        }
        if reference.path.as_os_str().is_empty() {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has an empty reference path"
            )));
        }
        if let Some(range) = reference.line_range
            && (range.start == 0 || range.end < range.start)
        {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has an invalid reference lineRange"
            )));
        }
    }
    for skill in &command.skills {
        if skill.visible_text.trim().is_empty() {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has an empty skill visibleText"
            )));
        }
        if skill.name.trim().is_empty() {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has an empty skill name"
            )));
        }
    }
    for completion in &command.subagent_completions {
        if completion.agent_id().trim().is_empty() {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has a subagent completion with an empty agentId"
            )));
        }
        if completion.agent().trim().is_empty() {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has a subagent completion with an empty agent"
            )));
        }
        if completion.description().trim().is_empty() {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has a subagent completion with an empty description"
            )));
        }
        if completion
            .changed_files
            .iter()
            .any(|path| path.trim().is_empty())
        {
            return Err(CerseiError::Config(format!(
                "Prompt command entry '{id}' has a subagent completion with an empty changed file"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_compression_intent(
    id: &str,
    intent: &SessionCompressionIntent,
) -> Result<()> {
    if intent.intent_id.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Compression intent entry '{id}' has an empty intentId"
        )));
    }

    if intent
        .source_run_id
        .as_deref()
        .is_some_and(|run_id| run_id.trim().is_empty())
    {
        return Err(CerseiError::Config(format!(
            "Compression intent entry '{id}' has an empty sourceRunId"
        )));
    }
    if intent.origin == Some(super::SessionCompactionOrigin::AutomaticTaskBoundary)
        && intent.source_run_id.is_none()
    {
        return Err(CerseiError::Config(format!(
            "Automatic compression intent entry '{id}' requires a sourceRunId"
        )));
    }
    if intent.origin != Some(super::SessionCompactionOrigin::AutomaticTaskBoundary)
        && intent.source_run_id.is_some()
    {
        return Err(CerseiError::Config(format!(
            "Non-automatic compression intent entry '{id}' cannot contain sourceRunId"
        )));
    }
    if intent
        .reason
        .as_deref()
        .is_some_and(|reason| reason.trim().is_empty())
    {
        return Err(CerseiError::Config(format!(
            "Compression intent entry '{id}' has an empty reason"
        )));
    }
    if intent
        .error
        .as_deref()
        .is_some_and(|error| error.trim().is_empty())
    {
        return Err(CerseiError::Config(format!(
            "Compression intent entry '{id}' has an empty error"
        )));
    }
    match intent.status {
        CompressionIntentStatus::Queued => {
            if intent.reason.is_some()
                || intent.error.is_some()
                || intent.source_revision.is_none()
                || intent.source_boundary.is_none()
            {
                return Err(CerseiError::Config(format!(
                    "Compression intent entry '{id}' has metadata invalid for queued status"
                )));
            }
        }
        CompressionIntentStatus::Applied => {
            if intent.reason.is_some()
                || intent.error.is_some()
                || intent.source_revision.is_some()
                || intent.source_boundary.is_some()
            {
                return Err(CerseiError::Config(format!(
                    "Compression intent entry '{id}' has metadata invalid for applied status"
                )));
            }
        }
        CompressionIntentStatus::Skipped if intent.reason.is_none() || intent.error.is_some() => {
            return Err(CerseiError::Config(format!(
                "Compression intent entry '{id}' requires a reason and no error when skipped"
            )));
        }
        CompressionIntentStatus::Failed if intent.error.is_none() => {
            return Err(CerseiError::Config(format!(
                "Compression intent entry '{id}' requires an error when failed"
            )));
        }
        CompressionIntentStatus::Cancelled if intent.error.is_some() => {
            return Err(CerseiError::Config(format!(
                "Compression intent entry '{id}' cannot contain an error when cancelled"
            )));
        }
        CompressionIntentStatus::Skipped
        | CompressionIntentStatus::Failed
        | CompressionIntentStatus::Cancelled => {
            if intent.source_revision.is_some() || intent.source_boundary.is_some() {
                return Err(CerseiError::Config(format!(
                    "Compression intent entry '{id}' cannot bind a terminal state to a source revision"
                )));
            }
        }
    }
    Ok(())
}
pub(crate) fn validate_compression_intent_source(
    id: &str,
    parent_id: Option<&str>,
    intent: &SessionCompressionIntent,
) -> Result<()> {
    if intent.status != CompressionIntentStatus::Queued {
        return Ok(());
    }
    let source_revision = intent
        .source_revision
        .as_ref()
        .expect("queued source revision was validated");
    let source_boundary = intent
        .source_boundary
        .as_ref()
        .expect("queued source boundary was validated");
    if &source_revision.active_leaf != source_boundary {
        return Err(CerseiError::Config(format!(
            "Compression intent entry '{id}' sourceBoundary differs from sourceRevision.activeLeaf"
        )));
    }
    let parent_matches = match source_boundary {
        SessionRevisionLeaf::Root => parent_id.is_none(),
        SessionRevisionLeaf::Entry { entry_id } => parent_id == Some(entry_id.as_str()),
    };
    if !parent_matches {
        return Err(CerseiError::Config(format!(
            "Compression intent entry '{id}' is not the immediate child of its sourceBoundary"
        )));
    }
    Ok(())
}

fn validate_compression_intent_transition(
    id: &str,
    statuses: &HashMap<String, CompressionIntentStatus>,
    intent: &SessionCompressionIntent,
) -> Result<()> {
    match (statuses.get(&intent.intent_id).copied(), intent.status) {
        (None, CompressionIntentStatus::Queued)
        | (Some(CompressionIntentStatus::Queued), CompressionIntentStatus::Queued)
        | (Some(CompressionIntentStatus::Queued), _) => Ok(()),
        (None, status) => Err(CerseiError::Config(format!(
            "Compression intent entry '{id}' starts intent '{}' with terminal status '{status:?}'",
            intent.intent_id
        ))),
        (Some(status), _) => Err(CerseiError::Config(format!(
            "Compression intent entry '{id}' follows terminal status '{status:?}' for intent '{}'",
            intent.intent_id
        ))),
    }
}

pub(crate) fn validate_run_lifecycle(id: &str, lifecycle: &SessionRunLifecycle) -> Result<()> {
    if lifecycle.run_id.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Run lifecycle entry '{id}' has an empty runId"
        )));
    }
    Ok(())
}

pub(crate) fn validate_plan_lifecycle(id: &str, lifecycle: &SessionPlanLifecycle) -> Result<()> {
    if lifecycle.artifact.plan_id.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Plan lifecycle entry '{id}' has an empty artifact planId"
        )));
    }
    if lifecycle.artifact.path.as_os_str().is_empty() {
        return Err(CerseiError::Config(format!(
            "Plan lifecycle entry '{id}' has an empty artifact path"
        )));
    }
    if lifecycle.artifact.slug.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Plan lifecycle entry '{id}' has an empty artifact slug"
        )));
    }
    if lifecycle.artifact.display_name.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Plan lifecycle entry '{id}' has an empty artifact displayName"
        )));
    }
    Ok(())
}

fn validate_active_leaf(
    id: &str,
    target: &SessionLeafTarget,
    seen_branch_entries: &HashSet<String>,
) -> Result<()> {
    let SessionLeafTarget::Entry(target_leaf_id) = target else {
        return Ok(());
    };
    let target_leaf_id = target_leaf_id.trim();
    if target_leaf_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Active leaf entry '{id}' has an empty targetLeafId"
        )));
    }
    if !seen_branch_entries.contains(target_leaf_id) {
        return Err(CerseiError::Config(format!(
            "Active leaf entry '{id}' references unknown or later targetLeafId \
             '{target_leaf_id}'"
        )));
    }
    Ok(())
}

fn validate_compaction(
    id: &str,
    parent_id: Option<&str>,
    compaction: SessionCompactionRef<'_>,
    seen: &HashSet<String>,
    seen_compaction_boundaries: &HashSet<String>,
    parent_by_id: &HashMap<String, Option<String>>,
) -> Result<()> {
    if compaction.summary.trim().is_empty() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has an empty summary"
        )));
    }
    if let Some(details) = compaction.details {
        validate_compaction_details(id, details)?;
    }
    let Some(first_kept_entry_id) = compaction.first_kept_entry_id.map(str::trim) else {
        return Ok(());
    };
    if first_kept_entry_id.is_empty() {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has an empty firstKeptEntryId"
        )));
    }
    if !seen.contains(first_kept_entry_id) {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' references missing firstKeptEntryId \
             '{first_kept_entry_id}'"
        )));
    }
    if !seen_compaction_boundaries.contains(first_kept_entry_id) {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' firstKeptEntryId '{first_kept_entry_id}' does not \
             reference a message or branch summary entry"
        )));
    }
    if !is_ancestor(first_kept_entry_id, parent_id, parent_by_id) {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' firstKeptEntryId '{first_kept_entry_id}' is not on the \
             compacted branch"
        )));
    }

    Ok(())
}

pub(crate) fn validate_compaction_details(
    id: &str,
    details: &super::SessionCompactionDetails,
) -> Result<()> {
    if details
        .source_run_id
        .as_deref()
        .is_some_and(|run_id| run_id.trim().is_empty())
    {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has an empty sourceRunId"
        )));
    }
    for leaf in [
        details
            .source_revision
            .as_ref()
            .map(|revision| &revision.active_leaf),
        details.source_boundary.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        if matches!(leaf, SessionRevisionLeaf::Entry { .. })
            && leaf
                .entry_id()
                .is_some_and(|entry_id| entry_id.trim().is_empty())
        {
            return Err(CerseiError::Config(format!(
                "Compaction entry '{id}' has an empty source revision leaf"
            )));
        }
    }
    if let Some(fingerprint) = &details.policy_fingerprint
        && [
            fingerprint.provider.as_str(),
            fingerprint.model.as_str(),
            fingerprint.policy.as_str(),
        ]
        .into_iter()
        .any(|value| value.trim().is_empty())
    {
        return Err(CerseiError::Config(format!(
            "Compaction entry '{id}' has an incomplete policyFingerprint"
        )));
    }

    if let Some(fingerprint) = &details.policy_fingerprint {
        match (
            fingerprint.summary_provider.as_deref(),
            fingerprint.summary_model.as_deref(),
        ) {
            (None, None) => {}
            (Some(provider), Some(model))
                if !provider.trim().is_empty() && !model.trim().is_empty() => {}
            _ => {
                return Err(CerseiError::Config(format!(
                    "Compaction entry '{id}' has an incomplete summary policy fingerprint"
                )));
            }
        }
    }
    Ok(())
}

fn is_ancestor(
    ancestor_id: &str,
    parent_id: Option<&str>,
    parent_by_id: &HashMap<String, Option<String>>,
) -> bool {
    let mut current = parent_id;
    while let Some(id) = current {
        if id == ancestor_id {
            return true;
        }
        current = parent_by_id.get(id).and_then(Option::as_deref);
    }
    false
}
