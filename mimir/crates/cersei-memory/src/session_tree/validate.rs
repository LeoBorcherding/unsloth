//! Canonical session transcript validation.

use cersei_types::{CerseiError, Result};
use std::collections::{HashMap, HashSet};

use super::leaf::SessionLeafTarget;
use super::schema::{
    SessionBranchSummaryRef, SessionCompactionRef, SessionEntry, SessionFileContextRecord,
    SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle,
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
        if entry.is_branch_entry() {
            self.parent_by_id.insert(
                id.to_string(),
                entry.parent_id().map(str::trim).map(ToString::to_string),
            );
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
