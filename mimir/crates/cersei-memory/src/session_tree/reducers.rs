//! Active branch reducers for persisted session state.

use cersei_types::{ModeSelection, Result};
use std::collections::HashSet;

use super::leaf::SessionLeafTarget;
use super::schema::{
    PromptCommandStatus, SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle,
};
use super::transcript::SessionTranscript;
use super::{SessionEntry, SessionFileContextRecord};

impl SessionTranscript {
    /// Returns the latest mode selection on the active branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path is invalid.
    pub fn active_mode_selection(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Option<ModeSelection>> {
        Ok(active_mode_selection_from_path(
            &self.active_path_entries(target)?,
        ))
    }

    /// Returns the latest plan lifecycle on the selected branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn latest_plan_lifecycle(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Option<SessionPlanLifecycle>> {
        Ok(latest_plan_lifecycle_from_path(
            &self.active_path_entries(target)?,
        ))
    }

    /// Returns the active plan lifecycle on the selected branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn active_plan_lifecycle(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Option<SessionPlanLifecycle>> {
        Ok(active_plan_lifecycle_from_path(
            &self.active_path_entries(target)?,
        ))
    }

    /// Returns queued prompt commands on the selected branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn pending_prompt_commands(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Vec<SessionPromptCommand>> {
        Ok(pending_prompt_commands_from_path(
            &self.active_path_entries(target)?,
        ))
    }

    /// Returns the latest run lifecycle on the selected branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn current_run_lifecycle(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Option<SessionRunLifecycle>> {
        Ok(current_run_lifecycle_from_path(
            &self.active_path_entries(target)?,
        ))
    }
}

pub(crate) fn active_mode_selection_from_path(path: &[&SessionEntry]) -> Option<ModeSelection> {
    path.iter()
        .rev()
        .find_map(|entry| entry.mode_selection().cloned())
}

pub(crate) fn latest_plan_lifecycle_from_path(
    path: &[&SessionEntry],
) -> Option<SessionPlanLifecycle> {
    path.iter()
        .rev()
        .find_map(|entry| entry.plan_lifecycle())
        .cloned()
}

pub(crate) fn active_plan_lifecycle_from_path(
    path: &[&SessionEntry],
) -> Option<SessionPlanLifecycle> {
    path.iter()
        .rev()
        .find_map(|entry| entry.plan_lifecycle())
        .filter(|lifecycle| lifecycle.status.is_active())
        .cloned()
}

pub(crate) fn pending_prompt_commands_from_path(
    path: &[&SessionEntry],
) -> Vec<SessionPromptCommand> {
    let mut seen = HashSet::new();
    let mut pending = Vec::new();
    for command in path.iter().rev().filter_map(|entry| entry.prompt_command()) {
        if seen.insert(command.command_id.clone()) && command.status == PromptCommandStatus::Queued
        {
            pending.push(command.clone());
        }
    }
    pending.reverse();
    pending
}

pub(crate) fn current_run_lifecycle_from_path(
    path: &[&SessionEntry],
) -> Option<SessionRunLifecycle> {
    path.iter()
        .rev()
        .find_map(|entry| entry.run_lifecycle())
        .cloned()
}

pub(crate) fn active_file_context_records_from_path(
    path: &[&SessionEntry],
) -> Vec<SessionFileContextRecord> {
    let mut records = Vec::new();
    let mut replay_start = 0usize;
    if let Some((index, compaction)) = path
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, entry)| entry.compaction().map(|compaction| (index, compaction)))
        && let Some(details) = compaction.details
    {
        records.extend(details.file_context.iter().cloned());
        replay_start = index.saturating_add(1);
    }

    for entry in &path[replay_start..] {
        if let Some(context) = entry.file_context() {
            records.push(context.clone());
        }
    }
    records
}
