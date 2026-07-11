//! Active branch reducers for persisted session state.

use cersei_types::{ModeSelection, Result};
use std::collections::HashSet;

use super::leaf::SessionLeafTarget;
use super::schema::{
    CompressionIntentStatus, PromptCommandStatus, SessionCompressionIntent, SessionPlanLifecycle,
    SessionPromptCommand, SessionRunLifecycle,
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

    /// Returns the latest compression intent on the selected branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn latest_compression_intent(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Option<SessionCompressionIntent>> {
        Ok(latest_compression_intent_from_path(
            &self.active_path_entries(target)?,
        ))
    }

    /// Returns queued compression intents on the selected branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the selected active path is invalid.
    pub fn pending_compression_intents(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Vec<SessionCompressionIntent>> {
        Ok(pending_compression_intents_from_path(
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

pub(crate) fn prompt_commands_from_path(path: &[&SessionEntry]) -> Vec<SessionPromptCommand> {
    let mut commands = Vec::<SessionPromptCommand>::new();
    for command in path.iter().filter_map(|entry| entry.prompt_command()) {
        if let Some(existing) = commands
            .iter_mut()
            .find(|existing| existing.command_id == command.command_id)
        {
            existing.clone_from(command);
        } else {
            commands.push(command.clone());
        }
    }
    commands
}

pub(crate) fn run_lifecycles_from_path(path: &[&SessionEntry]) -> Vec<SessionRunLifecycle> {
    let mut runs = Vec::<SessionRunLifecycle>::new();
    for lifecycle in path.iter().filter_map(|entry| entry.run_lifecycle()) {
        if let Some(existing) = runs
            .iter_mut()
            .find(|existing| existing.run_id == lifecycle.run_id)
        {
            existing.clone_from(lifecycle);
        } else {
            runs.push(lifecycle.clone());
        }
    }
    runs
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
pub(crate) fn latest_compression_intent_from_path(
    path: &[&SessionEntry],
) -> Option<SessionCompressionIntent> {
    compression_intents_from_path(path).pop()
}

pub(crate) fn compression_intents_from_path(
    path: &[&SessionEntry],
) -> Vec<SessionCompressionIntent> {
    let mut intents = Vec::<SessionCompressionIntent>::new();
    for state in path.iter().filter_map(|entry| entry.compression_intent()) {
        if let Some(intent) = intents
            .iter_mut()
            .find(|intent| intent.intent_id == state.intent_id)
        {
            intent.status = state.status;
            intent.reason.clone_from(&state.reason);
            intent.error.clone_from(&state.error);
        } else {
            intents.push(state.clone());
        }
    }
    intents
}

pub(crate) fn pending_compression_intents_from_path(
    path: &[&SessionEntry],
) -> Vec<SessionCompressionIntent> {
    compression_intents_from_path(path)
        .into_iter()
        .filter(|intent| intent.status == CompressionIntentStatus::Queued)
        .collect()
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
