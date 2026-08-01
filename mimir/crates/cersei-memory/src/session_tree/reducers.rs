//! Active branch reducers for persisted session state.

use cersei_types::{Result, SelectedMode};
use std::collections::HashSet;

use super::leaf::SessionLeafTarget;
use cersei_types::SessionBranchState;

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
    pub fn active_selected_mode(&self, target: &SessionLeafTarget) -> Result<Option<SelectedMode>> {
        Ok(active_selected_mode_from_path(
            &self.active_path_entries(target)?,
        ))
    }
    /// Returns the latest generic provider/model/reasoning state on the active branch.
    ///
    /// # Errors
    ///
    /// Returns an error if the active path is invalid.
    pub fn active_branch_state(
        &self,
        target: &SessionLeafTarget,
    ) -> Result<Option<SessionBranchState>> {
        Ok(active_branch_state_from_path(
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

pub(crate) fn active_branch_state_from_path(path: &[&SessionEntry]) -> Option<SessionBranchState> {
    path.iter()
        .rev()
        .find_map(|entry| entry.branch_state())
        .cloned()
}

pub(crate) fn active_selected_mode_from_path(path: &[&SessionEntry]) -> Option<SelectedMode> {
    path.iter()
        .rev()
        .find_map(|entry| entry.selected_mode().copied())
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

pub(crate) fn active_file_context_records_from_path(
    path: &[&SessionEntry],
) -> Vec<SessionFileContextRecord> {
    path.iter()
        .filter_map(|entry| entry.file_context().cloned())
        .collect()
}
