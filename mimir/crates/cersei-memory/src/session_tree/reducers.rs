//! Active branch reducers for persisted session state.

use cersei_types::{ModeSelection, Result};
use std::collections::HashSet;

use super::leaf::SessionLeafTarget;
use super::schema::{
    PromptCommandStatus, SessionPlanLifecycle, SessionPromptCommand, SessionRunLifecycle,
};
use super::transcript::SessionTranscript;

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
        Ok(self
            .active_path_entries(target)?
            .iter()
            .rev()
            .find_map(|entry| entry.mode_selection().cloned()))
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
        Ok(self
            .active_path_entries(target)?
            .iter()
            .rev()
            .find_map(|entry| entry.plan_lifecycle())
            .cloned())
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
        Ok(self
            .active_path_entries(target)?
            .iter()
            .rev()
            .find_map(|entry| entry.plan_lifecycle())
            .filter(|lifecycle| lifecycle.status.is_active())
            .cloned())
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
        let mut seen = HashSet::new();
        let mut pending = Vec::new();
        for command in self
            .active_path_entries(target)?
            .iter()
            .rev()
            .filter_map(|entry| entry.prompt_command())
        {
            if seen.insert(command.command_id.clone())
                && command.status == PromptCommandStatus::Queued
            {
                pending.push(command.clone());
            }
        }
        pending.reverse();
        Ok(pending)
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
        Ok(self
            .active_path_entries(target)?
            .iter()
            .rev()
            .find_map(|entry| entry.run_lifecycle())
            .cloned())
    }
}
