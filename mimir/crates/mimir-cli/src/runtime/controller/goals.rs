use std::sync::Arc;

use super::SessionController;
use crate::commands::GoalCommand;
use mimir_agent::RunInput;

pub(crate) struct GoalCommandResult {
    pub(super) record: Option<mimir_types::GoalRecord>,
    pub(super) request_id: Option<String>,
}

/// Why a goal command was refused or did not finish.
#[derive(Debug)]
pub(crate) enum GoalCommandError {
    /// Another request holds the session.
    Busy(String),
    Closed,
    /// The command does not apply to the current goal.
    Invalid(&'static str),
    Failed(String),
}

impl std::fmt::Display for GoalCommandError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy(message) | Self::Failed(message) => formatter.write_str(message),
            Self::Closed => formatter.write_str("session is closed"),
            Self::Invalid(message) => formatter.write_str(message),
        }
    }
}

impl From<GoalCommandError> for String {
    fn from(error: GoalCommandError) -> Self {
        error.to_string()
    }
}

impl SessionController {
    /// Goal controls can operate while the owned request is running. Starting or
    /// resuming a goal uses the same admission and driver as an ordinary prompt.
    pub(crate) async fn execute_goal(
        self: &Arc<Self>,
        command: GoalCommand,
        input: Option<RunInput>,
    ) -> Result<GoalCommandResult, GoalCommandError> {
        let lease = if matches!(
            command,
            GoalCommand::Start { .. } | GoalCommand::Resume { .. }
        ) {
            Some(self.acquire_prompt().map_err(GoalCommandError::Busy)?)
        } else {
            None
        };
        let mut locked = self.host.lock().await;
        let host = locked.as_mut().ok_or(GoalCommandError::Closed)?;
        let steer_edit = matches!(command, GoalCommand::Edit { .. })
            && host
                .session()
                .goal_record()
                .is_some_and(|goal| host.session().active_stream_goal_id() == Some(&goal.id));
        let captured_cancel = if matches!(command, GoalCommand::Pause | GoalCommand::Clear)
            && host
                .session()
                .goal_record()
                .is_some_and(|goal| host.session().active_stream_goal_id() == Some(&goal.id))
        {
            let lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            lifecycle.active_request.as_ref().map(|_| {
                self.prompt_cancel
                    .lock()
                    .expect("prompt cancellation mutex poisoned")
                    .clone()
            })
        } else {
            None
        };
        let action = host
            .session_mut()
            .lower_goal(command, input, None)
            .map_err(GoalCommandError::Invalid)?;
        self.publish_presentation(host);
        if let Some(cancel) = captured_cancel {
            let _lifecycle = self
                .lifecycle
                .lock()
                .expect("session lifecycle mutex poisoned");
            if let Some(goal_id) = host.session().active_stream_goal_id() {
                self.follow_ups.cancel_goal_guidance(goal_id);
            }
            cancel.cancel();
        }
        drop(locked);
        let mut request_id = None;
        let record = match action {
            crate::goal::GoalAction::Start(goal) | crate::goal::GoalAction::Resume(goal) => {
                let input = goal.input();
                let lease = lease.expect("goal startup retains admission");
                request_id = Some(lease.id().to_string());
                lease.spawn(
                    input,
                    Some(crate::runtime::config::SessionConfigChange {
                        mode: Some(mimir_agent::SessionMode::Build),
                        ..Default::default()
                    }),
                    Some(goal),
                );
                None
            }
            crate::goal::GoalAction::Show(record) => record,
            crate::goal::GoalAction::Changed(record) | crate::goal::GoalAction::Cleared(record) => {
                // Persistence failure must not skip withdrawal. Recovery remains
                // owned by this command, without detached work.
                let (persistence, settlement, cancellation) = tokio::join!(
                    self.persist_goal_changes(),
                    self.settle_goal_children(),
                    self.flush_cancelled_requests(),
                );
                settlement.map_err(GoalCommandError::Failed)?;
                persistence.map_err(GoalCommandError::Failed)?;
                cancellation.map_err(GoalCommandError::Failed)?;
                if steer_edit {
                    self.submit(RunInput::new(format!("The user explicitly edited this Goal. Continue only with the new objective: {}", record.objective)), super::InputDelivery::Realtime).await.map_err(|error| GoalCommandError::Failed(error.to_string()))?;
                }
                Some(record)
            }
        };
        Ok(GoalCommandResult { record, request_id })
    }

    /// The host, not its frontend, owns goal withdrawal on every terminal path.
    pub(super) async fn settle_goal_children(&self) -> Result<(), String> {
        let mut locked = self.host.lock().await;
        let Some(host) = locked.as_mut() else {
            return Ok(());
        };
        let session = host.session_mut();
        let goal_id = session
            .take_finished_goal()
            .or_else(|| session.settle_terminal_goal())
            .or_else(|| {
                session
                    .goal_record()
                    .filter(|record| crate::goal::phase_stops_children(record.phase))
                    .map(|record| record.id)
            });
        let result = if let Some(goal_id) = goal_id {
            host.subagents().settle_goal(&goal_id).await.map(|_| ())
        } else {
            Ok(())
        };
        self.publish_presentation(host);
        result
    }

    pub(crate) async fn cancel_from_user(&self) -> Result<(), String> {
        let result = if let Some(host) = self.host.lock().await.as_ref() {
            if host.session().active_stream_goal_id().is_some() {
                host.session()
                    .pause_goal_for_manual_cancel()
                    .await
                    .map_err(|error| error.to_string())
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        self.cancel();
        self.settle_goal_children().await?;
        result
    }
}
