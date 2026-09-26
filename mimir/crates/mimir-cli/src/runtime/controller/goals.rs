use std::sync::Arc;

use super::SessionController;
use crate::commands::GoalCommand;
use mimir_agent::RunInput;

pub(crate) struct GoalCommandResult {
    pub(super) record: Option<mimir_types::GoalRecord>,
    pub(super) request_id: Option<String>,
}

impl SessionController {
    /// Goal controls can operate while the owned request is running. Starting or
    /// resuming a goal uses the same admission and driver as an ordinary prompt.
    pub(crate) async fn execute_goal(
        self: &Arc<Self>,
        command: GoalCommand,
        input: Option<RunInput>,
    ) -> Result<GoalCommandResult, String> {
        let lease = if matches!(
            command,
            GoalCommand::Start { .. } | GoalCommand::Resume { .. }
        ) {
            Some(self.acquire_prompt()?)
        } else {
            None
        };
        let mut locked = self.host.lock().await;
        let host = locked.as_mut().ok_or("session is closed")?;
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
            .map_err(str::to_string)?;
        self.publish_presentation(host);
        drop(locked);
        if let Some(cancel) = captured_cancel {
            cancel.cancel();
        }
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
                self.persist_goal_changes().await?;
                if let Some(host) = self.host.lock().await.as_mut() {
                    Self::settle_stopped_goal_children(host);
                    Self::settle_terminal_goal(host);
                    self.publish_presentation(host);
                }
                Some(record)
            }
        };
        Ok(GoalCommandResult { record, request_id })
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
        result
    }
}
