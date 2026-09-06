use color_eyre::eyre::{Result, eyre};
use mimir_memory::{PlanLifecycleStatus, SessionPlanLifecycle};
use mimir_plugin::session_control::PlanDecision;

use super::SessionHost;
use crate::plan::PlanDocument;

impl SessionHost {
    /// Persist the user's decision before admitting implementation work.
    pub(crate) async fn decide_plan(
        &self,
        document: &PlanDocument,
        mut lifecycle: SessionPlanLifecycle,
        decision: PlanDecision,
    ) -> Result<(SessionPlanLifecycle, Option<mimir_agent::RunInput>)> {
        if document.session_id != self.session_config.id {
            return Err(eyre!("plan belongs to another session"));
        }
        let (status, input) = match decision {
            PlanDecision::Implement => {
                if !self.session.has_agent() {
                    return Err(eyre!("connect a model before implementing the plan"));
                }
                (
                    PlanLifecycleStatus::Accepted,
                    Some(mimir_agent::RunInput::accepted_plan_artifact(
                        document.markdown.clone(),
                        mimir_agent::AcceptedPlanContext::CurrentSession,
                        lifecycle.artifact.clone(),
                    )),
                )
            }
            PlanDecision::SaveAndStop => (PlanLifecycleStatus::SavedStopped, None),
        };
        lifecycle.status = status;
        lifecycle.source_tool_id = None;
        if self.session.has_agent() {
            self.session
                .append_plan_lifecycle(lifecycle.clone())
                .await?;
        } else {
            self.memory
                .append_entries(
                    &self.session_config.id,
                    mimir_memory::SessionAppendParent::Active,
                    &[mimir_memory::SessionAppendItem::PlanLifecycle(
                        lifecycle.clone(),
                    )],
                )
                .await?;
        }
        self.session.clear_plan_artifact();
        Ok((lifecycle, input))
    }
}
