use std::path::PathBuf;
use std::time::SystemTime;

use mimir_memory::{PlanLifecycleStatus, PlanNoticeKind, SessionPlanLifecycle};
use mimir_types::{PlanArtifactIdentity, PlanProposal};

use super::markdown::sections_from_proposal;

/// A current, reviewable plan. Temporary file unavailability lives outside this type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDocument {
    pub session_id: String,
    plan_id: String,
    pub slug: String,
    pub path: PathBuf,
    pub modified_at: Option<SystemTime>,
    pub markdown: String,
    pub proposal: PlanProposal,
    pub sections: Vec<PlanSection>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanSection {
    pub title: String,
    pub body: String,
}

impl PlanDocument {
    pub fn from_proposal(
        session_id: String,
        identity: PlanArtifactIdentity,
        path: PathBuf,
        modified_at: Option<SystemTime>,
        markdown: String,
        mut proposal: PlanProposal,
    ) -> color_eyre::Result<Self> {
        proposal.name = identity.display_name;
        let proposal = proposal.normalized();
        color_eyre::eyre::ensure!(
            proposal.is_reviewable(),
            "plan artifact '{}' requires non-empty proposal tabs and delivery stages with titles and bodies",
            path.display()
        );
        let sections = sections_from_proposal(&proposal);
        Ok(Self {
            session_id,
            plan_id: identity.plan_id,
            slug: identity.slug,
            path,
            modified_at,
            markdown,
            proposal,
            sections,
        })
    }

    pub fn lifecycle(
        &self,
        status: PlanLifecycleStatus,
        notice_kind: PlanNoticeKind,
        source_tool_id: Option<String>,
    ) -> SessionPlanLifecycle {
        SessionPlanLifecycle {
            artifact: self.identity(),
            notice_kind,
            status,
            source_tool_id,
        }
    }

    pub fn identity(&self) -> PlanArtifactIdentity {
        PlanArtifactIdentity::new(self.plan_id.clone(), self.slug.clone(), self.display_name())
    }

    pub fn selected_section(&self, selected: usize) -> Option<&PlanSection> {
        self.sections
            .get(selected)
            .or_else(|| self.sections.first())
    }

    pub fn display_name(&self) -> String {
        self.proposal.name.clone()
    }
}
