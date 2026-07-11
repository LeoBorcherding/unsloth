use std::path::PathBuf;
use std::time::SystemTime;

use cersei_agent::PlanArtifactRef;
use cersei_memory::{PlanLifecycleStatus, SessionPlanLifecycle};
use cersei_types::PlanProposal;

use super::frontmatter::slug_for_prompt;
use super::markdown::{parse_sections, sections_from_proposal};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDocument {
    pub session_id: String,
    pub slug: String,
    pub path: PathBuf,
    pub modified_at: Option<SystemTime>,
    pub markdown: String,
    pub proposal: Option<PlanProposal>,
    pub sections: Vec<PlanSection>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanSection {
    pub title: String,
    pub body: String,
}

impl PlanDocument {
    pub fn new(
        session_id: String,
        slug: String,
        path: PathBuf,
        modified_at: Option<SystemTime>,
        markdown: String,
    ) -> Self {
        let sections = parse_sections(&markdown);
        Self {
            session_id,
            slug,
            path,
            modified_at,
            markdown,
            proposal: None,
            sections,
        }
    }

    pub fn from_proposal(
        session_id: String,
        slug: String,
        path: PathBuf,
        modified_at: Option<SystemTime>,
        markdown: String,
        proposal: PlanProposal,
    ) -> Self {
        let sections = sections_from_proposal(&proposal);
        Self {
            session_id,
            slug,
            path,
            modified_at,
            markdown,
            proposal: Some(proposal),
            sections,
        }
    }

    pub fn lifecycle(
        &self,
        status: PlanLifecycleStatus,
        source_tool_id: Option<String>,
    ) -> SessionPlanLifecycle {
        SessionPlanLifecycle {
            artifact: PlanArtifactRef::new(
                self.slug.clone(),
                self.path.clone(),
                self.slug.clone(),
                self.display_name(),
            ),
            status,
            source_tool_id,
        }
    }

    pub fn selected_section(&self, selected: usize) -> Option<&PlanSection> {
        self.sections
            .get(selected)
            .or_else(|| self.sections.first())
    }

    pub fn final_section(&self) -> Option<&PlanSection> {
        self.sections.last()
    }

    pub fn display_name(&self) -> String {
        if let Some(proposal) = &self.proposal {
            let name = proposal.name.trim();
            if !name.is_empty() {
                return name.to_string();
            }
        }

        let session_prefix = slug_for_prompt(&self.session_id);
        let scoped_prefix = format!("{session_prefix}-");
        let slug = self.slug.strip_prefix(&scoped_prefix).unwrap_or(&self.slug);
        let slug = slug.trim_matches('-');
        if slug.is_empty() {
            "plan".to_string()
        } else {
            slug.to_string()
        }
    }
}
