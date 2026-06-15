use std::path::PathBuf;
use std::time::SystemTime;

use cersei::types::PlanProposal;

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

    pub fn selected_section(&self, selected: usize) -> Option<&PlanSection> {
        self.sections
            .get(selected)
            .or_else(|| self.sections.first())
    }
}
