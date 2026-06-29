use std::path::PathBuf;
use std::time::SystemTime;

use cersei_types::PlanProposal;

use super::frontmatter::slug_for_prompt;
use super::markdown::{parse_sections, sections_from_proposal};

/// Review lifecycle status persisted in plan frontmatter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanStatus {
    /// A plan is being drafted.
    Drafting,
    /// A submitted plan awaits user review.
    ReviewPending,
    /// A plan was saved and the task flow stopped.
    SavedStopped,
    /// A plan accepted for implementation.
    Accepted,
    /// A plan is being implemented.
    Implementing,
    /// A plan implementation completed.
    Completed,
    /// A plan was abandoned on this branch.
    Abandoned,
}

impl PlanStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Drafting => "drafting",
            Self::ReviewPending => "review_pending",
            Self::SavedStopped => "saved_stopped",
            Self::Accepted => "accepted",
            Self::Implementing => "implementing",
            Self::Completed => "completed",
            Self::Abandoned => "abandoned",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "drafting" => Some(Self::Drafting),
            "review_pending" => Some(Self::ReviewPending),
            "saved_stopped" => Some(Self::SavedStopped),
            "accepted" => Some(Self::Accepted),
            "implementing" => Some(Self::Implementing),
            "completed" => Some(Self::Completed),
            "abandoned" => Some(Self::Abandoned),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDocument {
    pub session_id: String,
    pub status: PlanStatus,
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
        Self::with_status(
            session_id,
            PlanStatus::ReviewPending,
            slug,
            path,
            modified_at,
            markdown,
        )
    }

    pub fn with_status(
        session_id: String,
        status: PlanStatus,
        slug: String,
        path: PathBuf,
        modified_at: Option<SystemTime>,
        markdown: String,
    ) -> Self {
        let sections = parse_sections(&markdown);
        Self {
            session_id,
            status,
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
        Self::from_proposal_with_status(
            session_id,
            PlanStatus::ReviewPending,
            slug,
            path,
            modified_at,
            markdown,
            proposal,
        )
    }

    pub fn from_proposal_with_status(
        session_id: String,
        status: PlanStatus,
        slug: String,
        path: PathBuf,
        modified_at: Option<SystemTime>,
        markdown: String,
        proposal: PlanProposal,
    ) -> Self {
        let sections = sections_from_proposal(&proposal);
        Self {
            session_id,
            status,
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
        let slug = strip_leading_noise_tokens(slug).trim_matches('-');
        if slug.is_empty() {
            "plan".to_string()
        } else {
            slug.to_string()
        }
    }
}

fn strip_leading_noise_tokens(slug: &str) -> &str {
    let mut start = 0usize;
    for token in slug.split('-') {
        if token.is_empty() {
            start = start.saturating_add(1);
            continue;
        }
        if !is_noise_slug_token(token) {
            break;
        }
        start = start.saturating_add(token.len()).saturating_add(1);
    }
    slug.get(start.min(slug.len())..).unwrap_or(slug)
}

fn is_noise_slug_token(token: &str) -> bool {
    let has_digit = token.chars().any(|ch| ch.is_ascii_digit());
    has_digit
        && token
            .chars()
            .all(|ch| ch.is_ascii_hexdigit() || matches!(ch, 't' | 'z'))
}
