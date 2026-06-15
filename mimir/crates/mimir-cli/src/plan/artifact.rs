use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::PlanDocument;

#[derive(Debug, Clone, PartialEq, Eq)]
/// Identifies a saved plan file for reload checks.
pub struct PlanArtifactSnapshot {
    session_id: String,
    slug: String,
    path: PathBuf,
    stamp: PlanArtifactStamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Records whether a saved plan artifact exists on disk.
pub enum PlanArtifactStamp {
    Missing,
    Present { modified_at: Option<SystemTime> },
}

impl PlanArtifactSnapshot {
    /// Creates a snapshot from a saved plan document.
    pub fn from_document(document: &PlanDocument) -> Option<Self> {
        let modified_at = document.modified_at?;
        Some(Self {
            session_id: document.session_id.clone(),
            slug: document.slug.clone(),
            path: document.path.clone(),
            stamp: PlanArtifactStamp::present(Some(modified_at)),
        })
    }

    /// Returns the owning session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Returns the plan slug.
    pub fn slug(&self) -> &str {
        &self.slug
    }

    /// Returns the saved plan path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the captured artifact stamp.
    pub const fn stamp(&self) -> PlanArtifactStamp {
        self.stamp
    }

    /// Returns whether the observed stamp differs from the snapshot.
    pub fn needs_reload(&self, observed: PlanArtifactStamp) -> bool {
        self.stamp != observed
    }
}

impl PlanArtifactStamp {
    /// Creates a present stamp from an optional modified time.
    pub const fn present(modified_at: Option<SystemTime>) -> Self {
        Self::Present { modified_at }
    }
}
