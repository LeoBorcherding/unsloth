use std::path::{Path, PathBuf};

use super::PlanDocument;
use cersei_agent::PlanArtifactRef;

#[derive(Debug, Clone, PartialEq, Eq)]
/// Identifies a saved plan file for session-owned artifact watching.
pub struct PlanArtifactSnapshot {
    session_id: String,
    slug: String,
    path: PathBuf,
}

impl PlanArtifactSnapshot {
    /// Creates a snapshot from persisted lifecycle state.
    pub fn new(session_id: String, slug: String, path: PathBuf) -> Self {
        Self {
            session_id,
            slug,
            path,
        }
    }

    /// Creates a snapshot from a saved plan document.
    pub fn from_document(document: &PlanDocument) -> Option<Self> {
        document.modified_at?;
        Some(Self {
            session_id: document.session_id.clone(),
            slug: document.slug.clone(),
            path: document.path.clone(),
        })
    }

    /// Creates a snapshot from a session-scoped plan artifact reference.
    pub fn from_artifact_ref(session_id: &str, artifact: &PlanArtifactRef) -> Self {
        Self::new(
            session_id.to_string(),
            artifact.slug.clone(),
            artifact.path.clone(),
        )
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
}
