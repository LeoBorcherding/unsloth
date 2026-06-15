use std::time::SystemTime;

use crate::plan::PlanDocument;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PlanSessionState {
    document: Option<PlanDocument>,
    tracked_artifact: Option<TrackedPlanArtifact>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TrackedPlanArtifact {
    slug: String,
    modified_at: SystemTime,
}

impl PlanSessionState {
    pub(crate) fn document(&self) -> Option<&PlanDocument> {
        self.document.as_ref()
    }

    pub(crate) fn has_document(&self) -> bool {
        self.document.is_some()
    }

    pub(crate) fn tracked_artifact(&self) -> Option<&TrackedPlanArtifact> {
        self.tracked_artifact.as_ref()
    }

    pub(crate) fn artifact_needs_reload(&self, modified_at: Option<SystemTime>) -> bool {
        self.tracked_artifact
            .as_ref()
            .is_some_and(|artifact| Some(artifact.modified_at) != modified_at)
    }

    pub(crate) fn set_document(&mut self, document: PlanDocument) {
        self.tracked_artifact = document
            .modified_at
            .map(|modified_at| TrackedPlanArtifact::new(document.slug.clone(), modified_at));
        self.document = Some(document);
    }

    pub(crate) fn clear(&mut self) {
        self.document = None;
        self.tracked_artifact = None;
    }

    pub(crate) fn section_count(&self) -> usize {
        self.document
            .as_ref()
            .map(|document| document.sections.len())
            .unwrap_or_default()
    }
}

impl TrackedPlanArtifact {
    fn new(slug: String, modified_at: SystemTime) -> Self {
        Self { slug, modified_at }
    }

    pub(crate) fn slug(&self) -> &str {
        &self.slug
    }
}
