use std::time::SystemTime;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct PlanArtifactState {
    current: Option<PlanArtifact>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlanArtifact {
    slug: String,
    modified: Option<SystemTime>,
}

impl PlanArtifactState {
    pub(super) fn slug(&self) -> Option<&str> {
        self.current.as_ref().map(|artifact| artifact.slug.as_str())
    }

    pub(super) fn modified(&self) -> Option<SystemTime> {
        self.current.as_ref().and_then(|artifact| artifact.modified)
    }

    pub(super) fn track(&mut self, slug: impl Into<String>, modified: Option<SystemTime>) {
        self.current = Some(PlanArtifact {
            slug: slug.into(),
            modified,
        });
    }

    pub(super) fn clear(&mut self) {
        self.current = None;
    }
}
