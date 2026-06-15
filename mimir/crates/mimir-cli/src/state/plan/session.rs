use crate::plan::{PlanArtifactSnapshot, PlanDocument};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PlanSessionState {
    session_id: Option<String>,
    document: Option<PlanDocument>,
    tracked_artifact: Option<PlanArtifactSnapshot>,
}

impl PlanSessionState {
    pub(crate) fn start_session(&mut self, session_id: &str) -> bool {
        let changed = self.session_id.as_deref() != Some(session_id);
        if changed {
            self.document = None;
            self.tracked_artifact = None;
            self.session_id = Some(session_id.to_string());
        }
        changed
    }

    #[cfg(test)]
    pub(crate) fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    pub(crate) fn document(&self) -> Option<&PlanDocument> {
        self.document.as_ref()
    }

    pub(crate) fn has_document(&self) -> bool {
        self.document.is_some()
    }

    pub(crate) fn tracked_artifact(&self) -> Option<&PlanArtifactSnapshot> {
        self.tracked_artifact.as_ref()
    }

    pub(crate) fn set_document(&mut self, document: PlanDocument) -> bool {
        if let Some(session_id) = self.session_id.as_deref() {
            if session_id != document.session_id {
                self.clear_document();
                return false;
            }
        } else {
            self.session_id = Some(document.session_id.clone());
        }
        self.tracked_artifact = PlanArtifactSnapshot::from_document(&document);
        self.document = Some(document);
        true
    }

    pub(crate) fn clear_document(&mut self) {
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
