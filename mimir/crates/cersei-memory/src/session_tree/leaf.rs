//! Active branch leaf targets.

use super::transcript::SessionTranscript;

/// Target used when resolving a session branch.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SessionLeafTarget {
    /// Use the transcript's latest branch entry.
    #[default]
    Default,
    /// Use the root before any branch entry.
    Root,
    /// Use a specific branch entry.
    Entry(String),
}

impl SessionLeafTarget {
    /// Creates a target for one branch entry.
    #[must_use]
    pub fn entry(id: impl Into<String>) -> Self {
        Self::Entry(id.into())
    }

    /// Creates a root or entry target from an optional entry id.
    #[must_use]
    pub fn from_entry_id(id: Option<String>) -> Self {
        id.map_or(Self::Root, Self::Entry)
    }

    /// Resolves this target to a concrete entry id for a transcript.
    #[must_use]
    pub fn resolved_entry_id(&self, transcript: &SessionTranscript) -> Option<String> {
        match self {
            Self::Default => transcript.default_leaf_id(),
            Self::Root => None,
            Self::Entry(id) => {
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_string())
            }
        }
    }

    pub(crate) fn entry_id_or_else(
        self,
        default: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        match self {
            Self::Default => default(),
            Self::Root => None,
            Self::Entry(id) => {
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_string())
            }
        }
    }

    pub(crate) fn from_path(id: Option<&str>) -> Self {
        id.map_or(Self::Root, |id| Self::Entry(id.to_string()))
    }

    pub(crate) fn from_owned(id: Option<String>) -> Self {
        id.map_or(Self::Root, Self::Entry)
    }
}
