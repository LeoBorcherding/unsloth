use serde::{Deserialize, Serialize};

use crate::SessionMode;

/// Request-local build submode selected for a user run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuildSubmode {
    Chat,
    Analyze,
    FastCode,
    Code,
    RunVerify,
    Setup,
    Niche,
}

impl BuildSubmode {
    /// Stable snake-case label used in traces and JSON output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Analyze => "analyze",
            Self::FastCode => "fast_code",
            Self::Code => "code",
            Self::RunVerify => "run_verify",
            Self::Setup => "setup",
            Self::Niche => "niche",
        }
    }

    /// Mimir-compatible mode identifier.
    #[must_use]
    pub const fn mode_id(self) -> &'static str {
        match self {
            Self::Chat => "CHAT",
            Self::Analyze => "ANALYZE",
            Self::FastCode => "FAST_CODE",
            Self::Code => "CODE",
            Self::RunVerify => "RUN_VERIFY",
            Self::Setup => "SETUP",
            Self::Niche => "NICHE",
        }
    }

    /// Returns whether the model may request escalation to Code.
    #[must_use]
    pub const fn can_escalate_to_code(self) -> bool {
        matches!(
            self,
            Self::FastCode | Self::RunVerify | Self::Setup | Self::Niche
        )
    }

    /// Returns whether this submode may use structured status updates.
    #[must_use]
    pub const fn allows_status_updates(self) -> bool {
        matches!(self, Self::Code | Self::Setup | Self::Niche)
    }
}

/// Request-local mode selected for one agent run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnMode {
    Plan,
    Build(BuildSubmode),
}

impl TurnMode {
    /// Stable label used in traces and JSON output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Build(submode) => submode.as_str(),
        }
    }

    /// Persisted coarse session mode needed by existing plan/build state.
    #[must_use]
    pub const fn session_mode(self) -> SessionMode {
        match self {
            Self::Plan => SessionMode::Plan,
            Self::Build(_) => SessionMode::Build,
        }
    }

    /// Returns the build submode, if this is a build turn.
    #[must_use]
    pub const fn build_submode(self) -> Option<BuildSubmode> {
        match self {
            Self::Plan => None,
            Self::Build(submode) => Some(submode),
        }
    }

    /// Returns whether structured status updates are allowed.
    #[must_use]
    pub const fn allows_status_updates(self) -> bool {
        match self {
            Self::Plan => true,
            Self::Build(submode) => submode.allows_status_updates(),
        }
    }
}

/// Where the selected mode came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationSource {
    Session,
    Heuristic,
    Classifier,
    Fallback,
}

impl ClassificationSource {
    /// Stable snake-case label used in traces and JSON output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Session => "session",
            Self::Heuristic => "heuristic",
            Self::Classifier => "classifier",
            Self::Fallback => "fallback",
        }
    }
}

/// Result of selecting a request-local mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeClassification {
    pub mode: TurnMode,
    pub source: ClassificationSource,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub fallback_reason: Option<String>,
}

impl ModeClassification {
    /// Creates a classification result without classifier provider metadata.
    #[must_use]
    pub fn new(mode: TurnMode, source: ClassificationSource) -> Self {
        Self {
            mode,
            source,
            provider: None,
            model: None,
            fallback_reason: None,
        }
    }

    /// Creates a classifier-backed classification result.
    #[must_use]
    pub fn classifier(
        mode: TurnMode,
        provider: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            mode,
            source: ClassificationSource::Classifier,
            provider: Some(provider.into()),
            model: Some(model.into()),
            fallback_reason: None,
        }
    }

    /// Creates a fallback result, preserving classifier metadata when known.
    #[must_use]
    pub fn fallback(
        mode: TurnMode,
        provider: Option<String>,
        model: Option<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            mode,
            source: ClassificationSource::Fallback,
            provider,
            model,
            fallback_reason: Some(reason.into()),
        }
    }
}

/// Records an explicit request-local mode escalation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeEscalation {
    pub from: BuildSubmode,
    pub to: BuildSubmode,
    pub reason: String,
}
