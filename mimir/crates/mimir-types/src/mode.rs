//! Build and Plan execution modes.

use serde::{Deserialize, Serialize};

/// Agent session execution and access mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    /// Build operation with the configured permission policy.
    #[default]
    Build,
    /// Read-only planning mode.
    Plan,
}

impl SessionMode {
    /// Returns the stable snake-case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Plan => "plan",
        }
    }

    /// Returns the model-facing mode identifier.
    #[must_use]
    pub const fn mode_id(self) -> &'static str {
        match self {
            Self::Build => "BUILD",
            Self::Plan => "PLAN",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SessionMode;

    #[test]
    fn build_is_default_and_modes_round_trip_as_coarse_labels() {
        assert_eq!(SessionMode::default(), SessionMode::Build);
        for mode in [SessionMode::Build, SessionMode::Plan] {
            let value = serde_json::to_value(mode).unwrap();
            assert_eq!(value, mode.as_str());
            assert_eq!(serde_json::from_value::<SessionMode>(value).unwrap(), mode);
        }
        assert_eq!(SessionMode::Build.mode_id(), "BUILD");
        assert_eq!(SessionMode::Plan.mode_id(), "PLAN");
    }
}
