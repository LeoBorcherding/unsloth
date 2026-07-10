//! Request mode selection types.

use serde::{Deserialize, Serialize, ser::SerializeStruct};

/// Agent session access mode.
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
}

/// Request-local build submode selected for a user run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuildSubmode {
    Chat,
    AdvancedChat,
    Brainstorm,
    FastCode,
    Code,
    RunVerify,
    Setup,
    Niche,
}

impl BuildSubmode {
    /// Returns the Mimir decision-tree priority.
    #[must_use]
    pub const fn decision_priority(self) -> u8 {
        match self {
            Self::Chat => 10,
            Self::AdvancedChat => 20,
            Self::Brainstorm => 30,
            Self::RunVerify => 40,
            Self::FastCode => 50,
            Self::Setup => 60,
            Self::Code => 90,
            Self::Niche => 95,
        }
    }

    /// Returns the stable snake-case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::AdvancedChat => "advanced_chat",
            Self::Brainstorm => "brainstorm",
            Self::FastCode => "fast_code",
            Self::Code => "code",
            Self::RunVerify => "run_verify",
            Self::Setup => "setup",
            Self::Niche => "niche",
        }
    }

    /// Returns the stable model-facing mode identifier.
    #[must_use]
    pub const fn mode_id(self) -> &'static str {
        match self {
            Self::Chat => "CHAT",
            Self::AdvancedChat => "ADVANCED_CHAT",
            Self::Brainstorm => "BRAINSTORM",
            Self::FastCode => "FAST_CODE",
            Self::Code => "CODE",
            Self::RunVerify => "RUN_VERIFY",
            Self::Setup => "SETUP",
            Self::Niche => "NICHE",
        }
    }

    /// Parses a build mode identifier.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match normalize_mode_token(value).as_str() {
            "CHAT" => Some(Self::Chat),
            "ADVANCED_CHAT" => Some(Self::AdvancedChat),
            "BRAINSTORM" => Some(Self::Brainstorm),
            "FAST_CODE" => Some(Self::FastCode),
            "CODE" => Some(Self::Code),
            "RUN_VERIFY" => Some(Self::RunVerify),
            "SETUP" => Some(Self::Setup),
            "NICHE" => Some(Self::Niche),
            _ => None,
        }
    }

    /// Returns whether this submode may use structured status updates.
    #[must_use]
    pub const fn allows_status_updates(self) -> bool {
        matches!(
            self,
            Self::Brainstorm | Self::Code | Self::Setup | Self::Niche
        )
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
    /// Returns the stable label used in traces and JSON output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Build(submode) => submode.as_str(),
        }
    }

    /// Returns the stable model-facing mode identifier.
    #[must_use]
    pub const fn mode_id(self) -> &'static str {
        match self {
            Self::Plan => "PLAN",
            Self::Build(submode) => submode.mode_id(),
        }
    }

    /// Parses a mode identifier.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        let token = normalize_mode_token(value);
        if token == "PLAN" {
            return Some(Self::Plan);
        }
        BuildSubmode::parse(&token).map(Self::Build)
    }

    /// Returns the persisted coarse session mode.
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

    /// Returns the Mimir decision-tree priority.
    #[must_use]
    pub const fn decision_priority(self) -> u8 {
        match self {
            Self::Plan => 0,
            Self::Build(submode) => submode.decision_priority(),
        }
    }
}

/// Where the selected mode came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModeSelectionOrigin {
    Requested,
    Default,
    Router,
    Persisted,
}

impl ModeSelectionOrigin {
    /// Returns the stable snake-case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Requested => "requested",
            Self::Default => "default",
            Self::Router => "router",
            Self::Persisted => "persisted",
        }
    }
}

/// Candidate modes supplied to routing, or one resolved active mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModeSelection {
    modes: Vec<TurnMode>,
}

impl ModeSelection {
    /// Creates a mode selection.
    ///
    /// # Panics
    /// Panics when the mode set is empty, duplicated, or crosses session modes.
    #[must_use]
    pub fn new(modes: Vec<TurnMode>) -> Self {
        Self::try_new(modes).expect("invalid mode selection")
    }

    /// Creates a mode selection and reports validation errors.
    ///
    /// # Errors
    /// Returns an error when the mode set violates selection invariants.
    pub fn try_new(modes: Vec<TurnMode>) -> std::result::Result<Self, String> {
        let selection = Self { modes };
        selection.validate()?;
        Ok(selection)
    }

    /// Returns candidate modes, or the single resolved active mode.
    #[must_use]
    pub fn modes(&self) -> &[TurnMode] {
        &self.modes
    }

    /// Returns the only mode, when the set is single-mode.
    #[must_use]
    pub fn single_mode(&self) -> Option<TurnMode> {
        match self.modes.as_slice() {
            [mode] => Some(*mode),
            _ => None,
        }
    }

    /// Returns the coarse session mode for this selection.
    #[must_use]
    pub fn session_mode(&self) -> SessionMode {
        self.modes[0].session_mode()
    }

    /// Returns whether this selection contains a mode.
    #[must_use]
    pub fn contains(&self, mode: TurnMode) -> bool {
        self.modes.contains(&mode)
    }

    /// Returns modes sorted by Mimir decision priority.
    #[must_use]
    pub fn decision_modes(&self) -> Vec<TurnMode> {
        let mut modes = self.modes.clone();
        modes.sort_by_key(|mode| mode.decision_priority());
        modes
    }

    /// Validates mode-set consistency.
    ///
    /// # Errors
    /// Returns an error when the mode set is invalid.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.modes.is_empty() {
            return Err("modes must not be empty".to_string());
        }
        let expected_session = self.modes[0].session_mode();
        for (index, mode) in self.modes.iter().enumerate() {
            if mode.session_mode() != expected_session {
                return Err("modes must not cross session modes".to_string());
            }
            if self.modes[..index].contains(mode) {
                return Err(format!("duplicate mode '{}'", mode.as_str()));
            }
        }
        Ok(())
    }

    /// Creates a single-mode selection.
    #[must_use]
    pub fn single(mode: TurnMode) -> Self {
        Self::new(vec![mode])
    }

    /// Creates the default code-task mode selection.
    #[must_use]
    pub fn code_task() -> Self {
        Self::new(vec![
            TurnMode::Build(BuildSubmode::FastCode),
            TurnMode::Build(BuildSubmode::Code),
            TurnMode::Build(BuildSubmode::RunVerify),
            TurnMode::Build(BuildSubmode::Setup),
            TurnMode::Build(BuildSubmode::Niche),
        ])
    }

    /// Creates a default selection for a coarse session mode.
    #[must_use]
    pub fn default_for_session_mode(mode: SessionMode) -> Self {
        match mode {
            SessionMode::Build => Self::single(TurnMode::Build(BuildSubmode::Code)),
            SessionMode::Plan => Self::single(TurnMode::Plan),
        }
    }

    /// Returns whether the selection can be reused in this session mode.
    #[must_use]
    pub fn compatible_with_session_mode(&self, mode: SessionMode) -> bool {
        self.modes
            .iter()
            .all(|selected| selected.session_mode() == mode)
    }

    /// Returns whether any selected mode can use status updates.
    #[must_use]
    pub fn allows_status_updates(&self) -> bool {
        self.modes.iter().any(|mode| mode.allows_status_updates())
    }

    /// Returns modes as stable labels.
    #[must_use]
    pub fn mode_labels(&self) -> Vec<&'static str> {
        self.modes.iter().map(|mode| mode.as_str()).collect()
    }
}

impl Serialize for ModeSelection {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut state = serializer.serialize_struct("ModeSelection", 1)?;
        state.serialize_field("modes", &self.mode_labels())?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for ModeSelection {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawModeSelection {
            modes: Vec<String>,
        }

        let raw = RawModeSelection::deserialize(deserializer)?;
        let modes = raw
            .modes
            .iter()
            .map(|mode| {
                TurnMode::parse(mode).ok_or_else(|| {
                    serde::de::Error::custom(format!("mode '{mode}' is not recognized"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::try_new(modes).map_err(serde::de::Error::custom)
    }
}

fn normalize_mode_token(value: &str) -> String {
    value
        .trim()
        .trim_matches(|ch: char| ch == '"' || ch == '\'' || ch == '`' || ch == '[' || ch == ']')
        .replace('-', "_")
        .to_ascii_uppercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_selection_deserialization_rejects_duplicates() {
        let error = serde_json::from_value::<ModeSelection>(serde_json::json!({
            "modes": ["code", "code"]
        }))
        .expect_err("duplicates are invalid");

        assert!(error.to_string().contains("duplicate mode 'code'"));
    }

    #[test]
    fn default_build_selection_uses_single_code_mode() {
        let selection = ModeSelection::default_for_session_mode(SessionMode::Build);

        assert_eq!(selection.session_mode(), SessionMode::Build);
        assert_eq!(selection.mode_labels(), vec!["code"]);
        assert_eq!(
            selection.single_mode(),
            Some(TurnMode::Build(BuildSubmode::Code))
        );
    }

    #[test]
    fn code_task_selection_uses_code_modes_only() {
        let selection = ModeSelection::code_task();

        assert_eq!(selection.session_mode(), SessionMode::Build);
        assert_eq!(selection.single_mode(), None);
        assert_eq!(
            selection.mode_labels(),
            vec!["fast_code", "code", "run_verify", "setup", "niche"]
        );
    }

    #[test]
    fn decision_modes_use_mimir_priority() {
        let selection = ModeSelection::code_task();

        let labels = selection
            .decision_modes()
            .iter()
            .map(|mode| mode.as_str())
            .collect::<Vec<_>>();

        assert_eq!(
            labels,
            vec!["run_verify", "fast_code", "setup", "code", "niche"]
        );
    }

    #[test]
    fn mode_selection_serializes_with_stable_labels() {
        let selection = ModeSelection::code_task();

        assert_eq!(
            serde_json::to_value(selection).expect("selection should serialize"),
            serde_json::json!({
                "modes": ["fast_code", "code", "run_verify", "setup", "niche"]
            })
        );
    }

    #[test]
    fn status_updates_follow_selected_mode_set() {
        assert!(ModeSelection::code_task().allows_status_updates());
        assert!(ModeSelection::single(TurnMode::Build(BuildSubmode::Code)).allows_status_updates());
        assert!(
            !ModeSelection::single(TurnMode::Build(BuildSubmode::RunVerify))
                .allows_status_updates()
        );
        assert!(
            !ModeSelection::single(TurnMode::Build(BuildSubmode::Chat)).allows_status_updates()
        );
    }
}
