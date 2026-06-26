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
    /// Returns the stable snake-case label.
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

    /// Returns the stable model-facing mode identifier.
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

    /// Parses a build mode identifier.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match normalize_mode_token(value).as_str() {
            "CHAT" => Some(Self::Chat),
            "ANALYZE" => Some(Self::Analyze),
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
}

/// Where the selected mode came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModeSelectionOrigin {
    Persisted,
    Requested,
    Default,
    Switch,
}

impl ModeSelectionOrigin {
    /// Returns the stable snake-case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Persisted => "persisted",
            Self::Requested => "requested",
            Self::Default => "default",
            Self::Switch => "switch",
        }
    }
}

/// Stable family of modes allowed for one request selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModeFamily {
    Plan,
    Chat,
    Analyze,
    FastCode,
    Code,
    CodeTask,
    RunVerify,
    Setup,
    Niche,
}

const PLAN_MODES: [TurnMode; 1] = [TurnMode::Plan];
const CHAT_MODES: [TurnMode; 1] = [TurnMode::Build(BuildSubmode::Chat)];
const ANALYZE_MODES: [TurnMode; 1] = [TurnMode::Build(BuildSubmode::Analyze)];
const FAST_CODE_MODES: [TurnMode; 1] = [TurnMode::Build(BuildSubmode::FastCode)];
const CODE_MODES: [TurnMode; 1] = [TurnMode::Build(BuildSubmode::Code)];
const CODE_TASK_MODES: [TurnMode; 5] = [
    TurnMode::Build(BuildSubmode::FastCode),
    TurnMode::Build(BuildSubmode::Code),
    TurnMode::Build(BuildSubmode::RunVerify),
    TurnMode::Build(BuildSubmode::Setup),
    TurnMode::Build(BuildSubmode::Niche),
];
const RUN_VERIFY_MODES: [TurnMode; 1] = [TurnMode::Build(BuildSubmode::RunVerify)];
const SETUP_MODES: [TurnMode; 1] = [TurnMode::Build(BuildSubmode::Setup)];
const NICHE_MODES: [TurnMode; 1] = [TurnMode::Build(BuildSubmode::Niche)];

impl ModeFamily {
    /// Returns the stable snake-case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Chat => "chat",
            Self::Analyze => "analyze",
            Self::FastCode => "fast_code",
            Self::Code => "code",
            Self::CodeTask => "code_task",
            Self::RunVerify => "run_verify",
            Self::Setup => "setup",
            Self::Niche => "niche",
        }
    }

    /// Parses a mode family label.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match normalize_mode_token(value).as_str() {
            "PLAN" => Some(Self::Plan),
            "CHAT" => Some(Self::Chat),
            "ANALYZE" => Some(Self::Analyze),
            "FAST_CODE" => Some(Self::FastCode),
            "CODE" => Some(Self::Code),
            "CODE_TASK" => Some(Self::CodeTask),
            "RUN_VERIFY" => Some(Self::RunVerify),
            "SETUP" => Some(Self::Setup),
            "NICHE" => Some(Self::Niche),
            _ => None,
        }
    }

    /// Returns modes allowed under this family in stable render order.
    #[must_use]
    pub const fn allowed_modes(self) -> &'static [TurnMode] {
        match self {
            Self::Plan => &PLAN_MODES,
            Self::Chat => &CHAT_MODES,
            Self::Analyze => &ANALYZE_MODES,
            Self::FastCode => &FAST_CODE_MODES,
            Self::Code => &CODE_MODES,
            Self::CodeTask => &CODE_TASK_MODES,
            Self::RunVerify => &RUN_VERIFY_MODES,
            Self::Setup => &SETUP_MODES,
            Self::Niche => &NICHE_MODES,
        }
    }

    /// Returns the default selected mode for this family.
    #[must_use]
    pub const fn default_mode(self) -> TurnMode {
        match self {
            Self::Plan => TurnMode::Plan,
            Self::Chat => TurnMode::Build(BuildSubmode::Chat),
            Self::Analyze => TurnMode::Build(BuildSubmode::Analyze),
            Self::FastCode => TurnMode::Build(BuildSubmode::FastCode),
            Self::Code | Self::CodeTask => TurnMode::Build(BuildSubmode::Code),
            Self::RunVerify => TurnMode::Build(BuildSubmode::RunVerify),
            Self::Setup => TurnMode::Build(BuildSubmode::Setup),
            Self::Niche => TurnMode::Build(BuildSubmode::Niche),
        }
    }

    /// Returns whether this family can contain the selected mode.
    #[must_use]
    pub fn allows(self, mode: TurnMode) -> bool {
        self.allowed_modes().contains(&mode)
    }

    /// Returns the single-mode family for a selected mode.
    #[must_use]
    pub const fn single_for(mode: TurnMode) -> Self {
        match mode {
            TurnMode::Plan => Self::Plan,
            TurnMode::Build(BuildSubmode::Chat) => Self::Chat,
            TurnMode::Build(BuildSubmode::Analyze) => Self::Analyze,
            TurnMode::Build(BuildSubmode::FastCode) => Self::FastCode,
            TurnMode::Build(BuildSubmode::Code) => Self::Code,
            TurnMode::Build(BuildSubmode::RunVerify) => Self::RunVerify,
            TurnMode::Build(BuildSubmode::Setup) => Self::Setup,
            TurnMode::Build(BuildSubmode::Niche) => Self::Niche,
        }
    }

    /// Returns the default family for a selected mode.
    #[must_use]
    pub const fn default_for_selected(mode: TurnMode) -> Self {
        match mode {
            TurnMode::Build(
                BuildSubmode::FastCode
                | BuildSubmode::Code
                | BuildSubmode::RunVerify
                | BuildSubmode::Setup
                | BuildSubmode::Niche,
            ) => Self::CodeTask,
            _ => Self::single_for(mode),
        }
    }
}

/// Selected request mode and compatible mode family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModeSelection {
    selected: TurnMode,
    family: ModeFamily,
}

impl ModeSelection {
    /// Creates a mode selection.
    ///
    /// # Panics
    /// Panics when `family` does not allow `selected`.
    #[must_use]
    pub fn new(selected: TurnMode, family: ModeFamily) -> Self {
        assert!(
            family.allows(selected),
            "mode family must allow selected mode"
        );
        Self { selected, family }
    }

    /// Returns the selected request mode.
    #[must_use]
    pub const fn selected(&self) -> TurnMode {
        self.selected
    }

    /// Returns the selected mode family.
    #[must_use]
    pub const fn family(&self) -> ModeFamily {
        self.family
    }

    /// Validates selected mode and family consistency.
    ///
    /// # Errors
    /// Returns an error when the family cannot contain the selected mode.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.family.allows(self.selected) {
            return Ok(());
        }
        Err(format!(
            "mode family '{}' does not allow selected mode '{}'",
            self.family.as_str(),
            self.selected.as_str()
        ))
    }

    /// Creates a single-mode selection.
    #[must_use]
    pub fn single(selected: TurnMode) -> Self {
        Self::new(selected, ModeFamily::single_for(selected))
    }

    /// Creates a default-family selection.
    #[must_use]
    pub fn default_family(selected: TurnMode) -> Self {
        Self::new(selected, ModeFamily::default_for_selected(selected))
    }

    /// Returns whether the selection can be reused in this session mode.
    #[must_use]
    pub const fn compatible_with_session_mode(&self, mode: SessionMode) -> bool {
        matches!(
            (self.selected.session_mode(), mode),
            (SessionMode::Build, SessionMode::Build) | (SessionMode::Plan, SessionMode::Plan)
        )
    }

    /// Returns allowed modes as stable labels.
    #[must_use]
    pub fn allowed_mode_labels(&self) -> Vec<&'static str> {
        self.family
            .allowed_modes()
            .iter()
            .map(|mode| mode.as_str())
            .collect()
    }
}

impl Serialize for ModeSelection {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut state = serializer.serialize_struct("ModeSelection", 2)?;
        state.serialize_field("selected", self.selected.as_str())?;
        state.serialize_field("family", self.family.as_str())?;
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
            selected: String,
            family: ModeFamily,
        }

        let raw = RawModeSelection::deserialize(deserializer)?;
        let selected = TurnMode::parse(&raw.selected).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "selected mode '{}' is not recognized",
                raw.selected
            ))
        })?;
        let selection = Self {
            selected,
            family: raw.family,
        };
        selection.validate().map_err(serde::de::Error::custom)?;
        Ok(selection)
    }
}

fn normalize_mode_token(value: &str) -> String {
    value
        .trim()
        .trim_matches(|ch: char| ch == '"' || ch == '\'' || ch == '`')
        .replace('-', "_")
        .to_ascii_uppercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_selection_deserialization_rejects_incompatible_family() {
        let error = serde_json::from_value::<ModeSelection>(serde_json::json!({
            "selected": "chat",
            "family": "code_task"
        }))
        .expect_err("chat is not allowed in the code_task family");

        assert!(
            error
                .to_string()
                .contains("mode family 'code_task' does not allow selected mode 'chat'")
        );
    }

    #[test]
    fn default_code_selection_uses_code_task_family() {
        let selection = ModeSelection::default_family(TurnMode::Build(BuildSubmode::Code));

        assert_eq!(selection.family(), ModeFamily::CodeTask);
        assert_eq!(
            selection.allowed_mode_labels(),
            vec!["fast_code", "code", "run_verify", "setup", "niche"]
        );
    }

    #[test]
    fn default_code_task_member_selection_uses_code_task_family() {
        let selection = ModeSelection::default_family(TurnMode::Build(BuildSubmode::RunVerify));

        assert_eq!(selection.family(), ModeFamily::CodeTask);
        assert_eq!(
            selection.selected(),
            TurnMode::Build(BuildSubmode::RunVerify)
        );
    }

    #[test]
    fn mode_selection_serializes_with_stable_labels() {
        let selection = ModeSelection::default_family(TurnMode::Build(BuildSubmode::Code));

        assert_eq!(
            serde_json::to_value(selection).expect("selection should serialize"),
            serde_json::json!({
                "selected": "code",
                "family": "code_task"
            })
        );
    }
}
