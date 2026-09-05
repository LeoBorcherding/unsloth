use super::{Error, InputHandlerId, MAX_SURFACES_PER_COMMIT, SceneCallback};

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TuiOwner {
    Native(String),
    Guest {
        plugin_id: String,
        activation_id: String,
    },
}

impl TuiOwner {
    pub fn native(id: impl Into<String>) -> Self {
        Self::Native(id.into())
    }

    pub fn guest(plugin_id: impl Into<String>, activation_id: impl Into<String>) -> Self {
        Self::Guest {
            plugin_id: plugin_id.into(),
            activation_id: activation_id.into(),
        }
    }

    pub(super) fn order_key(&self) -> (u8, &str, &str) {
        match self {
            Self::Native(id) => (0, id, ""),
            Self::Guest {
                plugin_id,
                activation_id,
            } => (1, plugin_id, activation_id),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tone {
    Normal,
    Muted,
    Accent,
    Success,
    Warning,
    Error,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Emphasis {
    Plain,
    Bold,
    Dim,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneSpan {
    pub text: String,
    pub tone: Tone,
    pub emphasis: Emphasis,
}

impl SceneSpan {
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            tone: Tone::Normal,
            emphasis: Emphasis::Plain,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneLine {
    pub spans: Vec<SceneSpan>,
    pub callback: Option<InputHandlerId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneBlock {
    Line(SceneLine),
    Paragraph(Vec<SceneSpan>),
    List(Vec<SceneLine>),
    KeyValue {
        key: Vec<SceneSpan>,
        value: Vec<SceneSpan>,
    },
    Progress {
        label: Vec<SceneSpan>,
        current: u64,
        total: u64,
    },
    Divider,
    Spacer(u16),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SceneBounds {
    pub min_width: u16,
    pub preferred_width: u16,
    pub min_height: u16,
    pub max_height: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneSnapshot {
    pub bounds: SceneBounds,
    pub callbacks: Vec<SceneCallback>,
    pub blocks: Vec<SceneBlock>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResponsiveScenes {
    pub wide: SceneSnapshot,
    pub narrow: Option<SceneSnapshot>,
    pub tiny: Option<SceneSnapshot>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PanelRole {
    Navigation,
    Inspection,
    Activity,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HostSlot {
    AboveTranscript,
    BelowTranscript,
    AboveComposer,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SurfaceKind {
    View { title: String },
    Panel { role: PanelRole, fill_height: bool },
    HostSlot { slot: HostSlot },
    Overlay { modal: bool },
}

impl SurfaceKind {
    /// Host-owned chrome is outside guest content and its input hit regions.
    #[must_use]
    pub fn content_area(&self, area: SceneRect) -> SceneRect {
        let (horizontal, top, bottom) = match self {
            Self::Overlay { .. } if area.width >= 8 && area.height >= 7 => (2, 3, 1),
            Self::Overlay { .. } if area.width >= 8 && area.height >= 5 => (2, 1, 1),
            Self::Panel { .. } => (
                if area.width >= 6 { 2 } else { 0 },
                u16::from(area.height >= 3),
                u16::from(area.height >= 3),
            ),
            _ => (0, 0, 0),
        };
        SceneRect {
            x: area.x.saturating_add(horizontal),
            y: area.y.saturating_add(top),
            width: area.width.saturating_sub(horizontal * 2),
            height: area.height.saturating_sub(top + bottom),
        }
    }

    pub(super) fn chrome_size(&self) -> (u16, u16) {
        match self {
            Self::Overlay { .. } => (4, 4),
            Self::Panel { .. } => (4, 2),
            _ => (0, 0),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SurfaceContribution {
    pub stable_id: String,
    pub author_order: i32,
    pub kind: SurfaceKind,
    pub scenes: ResponsiveScenes,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SurfaceRefresh {
    pub expected: ContributionGeneration,
    pub contribution: SurfaceContribution,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ContributionGeneration(pub(super) u64);

impl ContributionGeneration {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    #[must_use]
    pub const fn from_raw(value: u64) -> Option<Self> {
        if value == 0 { None } else { Some(Self(value)) }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayoutClass {
    Wide,
    Narrow,
    Tiny,
}

impl LayoutClass {
    #[must_use]
    pub const fn for_width(width: u16) -> Self {
        if width >= 100 {
            Self::Wide
        } else if width >= 48 {
            Self::Narrow
        } else {
            Self::Tiny
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SceneRect {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostFrame {
    pub header_height: u16,
    pub bottom_reserved: u16,
    pub transcript_gap_height: u16,
    pub min_transcript_height: u16,
}

impl Default for HostFrame {
    fn default() -> Self {
        Self {
            header_height: 0,
            bottom_reserved: 0,
            transcript_gap_height: 0,
            min_transcript_height: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HostSlotHeights {
    pub above_transcript: u16,
    pub below_transcript: u16,
    pub above_composer: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedSurface {
    pub owner: TuiOwner,
    pub generation: ContributionGeneration,
    pub stable_id: String,
    pub kind: SurfaceKind,
    pub scene: SceneSnapshot,
    pub area: SceneRect,
    pub clipped: bool,
}

impl PreparedSurface {
    #[must_use]
    pub fn content_area(&self) -> SceneRect {
        self.kind.content_area(self.area)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedScene {
    pub class: LayoutClass,
    /// The host-owned application root after wide semantic panels reserve columns.
    pub host_view: SceneRect,
    pub host_slots: HostSlotHeights,
    pub surfaces: Vec<PreparedSurface>,
    pub source_revision: u64,
    pub theme_revision: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TuiDiagnostic {
    pub owner: TuiOwner,
    pub stable_id: String,
    pub message: String,
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum TuiBrokerError {
    #[error("a scene commit must contain between 1 and {MAX_SURFACES_PER_COMMIT} surfaces")]
    InvalidBatchSize,
    #[error("surface identity is invalid: {0}")]
    InvalidIdentity(String),
    #[error("duplicate surface `{0}` in one atomic commit")]
    DuplicateSurface(String),
    #[error("scene for `{surface}` is invalid: {message}")]
    InvalidScene { surface: String, message: String },
    #[error("contribution generation space is exhausted")]
    GenerationExhausted,
    #[error("contribution generation {0} is not current for this owner")]
    StaleGeneration(u64),
    #[error("TUI Broker state is unavailable")]
    Unavailable,
}
