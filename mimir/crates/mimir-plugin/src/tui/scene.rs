use super::{Error, InputHandlerId, SceneCallback};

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
    /// Exact host-rendered styling; guest spans use semantic tone and emphasis.
    pub style: Option<ratatui_core::style::Style>,
}

impl SceneSpan {
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            tone: Tone::Normal,
            emphasis: Emphasis::Plain,
            style: None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneLine {
    pub spans: Vec<SceneSpan>,
    pub callback: Option<InputHandlerId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneControl {
    pub id: String,
    pub handler: InputHandlerId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneItem {
    pub id: String,
    pub label: Vec<SceneSpan>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneBlock {
    AlignedRow {
        left: Vec<SceneSpan>,
        right: Vec<SceneSpan>,
    },
    Tabs {
        control: SceneControl,
        items: Vec<SceneItem>,
        selected: String,
    },
    TextField {
        control: SceneControl,
        label: Vec<SceneSpan>,
        value: String,
        placeholder: String,
    },
    SelectList {
        control: SceneControl,
        items: Vec<SceneItem>,
        selected: Option<String>,
        height: u16,
    },
    Action {
        control: SceneControl,
        label: Vec<SceneSpan>,
    },
    Line(SceneLine),
    Paragraph(Vec<SceneSpan>),
    /// Markdown source rendered and wrapped by the host's text renderer.
    Markdown(String),
    List(Vec<SceneLine>),
    KeyValue {
        key: Vec<SceneSpan>,
        value: Vec<SceneSpan>,
    },

    ActivityCalendar {
        days: Vec<ActivityDay>,
    },
    Progress {
        label: Vec<SceneSpan>,
        current: u64,
        total: Option<u64>,
    },
    Divider,
    Spacer(u16),
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ActivityDay {
    pub date: String,
    pub value: u64,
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
    pub header: Vec<SceneBlock>,
    pub blocks: Vec<SceneBlock>,
    pub footer: Vec<SceneBlock>,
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

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HostRegion {
    Header,
    ComposerStatus,
    Footer,
    WorkStatus,
    Subagents,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ViewExtent {
    /// Content-sized temporary view in place of the native composer chrome.
    Composer,
    #[default]
    Content,
    Terminal,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SurfaceKind {
    View {
        title: String,
        extent: ViewExtent,
    },
    Panel {
        role: PanelRole,
        fill_height: bool,
    },
    HostSlot {
        slot: HostSlot,
    },
    /// Activation-owned interactive content adjacent to the transcript.
    Inline {
        title: String,
        fallback: String,
        saveable: bool,
    },
    Overlay {
        modal: bool,
    },
    Replacement {
        region: HostRegion,
    },
    Hidden {
        region: HostRegion,
    },
}

/// Panels shorter than this spend no rows on vertical padding.
const PANEL_PADDED_MIN_HEIGHT: u16 = 5;

impl SurfaceKind {
    /// Host-owned chrome is outside guest content and its input hit regions.
    #[must_use]
    pub fn content_area(&self, area: SceneRect) -> SceneRect {
        let (horizontal, top, bottom) = match self {
            Self::View {
                extent: ViewExtent::Composer,
                ..
            } => {
                let (top, bottom) = match area.height {
                    0..=2 => (0, 0),
                    // Preserve body rows in short composer viewports before
                    // spending space on top/bottom breathing room.
                    3..=6 => (1, 0),
                    _ => (2, 1),
                };
                (if area.width >= 8 { 2 } else { 0 }, top, bottom)
            }
            Self::Overlay { .. } if area.width >= 8 && area.height >= 7 => (3, 2, 2),
            Self::Overlay { .. } if area.width >= 8 && area.height >= 5 => (3, 1, 1),
            Self::Panel { .. } => {
                let padded = u16::from(area.height >= PANEL_PADDED_MIN_HEIGHT);
                (if area.width >= 6 { 2 } else { 0 }, padded, padded)
            }
            _ => (0, 0, 0),
        };
        SceneRect {
            x: area.x.saturating_add(horizontal),
            y: area.y.saturating_add(top),
            width: area.width.saturating_sub(horizontal * 2),
            height: area.height.saturating_sub(top + bottom),
        }
    }

    pub(super) fn horizontal_chrome(&self) -> u16 {
        match self {
            Self::View {
                extent: ViewExtent::Composer,
                ..
            }
            | Self::Panel { .. } => 4,
            Self::Overlay { .. } => 6,
            _ => 0,
        }
    }

    /// Rows added around `content` rows; a short panel keeps every row for content.
    pub(super) fn vertical_chrome(&self, content: u16) -> u16 {
        match self {
            Self::View {
                extent: ViewExtent::Composer,
                ..
            } => 3,
            Self::Overlay { .. } => 4,
            Self::Panel { .. } if content.saturating_add(2) >= PANEL_PADDED_MIN_HEIGHT => 2,
            _ => 0,
        }
    }

    pub(super) fn snapshot_span(span: SceneSpan) -> mimir_memory::PluginSnapshotSpan {
        mimir_memory::PluginSnapshotSpan {
            text: span.text,
            style: span.style,
            tone: match span.tone {
                Tone::Normal => mimir_memory::PluginSnapshotTone::Normal,
                Tone::Muted => mimir_memory::PluginSnapshotTone::Muted,
                Tone::Accent => mimir_memory::PluginSnapshotTone::Accent,
                Tone::Success => mimir_memory::PluginSnapshotTone::Success,
                Tone::Warning => mimir_memory::PluginSnapshotTone::Warning,
                Tone::Error => mimir_memory::PluginSnapshotTone::Error,
            },
            emphasis: match span.emphasis {
                Emphasis::Plain => mimir_memory::PluginSnapshotEmphasis::Plain,
                Emphasis::Bold => mimir_memory::PluginSnapshotEmphasis::Bold,
                Emphasis::Dim => mimir_memory::PluginSnapshotEmphasis::Dim,
            },
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SurfaceContribution {
    pub stable_id: String,
    pub author_order: i32,
    pub kind: SurfaceKind,
    pub scenes: Option<ResponsiveScenes>,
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

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct InlineAnchor {
    /// Number of committed transcript turns visible when this block first appeared.
    pub turn: usize,
    /// Number of parts already visible in the then-progressing turn.
    pub part: usize,
    /// Stable ordering for blocks first published at the same transcript point.
    pub sequence: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostFrame {
    /// Temporarily yield extension views to a native question or review decision.
    pub host_input: bool,
    pub header_height: u16,
    pub input_height: u16,
    pub composer_status_height: u16,
    pub footer_height: u16,
    pub inline_menu_height: u16,
    pub transcript_gap_height: u16,
    pub min_transcript_height: u16,
    /// Current transcript position used to anchor newly published inline blocks.
    pub transcript_turns: usize,
    pub progressing_parts: usize,
}

impl Default for HostFrame {
    fn default() -> Self {
        Self {
            host_input: false,
            header_height: 0,
            input_height: 0,
            composer_status_height: 0,
            footer_height: 0,
            inline_menu_height: 0,
            transcript_gap_height: 0,
            min_transcript_height: 1,
            transcript_turns: 0,
            progressing_parts: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PreparedHostFrame {
    pub header: SceneRect,
    pub messages: SceneRect,
    pub above_composer: SceneRect,
    pub inline_menu: SceneRect,
    pub composer_status: SceneRect,
    pub input: SceneRect,
    pub footer: SceneRect,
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
    pub content: super::PreparedContent,
    /// Present only for inline surfaces; retained across scene refresh generations.
    pub inline_anchor: Option<InlineAnchor>,
    /// Input focus is on this surface or one of its rows or controls.
    pub focused: bool,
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
    pub frame: PreparedHostFrame,
    pub replaced_regions: std::collections::BTreeSet<HostRegion>,
    pub selected_view: Option<ViewExtent>,
    pub surfaces: Vec<PreparedSurface>,
    pub source_revision: u64,
    pub theme_revision: u64,
}

impl PreparedScene {
    #[must_use]
    pub fn native_region_visible(&self, region: HostRegion) -> bool {
        self.selected_view != Some(ViewExtent::Terminal)
            && !(self.selected_view == Some(ViewExtent::Composer)
                && matches!(region, HostRegion::ComposerStatus | HostRegion::Footer))
            && !self.replaced_regions.contains(&region)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TuiDiagnostic {
    pub owner: TuiOwner,
    pub stable_id: String,
    pub message: String,
}

#[derive(Debug, Error, Eq, PartialEq)]
pub enum TuiBrokerError {
    #[error("a scene commit must contain at least one surface")]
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
    #[error("surface does not support saved snapshots")]
    SnapshotUnavailable,
    #[error("saving the snapshot failed: {0}")]
    SnapshotFailed(String),

    #[error("composer contribution is invalid: {0}")]
    InvalidInput(String),

    #[error("TUI Broker state is unavailable")]
    Unavailable,
}
