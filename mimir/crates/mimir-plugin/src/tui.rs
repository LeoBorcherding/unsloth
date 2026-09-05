mod input;
pub use input::*;
mod question;
pub use question::{Question, QuestionAnswer, QuestionChoice, QuestionHandle};

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use mimir_runtime::ServiceKey;
use thiserror::Error;
use unicode_width::UnicodeWidthStr;

pub const TUI_BROKER_SERVICE: ServiceKey<TuiBrokerService> = ServiceKey::new("mimir.tui-broker");

pub const MAX_SURFACES_PER_COMMIT: usize = 32;
pub const MAX_BLOCKS_PER_SCENE: usize = 256;
pub const MAX_SPANS_PER_SCENE: usize = 1_024;
pub const MAX_TEXT_BYTES_PER_SCENE: usize = 64 * 1_024;
pub const MAX_SCENE_WIDTH: u16 = 512;
pub const MAX_SCENE_HEIGHT: u16 = 512;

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

    fn order_key(&self) -> (u8, &str, &str) {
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

    fn chrome_size(&self) -> (u16, u16) {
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
pub struct ContributionGeneration(u64);

impl ContributionGeneration {
    pub const fn get(self) -> u64 {
        self.0
    }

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

#[derive(Clone)]
pub struct TuiBrokerService {
    inner: Arc<BrokerInner>,
}

struct BrokerInner {
    next_generation: AtomicU64,
    state: Mutex<BrokerState>,

    changes: tokio::sync::watch::Sender<u64>,
}

#[derive(Default)]
struct BrokerState {
    contributions: BTreeMap<ContributionGeneration, StoredContribution>,
    current: HashMap<(TuiOwner, String), ContributionGeneration>,
    revision: u64,
    diagnostics: Vec<TuiDiagnostic>,

    selected_view: Option<ContributionGeneration>,
    input: input::InteractionState,
    preparation: Option<(u16, u16, u64, HostFrame)>,
    questions: BTreeMap<ContributionGeneration, question::QuestionState>,
}

#[derive(Clone)]
struct StoredContribution {
    owner: TuiOwner,
    generation: ContributionGeneration,
    contribution: SurfaceContribution,
    publication: Arc<std::sync::atomic::AtomicBool>,
}

impl Default for TuiBrokerService {
    fn default() -> Self {
        Self::new()
    }
}

impl TuiBrokerService {
    pub fn new() -> Self {
        let (changes, _) = tokio::sync::watch::channel(0);
        Self {
            inner: Arc::new(BrokerInner {
                next_generation: AtomicU64::new(1),
                state: Mutex::new(BrokerState::default()),
                changes,
            }),
        }
    }

    pub fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.inner.changes.subscribe()
    }

    pub fn commit(
        &self,
        owner: TuiOwner,
        contributions: Vec<SurfaceContribution>,
        publication: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<Vec<TuiRegistration>, TuiBrokerError> {
        validate_batch(&contributions)?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        for contribution in &contributions {
            if let Some(generation) = state
                .current
                .get(&(owner.clone(), contribution.stable_id.clone()))
            {
                return Err(TuiBrokerError::StaleGeneration(generation.get()));
            }
        }
        let generations = self.reserve_generations(contributions.len())?;
        let mut registrations = Vec::with_capacity(contributions.len());
        for (contribution, generation) in contributions.into_iter().zip(generations) {
            let key = (owner.clone(), contribution.stable_id.clone());
            state.current.insert(key, generation);
            state.contributions.insert(
                generation,
                StoredContribution {
                    owner: owner.clone(),
                    generation,
                    contribution,
                    publication: Arc::clone(&publication),
                },
            );
            registrations.push(TuiRegistration {
                service: self.clone(),
                owner: owner.clone(),
                generation,
            });
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(registrations)
    }

    /// Atomically replaces the complete scene set for a long-lived native owner.
    /// Unchanged snapshots retain their current generations, while every changed
    /// commit receives fresh generations and removes only this owner's prior set.
    pub fn sync_owner(
        &self,
        owner: TuiOwner,
        contributions: Vec<SurfaceContribution>,
    ) -> Result<Vec<ContributionGeneration>, TuiBrokerError> {
        if contributions.len() > MAX_SURFACES_PER_COMMIT {
            return Err(TuiBrokerError::InvalidBatchSize);
        }
        if !contributions.is_empty() {
            validate_batch(&contributions)?;
        }
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let unchanged = state
            .current
            .iter()
            .filter(|((current_owner, _), _)| current_owner == &owner)
            .count()
            == contributions.len()
            && contributions.iter().all(|contribution| {
                state
                    .current
                    .get(&(owner.clone(), contribution.stable_id.clone()))
                    .and_then(|generation| state.contributions.get(generation))
                    .is_some_and(|stored| stored.contribution == *contribution)
            });
        if unchanged {
            return Ok(contributions
                .iter()
                .filter_map(|contribution| {
                    state
                        .current
                        .get(&(owner.clone(), contribution.stable_id.clone()))
                        .copied()
                })
                .collect());
        }
        let selected_stable_id = state
            .selected_view
            .and_then(|generation| state.contributions.get(&generation))
            .filter(|stored| stored.owner == owner)
            .map(|stored| stored.contribution.stable_id.clone());

        let generations = self.reserve_generations(contributions.len())?;
        let retired = state
            .current
            .iter()
            .filter_map(|((current_owner, _), generation)| {
                (current_owner == &owner).then_some(*generation)
            })
            .collect::<Vec<_>>();
        state
            .current
            .retain(|(current_owner, _), _| current_owner != &owner);
        for generation in retired {
            if state.selected_view == Some(generation) {
                state.selected_view = None;
            }
            state.contributions.remove(&generation);
        }
        let publication = Arc::new(std::sync::atomic::AtomicBool::new(true));
        for (contribution, generation) in contributions.into_iter().zip(generations.iter().copied())
        {
            let restore_selection = selected_stable_id.as_deref()
                == Some(contribution.stable_id.as_str())
                && matches!(&contribution.kind, SurfaceKind::View { .. });
            state
                .current
                .insert((owner.clone(), contribution.stable_id.clone()), generation);
            state.contributions.insert(
                generation,
                StoredContribution {
                    owner: owner.clone(),
                    generation,
                    contribution,
                    publication: Arc::clone(&publication),
                },
            );

            if restore_selection {
                state.selected_view = Some(generation);
            }
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(generations)
    }

    pub fn retire_owner(&self, owner: &TuiOwner) -> Result<(), TuiBrokerError> {
        self.sync_owner(owner.clone(), Vec::new())?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        state.input.sources.remove(owner);
        let BrokerState {
            questions,
            contributions,
            ..
        } = &mut *state;
        questions.retain(|generation, _| contributions.contains_key(generation));
        Ok(())
    }

    pub fn replace(
        &self,
        owner: TuiOwner,
        expected: ContributionGeneration,
        contribution: SurfaceContribution,
        publication: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<TuiRegistration, TuiBrokerError> {
        validate_batch(std::slice::from_ref(&contribution))?;
        let generation = self.reserve_generations(1)?[0];
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let key = (owner.clone(), contribution.stable_id.clone());
        if state.current.get(&key).copied() != Some(expected) {
            return Err(TuiBrokerError::StaleGeneration(expected.get()));
        }
        let was_selected = state.selected_view == Some(expected);
        let preserves_selection = matches!(&contribution.kind, SurfaceKind::View { .. });
        state.current.insert(key, generation);
        state.contributions.remove(&expected);
        state.contributions.insert(
            generation,
            StoredContribution {
                owner: owner.clone(),
                generation,
                contribution,
                publication,
            },
        );
        if was_selected {
            state.selected_view = preserves_selection.then_some(generation);
        }
        let revision = bump_revision(&mut state);
        let registration = TuiRegistration {
            service: self.clone(),
            owner,
            generation,
        };
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(registration)
    }

    /// Atomically refreshes current surfaces. Every target must still be current for
    /// this owner; otherwise the complete refresh is rejected and last-good scenes remain.
    pub fn refresh(
        &self,
        owner: TuiOwner,
        refreshes: Vec<SurfaceRefresh>,
    ) -> Result<Vec<TuiRegistration>, TuiBrokerError> {
        let contributions = refreshes
            .iter()
            .map(|refresh| refresh.contribution.clone())
            .collect::<Vec<_>>();
        validate_batch(&contributions)?;
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        for refresh in &refreshes {
            let key = (owner.clone(), refresh.contribution.stable_id.clone());
            if state.current.get(&key).copied() != Some(refresh.expected) {
                return Err(TuiBrokerError::StaleGeneration(refresh.expected.get()));
            }
        }
        let generations = self.reserve_generations(refreshes.len())?;
        let mut registrations = Vec::with_capacity(refreshes.len());
        for (refresh, generation) in refreshes.into_iter().zip(generations) {
            let was_selected = state.selected_view == Some(refresh.expected);
            let preserves_selection =
                matches!(&refresh.contribution.kind, SurfaceKind::View { .. });
            let publication = state
                .contributions
                .get(&refresh.expected)
                .expect("refresh targets were revalidated while holding the lock")
                .publication
                .clone();
            state.contributions.remove(&refresh.expected);
            state.current.insert(
                (owner.clone(), refresh.contribution.stable_id.clone()),
                generation,
            );
            state.contributions.insert(
                generation,
                StoredContribution {
                    owner: owner.clone(),
                    generation,
                    contribution: refresh.contribution,
                    publication,
                },
            );
            if was_selected {
                state.selected_view = preserves_selection.then_some(generation);
            }
            registrations.push(TuiRegistration {
                service: self.clone(),
                owner: owner.clone(),
                generation,
            });
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(registrations)
    }

    /// Selects one current top-level extension View, or the host transcript with `None`.
    pub fn select_view(
        &self,
        generation: Option<ContributionGeneration>,
    ) -> Result<(), TuiBrokerError> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        if let Some(generation) = generation {
            let Some(stored) = state.contributions.get(&generation) else {
                return Err(TuiBrokerError::StaleGeneration(generation.get()));
            };
            let key = (stored.owner.clone(), stored.contribution.stable_id.clone());
            if state.current.get(&key).copied() != Some(generation)
                || !matches!(stored.contribution.kind, SurfaceKind::View { .. })
            {
                return Err(TuiBrokerError::StaleGeneration(generation.get()));
            }
        }
        if state.selected_view == generation {
            return Ok(());
        }
        state.selected_view = generation;
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(())
    }

    pub fn snapshot(&self) -> Vec<(TuiOwner, ContributionGeneration, SurfaceContribution)> {
        let Ok(state) = self.inner.state.lock() else {
            return Vec::new();
        };
        let mut visible = state
            .contributions
            .values()
            .filter(|stored| state.live(stored))
            .cloned()
            .collect::<Vec<_>>();
        visible.sort_by(|left, right| {
            left.owner
                .order_key()
                .cmp(&right.owner.order_key())
                .then_with(|| {
                    left.contribution
                        .author_order
                        .cmp(&right.contribution.author_order)
                })
                .then_with(|| {
                    left.contribution
                        .stable_id
                        .cmp(&right.contribution.stable_id)
                })
                .then_with(|| left.generation.cmp(&right.generation))
        });
        visible
            .into_iter()
            .map(|stored| (stored.owner, stored.generation, stored.contribution))
            .collect()
    }

    pub fn revision(&self) -> u64 {
        self.inner.state.lock().map_or(0, |state| state.revision)
    }

    pub fn diagnostics(&self) -> Vec<TuiDiagnostic> {
        self.inner
            .state
            .lock()
            .map_or_else(|_| Vec::new(), |state| state.diagnostics.clone())
    }

    pub fn prepare(
        &self,
        width: u16,
        height: u16,
        theme_revision: u64,
        host: HostFrame,
    ) -> PreparedScene {
        #[derive(Clone, Copy)]
        enum Placement {
            View,
            Side,
            AboveTranscript,
            BelowTranscript,
            AboveComposer,
            Overlay,
        }

        struct Selected {
            owner: TuiOwner,
            generation: ContributionGeneration,
            contribution: SurfaceContribution,
            scene: SceneSnapshot,
            measured: (u16, u16),
            desired_height: u16,
            allocated_height: u16,
            placement: Placement,
        }

        let class = LayoutClass::for_width(width);
        let (source_revision, selected_view, snapshot) = match self.inner.state.lock() {
            Ok(state) => {
                let mut visible = state
                    .contributions
                    .values()
                    .filter(|stored| state.live(stored))
                    .cloned()
                    .map(|mut stored| {
                        if let Some(question) = state.questions.get(&stored.generation) {
                            let content = stored.contribution.kind.content_area(SceneRect {
                                width: width.min(80),
                                height: height
                                    .saturating_sub(host.header_height)
                                    .saturating_sub(host.bottom_reserved),
                                ..SceneRect::default()
                            });
                            stored.contribution.scenes.wide =
                                question.scene(content.width, content.height);
                        }
                        stored
                    })
                    .collect::<Vec<_>>();
                visible.sort_by(|left, right| {
                    left.owner
                        .order_key()
                        .cmp(&right.owner.order_key())
                        .then_with(|| {
                            left.contribution
                                .author_order
                                .cmp(&right.contribution.author_order)
                        })
                        .then_with(|| {
                            left.contribution
                                .stable_id
                                .cmp(&right.contribution.stable_id)
                        })
                        .then_with(|| left.generation.cmp(&right.generation))
                });
                let selected_view = state.selected_view.filter(|generation| {
                    visible.iter().any(|stored| {
                        stored.generation == *generation
                            && matches!(stored.contribution.kind, SurfaceKind::View { .. })
                    })
                });
                (state.revision, selected_view, visible)
            }
            Err(_) => (0, None, Vec::new()),
        };

        let compact_panel = if class == LayoutClass::Wide {
            None
        } else {
            snapshot
                .iter()
                .find(|stored| {
                    matches!(
                        stored.contribution.kind,
                        SurfaceKind::Panel {
                            role: PanelRole::Activity,
                            ..
                        }
                    )
                })
                .or_else(|| {
                    (class == LayoutClass::Narrow)
                        .then(|| {
                            snapshot.iter().find(|stored| {
                                matches!(stored.contribution.kind, SurfaceKind::Panel { .. })
                            })
                        })
                        .flatten()
                })
                .map(|stored| stored.generation)
        };
        let mut selected = Vec::new();
        for stored in snapshot {
            let placement = match stored.contribution.kind {
                SurfaceKind::View { .. } if Some(stored.generation) == selected_view => {
                    Placement::View
                }
                SurfaceKind::View { .. } => continue,
                SurfaceKind::Panel { .. } if class == LayoutClass::Wide => Placement::Side,
                SurfaceKind::Panel { .. } if Some(stored.generation) != compact_panel => continue,
                SurfaceKind::Panel { .. } if class == LayoutClass::Narrow => {
                    Placement::BelowTranscript
                }
                SurfaceKind::Panel { .. } => Placement::AboveComposer,
                SurfaceKind::HostSlot {
                    slot: HostSlot::AboveTranscript,
                } => Placement::AboveTranscript,
                SurfaceKind::HostSlot {
                    slot: HostSlot::BelowTranscript,
                } => Placement::BelowTranscript,
                SurfaceKind::HostSlot {
                    slot: HostSlot::AboveComposer,
                } => Placement::AboveComposer,
                SurfaceKind::Overlay { .. } => Placement::Overlay,
            };
            let scene = select_scene(&stored.contribution.scenes, class).clone();
            let measured = measure_scene(&scene);
            let desired_height = scene
                .bounds
                .max_height
                .min(measured.1.max(scene.bounds.min_height))
                .max(1)
                .saturating_add(stored.contribution.kind.chrome_size().1);
            selected.push(Selected {
                owner: stored.owner,
                generation: stored.generation,
                contribution: stored.contribution,
                scene,
                measured,
                desired_height,
                allocated_height: desired_height,
                placement,
            });
        }

        let side_width = if class == LayoutClass::Wide {
            selected
                .iter()
                .filter(|surface| matches!(surface.placement, Placement::Side))
                .map(|surface| surface.scene.bounds.preferred_width.saturating_add(4))
                .max()
                .map_or(0, |preferred| {
                    preferred
                        .min((width / 3).clamp(20, 48))
                        .min(width.saturating_sub(1))
                })
        } else {
            0
        };
        let host_view = SceneRect {
            x: 0,
            y: 0,
            width: width.saturating_sub(side_width),
            height,
        };

        // Content-sized panels retain their space; fill panels share what is left.
        // Compact placements never stretch into the composer.
        let fills_height = |surface: &Selected| {
            matches!(surface.placement, Placement::Side)
                && matches!(
                    surface.contribution.kind,
                    SurfaceKind::Panel {
                        fill_height: true,
                        ..
                    }
                )
        };
        let mut fill_count = selected
            .iter()
            .filter(|surface| fills_height(surface))
            .count() as u16;
        let fixed_height = selected
            .iter()
            .filter(|surface| {
                matches!(surface.placement, Placement::Side) && !fills_height(surface)
            })
            .fold(0u16, |total, surface| {
                total.saturating_add(surface.desired_height)
            });
        let mut remaining = height.saturating_sub(fixed_height);
        for surface in &mut selected {
            if fills_height(surface) {
                surface.allocated_height = remaining / fill_count;
                remaining -= surface.allocated_height;
                fill_count -= 1;
            }
        }

        let header_height = host.header_height.min(height);
        let bottom_reserved = host
            .bottom_reserved
            .min(height.saturating_sub(header_height));
        let safe_bottom = height.saturating_sub(bottom_reserved);
        let transcript_gap = host
            .transcript_gap_height
            .min(safe_bottom.saturating_sub(header_height));
        let mut extension_budget = safe_bottom
            .saturating_sub(header_height)
            .saturating_sub(transcript_gap)
            .saturating_sub(host.min_transcript_height);
        let mut host_slots = HostSlotHeights::default();
        for surface in &mut selected {
            let target = match surface.placement {
                Placement::AboveTranscript => Some(&mut host_slots.above_transcript),
                Placement::BelowTranscript => Some(&mut host_slots.below_transcript),
                Placement::AboveComposer => Some(&mut host_slots.above_composer),
                Placement::View | Placement::Side | Placement::Overlay => None,
            };
            if let Some(total) = target {
                surface.allocated_height = surface.desired_height.min(extension_budget);
                extension_budget = extension_budget.saturating_sub(surface.allocated_height);
                *total = total.saturating_add(surface.allocated_height);
            }
        }

        let transcript_top = header_height.saturating_add(host_slots.above_transcript);
        let lower_extensions = host_slots
            .below_transcript
            .saturating_add(host_slots.above_composer);
        let lower_start = safe_bottom.saturating_sub(lower_extensions);
        let transcript_bottom = lower_start.saturating_sub(transcript_gap);
        let mut above_transcript_y = header_height;
        let mut below_transcript_y = lower_start;
        let mut above_composer_y = lower_start.saturating_add(host_slots.below_transcript);
        let mut side_y = 0;
        let mut overlay_index = 0u16;

        let mut surfaces = Vec::with_capacity(selected.len());
        for surface in selected {
            let area = match surface.placement {
                Placement::View => SceneRect {
                    x: 0,
                    y: transcript_top,
                    width: host_view.width,
                    height: transcript_bottom.saturating_sub(transcript_top),
                },
                Placement::Side => {
                    let panel_height = surface.allocated_height.min(height.saturating_sub(side_y));
                    let area = SceneRect {
                        x: host_view.width,
                        y: side_y,
                        width: side_width,
                        height: panel_height,
                    };
                    side_y = side_y.saturating_add(panel_height);
                    area
                }
                Placement::AboveTranscript => {
                    let area = SceneRect {
                        x: 0,
                        y: above_transcript_y,
                        width: host_view.width,
                        height: surface.allocated_height,
                    };
                    above_transcript_y =
                        above_transcript_y.saturating_add(surface.allocated_height);
                    area
                }
                Placement::BelowTranscript => {
                    let area = SceneRect {
                        x: 0,
                        y: below_transcript_y,
                        width: host_view.width,
                        height: surface.allocated_height,
                    };
                    below_transcript_y =
                        below_transcript_y.saturating_add(surface.allocated_height);
                    area
                }
                Placement::AboveComposer => {
                    let area = SceneRect {
                        x: 0,
                        y: above_composer_y,
                        width: host_view.width,
                        height: surface.allocated_height,
                    };
                    above_composer_y = above_composer_y.saturating_add(surface.allocated_height);
                    area
                }
                Placement::Overlay => {
                    let overlay_height = surface
                        .desired_height
                        .min(safe_bottom.saturating_sub(header_height).max(1));
                    let overlay_width = surface
                        .scene
                        .bounds
                        .preferred_width
                        .saturating_add(surface.contribution.kind.chrome_size().0)
                        .min(width)
                        .max(1);
                    let area = SceneRect {
                        x: width.saturating_sub(overlay_width) / 2,
                        y: header_height
                            .saturating_add(
                                safe_bottom
                                    .saturating_sub(header_height)
                                    .saturating_sub(overlay_height)
                                    / 2,
                            )
                            .saturating_add(overlay_index),
                        width: overlay_width,
                        height: overlay_height,
                    };
                    overlay_index = overlay_index.saturating_add(1);
                    area
                }
            };
            if area.width == 0 || area.height == 0 {
                continue;
            }
            let content_area = surface.contribution.kind.content_area(area);
            let clipped = surface.measured.0 > content_area.width
                || surface.desired_height > area.height
                || surface.scene.bounds.min_width > content_area.width;
            surfaces.push(PreparedSurface {
                owner: surface.owner,
                generation: surface.generation,
                stable_id: surface.contribution.stable_id,
                kind: surface.contribution.kind,
                scene: surface.scene,
                area,
                clipped,
            });
        }
        surfaces.sort_by_key(|surface| matches!(surface.kind, SurfaceKind::Overlay { .. }));

        if let Ok(mut state) = self.inner.state.lock()
            && state.revision == source_revision
        {
            state.preparation = Some((width, height, theme_revision, host));
            state.input.prepared = surfaces.clone();
            state.reconcile_input();
        }

        PreparedScene {
            class,
            host_view,
            host_slots,
            surfaces,
            source_revision,
            theme_revision,
        }
    }

    pub fn note_diagnostic(&self, diagnostic: TuiDiagnostic) {
        if let Ok(mut state) = self.inner.state.lock() {
            state.diagnostics.push(diagnostic);
            let revision = bump_revision(&mut state);
            drop(state);
            self.inner.changes.send_replace(revision);
        }
    }

    fn reserve_generations(
        &self,
        count: usize,
    ) -> Result<Vec<ContributionGeneration>, TuiBrokerError> {
        let count = u64::try_from(count).map_err(|_| TuiBrokerError::GenerationExhausted)?;
        let start = self
            .inner
            .next_generation
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |next| {
                next.checked_add(count)
            })
            .map_err(|_| TuiBrokerError::GenerationExhausted)?;
        Ok((0..count)
            .map(|offset| ContributionGeneration(start + offset))
            .collect())
    }

    fn withdraw(
        &self,
        owner: &TuiOwner,
        generation: ContributionGeneration,
    ) -> Result<(), TuiBrokerError> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| TuiBrokerError::Unavailable)?;
        let Some(stored) = state.contributions.get(&generation) else {
            return Ok(());
        };
        if &stored.owner != owner {
            return Err(TuiBrokerError::StaleGeneration(generation.get()));
        }
        let stable_id = stored.contribution.stable_id.clone();
        state.contributions.remove(&generation);
        state.questions.remove(&generation);
        if state
            .current
            .get(&(owner.clone(), stable_id.clone()))
            .copied()
            == Some(generation)
        {
            state.current.remove(&(owner.clone(), stable_id));
        }
        if state.selected_view == Some(generation) {
            state.selected_view = None;
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(())
    }
}

pub struct TuiRegistration {
    service: TuiBrokerService,
    owner: TuiOwner,
    generation: ContributionGeneration,
}

impl TuiRegistration {
    pub const fn generation(&self) -> ContributionGeneration {
        self.generation
    }

    pub fn retire(self) -> Result<(), TuiBrokerError> {
        self.service.withdraw(&self.owner, self.generation)
    }
}

fn bump_revision(state: &mut BrokerState) -> u64 {
    state.revision = state.revision.saturating_add(1);
    state.revision
}

fn validate_batch(contributions: &[SurfaceContribution]) -> Result<(), TuiBrokerError> {
    if contributions.is_empty() || contributions.len() > MAX_SURFACES_PER_COMMIT {
        return Err(TuiBrokerError::InvalidBatchSize);
    }
    let mut ids = BTreeSet::new();
    for contribution in contributions {
        if !valid_id(&contribution.stable_id) {
            return Err(TuiBrokerError::InvalidIdentity(
                contribution.stable_id.clone(),
            ));
        }
        if !ids.insert(contribution.stable_id.clone()) {
            return Err(TuiBrokerError::DuplicateSurface(
                contribution.stable_id.clone(),
            ));
        }
        match &contribution.kind {
            SurfaceKind::View { title } if title.trim().is_empty() => {
                return Err(TuiBrokerError::InvalidIdentity(
                    contribution.stable_id.clone(),
                ));
            }
            _ => {}
        }
        validate_scene(&contribution.stable_id, &contribution.scenes.wide)?;
        if let Some(scene) = &contribution.scenes.narrow {
            validate_scene(&contribution.stable_id, scene)?;
        }
        if let Some(scene) = &contribution.scenes.tiny {
            validate_scene(&contribution.stable_id, scene)?;
        }
    }
    Ok(())
}

fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
}

fn validate_scene(surface: &str, scene: &SceneSnapshot) -> Result<(), TuiBrokerError> {
    let bounds = scene.bounds;
    if bounds.min_width == 0
        || bounds.preferred_width < bounds.min_width
        || bounds.preferred_width > MAX_SCENE_WIDTH
        || bounds.min_height == 0
        || bounds.max_height < bounds.min_height
        || bounds.max_height > MAX_SCENE_HEIGHT
    {
        return invalid_scene(surface, "declared bounds are inconsistent or oversized");
    }
    if scene.blocks.len() > MAX_BLOCKS_PER_SCENE {
        return invalid_scene(surface, "too many semantic blocks");
    }
    let callback_set = scene
        .callbacks
        .iter()
        .map(|callback| &callback.handler)
        .collect::<BTreeSet<_>>();
    if callback_set.len() != scene.callbacks.len() {
        return invalid_scene(surface, "callback declarations are invalid or duplicated");
    }
    let mut spans = 0usize;
    let mut bytes = 0usize;
    for block in &scene.blocks {
        match block {
            SceneBlock::Line(line) => {
                validate_callback(surface, line.callback.as_ref(), &callback_set)?;
                count_spans(&line.spans, &mut spans, &mut bytes);
            }
            SceneBlock::Paragraph(line) => count_spans(line, &mut spans, &mut bytes),
            SceneBlock::List(lines) => {
                for line in lines {
                    validate_callback(surface, line.callback.as_ref(), &callback_set)?;
                    count_spans(&line.spans, &mut spans, &mut bytes);
                }
            }
            SceneBlock::KeyValue { key, value } => {
                count_spans(key, &mut spans, &mut bytes);
                count_spans(value, &mut spans, &mut bytes);
            }
            SceneBlock::Progress {
                label,
                current,
                total,
            } => {
                if *total == 0 || current > total {
                    return invalid_scene(surface, "progress value is outside its total");
                }
                count_spans(label, &mut spans, &mut bytes);
            }
            SceneBlock::Divider => {}
            SceneBlock::Spacer(rows) if *rows > MAX_SCENE_HEIGHT => {
                return invalid_scene(surface, "spacer is oversized");
            }
            SceneBlock::Spacer(_) => {}
        }
    }
    if spans > MAX_SPANS_PER_SCENE || bytes > MAX_TEXT_BYTES_PER_SCENE {
        return invalid_scene(surface, "semantic content exceeds scene limits");
    }
    let measured = measure_scene(scene);
    if measured.0 > bounds.preferred_width || measured.1 > bounds.max_height {
        return invalid_scene(surface, "measured content exceeds declared bounds");
    }
    Ok(())
}

fn invalid_scene<T>(surface: &str, message: &str) -> Result<T, TuiBrokerError> {
    Err(TuiBrokerError::InvalidScene {
        surface: surface.to_string(),
        message: message.to_string(),
    })
}

fn validate_callback(
    surface: &str,
    callback: Option<&InputHandlerId>,
    declarations: &BTreeSet<&InputHandlerId>,
) -> Result<(), TuiBrokerError> {
    if callback.is_some_and(|callback| !declarations.contains(callback)) {
        return invalid_scene(surface, "semantic block refers to an undeclared callback");
    }
    Ok(())
}

fn count_spans(spans: &[SceneSpan], count: &mut usize, bytes: &mut usize) {
    *count = count.saturating_add(spans.len());
    *bytes = bytes.saturating_add(spans.iter().map(|span| span.text.len()).sum::<usize>());
}

fn measure_scene(scene: &SceneSnapshot) -> (u16, u16) {
    let mut width = 0usize;
    let mut height = 0usize;
    for block in &scene.blocks {
        match block {
            SceneBlock::Line(line) => {
                width = width.max(spans_width(&line.spans));
                height = height.saturating_add(1);
            }
            SceneBlock::Paragraph(spans) => {
                width = width.max(spans_width(spans));
                height = height.saturating_add(1);
            }
            SceneBlock::List(lines) => {
                width = width.max(
                    lines
                        .iter()
                        .map(|line| spans_width(&line.spans).saturating_add(2))
                        .max()
                        .unwrap_or(0),
                );
                height = height.saturating_add(lines.len());
            }
            SceneBlock::KeyValue { key, value } => {
                width = width.max(
                    spans_width(key)
                        .saturating_add(2)
                        .saturating_add(spans_width(value)),
                );
                height = height.saturating_add(1);
            }
            SceneBlock::Progress {
                label,
                current,
                total,
            } => {
                let suffix = format!(" {current}/{total}");
                width = width.max(spans_width(label).saturating_add(suffix.width()));
                height = height.saturating_add(1);
            }
            SceneBlock::Divider => height = height.saturating_add(1),
            SceneBlock::Spacer(rows) => height = height.saturating_add(usize::from(*rows)),
        }
    }
    (
        u16::try_from(width).unwrap_or(u16::MAX),
        u16::try_from(height).unwrap_or(u16::MAX),
    )
}

fn spans_width(spans: &[SceneSpan]) -> usize {
    spans
        .iter()
        .map(|span| UnicodeWidthStr::width(span.text.as_str()))
        .sum()
}

fn select_scene(scenes: &ResponsiveScenes, class: LayoutClass) -> &SceneSnapshot {
    match class {
        LayoutClass::Wide => &scenes.wide,
        LayoutClass::Narrow => scenes.narrow.as_ref().unwrap_or(&scenes.wide),
        LayoutClass::Tiny => scenes
            .tiny
            .as_ref()
            .or(scenes.narrow.as_ref())
            .unwrap_or(&scenes.wide),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn scene(text: &str, width: u16) -> SceneSnapshot {
        SceneSnapshot {
            bounds: SceneBounds {
                min_width: 1,
                preferred_width: width,
                min_height: 1,
                max_height: 4,
            },
            callbacks: Vec::new(),
            blocks: vec![SceneBlock::Line(SceneLine {
                spans: vec![SceneSpan::plain(text)],
                callback: None,
            })],
        }
    }

    fn surface(id: &str, order: i32, kind: SurfaceKind) -> SurfaceContribution {
        SurfaceContribution {
            stable_id: id.to_string(),
            author_order: order,
            kind,
            scenes: ResponsiveScenes {
                wide: scene(id, 40),
                narrow: Some(scene("narrow", 20)),
                tiny: Some(scene("tiny", 10)),
            },
        }
    }

    #[test]
    fn interleaved_sources_are_owner_author_and_stable_ordered() {
        let broker = TuiBrokerService::new();
        let visible = Arc::new(AtomicBool::new(true));
        broker
            .commit(
                TuiOwner::guest("z.plugin", "1"),
                vec![surface(
                    "guest-z",
                    0,
                    SurfaceKind::Panel {
                        role: PanelRole::Inspection,
                        fill_height: false,
                    },
                )],
                Arc::clone(&visible),
            )
            .unwrap();
        broker
            .commit(
                TuiOwner::native("mimir.status"),
                vec![surface(
                    "status",
                    10,
                    SurfaceKind::HostSlot {
                        slot: HostSlot::AboveComposer,
                    },
                )],
                Arc::clone(&visible),
            )
            .unwrap();
        broker
            .commit(
                TuiOwner::guest("a.plugin", "1"),
                vec![surface(
                    "guest-a",
                    -1,
                    SurfaceKind::Panel {
                        role: PanelRole::Navigation,
                        fill_height: false,
                    },
                )],
                visible,
            )
            .unwrap();

        assert_eq!(
            broker
                .snapshot()
                .into_iter()
                .map(|(_, _, contribution)| contribution.stable_id)
                .collect::<Vec<_>>(),
            ["status", "guest-a", "guest-z"]
        );
    }

    #[test]
    fn malformed_replace_preserves_last_good_and_generations_never_repeat() {
        let broker = TuiBrokerService::new();
        let visible = Arc::new(AtomicBool::new(true));
        let first = broker
            .commit(
                TuiOwner::guest("a.plugin", "1"),
                vec![surface(
                    "panel",
                    0,
                    SurfaceKind::Panel {
                        role: PanelRole::Activity,
                        fill_height: false,
                    },
                )],
                Arc::clone(&visible),
            )
            .unwrap()
            .remove(0);
        let mut malformed = surface(
            "panel",
            0,
            SurfaceKind::Panel {
                role: PanelRole::Activity,
                fill_height: false,
            },
        );
        malformed.scenes.wide.bounds.preferred_width = 2;
        assert!(
            broker
                .replace(
                    TuiOwner::guest("a.plugin", "1"),
                    first.generation(),
                    malformed,
                    Arc::clone(&visible),
                )
                .is_err()
        );
        assert_eq!(broker.snapshot()[0].1, first.generation());

        let next = broker
            .replace(
                TuiOwner::guest("a.plugin", "1"),
                first.generation(),
                surface(
                    "panel",
                    0,
                    SurfaceKind::Panel {
                        role: PanelRole::Activity,
                        fill_height: false,
                    },
                ),
                visible,
            )
            .unwrap();
        assert!(next.generation().get() > first.generation().get());
    }

    #[test]
    fn current_generation_recovery_cannot_remove_foreign_or_replacement_surfaces() {
        let broker = TuiBrokerService::new();
        let visible = Arc::new(AtomicBool::new(true));
        let old = broker
            .commit(
                TuiOwner::guest("a.plugin", "1"),
                vec![surface(
                    "activity",
                    0,
                    SurfaceKind::Panel {
                        role: PanelRole::Activity,
                        fill_height: false,
                    },
                )],
                Arc::clone(&visible),
            )
            .unwrap()
            .remove(0);
        let foreign = broker
            .commit(
                TuiOwner::guest("b.plugin", "1"),
                vec![surface(
                    "activity",
                    0,
                    SurfaceKind::Panel {
                        role: PanelRole::Activity,
                        fill_height: false,
                    },
                )],
                Arc::clone(&visible),
            )
            .unwrap()
            .remove(0);
        let replacement = broker
            .replace(
                TuiOwner::guest("a.plugin", "1"),
                old.generation(),
                surface(
                    "activity",
                    0,
                    SurfaceKind::Panel {
                        role: PanelRole::Activity,
                        fill_height: false,
                    },
                ),
                visible,
            )
            .unwrap();

        old.retire().unwrap();
        let generations = broker
            .snapshot()
            .into_iter()
            .map(|(_, generation, _)| generation)
            .collect::<BTreeSet<_>>();
        assert_eq!(
            generations,
            [foreign.generation(), replacement.generation()]
                .into_iter()
                .collect()
        );
    }

    #[test]
    fn responsive_preparation_selects_variants_preserves_host_and_clips() {
        let broker = TuiBrokerService::new();
        let visible = Arc::new(AtomicBool::new(true));
        broker
            .commit(
                TuiOwner::guest("a.plugin", "1"),
                vec![surface(
                    "activity",
                    0,
                    SurfaceKind::Panel {
                        role: PanelRole::Activity,
                        fill_height: false,
                    },
                )],
                visible,
            )
            .unwrap();

        let wide = broker.prepare(120, 24, 1, HostFrame::default());
        assert_eq!(wide.class, LayoutClass::Wide);
        assert!(wide.host_view.width < 120);
        assert_eq!(
            wide.surfaces[0].scene.blocks[0],
            scene("activity", 40).blocks[0]
        );

        let narrow = broker.prepare(80, 8, 2, HostFrame::default());
        assert_eq!(narrow.class, LayoutClass::Narrow);
        assert_eq!(narrow.host_view.width, 80);
        assert_eq!(
            narrow.surfaces[0].scene.blocks[0],
            scene("narrow", 20).blocks[0]
        );

        let tiny = broker.prepare(30, 6, 3, HostFrame::default());
        assert_eq!(tiny.class, LayoutClass::Tiny);
        assert_eq!(
            tiny.host_view,
            SceneRect {
                x: 0,
                y: 0,
                width: 30,
                height: 6
            }
        );
        assert_eq!(tiny.surfaces.len(), 1);
        assert!(matches!(
            tiny.surfaces[0].kind,
            SurfaceKind::Panel {
                role: PanelRole::Activity,
                ..
            }
        ));
        assert_eq!(
            tiny.surfaces[0].scene.blocks[0],
            scene("tiny", 10).blocks[0]
        );
    }

    #[tokio::test]
    async fn refresh_is_current_generation_atomic_and_wakes_latest_redraw() {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("a.plugin", "1");
        let visible = Arc::new(AtomicBool::new(true));
        let mut changes = broker.subscribe();
        let initial = broker
            .commit(
                owner.clone(),
                vec![surface(
                    "activity",
                    0,
                    SurfaceKind::Panel {
                        role: PanelRole::Activity,
                        fill_height: false,
                    },
                )],
                visible,
            )
            .unwrap()
            .remove(0);
        changes.changed().await.unwrap();

        let mut latest = surface(
            "activity",
            0,
            SurfaceKind::Panel {
                role: PanelRole::Activity,
                fill_height: false,
            },
        );
        latest.scenes.wide = scene("latest", 40);
        let refreshed = broker
            .refresh(
                owner.clone(),
                vec![SurfaceRefresh {
                    expected: initial.generation(),
                    contribution: latest,
                }],
            )
            .unwrap()
            .remove(0);
        changes.changed().await.unwrap();
        assert_eq!(*changes.borrow_and_update(), broker.revision());
        assert_eq!(broker.snapshot()[0].1, refreshed.generation());
        assert_eq!(
            broker.snapshot()[0].2.scenes.wide.blocks[0],
            scene("latest", 40).blocks[0]
        );

        let revision = broker.revision();
        assert!(matches!(
            broker.refresh(
                owner,
                vec![SurfaceRefresh {
                    expected: initial.generation(),
                    contribution: surface(
                        "activity",
                        0,
                        SurfaceKind::Panel {
                            role: PanelRole::Activity,
                            fill_height: false,
                        },
                    ),
                }],
            ),
            Err(TuiBrokerError::StaleGeneration(_))
        ));
        assert_eq!(broker.revision(), revision);
        assert_eq!(broker.snapshot()[0].1, refreshed.generation());
    }

    #[test]
    fn extension_views_require_host_selection() {
        let broker = TuiBrokerService::new();
        let view = broker
            .commit(
                TuiOwner::guest("a.plugin", "1"),
                vec![surface(
                    "view",
                    0,
                    SurfaceKind::View {
                        title: "View".to_string(),
                    },
                )],
                Arc::new(AtomicBool::new(true)),
            )
            .unwrap()
            .remove(0);

        assert!(
            broker
                .prepare(120, 24, 0, HostFrame::default())
                .surfaces
                .is_empty()
        );
        broker.select_view(Some(view.generation())).unwrap();
        assert!(
            broker
                .prepare(120, 24, 0, HostFrame::default())
                .surfaces
                .iter()
                .any(|surface| matches!(surface.kind, SurfaceKind::View { .. }))
        );
        broker.select_view(None).unwrap();
        assert!(
            broker
                .prepare(120, 24, 0, HostFrame::default())
                .surfaces
                .is_empty()
        );
    }

    #[test]
    fn selected_view_survives_refresh_and_owner_sync_until_retired() {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("a.plugin", "1");
        let view = broker
            .commit(
                owner.clone(),
                vec![surface(
                    "view",
                    0,
                    SurfaceKind::View {
                        title: "View".to_string(),
                    },
                )],
                Arc::new(AtomicBool::new(true)),
            )
            .unwrap()
            .remove(0);
        broker.select_view(Some(view.generation())).unwrap();

        let refreshed = broker
            .refresh(
                owner,
                vec![SurfaceRefresh {
                    expected: view.generation(),
                    contribution: surface(
                        "view",
                        0,
                        SurfaceKind::View {
                            title: "View".to_string(),
                        },
                    ),
                }],
            )
            .unwrap()
            .remove(0);
        assert_eq!(
            broker.prepare(120, 24, 0, HostFrame::default()).surfaces[0].generation,
            refreshed.generation()
        );

        broker
            .sync_owner(
                TuiOwner::native("mimir.status"),
                vec![surface(
                    "status",
                    0,
                    SurfaceKind::HostSlot {
                        slot: HostSlot::AboveComposer,
                    },
                )],
            )
            .unwrap();
        assert!(
            broker
                .prepare(120, 24, 0, HostFrame::default())
                .surfaces
                .iter()
                .any(|surface| surface.generation == refreshed.generation())
        );

        refreshed.retire().unwrap();
        assert!(
            broker
                .prepare(120, 24, 0, HostFrame::default())
                .surfaces
                .iter()
                .all(|surface| !matches!(surface.kind, SurfaceKind::View { .. }))
        );
    }

    #[test]
    fn selected_native_view_follows_same_owner_sync_generation() {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::native("native-view");
        let first = broker
            .sync_owner(
                owner.clone(),
                vec![surface(
                    "view",
                    0,
                    SurfaceKind::View {
                        title: "View".to_string(),
                    },
                )],
            )
            .unwrap()[0];
        broker.select_view(Some(first)).unwrap();

        let mut changed = surface(
            "view",
            0,
            SurfaceKind::View {
                title: "View".to_string(),
            },
        );
        changed.scenes.wide = scene("changed", 40);
        let replacement = broker.sync_owner(owner, vec![changed]).unwrap()[0];

        assert_ne!(replacement, first);
        assert_eq!(
            broker.prepare(120, 24, 0, HostFrame::default()).surfaces[0].generation,
            replacement
        );
    }

    #[test]
    fn progress_measurement_includes_full_u64_suffix() {
        let label = vec![SceneSpan::plain("p")];
        let snapshot = SceneSnapshot {
            bounds: SceneBounds {
                min_width: 1,
                preferred_width: 64,
                min_height: 1,
                max_height: 1,
            },
            callbacks: Vec::new(),
            blocks: vec![SceneBlock::Progress {
                label,
                current: u64::MAX,
                total: u64::MAX,
            }],
        };

        assert_eq!(
            measure_scene(&snapshot).0,
            u16::try_from(format!("p {}/{}", u64::MAX, u64::MAX).width()).unwrap()
        );
    }

    #[test]
    fn unpublished_atomic_batch_is_never_partially_visible() {
        let broker = TuiBrokerService::new();
        let publication = Arc::new(AtomicBool::new(false));
        let registrations = broker
            .commit(
                TuiOwner::guest("a.plugin", "1"),
                vec![
                    surface(
                        "one",
                        0,
                        SurfaceKind::View {
                            title: "One".to_string(),
                        },
                    ),
                    surface(
                        "two",
                        1,
                        SurfaceKind::HostSlot {
                            slot: HostSlot::BelowTranscript,
                        },
                    ),
                ],
                Arc::clone(&publication),
            )
            .unwrap();
        assert!(broker.snapshot().is_empty());
        publication.store(true, Ordering::Release);
        assert_eq!(broker.snapshot().len(), 2);
        for registration in registrations {
            registration.retire().unwrap();
        }
        assert!(broker.snapshot().is_empty());
    }

    #[test]
    fn fill_panels_share_remaining_side_height_without_overlap() {
        let broker = TuiBrokerService::new();
        let panels = [("first", true), ("content", false), ("last", true)]
            .into_iter()
            .enumerate()
            .map(|(order, (id, fill_height))| {
                surface(
                    id,
                    order as i32,
                    SurfaceKind::Panel {
                        role: PanelRole::Inspection,
                        fill_height,
                    },
                )
            })
            .collect();
        broker
            .sync_owner(TuiOwner::guest("sidebar", "1"), panels)
            .unwrap();
        for height in [2, 12, 40, 60] {
            let scene = broker.prepare(120, height, 0, HostFrame::default());
            let mut bottom = 0;
            for panel in &scene.surfaces {
                assert_eq!(panel.area.y, bottom);
                bottom += panel.area.height;
                assert!(bottom <= height);
            }
            assert_eq!(bottom, height);
        }
    }

    #[test]
    fn callback_references_and_measured_bounds_are_validated() {
        let broker = TuiBrokerService::new();
        let visible = Arc::new(AtomicBool::new(true));
        let mut invalid = surface(
            "panel",
            0,
            SurfaceKind::Panel {
                role: PanelRole::Inspection,
                fill_height: false,
            },
        );
        invalid.scenes.wide.blocks[0] = SceneBlock::Line(SceneLine {
            spans: vec![SceneSpan::plain("ok")],
            callback: Some(InputHandlerId(42)),
        });
        assert!(matches!(
            broker.commit(TuiOwner::guest("a.plugin", "1"), vec![invalid], visible),
            Err(TuiBrokerError::InvalidScene { .. })
        ));
    }
}
