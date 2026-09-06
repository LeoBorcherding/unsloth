mod contributions;
mod scene;
pub use scene::*;
mod layout;
mod validation;
use validation::validate_batch;

mod input;
pub use input::*;
mod controls;
pub use controls::{PreparedContent, PreparedRow, TabPosition, split_viewport, tab_positions};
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
    identity: ContributionGeneration,
    contribution: SurfaceContribution,
    publication: Arc<std::sync::atomic::AtomicBool>,
}

impl Default for TuiBrokerService {
    fn default() -> Self {
        Self::new()
    }
}

impl TuiBrokerService {
    #[must_use]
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

    #[must_use]
    pub fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.inner.changes.subscribe()
    }

    /// Selects one current top-level extension View, or the host transcript with `None`.
    ///
    /// # Errors
    ///
    /// Returns an error for an unavailable broker or a generation that is not a current, published view.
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

    #[must_use]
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

    /// Whether the native frontend may prepare and animate this region.
    #[must_use]
    pub fn native_region_visible(&self, region: HostRegion) -> bool {
        let Ok(state) = self.inner.state.lock() else {
            return false;
        };
        !state.contributions.values().filter(|stored| state.live(stored)).any(|stored| {
            matches!(stored.contribution.kind, SurfaceKind::View { extent: ViewExtent::Terminal, .. }) && state.selected_view == Some(stored.generation)
                || matches!(stored.owner, TuiOwner::Guest { .. }) && matches!(stored.contribution.kind, SurfaceKind::Replacement { region: target } | SurfaceKind::Hidden { region: target } if target == region)
        })
    }

    #[must_use]
    pub fn revision(&self) -> u64 {
        self.inner.state.lock().map_or(0, |state| state.revision)
    }

    #[must_use]
    pub fn diagnostics(&self) -> Vec<TuiDiagnostic> {
        self.inner
            .state
            .lock()
            .map_or_else(|_| Vec::new(), |state| state.diagnostics.clone())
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
        let input_key = (owner.clone(), stable_id.clone());
        state.contributions.remove(&generation);
        state.questions.remove(&generation);
        state.input.controls.remove(&input_key);
        state.input.dismissed.remove(&input_key);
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
    #[must_use]
    pub const fn generation(&self) -> ContributionGeneration {
        self.generation
    }

    ///
    /// # Errors
    ///
    /// Returns an error if the broker is unavailable or this registration no longer owns the current generation.
    pub fn retire(self) -> Result<(), TuiBrokerError> {
        self.service.withdraw(&self.owner, self.generation)
    }
}

fn bump_revision(state: &mut BrokerState) -> u64 {
    state.revision = state.revision.saturating_add(1);
    state.revision
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn scene(text: &str, width: u16) -> SceneSnapshot {
        SceneSnapshot {
            header: Vec::new(),
            footer: Vec::new(),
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
            scenes: Some(ResponsiveScenes {
                wide: scene(id, 40),
                narrow: Some(scene("narrow", 20)),
                tiny: Some(scene("tiny", 10)),
            }),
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
        malformed
            .scenes
            .as_mut()
            .unwrap()
            .wide
            .bounds
            .preferred_width = 0;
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
        latest.scenes.as_mut().unwrap().wide = scene("latest", 40);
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
            broker.snapshot()[0].2.scenes.as_ref().unwrap().wide.blocks[0],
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
                        extent: crate::ViewExtent::Content,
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
                        extent: crate::ViewExtent::Content,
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
                            extent: crate::ViewExtent::Content,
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
                        extent: crate::ViewExtent::Content,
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
                extent: crate::ViewExtent::Content,
                title: "View".to_string(),
            },
        );
        changed.scenes.as_mut().unwrap().wide = scene("changed", 40);
        let replacement = broker.sync_owner(owner, vec![changed]).unwrap()[0];

        assert_ne!(replacement, first);
        assert_eq!(
            broker.prepare(120, 24, 0, HostFrame::default()).surfaces[0].generation,
            replacement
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
                            extent: crate::ViewExtent::Content,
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
                    i32::try_from(order).expect("value is within the supported range"),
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
        invalid.scenes.as_mut().unwrap().wide.blocks[0] = SceneBlock::Line(SceneLine {
            spans: vec![SceneSpan::plain("ok")],
            callback: Some(InputHandlerId(42)),
        });
        assert!(matches!(
            broker.commit(TuiOwner::guest("a.plugin", "1"), vec![invalid], visible),
            Err(TuiBrokerError::InvalidScene { .. })
        ));
    }
}
