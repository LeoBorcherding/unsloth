use super::{
    ContributionGeneration, HostFrame, HostRegion, HostSlot, HostSlotHeights, InlineAnchor,
    LayoutClass, PanelRole, PreparedHostFrame, PreparedScene, PreparedSurface, ResponsiveScenes,
    SceneBlock, SceneRect, SceneSnapshot, SurfaceKind, TuiBrokerService, TuiOwner, ViewExtent,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy)]
enum Placement {
    View,
    Side,
    AboveTranscript,
    BelowTranscript,

    Inline,
    AboveComposer,
    Region(HostRegion),
    Overlay,
}

struct Selected {
    owner: TuiOwner,
    generation: ContributionGeneration,
    stable_id: String,
    kind: SurfaceKind,
    scene: SceneSnapshot,
    desired: u16,
    allocated: u16,
    placement: Placement,
    inline_anchor: Option<InlineAnchor>,
}

impl TuiBrokerService {
    /// Prepare one authoritative frame for rendering and input routing.
    #[expect(
        clippy::too_many_lines,
        reason = "allocation resolves the frame and contributions together"
    )]
    #[expect(
        clippy::must_use_candidate,
        reason = "preparation updates input geometry"
    )]
    pub fn prepare(
        &self,
        width: u16,
        height: u16,
        theme_revision: u64,
        host: HostFrame,
    ) -> PreparedScene {
        let class = LayoutClass::for_width(width);
        let (source_revision, selected_view, snapshot) = {
            let Ok(mut state) = self.inner.state.lock() else {
                return PreparedScene {
                    class,
                    host_view: SceneRect::default(),
                    host_slots: HostSlotHeights::default(),
                    frame: PreparedHostFrame::default(),
                    replaced_regions: BTreeSet::new(),
                    selected_view: None,
                    surfaces: Vec::new(),
                    source_revision: 0,
                    theme_revision,
                };
            };
            let unanchored = state
                .contributions
                .iter()
                .filter(|(_, stored)| {
                    state.live(stored)
                        && stored.inline_anchor.is_none()
                        && matches!(stored.contribution.kind, SurfaceKind::Inline { .. })
                })
                .map(|(generation, _)| *generation)
                .collect::<Vec<_>>();
            for generation in unanchored {
                let sequence = state.next_inline_sequence;
                state.next_inline_sequence = state.next_inline_sequence.saturating_add(1);
                if let Some(stored) = state.contributions.get_mut(&generation) {
                    let anchor = InlineAnchor {
                        turn: host.transcript_turns,
                        part: host.progressing_parts,
                        sequence,
                    };
                    stored.inline_anchor = Some(anchor);
                    state.pending_inline_boundaries.push(anchor);
                }
            }
            let mut visible = state
                .contributions
                .values()
                .filter(|stored| state.live(stored))
                .cloned()
                .collect::<Vec<_>>();
            visible.sort_by(|a, b| {
                a.owner
                    .order_key()
                    .cmp(&b.owner.order_key())
                    .then_with(|| {
                        a.contribution
                            .author_order
                            .cmp(&b.contribution.author_order)
                    })
                    .then_with(|| a.contribution.stable_id.cmp(&b.contribution.stable_id))
            });
            let selected_view =
                state
                    .selected_view
                    .filter(|_| !host.host_input)
                    .filter(|generation| {
                        visible.iter().any(|stored| {
                            stored.generation == *generation
                                && matches!(stored.contribution.kind, SurfaceKind::View { .. })
                        })
                    });
            for stored in &mut visible {
                if let Some(question) = state.questions.get(&stored.generation) {
                    let content = stored.contribution.kind.content_area(SceneRect {
                        width: width.min(80),
                        height: height.saturating_sub(
                            host.header_height
                                + host.input_height
                                + host.composer_status_height
                                + host.footer_height
                                + host.inline_menu_height,
                        ),
                        ..SceneRect::default()
                    });
                    if let Some(scenes) = &mut stored.contribution.scenes {
                        scenes.wide = question.scene(content.width, content.height);
                    }
                }
            }
            (state.revision, selected_view, visible)
        };
        let extent = snapshot
            .iter()
            .find(|stored| Some(stored.generation) == selected_view)
            .and_then(|stored| match stored.contribution.kind {
                SurfaceKind::View { extent, .. } => Some(extent),
                _ => None,
            });
        let terminal = extent == Some(ViewExtent::Terminal);
        // Which owner class claims each region: guests take precedence over
        // native fallbacks. Every replacement of the winning class is shown,
        // stacked in contribution order.
        let mut claims = BTreeMap::new();
        for stored in &snapshot {
            if let SurfaceKind::Replacement { region } | SurfaceKind::Hidden { region } =
                stored.contribution.kind
            {
                let guest = matches!(stored.owner, TuiOwner::Guest { .. });
                let claim = claims.entry(region).or_insert(guest);
                *claim |= guest;
            }
        }
        let replaced_regions = claims
            .iter()
            .filter(|(_, guest)| **guest)
            .map(|(region, _)| *region)
            .collect();
        let compact_panel = if class == LayoutClass::Wide || terminal {
            None
        } else {
            snapshot
                .iter()
                .find(|s| {
                    matches!(
                        s.contribution.kind,
                        SurfaceKind::Panel {
                            role: PanelRole::Activity,
                            ..
                        }
                    )
                })
                .or_else(|| {
                    (class == LayoutClass::Narrow)
                        .then(|| {
                            snapshot
                                .iter()
                                .find(|s| matches!(s.contribution.kind, SurfaceKind::Panel { .. }))
                        })
                        .flatten()
                })
                .map(|s| s.generation)
        };
        let mut selected = Vec::new();
        for stored in snapshot {
            let kind = stored.contribution.kind;
            if terminal && !matches!(kind, SurfaceKind::View { .. } | SurfaceKind::Overlay { .. }) {
                continue;
            }
            let placement = match kind {
                SurfaceKind::View { .. } if Some(stored.generation) == selected_view => {
                    Placement::View
                }
                SurfaceKind::View { .. } | SurfaceKind::Hidden { .. } => continue,
                SurfaceKind::Panel { .. } if class == LayoutClass::Wide => Placement::Side,
                SurfaceKind::Panel { .. } if Some(stored.generation) != compact_panel => continue,
                SurfaceKind::Panel { .. } => {
                    if class == LayoutClass::Narrow {
                        Placement::BelowTranscript
                    } else {
                        Placement::AboveComposer
                    }
                }
                SurfaceKind::HostSlot {
                    slot: HostSlot::AboveTranscript,
                } => Placement::AboveTranscript,
                SurfaceKind::HostSlot {
                    slot: HostSlot::BelowTranscript,
                } => Placement::BelowTranscript,
                SurfaceKind::Inline { .. } => Placement::Inline,

                SurfaceKind::Overlay { .. } => Placement::Overlay,
                SurfaceKind::Replacement { region }
                    if claims.get(&region)
                        != Some(&matches!(stored.owner, TuiOwner::Guest { .. })) =>
                {
                    continue;
                }
                SurfaceKind::HostSlot {
                    slot: HostSlot::AboveComposer,
                }
                | SurfaceKind::Replacement {
                    region: HostRegion::WorkStatus | HostRegion::Subagents,
                } => Placement::AboveComposer,
                SurfaceKind::Replacement { region } => Placement::Region(region),
            };
            let Some(scenes) = stored.contribution.scenes else {
                continue;
            };
            let scene = select_scene(&scenes, class).clone();
            // Height is measured below, once the side column fixes actual widths.
            selected.push(Selected {
                owner: stored.owner,
                generation: stored.generation,
                stable_id: stored.contribution.stable_id,
                kind,
                scene,
                desired: 0,
                allocated: 0,
                placement,

                inline_anchor: stored.inline_anchor,
            });
        }
        let side_width = selected
            .iter()
            .filter(|s| matches!(s.placement, Placement::Side))
            .map(|s| s.scene.bounds.preferred_width.saturating_add(4))
            .max()
            .map_or(0, |preferred| {
                preferred
                    .min((width / 3).clamp(20, 48))
                    .min(width.saturating_sub(1))
            });
        let host_view = SceneRect {
            width: width.saturating_sub(side_width),
            height,
            ..SceneRect::default()
        };
        for surface in &mut selected {
            let outer_width = match surface.placement {
                Placement::Side => side_width,
                Placement::Overlay => surface
                    .scene
                    .bounds
                    .preferred_width
                    .saturating_add(surface.kind.chrome_size().0)
                    .min(width),
                Placement::View if terminal => width,
                _ => host_view.width,
            };
            let columns = surface
                .kind
                .content_area(SceneRect {
                    width: outer_width,
                    height,
                    ..SceneRect::default()
                })
                .width;
            surface.desired = scene_height(&surface.scene, columns)
                .max(surface.scene.bounds.min_height)
                .min(surface.scene.bounds.max_height)
                .saturating_add(surface.kind.chrome_size().1);
            surface.allocated = surface.desired;
        }

        let region_height = |region, native| {
            if terminal {
                0
            } else if claims.contains_key(&region) {
                selected
                    .iter()
                    .filter(|s| matches!(s.placement, Placement::Region(r) if r == region))
                    .fold(0, |total: u16, s| total.saturating_add(s.desired))
            } else {
                native
            }
        };
        // Keep the input available on tiny terminals; bars use only its remaining space.
        let input_height = if terminal {
            0
        } else {
            host.input_height.min(height)
        };
        // Plugin scenes stacked in a region never squeeze out the transcript.
        let reserve = if claims.values().any(|guest| *guest) {
            host.min_transcript_height
        } else {
            0
        };
        let mut spare = height.saturating_sub(input_height + reserve);
        let header_height = region_height(HostRegion::Header, host.header_height).min(spare);
        spare -= header_height;
        let footer_height = region_height(HostRegion::Footer, host.footer_height).min(spare);
        spare -= footer_height;
        let status_height =
            region_height(HostRegion::ComposerStatus, host.composer_status_height).min(spare);
        spare -= status_height;
        let mut remaining = (spare + reserve).min(height.saturating_sub(input_height));
        let menu_height = if terminal {
            0
        } else {
            host.inline_menu_height.min(remaining)
        };
        remaining -= menu_height;
        let gap = if terminal {
            0
        } else {
            host.transcript_gap_height
                .min(remaining.saturating_sub(host.min_transcript_height))
        };
        remaining -= gap;
        let mut budget = remaining.saturating_sub(host.min_transcript_height);
        let mut host_slots = HostSlotHeights::default();
        for surface in &mut selected {
            let slot = match surface.placement {
                Placement::AboveTranscript => Some(&mut host_slots.above_transcript),
                Placement::BelowTranscript => Some(&mut host_slots.below_transcript),
                Placement::AboveComposer => Some(&mut host_slots.above_composer),
                _ => None,
            };
            if let Some(total) = slot {
                surface.allocated = surface.desired.min(budget);
                budget -= surface.allocated;
                *total += surface.allocated;
            }
        }
        let rect = |y, h| SceneRect {
            x: 0,
            y,
            width: host_view.width,
            height: h,
        };
        let mut frame = PreparedHostFrame::default();
        let mut y = header_height;
        frame.header = rect(0, header_height);
        y += host_slots.above_transcript;
        let messages_height = remaining.saturating_sub(
            host_slots.above_transcript + host_slots.below_transcript + host_slots.above_composer,
        );
        frame.messages = rect(y, messages_height);
        y += messages_height + gap;
        let mut below_y = y;
        y += host_slots.below_transcript;
        frame.above_composer = rect(y, host_slots.above_composer);
        y += host_slots.above_composer;
        frame.inline_menu = rect(y, menu_height);
        y += menu_height;
        frame.composer_status = rect(y, status_height);
        y += status_height;
        frame.input = rect(y, input_height);
        y += input_height;
        frame.footer = rect(y, footer_height);
        let fill = |s: &Selected| {
            matches!(s.placement, Placement::Side)
                && matches!(
                    s.kind,
                    SurfaceKind::Panel {
                        fill_height: true,
                        ..
                    }
                )
        };
        let mut fills = selected.iter().filter(|s| fill(s)).count();
        let fixed = selected
            .iter()
            .filter(|s| matches!(s.placement, Placement::Side) && !fill(s))
            .fold(0u16, |sum, s| sum.saturating_add(s.desired));
        let mut free = height.saturating_sub(fixed);
        for surface in &mut selected {
            if fill(surface) {
                surface.allocated = u16::try_from(usize::from(free) / fills).unwrap_or(free);
                free -= surface.allocated;
                fills -= 1;
            }
        }
        let mut above_y = header_height;
        let mut composer_y = frame.above_composer.y;
        let mut side_y = 0;
        let mut region_used = BTreeMap::new();
        let mut surfaces = Vec::new();
        for surface in selected {
            let area = match surface.placement {
                Placement::View => {
                    if terminal {
                        SceneRect {
                            width,
                            height,
                            ..SceneRect::default()
                        }
                    } else {
                        frame.messages
                    }
                }
                Placement::Side => {
                    let h = surface.allocated.min(height.saturating_sub(side_y));
                    let area = SceneRect {
                        x: host_view.width,
                        y: side_y,
                        width: side_width,
                        height: h,
                    };
                    side_y += h;
                    area
                }
                Placement::AboveTranscript => {
                    let area = rect(above_y, surface.allocated);
                    above_y += surface.allocated;
                    area
                }
                Placement::BelowTranscript => {
                    let area = rect(below_y, surface.allocated);
                    below_y += surface.allocated;
                    area
                }
                Placement::Inline => SceneRect {
                    x: frame.messages.x,
                    y: frame.messages.y,
                    width: frame.messages.width,
                    height: surface.allocated,
                },
                Placement::AboveComposer => {
                    let area = rect(composer_y, surface.allocated);
                    composer_y += surface.allocated;
                    area
                }
                Placement::Region(region) => {
                    let frame = match region {
                        HostRegion::Header => frame.header,
                        HostRegion::ComposerStatus => frame.composer_status,
                        HostRegion::Footer => frame.footer,
                        HostRegion::WorkStatus | HostRegion::Subagents => unreachable!(),
                    };
                    let used: &mut u16 = region_used.entry(region).or_default();
                    let h = surface.allocated.min(frame.height.saturating_sub(*used));
                    let area = SceneRect {
                        y: frame.y + *used,
                        height: h,
                        ..frame
                    };
                    *used += h;
                    area
                }
                Placement::Overlay => {
                    let top = if terminal { 0 } else { header_height };
                    let bottom = if terminal {
                        height
                    } else {
                        frame.inline_menu.y
                    };
                    let h = surface.desired.min(bottom.saturating_sub(top));
                    let w = surface
                        .scene
                        .bounds
                        .preferred_width
                        .saturating_add(surface.kind.chrome_size().0)
                        .min(width);
                    SceneRect {
                        x: width.saturating_sub(w) / 2,
                        y: top + bottom.saturating_sub(top + h) / 2,
                        width: w,
                        height: h,
                    }
                }
            };
            if area.width == 0 || area.height == 0 {
                continue;
            }
            surfaces.push(PreparedSurface {
                owner: surface.owner,
                generation: surface.generation,
                stable_id: surface.stable_id,
                kind: surface.kind,
                scene: surface.scene,
                area,
                content: super::PreparedContent::default(),

                inline_anchor: surface.inline_anchor,
            });
        }
        surfaces.sort_by_key(|surface| matches!(surface.kind, SurfaceKind::Overlay { .. }));
        if let Ok(mut state) = self.inner.state.lock()
            && state.revision == source_revision
        {
            state.preparation = Some((width, height, theme_revision, host));
            state.prepare_controls(&mut surfaces);
        }
        PreparedScene {
            class,
            host_view,
            host_slots,
            frame,
            replaced_regions,
            selected_view: extent,
            surfaces,
            source_revision,
            theme_revision,
        }
    }
}

fn scene_height(scene: &SceneSnapshot, columns: u16) -> u16 {
    let height = scene
        .header
        .iter()
        .chain(&scene.blocks)
        .chain(&scene.footer)
        .map(|block| match block {
            SceneBlock::Paragraph(spans) => {
                super::controls::layout_paragraph(spans, columns, |_, _, _| {})
            }
            SceneBlock::List(lines) => lines.len(),
            SceneBlock::SelectList { height, .. } | SceneBlock::Spacer(height) => {
                usize::from(*height)
            }
            SceneBlock::ActivityCalendar { .. } => 7,

            _ => 1,
        })
        .fold(0usize, usize::saturating_add);
    u16::try_from(height).unwrap_or(u16::MAX)
}

pub(super) fn select_scene(scenes: &ResponsiveScenes, class: LayoutClass) -> &SceneSnapshot {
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
    use crate::{SceneBounds, SceneSpan, SurfaceContribution};

    fn contribution(id: &str, kind: SurfaceKind, text: &str) -> SurfaceContribution {
        SurfaceContribution {
            stable_id: id.into(),
            author_order: 0,
            scenes: (!matches!(kind, SurfaceKind::Hidden { .. })).then(|| ResponsiveScenes {
                wide: SceneSnapshot {
                    bounds: SceneBounds {
                        min_width: 1,
                        preferred_width: 30,
                        min_height: 1,
                        max_height: 20,
                    },
                    callbacks: vec![],
                    header: vec![],
                    footer: vec![],
                    blocks: vec![SceneBlock::Paragraph(vec![SceneSpan::plain(text)])],
                },
                narrow: None,
                tiny: None,
            }),
            kind,
        }
    }

    fn frame() -> HostFrame {
        HostFrame {
            header_height: 1,
            input_height: 3,
            composer_status_height: 1,
            footer_height: 1,
            transcript_gap_height: 1,
            ..HostFrame::default()
        }
    }

    #[test]
    fn guest_replacements_stack_hide_native_regions_and_restore_on_withdrawal() {
        let broker = TuiBrokerService::new();
        let before = broker.prepare(80, 24, 0, frame());
        let header = |text| {
            vec![contribution(
                "header",
                SurfaceKind::Replacement {
                    region: HostRegion::Header,
                },
                text,
            )]
        };
        let (a, y, z) = (
            TuiOwner::guest("a", "1"),
            TuiOwner::guest("y", "1"),
            TuiOwner::guest("z", "1"),
        );
        broker
            .sync_owner(
                a.clone(),
                vec![contribution(
                    "header",
                    SurfaceKind::Hidden {
                        region: HostRegion::Header,
                    },
                    "",
                )],
            )
            .unwrap();
        let hidden = broker.prepare(80, 24, 0, frame());
        assert_eq!(hidden.frame.header.height, 0);
        assert_eq!(
            hidden.frame.messages.height,
            before.frame.messages.height + 1
        );
        assert_eq!(hidden.frame.input, before.frame.input);
        assert!(!hidden.native_region_visible(HostRegion::Header));
        assert!(hidden.surfaces.is_empty());

        // Two plugins share the header, stacked in contribution order.
        broker.sync_owner(z.clone(), header("Second")).unwrap();
        broker.sync_owner(y.clone(), header("First")).unwrap();
        let stacked = broker.prepare(80, 24, 0, frame());
        assert_eq!(stacked.frame.header.height, 2);
        // Stacked plugin headers never take the transcript's last row.
        let tiny = broker.prepare(80, 6, 0, frame());
        assert!(tiny.frame.messages.height >= 1, "{:?}", tiny.frame);
        let rows = stacked
            .surfaces
            .iter()
            .map(|surface| {
                (
                    surface.content.rows[0].spans[0].text.as_str(),
                    surface.area.y,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            rows,
            [
                ("First", stacked.frame.header.y),
                ("Second", stacked.frame.header.y + 1)
            ]
        );

        for owner in [a, y, z] {
            broker.sync_owner(owner, vec![]).unwrap();
        }
        let restored = broker.prepare(80, 24, 0, frame());
        assert!(restored.native_region_visible(HostRegion::Header));
        assert_eq!(restored.frame, before.frame);
    }

    #[test]
    fn terminal_view_yields_to_host_input_and_restores_without_changing_selection() {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("browser", "1");
        let view = contribution(
            "browser",
            SurfaceKind::View {
                title: "Browser".into(),
                extent: ViewExtent::Terminal,
            },
            "Catalog",
        );
        broker.sync_owner(owner.clone(), vec![view]).unwrap();
        let generation = broker.snapshot()[0].1;
        broker.select_view(Some(generation)).unwrap();
        let full = broker.prepare(80, 24, 0, frame());
        assert_eq!(
            full.surfaces[0].area,
            SceneRect {
                width: 80,
                height: 24,
                ..SceneRect::default()
            }
        );
        assert_eq!(full.frame.input.height, 0);
        assert!(!broker.native_region_visible(HostRegion::Subagents));
        let question = broker.prepare(
            80,
            24,
            0,
            HostFrame {
                host_input: true,
                ..frame()
            },
        );
        assert!(question.selected_view.is_none());
        assert!(question.surfaces.is_empty());
        assert_eq!(question.frame.input.height, 3);
        assert_eq!(
            broker.prepare(80, 24, 0, frame()).selected_view,
            Some(ViewExtent::Terminal)
        );
        broker.withdraw_surface(&owner, generation).unwrap();
        assert!(broker.prepare(80, 24, 0, frame()).selected_view.is_none());
    }
}
