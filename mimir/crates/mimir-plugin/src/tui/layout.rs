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
        let (source_revision, selected_view, snapshot, markdown) = {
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
            (
                state.revision,
                selected_view,
                visible,
                state.markdown_renderer,
            )
        };
        let extent = snapshot
            .iter()
            .find(|stored| Some(stored.generation) == selected_view)
            .and_then(|stored| match stored.contribution.kind {
                SurfaceKind::View { extent, .. } => Some(extent),
                _ => None,
            });
        let terminal = extent == Some(ViewExtent::Terminal);
        let composer = extent == Some(ViewExtent::Composer);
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
            if composer
                && matches!(
                    kind,
                    SurfaceKind::Replacement {
                        region: HostRegion::ComposerStatus | HostRegion::Footer
                    }
                )
            {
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
            .map(|s| {
                s.scene
                    .bounds
                    .preferred_width
                    .saturating_add(s.kind.horizontal_chrome())
            })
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
                    .saturating_add(surface.kind.horizontal_chrome())
                    .min(width),
                Placement::View if terminal => width,
                _ => host_view.width,
            };
            let columns = surface
                .kind
                .row_area(
                    &surface.scene,
                    SceneRect {
                        width: outer_width,
                        height,
                        ..SceneRect::default()
                    },
                )
                .width;
            let content = scene_height(&surface.scene, columns, markdown)
                .max(surface.scene.bounds.min_height)
                .min(surface.scene.bounds.max_height);
            surface.desired = content.saturating_add(surface.kind.vertical_chrome(content));
            surface.allocated = surface.desired;
        }

        let region_height = |region, native| {
            if terminal
                || composer && matches!(region, HostRegion::ComposerStatus | HostRegion::Footer)
            {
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
        let input_height = if terminal || composer {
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
        let menu_height = if terminal || composer {
            0
        } else {
            host.inline_menu_height.min(remaining)
        };
        remaining -= menu_height;
        // A temporary composer grows with its scene up to half the available
        // rows (rounded up), leaving the rest for transcript, docks, and gap.
        let composer_height = if composer {
            selected
                .iter()
                .find(|s| matches!(s.placement, Placement::View))
                .map_or(0, |s| s.desired.min(remaining.div_ceil(2)))
        } else {
            0
        };
        remaining -= composer_height;
        let gap = if terminal {
            0
        } else {
            host.transcript_gap_height
                .min(remaining.saturating_sub(host.min_transcript_height))
        };
        remaining -= gap;
        let host_slots = allocate_docked(&mut selected, remaining, host.min_transcript_height);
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
        let composer_area = rect(y, composer_height);
        y += composer_height;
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
                    } else if composer {
                        composer_area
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
                        .saturating_add(surface.kind.horizontal_chrome())
                        .min(width);
                    SceneRect {
                        x: width.saturating_sub(w) / 2,
                        y: top + bottom.saturating_sub(top + h) / 2,
                        width: w,
                        height: h,
                    }
                }
            };
            // Even without drawable cells, a selected view owns input and Escape.
            if (area.width == 0 || area.height == 0)
                && !matches!(surface.placement, Placement::View)
            {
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

/// Sizes the surfaces docked above or below the transcript, from the `rows`
/// the transcript and its docked surfaces share.
///
/// Host surfaces come first and leave the transcript `min_transcript` rows.
/// Plugin surfaces yield to the transcript: together they never take it below
/// half of `rows`, except that each keeps its first row while any remain, so a
/// one-line summary stays visible on a small terminal.
fn allocate_docked(selected: &mut [Selected], rows: u16, min_transcript: u16) -> HostSlotHeights {
    let docked = |surface: &Selected| {
        matches!(
            surface.placement,
            Placement::AboveTranscript | Placement::BelowTranscript | Placement::AboveComposer
        )
    };
    let guest = |surface: &Selected| matches!(surface.owner, TuiOwner::Guest { .. });
    let budget = rows.saturating_sub(min_transcript);
    let mut guests = u16::try_from(
        selected
            .iter()
            .filter(|surface| docked(surface) && guest(surface))
            .count(),
    )
    .unwrap_or(u16::MAX);
    let mut host_budget = budget.saturating_sub(guests);
    let mut used = 0u16;
    for surface in selected.iter_mut().filter(|s| docked(s) && !guest(s)) {
        surface.allocated = surface.desired.min(host_budget);
        host_budget -= surface.allocated;
        used += surface.allocated;
    }
    let left = budget - used;
    let mut allowance = (rows / 2).saturating_sub(used).max(guests).min(left);
    for surface in selected.iter_mut().filter(|s| docked(s) && guest(s)) {
        guests -= 1;
        surface.allocated = surface
            .desired
            .min(allowance.saturating_sub(guests.min(allowance)));
        allowance -= surface.allocated;
    }
    let mut slots = HostSlotHeights::default();
    for surface in selected.iter() {
        match surface.placement {
            Placement::AboveTranscript => slots.above_transcript += surface.allocated,
            Placement::BelowTranscript => slots.below_transcript += surface.allocated,
            Placement::AboveComposer => slots.above_composer += surface.allocated,
            _ => {}
        }
    }
    slots
}

fn scene_height(
    scene: &SceneSnapshot,
    columns: u16,
    markdown: Option<super::MarkdownRenderer>,
) -> u16 {
    let height = scene
        .all_blocks()
        .map(|block| match block {
            SceneBlock::Markdown(source) => {
                super::controls::markdown_height(source, columns, markdown)
            }
            SceneBlock::Paragraph(spans) => {
                super::controls::layout_paragraph(spans, columns, |_, _, _| {})
            }
            SceneBlock::Table(table) => table.rows.len(),
            SceneBlock::Spacer(height) => usize::from(*height),
            SceneBlock::Line(_)
            | SceneBlock::Tabs { .. }
            | SceneBlock::TextField { .. }
            | SceneBlock::Progress { .. }
            | SceneBlock::Divider => 1,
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
    fn composer_view_grows_with_content_and_reserves_transcript_space() {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("temporary", "1");
        let make_view = |text: &str| {
            contribution(
                "temporary",
                SurfaceKind::View {
                    title: "Temporary".into(),
                    extent: ViewExtent::Composer,
                },
                text,
            )
        };
        let host = HostFrame {
            inline_menu_height: 5,
            ..frame()
        };
        broker
            .sync_owner(owner.clone(), vec![make_view("Loading…")])
            .unwrap();
        broker.select_view(Some(broker.snapshot()[0].1)).unwrap();
        let loading = broker.prepare(80, 24, 0, host);
        assert_eq!(loading.selected_view, Some(ViewExtent::Composer));
        assert_eq!(loading.surfaces[0].area.height, 4);
        assert_eq!(loading.surfaces[0].area.y, 20);
        assert_eq!(loading.frame.messages.height, 18);
        for region in [HostRegion::ComposerStatus, HostRegion::Footer] {
            assert!(!loading.native_region_visible(region));
        }
        assert_eq!(loading.frame.input.height, 0);
        assert_eq!(loading.frame.inline_menu.height, 0);
        assert_eq!(loading.frame.footer.height, 0);
        assert_eq!(loading.frame.composer_status.height, 0);

        broker
            .sync_owner(owner.clone(), vec![make_view("One\nTwo\nThree\nFour")])
            .unwrap();
        let answer = broker.prepare(80, 24, 0, host);
        assert_eq!(answer.surfaces[0].area.height, 7);
        assert_eq!(answer.frame.messages.height, 15);
        broker
            .sync_owner(owner.clone(), vec![make_view(&"Answer\n".repeat(40))])
            .unwrap();
        let long = broker.prepare(80, 24, 0, host);
        assert_eq!(long.surfaces[0].area.height, 12);
        assert_eq!(long.frame.messages.height, 10);
        assert_eq!(long.surfaces[0].area.y + long.surfaces[0].area.height, 24);

        let question = broker.prepare(
            80,
            24,
            0,
            HostFrame {
                host_input: true,
                ..host
            },
        );
        assert_eq!(question.selected_view, None);
        assert_eq!(question.frame.input.height, 3);
        assert!(question.surfaces.is_empty());
        assert_eq!(
            broker.prepare(80, 24, 0, host).selected_view,
            Some(ViewExtent::Composer)
        );
        broker.retire_owner(&owner).unwrap();
        let restored = broker.prepare(80, 24, 0, host);
        assert_eq!(restored.selected_view, None);
        assert_eq!(restored.frame.input.height, 3);
        assert!(restored.native_region_visible(HostRegion::Footer));
    }

    #[test]
    fn composer_view_is_bounded_at_tiny_sizes_and_wraps_at_actual_width() {
        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("temporary", "1");
        broker
            .sync_owner(
                owner,
                vec![contribution(
                    "temporary",
                    SurfaceKind::View {
                        title: "Temporary".into(),
                        extent: ViewExtent::Composer,
                    },
                    "A long answer that wraps across several terminal lines",
                )],
            )
            .unwrap();
        broker.select_view(Some(broker.snapshot()[0].1)).unwrap();
        for width in [0, 1, 8, 20, 80] {
            for height in 0..30 {
                let prepared = broker.prepare(width, height, 0, frame());
                assert_eq!(prepared.frame.input.height, 0);
                assert!(prepared.frame.messages.y + prepared.frame.messages.height <= height);
                for surface in &prepared.surfaces {
                    assert!(surface.area.y + surface.area.height <= height);
                    assert!(surface.area.x + surface.area.width <= width);
                    assert!(surface.area.height <= height.saturating_sub(1).div_ceil(2));
                }
            }
        }
        assert!(
            broker.prepare(20, 24, 0, frame()).surfaces[0].area.height
                > broker.prepare(80, 24, 0, frame()).surfaces[0].area.height
        );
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

    #[test]
    fn short_panels_spend_no_rows_on_padding() {
        let panel = SurfaceKind::Panel {
            role: PanelRole::Activity,
            fill_height: false,
        };
        let content_height = |height| {
            panel
                .content_area(SceneRect {
                    width: 40,
                    height,
                    ..SceneRect::default()
                })
                .height
        };
        assert_eq!(content_height(4), 4, "a squeezed panel keeps every row");
        assert_eq!(content_height(5), 3);
        assert_eq!(panel.vertical_chrome(2), 0);
        assert_eq!(panel.vertical_chrome(3), 2);

        let broker = TuiBrokerService::new();
        let owner = TuiOwner::guest("board", "1");
        broker
            .sync_owner(
                owner.clone(),
                vec![contribution("board", panel, "one line")],
            )
            .unwrap();
        let scene = broker.prepare(80, 24, 0, frame());
        let surface = scene
            .surfaces
            .iter()
            .find(|surface| surface.owner == owner)
            .expect("the panel is docked");
        assert_eq!(
            (surface.area.height, surface.content_area().height),
            (1, 1),
            "a one-line panel takes one row"
        );
    }

    #[test]
    fn docked_plugin_surfaces_yield_to_the_transcript_but_keep_their_first_row() {
        let lines = |count: usize| {
            (0..count)
                .map(|row| format!("line {row}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let slot = |id, text: &str| {
            contribution(
                id,
                SurfaceKind::HostSlot {
                    slot: HostSlot::AboveComposer,
                },
                text,
            )
        };
        let broker = TuiBrokerService::new();
        // A host checklist that alone would fill every spare row.
        broker
            .sync_owner(
                TuiOwner::native("status"),
                vec![slot("work-status", &lines(20))],
            )
            .unwrap();
        let activity = TuiOwner::guest("activity", "1");
        broker
            .sync_owner(activity.clone(), vec![slot("summary", &lines(20))])
            .unwrap();
        let height = |scene: &PreparedScene, owner: &TuiOwner| {
            scene
                .surfaces
                .iter()
                .find(|surface| &surface.owner == owner)
                .map_or(0, |surface| surface.area.height)
        };

        for (width, rows) in [(40, 12), (80, 24), (160, 48)] {
            let scene = broker.prepare(width, rows, 0, frame());
            let shared = scene.frame.messages.height + scene.host_slots.above_composer;
            assert!(
                height(&scene, &activity) >= 1,
                "{width}x{rows}: the plugin keeps its first row"
            );
            assert!(
                scene.frame.messages.height >= 1,
                "{width}x{rows}: the transcript keeps its minimum"
            );
            assert!(
                height(&scene, &activity) <= (shared / 2).max(1),
                "{width}x{rows}: the plugin never takes the transcript's half"
            );
        }

        // Without host surfaces competing, the plugin still leaves half the rows.
        broker
            .sync_owner(TuiOwner::native("status"), Vec::new())
            .unwrap();
        let scene = broker.prepare(80, 24, 0, frame());
        assert!(scene.frame.messages.height >= height(&scene, &activity));
        broker
            .sync_owner(activity.clone(), vec![slot("summary", &lines(3))])
            .unwrap();
        let scene = broker.prepare(80, 24, 0, frame());
        assert_eq!(height(&scene, &activity), 3, "a short slot is not shrunk");
    }
}
