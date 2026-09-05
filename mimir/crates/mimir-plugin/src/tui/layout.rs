use super::{
    ContributionGeneration, HostFrame, HostSlot, HostSlotHeights, LayoutClass, PanelRole,
    PreparedScene, PreparedSurface, ResponsiveScenes, SceneBlock, SceneRect, SceneSnapshot,
    SceneSpan, SurfaceContribution, SurfaceKind, TuiBrokerService, TuiOwner, UnicodeWidthStr,
};

impl TuiBrokerService {
    #[expect(
        clippy::must_use_candidate,
        reason = "preparation also updates the layout cache used by input routing"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "layout allocation processes shared remaining rectangles in host, view, panel, and overlay order"
    )]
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
                SurfaceKind::Panel { .. }
                | SurfaceKind::HostSlot {
                    slot: HostSlot::AboveComposer,
                } => Placement::AboveComposer,
                SurfaceKind::HostSlot {
                    slot: HostSlot::AboveTranscript,
                } => Placement::AboveTranscript,
                SurfaceKind::HostSlot {
                    slot: HostSlot::BelowTranscript,
                } => Placement::BelowTranscript,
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
            .count();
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
                surface.allocated_height =
                    u16::try_from(usize::from(remaining) / fill_count).unwrap_or(remaining);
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
            state.input.prepared.clone_from(&surfaces);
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
}

pub(super) fn measure_scene(scene: &SceneSnapshot) -> (u16, u16) {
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

pub(super) fn spans_width(spans: &[SceneSpan]) -> usize {
    spans
        .iter()
        .map(|span| UnicodeWidthStr::width(span.text.as_str()))
        .sum()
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
