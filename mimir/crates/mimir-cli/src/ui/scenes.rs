use mimir_plugin::{
    Emphasis, HostSlot, PreparedScene, ResponsiveScenes, SceneBlock, SceneBounds, SceneLine,
    SceneRect, SceneSnapshot, SceneSpan, SurfaceContribution, SurfaceKind, Tone, TuiDiagnostic,
    TuiOwner,
};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph, Widget},
};

use crate::app::App;

use super::{status_band, subagents, theme};

const NATIVE_STATUS_OWNER: &str = "mimir.status";
const NATIVE_SUBAGENTS_OWNER: &str = "mimir.subagents";

const NATIVE_OVERLAY_OWNER: &str = "mimir.overlays";

pub(crate) fn prepare(app: &App, area: Rect, host: mimir_plugin::HostFrame) -> PreparedScene {
    let broker = app.tui_broker();
    let inline_menu_open = app.state.mentions.is_active()
        || matches!(
            app.state.view.overlay,
            crate::state::Overlay::CommandMenu(_)
        );
    let agents = (!inline_menu_open)
        .then(|| subagents::prepare(app, area))
        .flatten();

    let status = if inline_menu_open || app.goal_view().is_some() || app.state.plan.is_view_open() {
        None
    } else {
        let full_height = status_band::status_band_height(&app.state.status);
        let height = if agents.is_some() && full_height > 0 {
            1
        } else {
            full_height
        };
        (height > 0).then(|| {
            let width = area.width.min(mimir_plugin::MAX_SCENE_WIDTH);
            let metrics = app.state.active_task_metrics();
            let lines = status_band::scene_lines(
                &app.state.status,
                metrics.as_ref(),
                width,
                height,
                agents.is_some(),
            );
            contribution("work-status", 0, scene_from_lines(lines, width, height))
        })
    };
    sync_native(
        app,
        TuiOwner::native(NATIVE_STATUS_OWNER),
        status.into_iter().collect(),
    );

    let agents = agents.map(|agents| {
        let width = area.width.min(mimir_plugin::MAX_SCENE_WIDTH);
        let height = agents.height();
        contribution(
            "active-subagents",
            1,
            scene_from_lines(agents.scene_lines(width), width, height),
        )
    });
    sync_native(
        app,
        TuiOwner::native(NATIVE_SUBAGENTS_OWNER),
        agents.into_iter().collect(),
    );

    sync_overlay(app, area);

    broker.prepare(area.width, area.height, theme::theme_revision(), host)
}

pub(crate) fn sync_overlay(app: &App, area: Rect) {
    sync_native(
        app,
        TuiOwner::native(NATIVE_OVERLAY_OWNER),
        overlay_contribution(app, area).into_iter().collect(),
    );
}

fn sync_native(app: &App, owner: TuiOwner, contributions: Vec<SurfaceContribution>) {
    if let Err(error) = app.tui_broker().sync_owner(owner.clone(), contributions) {
        app.tui_broker().note_diagnostic(TuiDiagnostic {
            owner,
            stable_id: "native-scene".to_string(),
            message: error.to_string(),
        });
    }
}

fn contribution(stable_id: &str, author_order: i32, scene: SceneSnapshot) -> SurfaceContribution {
    SurfaceContribution {
        stable_id: stable_id.to_string(),
        author_order,
        kind: SurfaceKind::HostSlot {
            slot: HostSlot::AboveComposer,
        },
        scenes: ResponsiveScenes {
            wide: scene,
            narrow: None,
            tiny: None,
        },
    }
}

fn overlay_contribution(app: &App, area: Rect) -> Option<SurfaceContribution> {
    if matches!(
        app.state.view.overlay,
        crate::state::Overlay::None | crate::state::Overlay::CommandMenu(_)
    ) {
        return None;
    }
    let scene = SceneSnapshot {
        bounds: SceneBounds {
            min_width: 1,
            preferred_width: area.width.clamp(1, mimir_plugin::MAX_SCENE_WIDTH),
            min_height: area.height.clamp(1, mimir_plugin::MAX_SCENE_HEIGHT),
            max_height: area.height.clamp(1, mimir_plugin::MAX_SCENE_HEIGHT),
        },
        callbacks: Vec::new(),
        blocks: Vec::new(),
    };
    Some(SurfaceContribution {
        stable_id: "active-overlay".to_string(),
        author_order: 0,
        kind: SurfaceKind::Overlay { modal: true },
        scenes: ResponsiveScenes {
            wide: scene,
            narrow: None,
            tiny: None,
        },
    })
}

fn scene_from_lines(lines: Vec<Line<'static>>, width: u16, height: u16) -> SceneSnapshot {
    SceneSnapshot {
        bounds: SceneBounds {
            min_width: 1,
            preferred_width: width.max(1),
            min_height: 1,
            max_height: height.max(1),
        },
        callbacks: Vec::new(),
        blocks: lines
            .into_iter()
            .map(|line| SceneBlock::Line(semantic_line(line)))
            .collect(),
    }
}

fn semantic_line(line: Line<'static>) -> SceneLine {
    SceneLine {
        spans: line
            .spans
            .into_iter()
            .map(|span| SceneSpan {
                text: span.content.into_owned(),
                tone: style_tone(span.style),
                emphasis: if span.style.add_modifier.contains(Modifier::BOLD) {
                    Emphasis::Bold
                } else if span.style.add_modifier.contains(Modifier::DIM) {
                    Emphasis::Dim
                } else {
                    Emphasis::Plain
                },
            })
            .collect(),
        callback: None,
    }
}

fn style_tone(style: Style) -> Tone {
    match style.fg {
        Some(color) if color == theme::accent_color() => Tone::Accent,
        Some(color) if color == theme::muted_color() || color == theme::subtle_color() => {
            Tone::Muted
        }
        Some(color) if color == theme::success_color() => Tone::Success,
        Some(color) if color == theme::warning_color() => Tone::Warning,
        _ => Tone::Normal,
    }
}

pub(super) fn render(app: &App, scene: &PreparedScene, origin: Rect, buffer: &mut Buffer) {
    for surface in scene
        .surfaces
        .iter()
        .filter(|surface| !matches!(surface.kind, SurfaceKind::Overlay { .. }))
    {
        render_surface(surface, origin, buffer);
    }
    let overlays = scene
        .surfaces
        .iter()
        .filter(|surface| matches!(surface.kind, SurfaceKind::Overlay { .. }))
        .collect::<Vec<_>>();
    if overlays
        .iter()
        .any(|surface| matches!(surface.kind, SurfaceKind::Overlay { modal: true }))
    {
        super::overlays::render_dialog_backdrop(origin, buffer);
    }
    for surface in overlays {
        if matches!(&surface.owner, TuiOwner::Native(owner) if owner == NATIVE_OVERLAY_OWNER) {
            super::overlays::render_dialog(&app.state.view.overlay, origin, None, true, buffer);
        } else {
            render_surface(surface, origin, buffer);
        }
    }
}

fn render_surface(surface: &mimir_plugin::PreparedSurface, origin: Rect, buffer: &mut Buffer) {
    let area = absolute_rect(surface.area, origin);
    if area.width == 0 || area.height == 0 {
        return;
    }
    Clear.render(area, buffer);
    let decorated = matches!(
        surface.kind,
        SurfaceKind::Overlay { .. } | SurfaceKind::Panel { .. }
    );
    let background = if decorated {
        theme::modal_bg()
    } else {
        theme::app_bg()
    };
    buffer.set_style(
        area,
        Style::default().fg(theme::text_color()).bg(background),
    );
    if matches!(surface.kind, SurfaceKind::Overlay { .. }) && area.width >= 8 && area.height >= 5 {
        super::overlays::render_modal_frame(area, buffer);
        if area.height >= 7 {
            super::overlays::render_dialog_header(
                "Dialog",
                Rect::new(area.x + 2, area.y + 1, area.width - 4, 1),
                buffer,
            );
        }
    } else if matches!(surface.kind, SurfaceKind::Panel { .. }) {
        Block::default()
            .borders(Borders::LEFT)
            .border_style(theme::modal_border_style())
            .render(area, buffer);
    }
    let content = absolute_rect(surface.content_area(), origin);
    let mut lines = Vec::new();
    for block in &surface.scene.blocks {
        match block {
            SceneBlock::Line(line) => lines.push(scene_line(line)),
            SceneBlock::Paragraph(spans) => lines.push(Line::from(scene_spans(spans))),
            SceneBlock::List(items) => {
                lines.extend(items.iter().map(|item| {
                    let mut spans = vec![Span::raw("• ")];
                    spans.extend(scene_spans(&item.spans));
                    Line::from(spans)
                }));
            }
            SceneBlock::KeyValue { key, value } => {
                let mut spans = scene_spans(key);
                spans.push(Span::raw(": "));
                spans.extend(scene_spans(value));
                lines.push(Line::from(spans));
            }
            SceneBlock::Progress {
                label,
                current,
                total,
            } => {
                let mut spans = scene_spans(label);
                spans.push(Span::styled(
                    format!(" {current}/{total}"),
                    Style::default().fg(theme::muted_color()),
                ));
                lines.push(Line::from(spans));
            }
            SceneBlock::Divider => lines.push(Line::from("─".repeat(usize::from(content.width)))),
            SceneBlock::Spacer(rows) => {
                lines.extend((0..*rows).map(|_| Line::default()));
            }
        }
    }
    Paragraph::new(lines)
        .style(Style::default().fg(theme::text_color()).bg(background))
        .render(content, buffer);
}

fn scene_line(line: &SceneLine) -> Line<'static> {
    Line::from(scene_spans(&line.spans))
}

fn scene_spans(spans: &[SceneSpan]) -> Vec<Span<'static>> {
    spans
        .iter()
        .map(|span| {
            let color = match span.tone {
                Tone::Normal => theme::text_color(),
                Tone::Muted => theme::muted_color(),
                Tone::Accent => theme::accent_color(),
                Tone::Success => theme::success_color(),
                Tone::Warning => theme::warning_color(),
                Tone::Error => theme::error_color(),
            };
            let modifier = match span.emphasis {
                Emphasis::Plain => Modifier::empty(),
                Emphasis::Bold => Modifier::BOLD,
                Emphasis::Dim => Modifier::DIM,
            };
            Span::styled(
                span.text.clone(),
                Style::default().fg(color).add_modifier(modifier),
            )
        })
        .collect()
}

fn absolute_rect(rect: SceneRect, origin: Rect) -> Rect {
    Rect::new(
        origin.x.saturating_add(rect.x),
        origin.y.saturating_add(rect.y),
        rect.width.min(origin.width.saturating_sub(rect.x)),
        rect.height.min(origin.height.saturating_sub(rect.y)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_plugin::{HostFrame, PanelRole, Question, QuestionChoice, TuiBrokerService};

    #[test]
    fn capability_dialog_chrome_preserves_content_at_all_sizes() {
        let broker = TuiBrokerService::new();
        let _question = broker
            .begin_question(
                TuiOwner::guest("question", "1"),
                Question {
                    prompt: "Choose a route".into(),
                    choices: vec![
                        QuestionChoice {
                            label: "Coast".into(),
                            description: "Sea views".into(),
                        },
                        QuestionChoice {
                            label: "Forest".into(),
                            description: "Shaded path".into(),
                        },
                    ],
                },
            )
            .unwrap();
        for (width, height) in [(120, 40), (80, 24), (40, 12)] {
            let area = Rect::new(0, 0, width, height);
            let scene = broker.prepare(
                width,
                height,
                0,
                HostFrame {
                    bottom_reserved: 4,
                    ..HostFrame::default()
                },
            );
            let surface = &scene.surfaces[0];
            let mut buffer = Buffer::empty(area);
            render_surface(surface, area, &mut buffer);
            let outer = surface.area;
            assert_eq!(buffer[(outer.x, outer.y)].symbol(), "┌");
            assert!(surface.content_area().y > outer.y);
            let text = buffer
                .content
                .iter()
                .map(ratatui::buffer::Cell::symbol)
                .collect::<String>();
            assert!(text.contains("Dialog ╱"));
            assert!(text.contains("Coast"));
            assert!(outer.y + outer.height <= height - 4);
        }
    }

    #[test]
    fn capability_panel_chrome_keeps_content_and_hides_tiny_inspection() {
        let broker = TuiBrokerService::new();
        let mut panel = contribution(
            "sidebar",
            0,
            scene_from_lines(vec![Line::from("Session")], 32, 1),
        );
        panel.kind = SurfaceKind::Panel {
            role: PanelRole::Inspection,
            fill_height: true,
        };
        broker
            .sync_owner(TuiOwner::guest("sidebar", "1"), vec![panel])
            .unwrap();
        for (width, height) in [(120, 40), (80, 24)] {
            let area = Rect::new(0, 0, width, height);
            let scene = broker.prepare(width, height, 0, HostFrame::default());
            let surface = &scene.surfaces[0];
            let mut buffer = Buffer::empty(area);
            render_surface(surface, area, &mut buffer);
            let content = surface.content_area();
            assert_eq!(content.x, surface.area.x + 2);
            assert_eq!(buffer[(content.x, content.y)].symbol(), "S");
            assert_eq!(buffer[(content.x, content.y)].bg, theme::modal_bg());
            if width == 120 {
                assert_eq!(surface.area.height, height);
                assert_eq!(buffer[(surface.area.x, height - 1)].symbol(), "│");
                assert_eq!(buffer[(content.x, height - 1)].bg, theme::modal_bg());
            } else {
                assert!(surface.area.height < height);
            }
        }
        assert!(
            broker
                .prepare(40, 12, 0, HostFrame::default())
                .surfaces
                .is_empty()
        );
    }
}
