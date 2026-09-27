use super::*;
use mimir_plugin::{HostFrame, InputKey, InputModifiers, TuiBrokerService, TuiInput, ViewExtent};
use std::sync::{Arc, Mutex};

const SOURCE: &str = "# Heading\n\n**Bold** and *italic* with `inline code`.\n\n- First list item with enough text to wrap across a narrow terminal\n- Second item\n\n> A quotation\n\n```rust\nlet answer = 42;\n```\n\n| Name | Value |\n| --- | --- |\n| answer | 42 |";

fn surface(kind: SurfaceKind, blocks: Vec<SceneBlock>) -> SurfaceContribution {
    SurfaceContribution {
        stable_id: "markdown".into(),
        author_order: 0,
        kind,
        scenes: Some(ResponsiveScenes {
            wide: SceneSnapshot {
                bounds: SceneBounds {
                    min_width: 1,
                    preferred_width: 80,
                    min_height: 1,
                    max_height: 512,
                },
                callbacks: vec![],
                header: vec![],
                blocks,
                footer: vec![],
            },
            narrow: None,
            tiny: None,
        }),
    }
}

fn view() -> SurfaceKind {
    SurfaceKind::View {
        title: "Markdown".into(),
        extent: ViewExtent::Composer,
    }
}

fn text(row: &mimir_plugin::PreparedRow) -> String {
    row.spans.iter().map(|span| span.text.as_str()).collect()
}

#[test]
fn markdown_scene_uses_transcript_layout_and_exact_styles() {
    for width in [16, 40, 80, 120] {
        let expected = super::super::markdown::render_markdown(SOURCE, width);
        let actual = markdown_rows(SOURCE, width);
        assert_eq!(actual.len(), expected.len());
        for (row, expected) in actual.iter().zip(expected) {
            let expected = expected.line;
            let actual = Line::from(scene_spans(row));
            assert_eq!(actual.to_string(), expected.to_string());
            for (actual, span) in actual.spans.iter().zip(
                expected
                    .spans
                    .iter()
                    .filter(|span| !span.content.is_empty()),
            ) {
                assert_eq!(actual.style, expected.style.patch(span.style));
            }
        }
        assert!(actual.iter().flatten().any(|span| {
            span.text == "Bold" && span.style.unwrap().add_modifier.contains(Modifier::BOLD)
        }));
        assert!(actual.iter().flatten().any(|span| {
            span.text == "italic" && span.style.unwrap().add_modifier.contains(Modifier::ITALIC)
        }));
        assert!(actual.iter().flatten().any(|span| span.text.contains('•')));
        assert!(actual.iter().flatten().any(|span| {
            span.text.contains("inline") && span.style == Some(theme::inline_code_style())
        }));
    }
    assert!(markdown_rows(SOURCE, 0).is_empty());
}

#[test]
fn markdown_measurement_matches_prepared_rows_across_layouts() {
    for kind in [
        view(),
        SurfaceKind::View {
            title: "Markdown".into(),
            extent: ViewExtent::Content,
        },
        SurfaceKind::View {
            title: "Markdown".into(),
            extent: ViewExtent::Terminal,
        },
        SurfaceKind::Overlay { modal: false },
        SurfaceKind::HostSlot {
            slot: HostSlot::AboveComposer,
        },
        SurfaceKind::Panel {
            role: mimir_plugin::PanelRole::Activity,
            fill_height: false,
        },
    ] {
        for width in [40, 80, 120] {
            let broker = TuiBrokerService::new().with_markdown_renderer(markdown_rows);
            broker
                .sync_owner(
                    TuiOwner::guest("markdown", "1"),
                    vec![surface(
                        kind.clone(),
                        vec![SceneBlock::Markdown(SOURCE.into())],
                    )],
                )
                .unwrap();
            if matches!(kind, SurfaceKind::View { .. }) {
                broker.select_view(Some(broker.snapshot()[0].1)).unwrap();
            }
            let scene = broker.prepare(width, 200, 0, HostFrame::default());
            let Some(surface) = scene.surfaces.first() else {
                continue;
            };
            let expected = markdown_rows(SOURCE, surface.content_area().width);
            assert_eq!(
                surface.content.rows.len(),
                expected.len(),
                "{kind:?} at {width}"
            );
            for (row, expected) in surface.content.rows.iter().zip(expected) {
                assert_eq!(row.spans, expected, "{kind:?} at {width}");
                assert!(Line::from(scene_spans(&row.spans)).width() <= usize::from(row.area.width));
            }
        }
    }
}

#[tokio::test]
async fn composer_markdown_scrolls_with_pinned_footer_and_host_frame() {
    let broker = TuiBrokerService::new().with_markdown_renderer(markdown_rows);
    let mut contribution = surface(view(), vec![SceneBlock::Markdown(SOURCE.repeat(4))]);
    let scene = &mut contribution.scenes.as_mut().unwrap().wide;
    scene.header = vec![
        SceneBlock::Markdown("**Question**".into()),
        SceneBlock::Spacer(1),
    ];
    scene.footer = vec![
        SceneBlock::Spacer(1),
        SceneBlock::Markdown("*Esc to close*".into()),
    ];
    broker
        .sync_owner(TuiOwner::guest("markdown", "1"), vec![contribution])
        .unwrap();
    broker.select_view(Some(broker.snapshot()[0].1)).unwrap();
    let initial = broker.prepare(80, 30, 0, HostFrame::default());
    let before = &initial.surfaces[0];
    let area = Rect::new(0, 0, 80, 30);
    let mut buffer = Buffer::empty(area);
    render_surface(before, area, &mut buffer);
    let content = before.content_area();
    assert_eq!(content.x, 2);
    assert_eq!(content.y, before.area.y + 2);
    assert_eq!(content.width, 76);
    for x in 0..80 {
        assert_eq!(buffer[(x, before.area.y)].symbol(), "─");
        assert_eq!(buffer[(x, before.area.y + 1)].symbol(), " ");
        assert_eq!(buffer[(x, 29)].symbol(), " ");
    }
    assert_eq!(buffer[(2, content.y)].symbol(), "Q");
    assert!(buffer[(2, content.y)].modifier.contains(Modifier::BOLD));
    assert_eq!(text(before.content.rows.last().unwrap()), "Esc to close");
    let first_body = text(&before.content.rows[2]);
    broker
        .route_input(TuiInput::Key {
            key: InputKey::PageDown,
            modifiers: InputModifiers::default(),
        })
        .await
        .unwrap();
    let next = broker.prepare(80, 30, 0, HostFrame::default());
    let after = &next.surfaces[0];
    assert_ne!(text(&after.content.rows[2]), first_body);
    assert_eq!(text(&after.content.rows[0]), "Question");
    assert_eq!(text(after.content.rows.last().unwrap()), "Esc to close");
    for width in [0, 1, 7, 8, 20, 80] {
        for height in 0..12 {
            let scene = broker.prepare(width, height, 0, HostFrame::default());
            for surface in scene.surfaces {
                let content = surface.content_area();
                assert!(content.x + content.width <= width);
                assert!(content.y + content.height <= height);
                let mut buffer = Buffer::empty(Rect::new(0, 0, width, height));
                render_surface(&surface, buffer.area, &mut buffer);
            }
        }
    }
}

#[test]
fn tiny_composer_keeps_answer_rows_with_spaced_footer() {
    let broker = TuiBrokerService::new().with_markdown_renderer(markdown_rows);
    let mut contribution = surface(view(), vec![SceneBlock::Markdown(SOURCE.repeat(4))]);
    contribution.scenes.as_mut().unwrap().wide.footer = vec![
        SceneBlock::Spacer(1),
        SceneBlock::Markdown("Esc to close".into()),
    ];
    broker
        .sync_owner(TuiOwner::guest("markdown", "1"), vec![contribution])
        .unwrap();
    broker.select_view(Some(broker.snapshot()[0].1)).unwrap();
    let scene = broker.prepare(80, 10, 0, HostFrame::default());
    let panel = &scene.surfaces[0];
    assert!(
        panel
            .content
            .rows
            .iter()
            .any(|row| text(row).contains("Heading")),
        "chrome must not hide the answer"
    );
    assert_eq!(text(panel.content.rows.last().unwrap()), "Esc to close");
}

#[tokio::test]
async fn saved_markdown_projection_roundtrips_native_styles() {
    let saved = Arc::new(Mutex::new(Vec::new()));
    let output = Arc::clone(&saved);
    let broker = TuiBrokerService::with_snapshot_saver(move |snapshot, _| {
        let output = Arc::clone(&output);
        async move {
            output.lock().unwrap().push(snapshot);
            Ok(())
        }
    })
    .with_markdown_renderer(markdown_rows);
    let owner = TuiOwner::guest("markdown", "1");
    broker
        .sync_owner(
            owner.clone(),
            vec![surface(
                SurfaceKind::Inline {
                    title: "Markdown".into(),
                    fallback: "Markdown answer".into(),
                    saveable: true,
                },
                vec![SceneBlock::Markdown("**Bold** *italic* `code`".into())],
            )],
        )
        .unwrap();
    let prepared = broker.prepare(80, 24, 0, HostFrame::default());
    let surface = &prepared.surfaces[0];
    assert!(
        broker
            .save_snapshot(&owner, surface.generation)
            .await
            .unwrap()
    );
    let saved = &saved.lock().unwrap()[0];
    let json = serde_json::to_string(saved).unwrap();
    let restored: mimir_memory::PluginDisplaySnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(&restored, saved);
    for (saved, live) in restored.lines[0]
        .spans
        .iter()
        .zip(&surface.content.rows[0].spans)
    {
        assert_eq!(saved.text, live.text);
        assert_eq!(saved.style, live.style);
    }
    assert!(
        restored.lines[0].spans.iter().any(|span| span
            .style
            .unwrap()
            .add_modifier
            .contains(Modifier::ITALIC))
    );
}

#[test]
fn indeterminate_progress_is_visible_and_uses_host_animation_admission() {
    let broker = TuiBrokerService::new();
    let owner = TuiOwner::guest("progress", "1");
    broker
        .sync_owner(
            owner.clone(),
            vec![surface(
                view(),
                vec![SceneBlock::Progress {
                    label: vec![SceneSpan::plain("Thinking…")],
                    current: 0,
                    total: None,
                }],
            )],
        )
        .unwrap();
    broker.select_view(Some(broker.snapshot()[0].1)).unwrap();
    let scene = broker.prepare(80, 24, 0, HostFrame::default());
    assert!(broker.has_visible_progress());
    let row = &scene.surfaces[0].content.rows[0];
    assert!(text(row).starts_with("⠋ Thinking"));
    let rendered = scene_row(row).to_string();
    assert!(rendered.ends_with(" Thinking…"));
    assert!(!rendered.contains('0'));
    broker.prepare(0, 0, 0, HostFrame::default());
    assert!(!broker.has_visible_progress());
    broker.retire_owner(&owner).unwrap();
    assert!(!broker.has_visible_progress());
}
