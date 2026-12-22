use super::*;
use mimir_plugin::{HostFrame, TuiBrokerService, ViewExtent};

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
