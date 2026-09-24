use super::support::*;
use crate::state::{ThinkingPart, TurnPart};
use mimir_types::{ThinkingKind, ToolRowGroup};

fn task(id: &str, item: &str) -> ToolCall {
    let mut presentation = RuntimeToolPresentation::new(ToolDisplayKind::Generic, "Create task");
    presentation.group = Some(ToolRowGroup {
        key: "tasks".into(),
        label: "Started tasks".into(),
        item: item.into(),
    });
    let mut tool = ToolCall::running(id, "create_task", &json!({}), presentation.clone());
    tool.finish(&crate::state::finished_tool_for_test(
        id,
        "create_task",
        "{\"id\":\"raw\"}",
        false,
        ToolOutputProfile::default(),
        presentation,
        None,
    ));
    tool
}

fn quiet_wait() -> ToolCall {
    tool_with_input_presentation(
        "wait_for_updates",
        RuntimeToolPresentation::new(ToolDisplayKind::Generic, "Wait for updates")
            .with_preview(ToolPreviewPolicy::Compact)
            .quiet(),
        json!({}),
        Some("1 plugin wake notice"),
    )
}

fn thought(duration_ms: u64) -> TurnPart {
    TurnPart::Thinking(ThinkingPart::completed(
        "private reasoning",
        ThinkingKind::Summary,
        duration_ms,
    ))
}

#[test]
fn adjacent_row_group_members_share_one_row_and_failures_break_out() {
    let mut failed = task("c", "Eval");
    failed.status = ToolStatus::Error;
    let parts = [
        TurnPart::Tool(task("a", "Bug fix PR")),
        TurnPart::Tool(quiet_wait()),
        TurnPart::Tool(task("b", "SFT comparison")),
        TurnPart::Tool(failed),
    ];

    let rows = part_rows(&parts, 100, ToolOutputMode::Preview, false);
    assert_eq!(rows[0], "◆︎ Started tasks · Bug fix PR, SFT comparison");
    assert_eq!(rows[1], "", "{rows:#?}");
    assert_eq!(rows[2], "◆︎ Create task");
    assert!(rows[3..].iter().any(|row| row.contains("raw")), "{rows:#?}");

    // One call renders its own title; the full transcript keeps every row.
    let single = part_rows(&parts[..1], 100, ToolOutputMode::Preview, false);
    assert_eq!(single[0], "◆︎ Create task");
    let full = part_rows(&parts, 100, ToolOutputMode::Full, false);
    assert!(!full.iter().any(|row| row.contains("Started tasks")));
    assert!(full.iter().any(|row| row.contains("Wait for updates")));
}

#[test]
fn row_groups_name_what_fits_and_pulse_while_running() {
    let parts = ["Bug fix PR", "SFT comparison", "Evaluation sweep", "Docs"]
        .iter()
        .enumerate()
        .map(|(index, item)| TurnPart::Tool(task(&index.to_string(), item)))
        .collect::<Vec<_>>();
    assert_eq!(
        part_rows(&parts, 60, ToolOutputMode::Preview, false),
        ["◆︎ Started tasks · Bug fix PR, SFT comparison, 2 more"]
    );

    let running = parts
        .iter()
        .map(|part| {
            let TurnPart::Tool(tool) = part else {
                unreachable!()
            };
            let mut tool = ToolCall::running(
                &tool.id,
                "create_task",
                &json!({}),
                tool.presentation.clone(),
            );
            tool.presentation.running_title = Some("Starting task".into());
            TurnPart::Tool(tool)
        })
        .collect::<Vec<_>>();
    let (segments, _) = super::super::super::turn::render_live_parts_segments_with_cache(
        &running[..2],
        100,
        ToolOutputMode::Preview,
        false,
        super::super::super::cell::ThinkingState::Streaming,
        &mut super::super::super::turn::PartsRenderCache::default(),
    );
    assert_eq!(segments.len(), 1);
    assert_eq!(
        line_text(&segments[0].lines[0]),
        "◆︎ Started tasks · Bug fix PR, SFT comparison"
    );
    assert_eq!(segments[0].pending_headers, [0]);
}

#[test]
fn quiet_calls_show_only_with_details_or_in_the_full_transcript() {
    let parts = [
        TurnPart::Text("Waiting on the workers.".into()),
        TurnPart::Tool(quiet_wait()),
    ];
    let preview = part_rows(&parts, 80, ToolOutputMode::Preview, false);
    assert_eq!(preview, ["Waiting on the workers."]);
    for (mode, details) in [
        (ToolOutputMode::Preview, true),
        (ToolOutputMode::Full, false),
    ] {
        let rows = part_rows(&parts, 80, mode, details);
        assert!(
            rows.iter().any(|row| row == "◆︎ Wait for updates"),
            "{mode:?}: {rows:#?}"
        );
    }
}

#[test]
fn collapsed_thinking_folds_into_the_next_row_or_hides_with_quiet_calls() {
    // Thinking before a visible call becomes a right-aligned note on its row.
    let rows = part_rows(
        &[
            thought(2_000),
            thought(3_000),
            TurnPart::Tool(task("a", "Bug fix PR")),
        ],
        60,
        ToolOutputMode::Preview,
        false,
    );
    assert!(rows[0].starts_with("◆︎ Create task "), "{rows:#?}");
    assert!(!rows.iter().any(|row| row.contains("Thought")), "{rows:#?}");
    assert!(rows[0].ends_with(" ∴︎ 5s"), "{rows:#?}");
    assert_eq!(Line::from(rows[0].as_str()).width(), 60);

    // Thinking that precedes only quiet calls hides with them.
    let quiet = [thought(5_000), TurnPart::Tool(quiet_wait())];
    assert!(part_rows(&quiet, 80, ToolOutputMode::Preview, false).is_empty());
    let details = part_rows(&quiet, 80, ToolOutputMode::Preview, true);
    assert_eq!(details[0], "∴︎ Thought for 5s");
    assert!(details.iter().any(|row| row == "private reasoning"));
    assert!(details.iter().any(|row| row == "◆︎ Wait for updates"));

    // Before text it stays a compact row.
    let before_text = part_rows(
        &[thought(5_000), TurnPart::Text("Done.".into())],
        80,
        ToolOutputMode::Preview,
        false,
    );
    assert_eq!(before_text, ["∴︎ Thought for 5s", "", "Done."]);
}

#[test]
fn folded_thinking_label_is_muted() {
    let lines = super::super::super::turn::render_parts(
        &[thought(4_000), TurnPart::Tool(task("a", "Bug fix PR"))],
        60,
        ToolOutputMode::Preview,
        super::super::super::cell::ThinkingState::Complete,
    );
    assert_eq!(span_fg(&lines[0], "∴︎ 4s"), theme::muted_style().fg);
}
