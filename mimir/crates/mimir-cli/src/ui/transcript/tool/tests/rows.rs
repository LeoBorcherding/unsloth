use super::support::*;
use crate::state::TurnPart;
use mimir_types::ToolRowGroup;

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
