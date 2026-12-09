use super::*;
use crate::state::{ToolCall, ToolStatus, Turn, TurnPart, TurnRole};
use mimir_tools::{Tool, shell::ShellTool};
use ratatui::{buffer::Buffer, layout::Rect};
use serde_json::json;

fn record(app: &mut App, input: &serde_json::Value, result: &mimir_tools::ToolResult) {
    let mut tool = ToolCall::running("live", "shell", input, ShellTool.presentation(input));
    tool.status = if result.is_error {
        ToolStatus::Error
    } else {
        ToolStatus::Done
    };
    tool.shell_execution.clone_from(&result.shell_execution);
    tool.set_complete_output(result.content.clone());
    if let Some(turn) = app
        .state
        .transcript
        .turns
        .last_mut()
        .filter(|turn| turn.role == TurnRole::Assistant)
    {
        turn.parts.push(TurnPart::Tool(tool));
    } else {
        app.state.transcript.turns.push(Turn {
            role: TurnRole::Assistant,
            parts: vec![TurnPart::Tool(tool)],
        });
    }
}

fn capture(app: &mut App, stage: &str, running: bool) {
    for width in [40, 80, 120] {
        let area = Rect::new(0, 0, width, 36);
        let mut buffer = Buffer::empty(area);
        crate::ui::render_app_for_test(app, area, &mut buffer);
        let rows: Vec<_> = (0..area.height)
            .map(|y| {
                (0..width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect();
        let input = rows
            .iter()
            .position(|row| row.contains("draft stays here"))
            .expect("draft visible");
        let footer = rows.iter().position(|row| row.contains("2 background"));
        if running {
            assert!(
                footer.is_some_and(|row| row < input),
                "summary must stay above input at {width}: {rows:#?}"
            );
        } else {
            assert!(
                footer.is_none(),
                "completed terminals must leave the footer"
            );
        }
        if let Some(root) = std::env::var_os("MIMIR_RETAINED_UI_EVIDENCE") {
            let root = std::path::PathBuf::from(root);
            std::fs::create_dir_all(&root).unwrap();
            let cells: Vec<_> = buffer.content.iter().map(|cell| json!({
                "text": cell.symbol(), "fg": format!("{:?}", cell.fg), "bg": format!("{:?}", cell.bg),
                "bold": cell.modifier.contains(ratatui::style::Modifier::BOLD),
            })).collect();
            std::fs::write(
                root.join(format!("{stage}-{width}.json")),
                serde_json::to_vec(
                    &json!({"stage": stage, "width": width, "height": area.height, "cells": cells}),
                )
                .unwrap(),
            )
            .unwrap();
            std::fs::write(root.join(format!("{stage}-{width}.txt")), rows.join("\n")).unwrap();
        }
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one real-process session walks the empty, inspected, and idle-completion states in order"
)]
async fn real_processes_inline_ps_empty_inspects_and_idle_completion() {
    let mut app = App::new();
    let dir = tempfile::tempdir().unwrap();
    let runtime = app.controller().tool_runtime_for_test();
    let ctx = mimir_tools::ToolContext {
        working_dir: dir.path().into(),
        session_id: app.session_id().into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        tool_call_id: None,
        invocation_id: None,
        invocation_deadline: None,
        session_mode: mimir_types::SessionMode::Build,
        tool_runtime: runtime.clone(),
        extensions: mimir_tools::Extensions::default(),
    };
    app.state.insert_str("draft stays here");
    app.execute_tui_command(crate::commands::TuiCommand::Ps, None)
        .await;
    assert_eq!(
        app.state.transcript.turns.last().unwrap().text_content(),
        "No running terminals."
    );
    let mut ids = Vec::new();
    for command in [
        "printf 'alpha started\\n'; while [ ! -e progress ]; do sleep 0.02; done; printf 'alpha progress\\n'; while [ ! -e finish ]; do sleep 0.02; done; printf 'alpha complete\\n'",
        "printf 'beta started\\n'; while [ ! -e finish ]; do sleep 0.02; done; printf 'beta complete\\n'",
    ] {
        let input = json!({"command":command, "yield_time_ms":250, "timeout_seconds":60});
        let result = ShellTool.execute(input.clone(), &ctx).await;
        assert!(!result.is_error, "{}", result.content);
        let metadata = result.shell_execution.as_ref().unwrap();
        assert_eq!(metadata.status, Some(RetainedTerminalStatus::Running));
        ids.push(metadata.session_id.unwrap());
        record(&mut app, &input, &result);
    }
    app.refresh_retained_terminals(true);
    assert_eq!(app.running_terminal_count(), 2);
    capture(&mut app, "running", true);
    app.state.begin_stream();
    capture(&mut app, "streaming", true);
    app.state.view.is_streaming = false;
    // Footer replacement does not hide the terminal summary above the composer.
    let owner = mimir_plugin::TuiOwner::guest("footer-probe", "test");
    app.tui_broker()
        .sync_owner(
            owner.clone(),
            vec![mimir_plugin::SurfaceContribution {
                stable_id: "custom-footer".into(),
                author_order: 0,
                kind: mimir_plugin::SurfaceKind::Replacement {
                    region: mimir_plugin::HostRegion::Footer,
                },
                scenes: Some(mimir_plugin::ResponsiveScenes {
                    wide: mimir_plugin::SceneSnapshot {
                        header: vec![mimir_plugin::SceneBlock::Line(mimir_plugin::SceneLine {
                            spans: vec![mimir_plugin::SceneSpan::plain("Plugin footer")],
                            callback: None,
                        })],
                        footer: vec![],
                        blocks: vec![],
                        callbacks: vec![],
                        bounds: mimir_plugin::SceneBounds {
                            min_width: 1,
                            preferred_width: 40,
                            min_height: 1,
                            max_height: 1,
                        },
                    },
                    narrow: None,
                    tiny: None,
                }),
            }],
        )
        .unwrap();
    let area = Rect::new(0, 0, 80, 36);
    let mut buffer = Buffer::empty(area);
    crate::ui::render_app_for_test(&mut app, area, &mut buffer);
    let text: String = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect();
    assert!(text.contains("Plugin footer"));
    assert!(text.contains("2 background terminals running · /ps to view"));
    app.tui_broker().sync_owner(owner, vec![]).unwrap();
    std::fs::write(dir.path().join("progress"), "").unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if runtime
                .retained_terminal_snapshots(32)
                .iter()
                .any(|t| t.session_id == ids[0] && t.has_unread_output)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    let before = app.state.transcript.turns.len();
    for _ in 0..2 {
        app.execute_tui_command(crate::commands::TuiCommand::Ps, None)
            .await;
        assert!(
            app.state
                .transcript
                .turns
                .last()
                .unwrap()
                .text_content()
                .contains("alpha progress")
        );
        assert!(
            app.state
                .transcript
                .turns
                .last()
                .unwrap()
                .text_content()
                .contains("running · main agent"),
            "/ps names each terminal's owner"
        );
        assert!(
            runtime
                .retained_terminal_snapshots(32)
                .iter()
                .any(|t| t.session_id == ids[0] && t.has_unread_output)
        );
        assert_eq!(app.state.prompt.text(), "draft stays here");
        assert!(matches!(
            app.state.view.overlay,
            crate::state::Overlay::None
        ));
    }
    assert_eq!(
        app.state.transcript.turns.len(),
        before + 2,
        "each explicit /ps appends a fresh snapshot"
    );
    capture(&mut app, "inline-ps", true);
    let inspect = json!({"action":"inspect", "session_id":ids[0], "yield_time_ms":5000});
    let output = ShellTool.execute(inspect.clone(), &ctx).await;
    assert!(!output.is_error);
    assert!(
        output.content.contains("alpha progress"),
        "/ps must not consume the model's unread output"
    );
    record(&mut app, &inspect, &output);
    for _ in 0..2 {
        let empty = ShellTool.execute(inspect.clone(), &ctx).await;
        assert!(!empty.is_error);
        assert_eq!(
            empty.shell_execution.as_ref().unwrap().output_empty,
            Some(true)
        );
        record(&mut app, &inspect, &empty);
    }
    capture(&mut app, "empty-polls", true);
    std::fs::write(dir.path().join("finish"), "").unwrap();
    // Refresh the real event-loop projection, not shell inspect. Agent is idle.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            app.refresh_retained_terminals(false);
            if app.running_terminal_count() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    for id in ids {
        let input = json!({"action":"inspect", "session_id":id, "yield_time_ms":5000});
        let result = ShellTool.execute(input.clone(), &ctx).await;
        assert!(!result.is_error);
        assert_eq!(
            result.shell_execution.as_ref().unwrap().status,
            Some(RetainedTerminalStatus::Completed)
        );
        assert!(result.content.contains("complete"));
        record(&mut app, &input, &result);
    }
    capture(&mut app, "completed", false);
    assert_eq!(app.state.prompt.text(), "draft stays here");
}
