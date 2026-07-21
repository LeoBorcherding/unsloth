use ratatui::{buffer::Buffer, layout::Rect, style::Modifier};

use crate::{
    app::App,
    commands::CommandPalette,
    state::{
        InputMode, LARGE_PASTE_CHAR_THRESHOLD, Overlay, TextEdit, TextEditKey, TextEditModifiers,
        ToolStartedUpdate, TreeActionTarget,
    },
};
use cersei_agent::RunReferenceKind;
use cersei_tools::skills::SkillMeta;
use std::path::PathBuf;

use super::*;

fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
    (area.x..area.right())
        .map(|column| buffer[(column, row)].symbol())
        .collect::<String>()
}

fn row_is_blank(buffer: &Buffer, area: Rect, row: u16) -> bool {
    (area.x..area.right()).all(|column| buffer[(column, row)].symbol() == " ")
}

fn char_index(value: &str, needle: &str) -> Option<usize> {
    value
        .find(needle)
        .map(|byte_index| value[..byte_index].chars().count())
}

fn cell_x_for_text(buffer: &Buffer, area: Rect, row: u16, needle: &str) -> u16 {
    let index = char_index(&row_text(buffer, area, row), needle)
        .unwrap_or_else(|| panic!("expected row {row} to contain {needle:?}"));
    area.x
        .saturating_add(u16::try_from(index).expect("test row index should fit u16"))
}

fn assert_bold_key_cell(
    buffer: &Buffer,
    area: Rect,
    row: u16,
    needle: &str,
    color: ratatui::style::Color,
) {
    let x = cell_x_for_text(buffer, area, row, needle);
    assert_eq!(buffer[(x, row)].fg, color);
    assert!(buffer[(x, row)].modifier.contains(Modifier::BOLD));
}

fn prompt_background_fills(buffer: &Buffer) -> bool {
    buffer
        .content
        .iter()
        .all(|cell| cell.bg == super::super::theme::prompt_bg())
}

fn prompt_or_cursor_background_fills(buffer: &Buffer) -> bool {
    buffer.content.iter().all(|cell| {
        cell.bg == super::super::theme::prompt_bg()
            || cell.bg == super::super::theme::accent_color()
    })
}

fn row_has_cursor_background(buffer: &Buffer, area: Rect, row: u16) -> bool {
    (area.x..area.right())
        .any(|column| buffer[(column, row)].bg == super::super::theme::accent_color())
}

#[tokio::test]
async fn ordinary_prompt_uses_input_well_background_and_keeps_complete_border() {
    let app = App::new();
    let area = Rect::new(0, 0, 40, 3);
    let mut buffer = Buffer::empty(area);
    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(buffer.content.iter().all(|cell| {
        cell.bg == super::super::theme::app_bg() || cell.bg == super::super::theme::accent_color()
    }));
    assert_eq!(buffer[(0, 0)].symbol(), "┌");
    assert_eq!(buffer[(39, 0)].symbol(), "┐");
    assert_eq!(buffer[(0, 2)].symbol(), "└");
    assert_eq!(buffer[(39, 2)].symbol(), "┘");
}

#[tokio::test]
async fn prompt_textarea_cursor_uses_accent_background() {
    let mut app = App::new();
    app.state.prompt.replace_text("draft");
    let area = Rect::new(0, 0, 40, 3);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(buffer.content.iter().all(|cell| {
        cell.bg == super::super::theme::app_bg() || cell.bg == super::super::theme::accent_color()
    }));
    assert!(
        buffer
            .content
            .iter()
            .any(|cell| cell.bg == super::super::theme::accent_color())
    );
}

#[tokio::test]
async fn prompt_cursor_stays_visible_on_second_text_row() {
    let mut app = App::new();
    app.state.insert_paste("first\nsecond");
    let area = Rect::new(0, 0, 40, 4);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_text(&buffer, area, 2).contains("second"));
    assert!(row_has_cursor_background(&buffer, area, 2));
}

#[tokio::test]
async fn prompt_cursor_survives_wrapped_trailing_position() {
    let mut app = App::new();
    app.state.insert_str("one two three four five six");
    let area = Rect::new(0, 0, 17, 5);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!((2..area.bottom()).any(|row| row_has_cursor_background(&buffer, area, row)));
}

#[tokio::test]
async fn prompt_cursor_tracks_wrapped_trailing_spaces() {
    let mut app = App::new();
    app.state.insert_str("hello ");
    let area = Rect::new(0, 0, 10, 5);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_text(&buffer, area, 2).contains("hello"));
    assert!(row_has_cursor_background(&buffer, area, 3));
}

#[tokio::test]
async fn prompt_cursor_tracks_wrapped_inter_word_space() {
    let mut app = App::new();
    app.state.insert_str("hello world");
    for _ in 0..6 {
        app.state.prompt.apply_edit(TextEdit::new(
            TextEditKey::Left,
            TextEditModifiers::new(false, false, false),
        ));
    }
    let area = Rect::new(0, 0, 10, 5);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let hello_row = (area.top()..area.bottom())
        .find(|row| row_text(&buffer, area, *row).contains("hello"))
        .expect("wrapped first word");
    let cursor_row = (area.top()..area.bottom())
        .find(|row| row_has_cursor_background(&buffer, area, *row))
        .expect("cursor row");
    assert_eq!(cursor_row, hello_row.saturating_add(1));
    assert!(!row_has_cursor_background(&buffer, area, hello_row));
}

#[tokio::test]
async fn prompt_styles_selected_skill_mentions_only() {
    let mut app = App::new();
    app.state.prompt.insert_str("use @dep");
    let token = app
        .state
        .prompt
        .active_reference_token()
        .expect("skill token should be active");
    app.state.prompt.insert_skill_mention(
        &token,
        &SkillMeta {
            name: "deploy".to_string(),
            description: "Deploy application".to_string(),
            path: None,
            bundled: false,
        },
    );
    app.state.prompt.insert_str("read @main");
    let token = app
        .state
        .prompt
        .active_reference_token()
        .expect("file token should be active");
    app.state
        .prompt
        .insert_reference(&token, PathBuf::from("main.rs"), RunReferenceKind::File, "");
    app.state.prompt.insert_str(" raw @todo");
    let area = Rect::new(0, 0, 80, 3);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let skill_x = cell_x_for_text(&buffer, area, 1, "@deploy");
    assert_eq!(buffer[(skill_x, 1)].fg, super::super::theme::accent_color());
    assert!(buffer[(skill_x, 1)].modifier.contains(Modifier::BOLD));

    let file_x = cell_x_for_text(&buffer, area, 1, "@main.rs");
    assert_eq!(buffer[(file_x, 1)].fg, super::super::theme::text_color());
    assert!(!buffer[(file_x, 1)].modifier.contains(Modifier::BOLD));

    let raw_x = cell_x_for_text(&buffer, area, 1, "@todo");
    assert_eq!(buffer[(raw_x, 1)].fg, super::super::theme::text_color());
    assert!(!buffer[(raw_x, 1)].modifier.contains(Modifier::BOLD));
}

#[tokio::test]
async fn prompt_styles_tracked_large_paste_placeholder() {
    let mut app = App::new();
    let large = "x".repeat(LARGE_PASTE_CHAR_THRESHOLD + 10);
    let tracked_placeholder = format!("[Pasted Content {} chars]", large.chars().count());
    app.state.prompt.insert_paste(&large);
    app.state.prompt.insert_str(" [Pasted Content 10 chars]");
    let area = Rect::new(0, 0, 100, 3);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let tracked_x = cell_x_for_text(&buffer, area, 1, &tracked_placeholder);
    assert_eq!(buffer[(tracked_x, 1)].fg, super::super::theme::info_color());
    assert!(buffer[(tracked_x, 1)].modifier.contains(Modifier::ITALIC));

    let raw_x = cell_x_for_text(&buffer, area, 1, "[Pasted Content 10 chars]");
    assert_eq!(buffer[(raw_x, 1)].fg, super::super::theme::text_color());
    assert!(!buffer[(raw_x, 1)].modifier.contains(Modifier::ITALIC));
}

#[tokio::test]
async fn prompt_area_height_tracks_visible_prompt_rows() {
    let mut app = App::new();
    let width = prompt_area_width(80, false);

    assert_eq!(
        {
            let mut cache = PromptRenderCache::default();
            prompt_area_height_cached(&app, width, &mut cache)
        },
        PROMPT_HEIGHT
    );

    app.state.prompt.replace_text("one\ntwo\nthree");
    assert_eq!(
        {
            let mut cache = PromptRenderCache::default();
            prompt_area_height_cached(&app, width, &mut cache)
        },
        5
    );

    app.state.prompt.replace_text("one");
    assert_eq!(
        {
            let mut cache = PromptRenderCache::default();
            prompt_area_height_cached(&app, width, &mut cache)
        },
        PROMPT_HEIGHT
    );
}

#[tokio::test]
async fn prompt_area_height_uses_wrapped_rows_and_caps_height() {
    let mut app = App::new();
    let narrow_width = prompt_area_width(12, false);

    app.state.prompt.replace_text("hello world");
    assert_eq!(
        {
            let mut cache = PromptRenderCache::default();
            prompt_area_height_cached(&app, narrow_width, &mut cache)
        },
        4
    );

    app.state.prompt.replace_text(
        &std::iter::repeat_n("line", 20)
            .collect::<Vec<_>>()
            .join("\n"),
    );
    assert_eq!(
        {
            let mut cache = PromptRenderCache::default();
            prompt_area_height_cached(&app, narrow_width, &mut cache)
        },
        PROMPT_MAX_HEIGHT
    );
}

#[tokio::test]
async fn prompt_area_height_counts_trailing_spaces_and_cursor() {
    let mut app = App::new();
    let narrow_width = prompt_area_width(12, false);

    app.state.insert_str("hello ");
    assert_eq!(
        {
            let mut cache = PromptRenderCache::default();
            prompt_area_height_cached(&app, narrow_width, &mut cache)
        },
        4
    );

    app.state.insert_str("      ");
    assert_eq!(
        {
            let mut cache = PromptRenderCache::default();
            prompt_area_height_cached(&app, narrow_width, &mut cache)
        },
        5
    );
}

#[tokio::test]
async fn prompt_render_cache_reuses_height_projection_for_render() {
    let mut app = App::new();
    app.state.prompt.replace_text("hello world");
    let width = prompt_area_width(80, false);
    let area = Rect::new(0, 0, width, PROMPT_HEIGHT);
    let mut buffer = Buffer::empty(area);
    let mut cache = PromptRenderCache::default();

    let _height = prompt_area_height_cached(&app, width, &mut cache);
    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert_eq!(cache.rebuild_count(), 1);
}

#[tokio::test]
async fn prompt_render_cache_does_not_reuse_projection_across_sessions() {
    let mut first = App::new();
    let mut second = App::new();
    first.state.prompt.replace_text("old draft");
    second.state.prompt.replace_text("new draft");
    let width = prompt_area_width(80, false);
    let area = Rect::new(0, 0, width, PROMPT_HEIGHT);
    let mut cache = PromptRenderCache::default();

    let mut first_buffer = Buffer::empty(area);
    render_prompt_area_cached(&first, area, &mut cache, &mut first_buffer);
    let mut second_buffer = Buffer::empty(area);
    render_prompt_area_cached(&second, area, &mut cache, &mut second_buffer);
    let rendered = row_text(&second_buffer, area, 1);

    assert!(rendered.contains("new draft"));
    assert!(!rendered.contains("old draft"));
}

#[tokio::test]
async fn prompt_marker_has_left_padding() {
    let app = App::new();
    let area = Rect::new(0, 0, 40, 3);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert_eq!(buffer[(0, 1)].symbol(), "│");
    assert_eq!(buffer[(0, 1)].fg, super::super::theme::border_color());
    assert_eq!(buffer[(0, 1)].bg, super::super::theme::app_bg());
    assert_eq!(buffer[(1, 1)].symbol(), " ");
    assert_eq!(buffer[(2, 1)].symbol(), ">");
    assert_eq!(buffer[(4, 1)].bg, super::super::theme::accent_color());
}

#[tokio::test]
async fn prompt_bottom_border_shows_right_aligned_input_mode() {
    let area = Rect::new(0, 0, 40, 3);
    for (mode, label) in [
        (InputMode::Chat, " Chat "),
        (InputMode::Plan, " Plan "),
        (InputMode::Shell, " Shell "),
    ] {
        let mut app = App::new();
        app.state.set_input_mode(mode);
        let mut buffer = Buffer::empty(area);
        let mut cache = PromptRenderCache::default();

        render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

        let bottom = row_text(&buffer, area, area.bottom() - 1);
        assert!(bottom.ends_with(&format!("{label}┘")), "{bottom:?}");
    }
}

#[tokio::test]
async fn shell_prompt_uses_only_the_standard_marker() {
    let mut app = App::new();
    app.state.set_input_mode(InputMode::Shell);
    let area = Rect::new(0, 0, 40, 3);
    let mut buffer = Buffer::empty(area);
    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let prompt = row_text(&buffer, area, 1);
    assert!(prompt.contains("> "));
    assert!(!prompt.contains("Shell !"));
    assert_eq!(buffer[(2, 1)].fg, super::super::theme::warning_color());
}

#[tokio::test]
async fn prompt_border_uses_mode_color() {
    let area = Rect::new(0, 0, 40, 3);

    let mut plan_app = App::new();
    plan_app.state.set_input_mode(InputMode::Plan);
    let mut plan_buffer = Buffer::empty(area);
    let mut cache = PromptRenderCache::default();
    render_prompt_area_cached(&plan_app, area, &mut cache, &mut plan_buffer);

    assert_eq!(plan_buffer[(0, 1)].symbol(), "│");
    assert_eq!(plan_buffer[(0, 1)].fg, super::super::theme::accent_color());
    assert_eq!(plan_buffer[(0, 1)].bg, super::super::theme::app_bg());

    let mut shell_app = App::new();
    shell_app.state.set_input_mode(InputMode::Shell);
    let mut shell_buffer = Buffer::empty(area);
    let mut cache = PromptRenderCache::default();
    render_prompt_area_cached(&shell_app, area, &mut cache, &mut shell_buffer);

    assert_eq!(shell_buffer[(0, 1)].symbol(), "│");
    assert_eq!(
        shell_buffer[(0, 1)].fg,
        super::super::theme::warning_color()
    );
    assert_eq!(shell_buffer[(0, 1)].bg, super::super::theme::app_bg());
}

#[tokio::test]
async fn plan_prompt_uses_only_the_standard_marker() {
    let mut app = App::new();
    app.state.set_input_mode(InputMode::Plan);
    app.state
        .prompt
        .replace_text("make a plan\nchanges are fine");
    let area = Rect::new(0, 0, 60, 4);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let first_row = row_text(&buffer, area, 1);
    let next_row = row_text(&buffer, area, 2);
    assert!(first_row.contains("> make a plan"));
    assert!(!first_row.contains("Plan >"));
    assert_eq!(char_index(&next_row, "changes"), Some(4));
}

#[tokio::test]
async fn shell_prompt_wrapped_rows_keep_the_standard_marker_gutter() {
    let mut app = App::new();
    app.state.set_input_mode(InputMode::Shell);
    app.state.prompt.replace_text("one two three four five six");
    let area = Rect::new(0, 0, 17, 5);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let first_row = row_text(&buffer, area, 1);
    let next_row = row_text(&buffer, area, 2);
    assert!(first_row.contains("> one"));
    assert!(!first_row.contains("Shell !"));
    assert_eq!(char_index(&next_row, "three"), Some(4));
}

#[tokio::test]
async fn inline_command_menu_filter_renders_in_prompt_area() {
    let mut app = App::new();
    app.state.insert_str("draft");
    app.state.view.overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline()));
    let area = Rect::new(0, 0, 40, 3);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let text = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect::<String>();
    assert!(text.contains('/'));
    assert!(!text.contains("draft"));
}

#[tokio::test]
async fn transcript_controls_replace_prompt_area() {
    let mut app = App::new();
    app.state.insert_str("draft");
    app.state.open_latest_assistant_transcript();
    let area = Rect::new(0, 0, 80, 3);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let text = buffer
        .content
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect::<String>();
    assert!(text.contains("Esc to exit"));
    assert!(text.contains("Ctrl+N to show more"));
    assert!(!text.contains("draft"));
    assert!(
        buffer
            .content
            .iter()
            .all(|cell| cell.bg == super::super::theme::app_bg())
    );
}

#[tokio::test]
async fn plan_review_actions_render_above_prompt_editor() {
    let mut app = App::new();
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state
        .plan
        .review_submitted_plan(crate::plan::PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            "plan.md".into(),
            None,
            "# Plan\nDo it".to_string(),
        ));
    let area = Rect::new(0, 0, 100, 10);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_is_blank(&buffer, area, 0));
    assert_eq!(
        row_text(&buffer, area, 1).trim_start().trim_end(),
        "Plan is ready"
    );
    assert!(row_is_blank(&buffer, area, 2));
    let implement_row = row_text(&buffer, area, 3);
    let save_row = row_text(&buffer, area, 4);
    let view_row = row_text(&buffer, area, 5);
    assert!(implement_row.starts_with("→ 1. Confirm and implement"));
    assert!(implement_row.contains("Switch to Default and start coding."));
    assert!(save_row.starts_with("  2. Save the plan and stop"));
    assert!(save_row.contains("Save without starting implementation."));
    assert!(view_row.starts_with("  3. View entire plan Ctrl+P"));
    assert!(view_row.contains("Show every plan section."));
    assert!(row_is_blank(&buffer, area, 6));
    assert!(row_text(&buffer, area, 8).contains("> "));
    assert!(!row_text(&buffer, area, 8).contains("Plan >"));
    assert!(row_text(&buffer, area, 8).contains("What are we planning?"));
    assert!(
        buffer
            .content
            .iter()
            .all(|cell| cell.bg != super::super::theme::accent_color())
    );
    assert!(prompt_or_cursor_background_fills(&buffer));
}

#[tokio::test]
async fn plan_review_action_highlight_only_shows_while_actions_are_focused() {
    let mut app = App::new();
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state
        .plan
        .review_submitted_plan(crate::plan::PlanDocument::new(
            "session-a".to_string(),
            "plan".to_string(),
            "plan.md".into(),
            None,
            "# Plan\nDo it".to_string(),
        ));
    app.state.plan.focus_control_prompt();
    let area = Rect::new(0, 0, 100, 10);
    let mut buffer = Buffer::empty(area);
    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_text(&buffer, area, 3).starts_with("  1. Confirm and implement"));
    assert!((3..=5).all(|row| !row_text(&buffer, area, row).starts_with('→')));
    assert!(row_has_cursor_background(&buffer, area, 8));
}

#[tokio::test]
async fn plan_view_control_renders_above_prompt_editor() {
    let mut app = App::new();
    app.state.plan.start_session("session-a");
    app.state.plan.set_document(crate::plan::PlanDocument::new(
        "session-a".to_string(),
        "plan".to_string(),
        "plan.md".into(),
        None,
        "# Plan\nDo it".to_string(),
    ));
    app.state.plan.open_view();
    let area = Rect::new(0, 0, 100, 8);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_is_blank(&buffer, area, 0));
    assert_eq!(row_text(&buffer, area, 1).trim(), "Plan view");
    assert!(row_is_blank(&buffer, area, 2));
    let back_row = row_text(&buffer, area, 3);
    assert!(back_row.starts_with("→ 1. Back to the chat Ctrl+P"));
    assert!(back_row.contains("Return to chat."));
    assert!(row_is_blank(&buffer, area, 4));
    assert!(row_text(&buffer, area, 6).contains('>'));
    assert!(row_text(&buffer, area, 6).contains("Ask anything…"));
}

#[tokio::test]
async fn tree_action_choices_render_inline_in_prompt_area() {
    let mut app = App::new();
    app.state.start_tree_action(TreeActionTarget {
        selected_entry_id: "user-1".to_string(),
    });
    let area = Rect::new(0, 0, 100, 7);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_is_blank(&buffer, area, 0));
    assert_eq!(row_text(&buffer, area, 1).trim(), "Tree action");
    assert!(row_is_blank(&buffer, area, 2));
    let continue_row = row_text(&buffer, area, 3);
    assert!(continue_row.starts_with("→ 1. Continue here"));
    assert!(continue_row.contains("Continue from selected point."));
    assert!(row_text(&buffer, area, 4).starts_with("  2. Summarize branch"));
    assert!(row_text(&buffer, area, 5).starts_with("  3. Custom summary"));
    assert!(row_text(&buffer, area, 6).starts_with("  4. Fork session"));
}

#[tokio::test]
async fn tree_custom_summary_renders_prompt_editor_below_choices() {
    let mut app = App::new();
    app.state.start_tree_action(TreeActionTarget {
        selected_entry_id: "user-1".to_string(),
    });
    app.state
        .pending_tree_action_mut()
        .expect("tree action should be pending")
        .select_index(2);
    let area = Rect::new(0, 0, 100, 10);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_text(&buffer, area, 5).starts_with("→ 3. Custom summary"));
    assert!(row_text(&buffer, area, 8).contains('>'));
    assert!(row_text(&buffer, area, 8).contains("Ask anything…"));
}

#[tokio::test]
async fn ask_user_choices_render_in_prompt_action_chooser() {
    let mut app = App::new();
    app.state.begin_stream();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "target_file",
                    "prompt": "Which file should I edit?",
                    "options": [
                        {"label": "Current file", "description": "Use the file already under discussion."},
                        {"label": "Nearest match", "description": "Use the closest codebase match."}
                    ]
                }]
            }),
            cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::UserRequest),
        ));
    let area = Rect::new(0, 0, 100, 9);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_is_blank(&buffer, area, 0));
    assert_eq!(
        row_text(&buffer, area, 1).trim_start().trim_end(),
        "Question 1/1 (1 unanswered)"
    );
    assert_eq!(
        row_text(&buffer, area, 2).trim_start().trim_end(),
        "Which file should I edit?"
    );
    assert!(row_is_blank(&buffer, area, 3));
    let current_file_row = row_text(&buffer, area, 4);
    let nearest_match_row = row_text(&buffer, area, 5);
    let none_row = row_text(&buffer, area, 6);
    let footer_row = row_text(&buffer, area, 8);
    assert_eq!(
        char_index(&row_text(&buffer, area, 1), "Question"),
        char_index(&current_file_row, "1.")
    );
    assert_eq!(
        char_index(&row_text(&buffer, area, 2), "Which"),
        char_index(&current_file_row, "1.")
    );
    assert_eq!(
        char_index(&footer_row, "tab"),
        char_index(&current_file_row, "1.")
    );
    assert!(current_file_row.starts_with("  → 1. Current file (Recommended)"));
    assert!(current_file_row.contains("Use the file already under discussion."));
    assert!(nearest_match_row.starts_with("    2. Nearest match"));
    assert!(nearest_match_row.contains("Use the closest codebase match."));
    assert!(none_row.starts_with("    3. None of the above"));
    assert!(none_row.contains("Optionally, add details in notes (tab)."));
    assert!(footer_row.contains("tab to add notes"));
    assert!(footer_row.contains("enter to submit answer"));
    assert!(footer_row.contains("esc to interrupt"));
    assert_bold_key_cell(&buffer, area, 8, "tab", super::super::theme::accent_color());
    assert_bold_key_cell(
        &buffer,
        area,
        8,
        "enter",
        super::super::theme::accent_color(),
    );
    assert_bold_key_cell(&buffer, area, 8, "esc", super::super::theme::accent_color());
    assert!(prompt_background_fills(&buffer));
}

#[tokio::test]
async fn ask_user_freeform_question_renders_as_prompt_placeholder() {
    let mut app = App::new();
    app.state.begin_stream();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "ask-1",
        "ask_user",
        &serde_json::json!({
            "questions": [{
                "id": "details",
                "prompt": "What exact behavior should I preserve?"
            }]
        }),
        cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::UserRequest),
    ));
    let area = Rect::new(0, 0, 100, 10);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert_eq!(
        row_text(&buffer, area, 1).trim_start().trim_end(),
        "Question 1/1 (1 unanswered)"
    );
    assert_eq!(
        row_text(&buffer, area, 2).trim_start().trim_end(),
        "What exact behavior should I preserve?"
    );
    let prompt_row = row_text(&buffer, area, 4);
    assert!(prompt_row.contains('>'));
    assert!(prompt_row.contains("Type your answer (optional)"));
    assert!(row_text(&buffer, area, 9).contains("enter to submit answer"));
    assert!(prompt_or_cursor_background_fills(&buffer));
}

#[tokio::test]
async fn ask_user_multi_question_renders_current_question_and_navigation() {
    let mut app = App::new();
    app.state.begin_stream();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [
                    {
                        "id": "provider",
                        "prompt": "Which provider are you testing right now?",
                        "options": [
                            {"label": "Both", "description": "Covers the full PR surface across RunPod and Modal."},
                            {"label": "RunPod", "description": "Focuses on pod launch and Studio UI."},
                            {"label": "Modal", "description": "Focuses on sandbox launch and model loading."}
                        ]
                    },
                    {
                        "id": "details",
                        "prompt": "What should I preserve?"
                    }
                ]
            }),
            cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::UserRequest),
        ));
    let area = Rect::new(0, 0, 120, 10);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert_eq!(
        row_text(&buffer, area, 1).trim_start().trim_end(),
        "Question 1/2 (2 unanswered)"
    );
    assert_eq!(
        row_text(&buffer, area, 2).trim_start().trim_end(),
        "Which provider are you testing right now?"
    );
    assert!(row_text(&buffer, area, 4).starts_with("  → 1. Both (Recommended)"));
    assert!(row_text(&buffer, area, 7).starts_with("    4. None of the above"));
    let footer = row_text(&buffer, area, 9);
    assert!(footer.contains("tab to add notes"));
    assert!(footer.contains("←/→ to navigate questions"));
}

#[tokio::test]
async fn ask_user_all_answered_renders_submit_all_state() {
    let mut app = App::new();
    app.state.begin_stream();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [
                    {
                        "id": "provider",
                        "prompt": "Which provider are you testing right now?",
                        "options": [
                            {"label": "Both", "description": "Covers the full PR surface across RunPod and Modal."},
                            {"label": "RunPod", "description": "Focuses on pod launch and Studio UI."}
                        ]
                    },
                    {
                        "id": "details",
                        "prompt": "What should I preserve?"
                    }
                ]
            }),
            cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::UserRequest),
        ));
    app.state.transcript.commit_current_user_request_answer();
    app.state.transcript.move_to_next_user_request_question();
    app.state
        .transcript
        .set_current_user_request_freeform_answer("preserve flags".to_string());
    app.state.transcript.commit_current_user_request_answer();
    let area = Rect::new(0, 0, 120, 10);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert_eq!(
        row_text(&buffer, area, 1).trim_start().trim_end(),
        "Question 2/2 (all answered)"
    );
    let footer = row_text(&buffer, area, 9);
    assert!(footer.contains("enter to submit all"));
    assert!(!footer.contains("0 unanswered"));
}

#[tokio::test]
async fn ask_user_notes_height_stays_compact_for_empty_note() {
    let mut app = App::new();
    app.state.begin_stream();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
            "ask-1",
            "ask_user",
            &serde_json::json!({
                "questions": [{
                    "id": "provider",
                    "prompt": "Which provider are you testing right now?",
                    "options": [
                        {"label": "Both", "description": "Covers the full PR surface across RunPod and Modal."},
                        {"label": "RunPod", "description": "Focuses on pod launch and Studio UI."},
                        {"label": "Modal", "description": "Focuses on sandbox launch and model loading."}
                    ]
                }]
            }),
            cersei_tools::ToolPresentation::new(cersei_tools::ToolDisplayKind::UserRequest),
        ));

    let width = prompt_area_width(120, true);
    let collapsed_height = {
        let mut cache = PromptRenderCache::default();
        prompt_area_height_cached(&app, width, &mut cache)
    };
    app.state.transcript.show_user_request_notes();
    let expanded_height = {
        let mut cache = PromptRenderCache::default();
        prompt_area_height_cached(&app, width, &mut cache)
    };

    assert_eq!(collapsed_height, 10);
    assert_eq!(expanded_height, 12);

    let area = Rect::new(0, 0, 120, expanded_height);
    let mut buffer = Buffer::empty(area);
    let mut cache = PromptRenderCache::default();
    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    let notes_row = row_text(&buffer, area, 9);
    assert!(notes_row.contains('>'));
    assert!(notes_row.contains("Add notes"));
    assert!(row_is_blank(&buffer, area, 10));
    assert!(row_text(&buffer, area, 11).contains("tab or esc to clear notes"));
}
