use ratatui::{buffer::Buffer, layout::Rect, style::Modifier};

use crate::{
    app::App,
    commands::CommandPalette,
    state::{
        InputMode, LARGE_PASTE_CHAR_THRESHOLD, Overlay, TextEdit, TextEditKey, TextEditModifiers,
        ToolStartedUpdate,
    },
};
use mimir_agent::RunReferenceKind;
use mimir_tools::skills::SkillMeta;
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
    assert_eq!(buffer[(0, 0)].symbol(), "╭");
    assert_eq!(buffer[(39, 0)].symbol(), "╮");
    assert_eq!(buffer[(0, 2)].symbol(), "╰");
    assert_eq!(buffer[(39, 2)].symbol(), "╯");
}

#[tokio::test]
async fn prompt_rendered_cursor_coordinate_matrix() {
    enum Setup {
        Text(&'static str),
        Paste(&'static str),
        InterWord,
    }
    let cases = [
        (
            "draft cursor cell",
            Setup::Text("draft"),
            Rect::new(0, 0, 40, 3),
            (9, 1),
        ),
        (
            "second text row",
            Setup::Paste("first\nsecond"),
            Rect::new(0, 0, 40, 4),
            (10, 2),
        ),
        (
            "wrapped trailing position",
            Setup::Text("one two three four five six"),
            Rect::new(0, 0, 17, 5),
            (12, 3),
        ),
        (
            "wrapped trailing spaces",
            Setup::Text("hello "),
            Rect::new(0, 0, 10, 5),
            (5, 3),
        ),
        (
            "wrapped inter-word break space",
            Setup::InterWord,
            Rect::new(0, 0, 10, 5),
            (4, 2),
        ),
    ];
    for (case, setup, area, expected_cursor) in cases {
        let mut app = App::new();
        match setup {
            Setup::Text(text) => app.state.insert_str(text),
            Setup::Paste(text) => app.state.insert_paste(text),
            Setup::InterWord => {
                app.state.insert_str("hello world");
                for _ in 0..6 {
                    app.state.prompt.apply_edit(TextEdit::new(
                        TextEditKey::Left,
                        TextEditModifiers::new(false, false, false),
                    ));
                }
            }
        }
        let mut buffer = Buffer::empty(area);
        let mut cache = PromptRenderCache::default();
        render_prompt_area_cached(&app, area, &mut cache, &mut buffer);
        let cursor_cells = buffer
            .content
            .iter()
            .enumerate()
            .filter(|(_, cell)| cell.bg == super::super::theme::accent_color())
            .map(|(index, _)| {
                let index = u16::try_from(index).expect("buffer index");
                (area.x + index % area.width, area.y + index / area.width)
            })
            .collect::<Vec<_>>();
        assert_eq!(cursor_cells, [expected_cursor], "{case}: exact cursor cell");
        let cursor = &buffer[expected_cursor];
        let expected_style = super::super::theme::cursor_style();
        assert_eq!(
            cursor.fg,
            expected_style.fg.unwrap(),
            "{case}: cursor foreground role"
        );
        assert_eq!(
            cursor.bg,
            expected_style.bg.unwrap(),
            "{case}: cursor background role"
        );
        assert!(
            cursor.modifier.contains(Modifier::BOLD),
            "{case}: cursor emphasis"
        );
    }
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
        "deploy",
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
async fn prompt_area_height_width_content_maximum_matrix() {
    let long = std::iter::repeat_n("line", 20)
        .collect::<Vec<_>>()
        .join("\n");
    let cases = [
        ("empty uses minimum", "", 80, PROMPT_HEIGHT),
        ("three explicit rows", "one\ntwo\nthree", 80, 5),
        ("single row uses minimum", "one", 80, PROMPT_HEIGHT),
        ("narrow wrapping", "hello world", 12, 4),
        ("maximum height cap", long.as_str(), 12, PROMPT_MAX_HEIGHT),
        ("trailing space and cursor wrap", "hello ", 12, 4),
        ("repeated trailing spaces", "hello       ", 12, 5),
    ];
    for (case, text, terminal_width, expected) in cases {
        let mut app = App::new();
        app.state.prompt.replace_text(text);
        let width = prompt_area_width(terminal_width, false);
        let mut cache = PromptRenderCache::default();
        assert_eq!(
            prompt_area_height_cached(&app, width, &mut cache),
            expected,
            "{case}"
        );
    }
}

#[tokio::test]
async fn prompt_render_cache_preserves_visible_parity_and_reuses_projection() {
    let mut app = App::new();
    app.state.prompt.replace_text("hello world");
    let width = prompt_area_width(80, false);
    let area = Rect::new(0, 0, width, PROMPT_HEIGHT);
    let mut cache = PromptRenderCache::default();
    assert_eq!(
        prompt_area_height_cached(&app, width, &mut cache),
        PROMPT_HEIGHT,
        "height projection"
    );
    let mut reused_buffer = Buffer::empty(area);
    render_prompt_area_cached(&app, area, &mut cache, &mut reused_buffer);

    let mut fresh_buffer = Buffer::empty(area);
    render_prompt_area_cached(
        &app,
        area,
        &mut PromptRenderCache::default(),
        &mut fresh_buffer,
    );
    assert_eq!(
        reused_buffer, fresh_buffer,
        "cached and fresh rendering must be visibly identical"
    );
    assert_eq!(
        row_text(&reused_buffer, area, 1),
        format!("│ > hello world{}│", " ".repeat(62)),
        "exact visible prompt row"
    );
    assert_eq!(
        cache.rebuild_count(),
        1,
        "height-to-render projection reuse contract"
    );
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
        assert!(bottom.ends_with(&format!("{label}╯")), "{bottom:?}");
    }
}

#[test]
fn active_goal_overrides_only_the_chat_badge() {
    let area = Rect::new(0, 0, 40, 3);
    for (mode, label) in [
        (InputMode::Chat, " Goal "),
        (InputMode::Plan, " Plan "),
        (InputMode::Shell, " Shell "),
    ] {
        let mut buffer = Buffer::empty(area);
        super::editor::render_full_prompt_border(area, mode, true, false, &mut buffer);
        let bottom = row_text(&buffer, area, area.bottom() - 1);
        assert!(bottom.ends_with(&format!("{label}╯")), "{bottom:?}");
    }
}

#[tokio::test]
async fn prompt_input_mode_render_matrix() {
    let cases = [
        (
            "shell standard marker",
            InputMode::Shell,
            "",
            Rect::new(0, 0, 40, 3),
            None,
        ),
        (
            "plan multiline standard gutter",
            InputMode::Plan,
            "make a plan\nchanges are fine",
            Rect::new(0, 0, 60, 4),
            Some("changes"),
        ),
        (
            "shell wrapped standard gutter",
            InputMode::Shell,
            "one two three four five six",
            Rect::new(0, 0, 17, 5),
            Some("three"),
        ),
    ];
    for (case, mode, text, area, continuation) in cases {
        let mut app = App::new();
        app.state.set_input_mode(mode);
        app.state.prompt.replace_text(text);
        let mut buffer = Buffer::empty(area);
        render_prompt_area_cached(&app, area, &mut PromptRenderCache::default(), &mut buffer);
        assert_eq!(buffer[(0, 1)].symbol(), "│", "{case}: border glyph");
        let mode_color = if mode == InputMode::Shell {
            super::super::theme::warning_color()
        } else {
            super::super::theme::accent_color()
        };
        assert_eq!(buffer[(0, 1)].fg, mode_color, "{case}: border role");
        assert_eq!(buffer[(2, 1)].symbol(), ">", "{case}: standard marker");
        assert_eq!(buffer[(2, 1)].fg, mode_color, "{case}: marker role");
        assert!(
            !row_text(&buffer, area, 1).contains("Shell !"),
            "{case}: no legacy marker"
        );
        assert!(
            !row_text(&buffer, area, 1).contains("Plan >"),
            "{case}: no legacy marker"
        );
        if let Some(continuation) = continuation {
            let row = (2..area.bottom())
                .find(|row| row_text(&buffer, area, *row).contains(continuation))
                .unwrap_or_else(|| panic!("{case}: continuation"));
            assert_eq!(
                char_index(&row_text(&buffer, area, row), continuation),
                Some(4),
                "{case}: continuation gutter"
            );
        }
    }
}

#[tokio::test]
async fn argument_placeholders_render_gray_without_editing_input() {
    for inline in [false, true] {
        for text in [
            "/effort",
            "/effort ",
            "/effort high",
            "/eff",
            "/model",
            "/plan",
        ] {
            let mut app = App::new();
            if inline {
                let mut commands = CommandPalette::inline(crate::commands::test_command_snapshot());
                commands.filter.insert_str(&text[1..]);
                app.state.view.overlay = Overlay::CommandMenu(Box::new(commands));
            } else {
                app.state.insert_str(text);
            }
            let area = Rect::new(0, 0, 90, 3);
            let mut buffer = Buffer::empty(area);
            let mut cache = PromptRenderCache::default();
            render_prompt_area_cached(&app, area, &mut cache, &mut buffer);
            let row = row_text(&buffer, area, 1);
            let hint = match text {
                "/effort" | "/effort " => Some("[off|minimal|low|medium|high|xhigh|max]"),
                "/plan" => Some("[task]"),
                _ => None,
            };
            if let Some(hint) = hint {
                let x = cell_x_for_text(&buffer, area, 1, hint);
                assert_eq!(buffer[(x, 1)].fg, super::super::theme::subtle_color());
                assert!(row_has_cursor_background(&buffer, area, 1));
            } else {
                assert!(!row.contains('['), "{row}");
            }
            let actual = if let Overlay::CommandMenu(commands) = &app.state.view.overlay {
                commands.filter.text()
            } else {
                app.state.prompt.text()
            };
            assert_eq!(actual, text);
        }
    }
}

#[tokio::test]
async fn plugin_argument_placeholder_clips_inside_composer_border() {
    use crate::commands::{
        CommandArgument, CommandDescriptor, CommandOutcome, CommandOwner, HumanCommandRegistry,
    };
    let registry = HumanCommandRegistry::new();
    registry
        .add(
            CommandOwner::guest("example.questions", "activation"),
            CommandDescriptor::new(
                "ask",
                "Ask a question",
                CommandArgument::optional("question"),
                0,
            ),
            |_| async { Ok(CommandOutcome::Handled) },
        )
        .unwrap();
    for width in [10, 14, 40] {
        let mut app = App::new();
        let mut commands = CommandPalette::inline(registry.snapshot());
        commands.filter.insert_str("ask");
        app.state.view.overlay = Overlay::CommandMenu(Box::new(commands));
        let area = Rect::new(0, 0, width, 3);
        let mut buffer = Buffer::empty(area);
        render_prompt_area_cached(&app, area, &mut PromptRenderCache::default(), &mut buffer);
        let row = row_text(&buffer, area, 1);
        if width == 40 {
            assert!(row.contains("/ask [question]"), "{row}");
        } else if width == 14 {
            assert!(row.contains("/ask [que│"), "{row}");
        } else {
            assert!(!row.contains('['), "{row}");
        }
        assert_eq!(buffer[(width - 1, 0)].symbol(), "╮");
        assert_eq!(buffer[(width - 1, 1)].symbol(), "│");
        assert_eq!(buffer[(width - 1, 2)].symbol(), "╯");
    }
}

#[tokio::test]
async fn inline_command_menu_filter_renders_in_prompt_area() {
    let mut app = App::new();
    app.state.insert_str("draft");
    app.state.view.overlay = Overlay::CommandMenu(Box::new(CommandPalette::inline(
        crate::commands::test_command_snapshot(),
    )));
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
        .review_sample_plan(crate::plan::tests::document(
            ("plan", "plan", "Plan"),
            crate::plan::tests::proposal("Plan"),
        ));
    let area = Rect::new(0, 0, 100, 11);
    let mut buffer = Buffer::empty(area);

    let mut cache = PromptRenderCache::default();

    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);

    assert!(row_is_blank(&buffer, area, 0));
    assert_eq!(
        row_text(&buffer, area, 1).trim_start().trim_end(),
        "Choose next action"
    );
    assert!(row_is_blank(&buffer, area, 2));
    let implement_row = row_text(&buffer, area, 3);
    let fresh_row = row_text(&buffer, area, 4);
    let save_row = row_text(&buffer, area, 5);
    let view_row = row_text(&buffer, area, 6);
    assert!(implement_row.starts_with("→ 1. Confirm and implement"));
    assert!(implement_row.contains("Keep this conversation and start building."));
    assert!(fresh_row.starts_with("  2. Implement in a fresh context"));
    assert!(fresh_row.contains("Clear the conversation and build from the plan alone."));
    assert!(save_row.starts_with("  3. Save the plan and stop"));
    assert!(save_row.contains("Save without starting implementation."));
    assert!(view_row.starts_with("  4. View entire plan Ctrl+P"));
    assert!(view_row.contains("Show every plan section."));
    assert!(row_is_blank(&buffer, area, 7));
    assert!(row_text(&buffer, area, 9).contains("> "));
    assert!(!row_text(&buffer, area, 9).contains("Plan >"));
    assert!(row_text(&buffer, area, 9).contains("What are we planning?"));
    // The composer below the actions has no left rail.
    assert!((8..area.height).all(|row| row_text(&buffer, area, row).starts_with("  ")));
    // Only the selected action is on the accent bar; the prompt shows no cursor.
    for row in 0..area.height {
        let selected = row == 3;
        assert!(
            (area.x..area.right())
                .all(|x| (buffer[(x, row)].bg == super::super::theme::accent_color()) == selected),
            "row {row}"
        );
    }
    assert!(prompt_or_cursor_background_fills(&buffer));
}

#[tokio::test]
async fn plan_review_action_highlight_only_shows_while_actions_are_focused() {
    let mut app = App::new();
    app.state.set_input_mode(crate::state::InputMode::Plan);
    app.state.plan.start_session("session-a");
    app.state
        .plan
        .review_sample_plan(crate::plan::tests::document(
            ("plan", "plan", "Plan"),
            crate::plan::tests::proposal("Plan"),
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
    app.state.plan.set_document(crate::plan::tests::document(
        ("plan", "plan", "Plan"),
        crate::plan::tests::proposal("Plan"),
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
    assert!((5..area.height).all(|row| row_text(&buffer, area, row).starts_with("  ")));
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
            mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user"),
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
async fn capability_inline_question_wraps_and_keeps_options_notes_and_footer_separate() {
    let mut app = App::new();
    app.state.begin_stream();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "approval-1", "ask_user",
        &serde_json::json!({"questions": [{
            "id": "approval", "prompt": "Allow this long command to run? cargo test --package example --all-features --release -- --nocapture",
            "options": [
                {"label": "Approve", "description": "Run once"},
                {"label": "Deny", "description": "Do not run"}
            ]
        }]}),
        mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user"),
    ));
    let mut cache = PromptRenderCache::default();
    let width = 40;
    assert_eq!(prompt_area_height_cached(&app, width, &mut cache), 11);
    for notes in [false, true] {
        if notes {
            app.state.transcript.show_user_request_notes();
        }
        let height = prompt_area_height_cached(&app, width, &mut cache);
        assert_eq!(height, if notes { 13 } else { 11 });
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        render_prompt_area_cached(&app, area, &mut cache, &mut buffer);
        assert!(row_text(&buffer, area, 2).contains("Allow this long command"));
        assert!(!row_is_blank(&buffer, area, 3));
        assert!(!row_is_blank(&buffer, area, 4));
        assert!(row_is_blank(&buffer, area, 5));
        assert!(row_text(&buffer, area, 6).contains("1. Approve"));
        assert!(row_text(&buffer, area, 7).contains("2. Deny"));
        assert!(row_text(&buffer, area, 8).contains("3. None"));
        if notes {
            assert!(row_text(&buffer, area, 10).contains("Add notes"));
        }
        assert!(row_text(&buffer, area, height - 1).contains("tab"));
    }
    app.state.transcript.select_next_user_request_option();
    app.state.transcript.select_next_user_request_option();
    for height in [2, 3, 4, 5, 6, 8] {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        render_prompt_area_cached(&app, area, &mut cache, &mut buffer);
        let body = (0..height - 1)
            .map(|row| row_text(&buffer, area, row))
            .collect::<String>();
        assert!(body.contains("→ 3. None"), "height {height}: {body}");
        if height >= 5 {
            assert!(row_text(&buffer, area, 2).contains("Allow this long command"));
        }
        assert!(row_text(&buffer, area, height - 1).contains("tab"));
    }
}

#[tokio::test]
async fn capability_inline_freeform_uses_wrapped_question_height() {
    let mut app = App::new();
    app.state.begin_stream();
    app.state.start_tool(ToolStartedUpdate::from_arguments(
        "question-1", "ask_user",
        &serde_json::json!({"questions": [{
            "id": "details", "prompt": "Explain which exact behavior the next implementation should preserve and which behavior should change."
        }]}),
        mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user"),
    ));
    let mut cache = PromptRenderCache::default();
    let height = prompt_area_height_cached(&app, 40, &mut cache);
    assert_eq!(height, 9);
    let area = Rect::new(0, 0, 40, height);
    let mut buffer = Buffer::empty(area);
    render_prompt_area_cached(&app, area, &mut cache, &mut buffer);
    assert!(!row_is_blank(&buffer, area, 4));
    assert!(row_is_blank(&buffer, area, 5));
    assert!(row_text(&buffer, area, 6).contains("Type your answer"));
    assert!(row_text(&buffer, area, 8).contains("enter to submit"));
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
        mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user"),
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
            mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user"),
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
            mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user"),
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
            mimir_tools::ToolPresentation::new(mimir_tools::ToolDisplayKind::UserRequest, "Ask user"),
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
