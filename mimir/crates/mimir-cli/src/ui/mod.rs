mod action_chooser;
pub(crate) mod clipboard;
mod file_reference;

mod goal_view;
mod highlight;
mod hyperlink;
mod layout;
mod markdown;
mod overlays;
mod path;
mod plan_view;
mod prompt;
pub(crate) mod scenes;
mod splash;
mod status;
mod status_band;
pub(crate) mod subagents;
pub(crate) mod terminal;
mod text;
pub(crate) mod theme;
mod transcript;

pub(crate) use prompt::{PromptVerticalDirection, prompt_vertical_target};
use ratatui::{
    buffer::Buffer,
    layout::{Constraint, Layout, Rect},
    style::Style,
    widgets::{Clear, Paragraph, Widget},
};

use crate::app::App;
use crate::state::SelectionSnapshot;

use self::file_reference::{mention_picker_height, render_mention_picker};
use self::layout::{STATUS_HEIGHT, inset_x};

use self::goal_view::{
    PreparedGoalView, prepare as prepare_goal_view, prepare_readonly as prepare_goal_view_readonly,
    render as render_goal_view,
};
use self::overlays::{command_menu_height, render_inline_command_menu};
use self::plan_view::{
    PreparedPlanView, prepare_plan_view, prepare_plan_view_readonly, render_plan_view,
};
use self::prompt::{
    PromptRenderCache, prompt_area_height_cached, prompt_area_uses_full_width, prompt_area_width,
    render_composer_help, render_prompt_area_cached,
};
use self::status::{render_composer_status, render_header};
use self::theme::{app_bg, text_color, text_selection_style};
use self::transcript::{
    PreparedTranscriptViewport, TranscriptRenderCache, prepare_transcript_viewport,
    transcript_total_height,
};

pub(crate) fn plan_tab_at(
    plan: &crate::state::PlanState,
    area: Rect,
    column: u16,
    row: u16,
) -> Option<usize> {
    self::plan_view::tab_at(plan, area, column, row)
}

pub(crate) struct AppView<'a> {
    app: &'a App,
    prepared: &'a PreparedAppFrame,

    prompt_cache: &'a mut PromptRenderCache,
}

pub(crate) fn app_view<'a>(
    app: &'a App,
    prepared: &'a PreparedAppFrame,
    prompt_cache: &'a mut PromptRenderCache,
) -> AppView<'a> {
    AppView {
        app,
        prepared,
        prompt_cache,
    }
}

#[derive(Debug, Clone, Copy)]
struct AppAreas {
    root: Rect,
    header: Rect,
    messages: Rect,

    inline_menu: Option<Rect>,
    above_transcript: Option<Rect>,
    below_transcript: Option<Rect>,
    above_composer: Option<Rect>,
    composer_panel: Option<Rect>,
    composer_status: Option<Rect>,
    composer_help: Option<Rect>,
    input: Rect,
}

pub(crate) struct PreparedAppFrame {
    areas: AppAreas,
    scene: mimir_plugin::PreparedScene,
    content: PreparedContent,
}

enum PreparedContent {
    Goal(PreparedGoalView),
    Plan(PreparedPlanView),
    Transcript(PreparedTranscriptViewport),
}

impl Widget for &App {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let prepared =
            prepare_app_view_readonly(self, area, &mut transcript_cache, &mut prompt_cache);
        render_app(self, &prepared, &mut prompt_cache, buf);
    }
}

impl Widget for AppView<'_> {
    fn render(self, _area: Rect, buf: &mut Buffer) {
        render_app(self.app, self.prepared, self.prompt_cache, buf);
    }
}

pub(crate) fn prepare_app_view(
    app: &mut App,
    area: Rect,
    transcript_cache: &mut TranscriptRenderCache,

    prompt_cache: &mut PromptRenderCache,
) -> PreparedAppFrame {
    let (areas, scene) = prepare_app_layout(app, area, prompt_cache);
    app.state.view.messages_area = Some(areas.messages);
    app.state.view.root_area = Some(areas.root);

    let navigation_width = prompt::prompt_navigation_width(app, areas.input.width);
    app.state.prompt.set_visual_width(navigation_width);

    let content = if app.goal_view().is_some() {
        PreparedContent::Goal(prepare_goal_view(app, areas.messages))
    } else if app.state.plan.is_view_open() {
        PreparedContent::Plan(prepare_plan_view(app, areas.messages))
    } else {
        let total_height = transcript_total_height(app, areas.messages.width, transcript_cache);
        app.state
            .update_transcript_scroll_dimensions(total_height, areas.messages.height);
        let scroll_offset = app.state.transcript.transcript_scroll_offset();
        PreparedContent::Transcript(prepare_transcript_viewport(
            app,
            areas.messages.width,
            transcript_cache,
            scroll_offset,
            areas.messages.height,
        ))
    };

    app.state.view.inline_subagent_animation_visible = !app.state.view.overlay.is_open()
        && !app.state.mentions.is_active()
        && matches!(
            &content,
            PreparedContent::Transcript(transcript)
                if transcript.inline_subagent_animation_visible()
        );

    PreparedAppFrame {
        areas,
        scene,
        content,
    }
}

pub(crate) fn update_selection_snapshot(
    app: &mut App,
    prepared: &PreparedAppFrame,
    buffer: &mut Buffer,
) {
    if !app.state.view.text_selection.is_active() {
        app.state.view.text_selection.clear_snapshot();
        return;
    }

    let snapshot = if app.state.view.overlay.is_open() {
        SelectionSnapshot::from_buffer(buffer, prepared.areas.root)
    } else {
        match &prepared.content {
            PreparedContent::Goal(_) => {
                SelectionSnapshot::from_buffer(buffer, prepared.areas.messages)
            }

            PreparedContent::Plan(_) => {
                SelectionSnapshot::from_buffer(buffer, prepared.areas.messages)
            }
            PreparedContent::Transcript(transcript) => {
                transcript.selection_snapshot(prepared.areas.messages)
            }
        }
    };
    app.state.view.text_selection.set_snapshot(snapshot);
    app.state
        .view
        .text_selection
        .highlight(buffer, text_selection_style());
}

fn render_app(
    app: &App,
    prepared: &PreparedAppFrame,
    prompt_cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    Clear.render(prepared.areas.root, buf);
    buf.set_style(
        prepared.areas.root,
        Style::default().fg(text_color()).bg(app_bg()),
    );

    render_header(app, prepared.areas.header, buf);

    match &prepared.content {
        PreparedContent::Goal(goal) => {
            render_goal_view(app, goal, buf);
            render_composer(app, prepared.areas, prompt_cache, buf);
            scenes::render(app, &prepared.scene, prepared.areas.root, buf);
        }

        PreparedContent::Plan(plan) => {
            render_plan_view(app, plan, buf);
            render_composer(app, prepared.areas, prompt_cache, buf);
            scenes::render(app, &prepared.scene, prepared.areas.root, buf);
            render_mention_picker(&app.state.mentions, prepared.areas.inline_menu, buf);
        }
        PreparedContent::Transcript(messages) => {
            render_app_parts(app, messages, prepared, prompt_cache, buf);
        }
    }
    render_inline_command_menu(&app.state.view.overlay, prepared.areas.inline_menu, buf);
}

fn prepare_app_view_readonly(
    app: &App,
    area: Rect,
    transcript_cache: &mut TranscriptRenderCache,

    prompt_cache: &mut PromptRenderCache,
) -> PreparedAppFrame {
    let (areas, scene) = prepare_app_layout(app, area, prompt_cache);

    let content = if app.goal_view().is_some() {
        PreparedContent::Goal(prepare_goal_view_readonly(app, areas.messages))
    } else if app.state.plan.is_view_open() {
        PreparedContent::Plan(prepare_plan_view_readonly(app, areas.messages))
    } else {
        let total_height = transcript_total_height(app, areas.messages.width, transcript_cache);
        let scroll_offset = app
            .state
            .transcript
            .transcript_scroll_offset_for_dimensions(total_height, areas.messages.height);
        PreparedContent::Transcript(prepare_transcript_viewport(
            app,
            areas.messages.width,
            transcript_cache,
            scroll_offset,
            areas.messages.height,
        ))
    };

    PreparedAppFrame {
        areas,
        scene,
        content,
    }
}

fn prepare_app_layout(
    app: &App,
    area: Rect,
    prompt_cache: &mut PromptRenderCache,
) -> (AppAreas, mimir_plugin::PreparedScene) {
    let prepared = prepare_app_layout_at_width(app, area, area.width, prompt_cache);
    let main_width = prepared.1.host_view.width;
    if main_width == area.width {
        return prepared;
    }
    // Side width depends on terminal width and panel bounds, not bottom reservation.
    // Remeasure once at that width so wrapped input reserves its actual height.
    prepare_app_layout_at_width(app, area, main_width, prompt_cache)
}

fn prepare_app_layout_at_width(
    app: &App,
    area: Rect,
    main_width: u16,
    prompt_cache: &mut PromptRenderCache,
) -> (AppAreas, mimir_plugin::PreparedScene) {
    let prompt_full_width = prompt_area_uses_full_width(app);
    let prompt_width = prompt_area_width(main_width, prompt_full_width);
    let prompt_height = prompt_area_height_cached(app, prompt_width, prompt_cache);
    let inline_menu_open = inline_menu_open(app);
    let composer_height = if prompt_full_width {
        prompt_height
    } else if inline_menu_open {
        prompt_height.saturating_add(1)
    } else {
        prompt_height.saturating_add(2)
    };
    let available_menu_rows = area
        .height
        .saturating_sub(STATUS_HEIGHT)
        .saturating_sub(1)
        .saturating_sub(TRANSCRIPT_BOTTOM_GAP_HEIGHT)
        .saturating_sub(composer_height);
    let inline_menu_height = if app.state.mentions.is_active() {
        mention_picker_height(&app.state.mentions, available_menu_rows)
    } else if let crate::state::Overlay::CommandMenu(commands) = &app.state.view.overlay {
        command_menu_height(commands, available_menu_rows)
    } else {
        0
    };
    let scene = scenes::prepare(
        app,
        area,
        mimir_plugin::HostFrame {
            header_height: STATUS_HEIGHT,
            bottom_reserved: composer_height.saturating_add(inline_menu_height),
            transcript_gap_height: TRANSCRIPT_BOTTOM_GAP_HEIGHT,
            min_transcript_height: 1,
        },
    );
    let host = scene.host_view;
    let host_area = Rect::new(
        area.x.saturating_add(host.x),
        area.y.saturating_add(host.y),
        host.width.min(area.width.saturating_sub(host.x)),
        host.height.min(area.height.saturating_sub(host.y)),
    );
    let mut areas = app_areas(
        host_area,
        AppAreaSpec {
            inline_menu_height,
            host_slots: scene.host_slots,
            prompt_height,
            inline_prompt_visible: prompt_full_width,
        },
    );
    areas.root = area;
    (areas, scene)
}

fn render_app_parts(
    app: &App,
    messages: &PreparedTranscriptViewport,
    prepared: &PreparedAppFrame,
    prompt_cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    let areas = prepared.areas;
    Paragraph::new(messages.visible_lines.clone())
        .style(Style::default().fg(text_color()).bg(app_bg()))
        .render(areas.messages, buf);
    hyperlink::linkify_visible_urls(buf, areas.messages);

    render_composer(app, areas, prompt_cache, buf);
    scenes::render(app, &prepared.scene, prepared.areas.root, buf);
    render_mention_picker(&app.state.mentions, areas.inline_menu, buf);
}

fn render_composer(
    app: &App,
    areas: AppAreas,
    prompt_cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    if let Some(panel) = areas.composer_panel {
        buf.set_style(panel, Style::default().fg(text_color()).bg(app_bg()));
    }
    if let Some(area) = areas.composer_status {
        render_composer_status(app, area, buf);
    }
    render_prompt_area_cached(app, areas.input, prompt_cache, buf);
    if let Some(help) = areas.composer_help {
        render_composer_help(app, help, buf);
    }
}

fn inline_menu_open(app: &App) -> bool {
    app.state.mentions.is_active()
        || matches!(
            app.state.view.overlay,
            crate::state::Overlay::CommandMenu(_)
        )
}

const TRANSCRIPT_BOTTOM_GAP_HEIGHT: u16 = 1;

#[derive(Debug, Clone, Copy)]
struct AppAreaSpec {
    inline_menu_height: u16,
    host_slots: mimir_plugin::HostSlotHeights,
    prompt_height: u16,
    inline_prompt_visible: bool,
}

fn app_areas(area: Rect, spec: AppAreaSpec) -> AppAreas {
    let AppAreaSpec {
        inline_menu_height,
        host_slots,
        prompt_height,
        inline_prompt_visible,
    } = spec;
    let mut constraints = vec![Constraint::Length(STATUS_HEIGHT)];
    if host_slots.above_transcript > 0 {
        constraints.push(Constraint::Length(host_slots.above_transcript));
    }
    constraints.extend([
        Constraint::Min(1),
        Constraint::Length(TRANSCRIPT_BOTTOM_GAP_HEIGHT),
    ]);
    if host_slots.below_transcript > 0 {
        constraints.push(Constraint::Length(host_slots.below_transcript));
    }
    if host_slots.above_composer > 0 {
        constraints.push(Constraint::Length(host_slots.above_composer));
    }
    if inline_menu_height > 0 {
        constraints.push(Constraint::Length(inline_menu_height));
    }
    let composer_height = if inline_prompt_visible {
        prompt_height
    } else if inline_menu_height > 0 {
        prompt_height.saturating_add(1)
    } else {
        prompt_height.saturating_add(2)
    };
    constraints.push(Constraint::Length(composer_height));

    let chunks = Layout::vertical(constraints).split(area);
    let mut index = 0;
    let header = chunks[index];
    index += 1;
    let above_transcript = if host_slots.above_transcript > 0 {
        let slot = chunks[index];
        index += 1;
        Some(slot)
    } else {
        None
    };
    let messages = chunks[index];
    index += 2; // transcript and its protected bottom gap
    let below_transcript = if host_slots.below_transcript > 0 {
        let slot = chunks[index];
        index += 1;
        Some(slot)
    } else {
        None
    };
    let above_composer = if host_slots.above_composer > 0 {
        let slot = chunks[index];
        index += 1;
        Some(slot)
    } else {
        None
    };
    let inline_menu = if inline_menu_height > 0 {
        let slot = chunks[index];
        index += 1;
        Some(inset_x(slot, 1))
    } else {
        None
    };

    let composer_area = chunks[index];
    let (composer_panel, composer_status, composer_help, input) = if inline_prompt_visible {
        (None, None, None, composer_area)
    } else if inline_menu_height > 0 {
        let rows = Layout::vertical([Constraint::Length(prompt_height), Constraint::Length(1)])
            .split(composer_area);
        (
            Some(composer_area),
            None,
            Some(inset_x(rows[1], 1)),
            inset_x(rows[0], 1),
        )
    } else {
        let rows = Layout::vertical([
            Constraint::Length(STATUS_HEIGHT),
            Constraint::Length(prompt_height),
            Constraint::Length(1),
        ])
        .split(composer_area);
        (
            Some(composer_area),
            Some(inset_x(rows[0], 1)),
            Some(inset_x(rows[2], 1)),
            inset_x(rows[1], 1),
        )
    };

    AppAreas {
        root: area,
        header: inset_x(header, 1),
        messages: inset_x(messages, 1),

        inline_menu,
        above_transcript,
        below_transcript,
        above_composer,
        composer_panel,
        composer_status,
        composer_help,
        input,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::connection::Connection;
    use crate::session::SessionConfig;
    use crate::ui::layout::PROMPT_HEIGHT;
    use mimir_provider::registry::{AuthStore, ModelSpec, ProviderRegistry};

    fn model_connection(model: &str) -> Connection {
        let mut provider = ProviderRegistry::builtin()
            .provider("openrouter")
            .expect("openrouter provider should exist")
            .clone();
        provider.default_model = model.to_string();
        provider.models.push(ModelSpec::new(model));
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openrouter", "key");
        crate::llm::connection::ConnectionDraft::new(provider, auth)
            .with_model(model)
            .expect("test connection should resolve")
    }

    fn app_for_cwd(cwd: &std::path::Path) -> App {
        let session_config = SessionConfig::with_id(cwd, mimir_memory::new_session_id());
        App::new_with_session_config(
            crate::app::events::EventHandler::new_for_test(),
            session_config,
        )
    }

    fn render_app_for_test(
        app: &mut App,
        area: Rect,
        buf: &mut Buffer,
        transcript_cache: &mut TranscriptRenderCache,
    ) {
        let mut prompt_cache = PromptRenderCache::default();
        let prepared = prepare_app_view(app, area, transcript_cache, &mut prompt_cache);

        render_app(app, &prepared, &mut prompt_cache, buf);
    }

    fn row_text(buffer: &Buffer, area: Rect, row: u16) -> String {
        (area.x..area.right())
            .map(|column| buffer[(column, row)].symbol())
            .collect::<String>()
    }

    fn row_is_blank(buffer: &Buffer, area: Rect, row: u16) -> bool {
        (area.x..area.right()).all(|column| buffer[(column, row)].symbol() == " ")
    }

    fn buffer_text(buffer: &Buffer) -> String {
        buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>()
    }

    fn insert_running_subagent(app: &App, description: &str) {
        app.subagents()
            .insert_snapshot_for_test(crate::subagents::runs::SubagentSnapshot {
                id: "agent-ui-test".to_string(),
                agent: "explore".to_string(),
                model: None,
                description: description.to_string(),

                continued: false,
                status: crate::subagents::runs::SubagentStatus::Running,
                background: true,
                parent_tool_call_id: None,
                turns: 3,
                timeout: Some(std::time::Duration::from_mins(30)),
                remaining: Some(std::time::Duration::from_mins(15)),
                phase: "implement".to_string(),
                tool_uses: 2,
                tokens: 12_400,
                context_percent: 8.0,
                compactions: 0,
                elapsed: std::time::Duration::from_secs(4),
                activity: "searching".to_string(),
            });
    }

    #[tokio::test]
    async fn capability_sidebar_measures_wrapped_approval_at_main_column_width() {
        use mimir_plugin::{
            PanelRole, ResponsiveScenes, SceneBounds, SceneSnapshot, SurfaceContribution,
            SurfaceKind, TuiOwner,
        };
        use mimir_tools::ask_user::{AskUserOption, AskUserQuestion};
        let mut app = App::new();
        app.state.begin_stream();
        app.tui_broker()
            .sync_owner(
                TuiOwner::native("test.sidebar"),
                vec![SurfaceContribution {
                    stable_id: "sidebar".into(),
                    author_order: 0,
                    kind: SurfaceKind::Panel {
                        role: PanelRole::Inspection,
                        fill_height: false,
                    },
                    scenes: ResponsiveScenes {
                        wide: SceneSnapshot {
                            bounds: SceneBounds {
                                min_width: 1,
                                preferred_width: 34,
                                min_height: 1,
                                max_height: 1,
                            },
                            callbacks: vec![],
                            blocks: vec![],
                        },
                        narrow: None,
                        tiny: None,
                    },
                }],
            )
            .unwrap();
        app.state.transcript.start_tool_approval(
            "approval:call",
            "diagnostics",
            &[AskUserQuestion {
                id: "approve_tool_execution".into(),
                prompt: format!(
                    "Allow diagnostics to run? {} PREVIEW_END",
                    "inspect source and diagnostics ".repeat(5)
                ),
                allow_multiple: false,
                options: vec![
                    AskUserOption {
                        label: "Approve".into(),
                        description: "Run once".into(),
                    },
                    AskUserOption {
                        label: "Deny".into(),
                        description: "Do not run".into(),
                    },
                ],
            }],
        );
        let mut cache = PromptRenderCache::default();
        let area = Rect::new(0, 0, 120, 40);
        let (areas, _) = prepare_app_layout(&app, area, &mut cache);
        assert_eq!(areas.input.width, 82);
        assert_eq!(
            areas.input.height,
            prompt_area_height_cached(&app, areas.input.width, &mut cache)
        );
        assert!(areas.input.height > prompt_area_height_cached(&app, 120, &mut cache));
        let mut buffer = Buffer::empty(area);
        render_prompt_area_cached(&app, areas.input, &mut cache, &mut buffer);
        let text = buffer_text(&buffer);
        assert!(text.contains("PREVIEW_END"), "{text}");
        assert!(text.contains("1. Approve"));
        assert!(text.contains("2. Deny"));
        assert!(text.contains("enter to submit answer"));
    }

    #[test]
    fn overlay_selection_snapshot_includes_login_device_code_text() {
        let mut app = App::new();
        let mut login = crate::state::LoginOverlay::new(1);
        login.begin_oauth_device_login(1);
        login.show_oauth_device_code(
            1,
            crate::oauth::chatgpt::DeviceCodeInfo {
                user_code: "ABCD-EFGH".to_string(),
                verification_uri: "https://chatgpt.com/activate".to_string(),
                interval: std::time::Duration::from_secs(1),
                expires_in: std::time::Duration::from_mins(10),
            },
        );
        app.state.view.overlay = crate::state::Overlay::Login(Box::new(login));

        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let area = Rect::new(0, 0, 100, 30);
        let mut buffer = Buffer::empty(area);
        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);
        let selected_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("chatgpt.com/activate"))
            .expect("login URL should render");

        app.state
            .view
            .text_selection
            .begin(crate::state::SelectionPoint::new(0, selected_row));
        app.state
            .view
            .text_selection
            .drag_to(crate::state::SelectionPoint::new(
                area.right().saturating_sub(1),
                selected_row,
            ));
        update_selection_snapshot(&mut app, &prepared, &mut buffer);

        let selected = app
            .state
            .view
            .text_selection
            .selected_text()
            .expect("selection should copy text");
        assert!(selected.contains("https://chatgpt.com/activate"));
    }

    #[tokio::test]
    async fn consecutive_identical_frames_have_no_changed_cells() {
        let mut app = App::new();
        let mut transcript_cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 24);
        let mut first = Buffer::empty(area);
        let mut second = Buffer::empty(area);

        app.state.begin_stream();
        render_app_for_test(&mut app, area, &mut first, &mut transcript_cache);
        render_app_for_test(&mut app, area, &mut second, &mut transcript_cache);

        assert_eq!(first.diff_iter(&second).count(), 0);
        assert!(second.content().iter().all(|cell| !matches!(
            cell.diff_option,
            ratatui::buffer::CellDiffOption::AlwaysUpdate
        )));
    }

    #[tokio::test]
    async fn a_live_delta_does_not_dirty_the_whole_message_viewport() {
        let mut app = App::new();
        let mut transcript_cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 24);
        let mut before = Buffer::empty(area);
        let mut after = Buffer::empty(area);

        app.state.begin_stream();
        render_app_for_test(&mut app, area, &mut before, &mut transcript_cache);
        app.state
            .apply_stream_event(&mimir_agent::events::StreamEvent::TextDelta {
                index: 0,
                text: "x".to_string(),
            });
        render_app_for_test(&mut app, area, &mut after, &mut transcript_cache);

        let changed = before.diff_iter(&after).count();
        assert!(changed > 0);
        assert!(changed < usize::from(area.width) * usize::from(area.height) / 2);
    }

    #[tokio::test]
    async fn render_app_startup_splash_has_exact_ordered_rows_and_clipping() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 100, 26);
        let mut buffer = Buffer::empty(area);
        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let banner = include_str!("../../assets/mimir-banner.txt")
            .trim_end_matches('\n')
            .lines()
            .map(|row| format!("  {row:<98}"))
            .collect::<Vec<_>>();
        for (visible_offset, source_offset) in (2..8).enumerate() {
            let row = 1 + u16::try_from(visible_offset).expect("visible banner row");
            assert_eq!(
                row_text(&buffer, area, row),
                banner[source_offset],
                "clipped banner source row {source_offset}"
            );
        }
        assert_eq!(
            row_text(&buffer, area, 7),
            " ".repeat(100),
            "banner-to-metadata gap"
        );
        let metadata = row_text(&buffer, area, 8);
        let version = format!(
            "mimir coding agent  ●  version: v{}  ●  dir: ",
            env!("CARGO_PKG_VERSION")
        );
        assert!(
            metadata.trim_start().starts_with(&version),
            "exact metadata ordering: {metadata:?}"
        );
        assert!(!metadata.contains("model:"), "unset model is omitted");
        assert_eq!(
            row_text(&buffer, area, 9),
            " ".repeat(100),
            "metadata-to-command gap"
        );
        for (offset, expected) in [
            "  / available commands",
            "  @ search for a file or a folder",
            "  ! shell command",
            "  ? show help",
        ]
        .iter()
        .enumerate()
        {
            let row = 10 + u16::try_from(offset).expect("command row");
            assert_eq!(
                row_text(&buffer, area, row),
                format!("{expected:<100}"),
                "command row {offset}"
            );
        }
        assert_eq!(
            buffer[(5, 1)].fg,
            theme::accent_color(),
            "logo role at first surviving banner row"
        );
        assert_eq!(
            buffer[(2, 10)].fg,
            theme::link_color(),
            "first command symbol role"
        );
        assert_eq!(
            row_text(&buffer, area, 14),
            " ".repeat(100),
            "splash clipping boundary after commands"
        );
    }

    #[tokio::test]
    async fn startup_splash_cache_refreshes_after_theme_switch() {
        theme::set_active_theme(theme::DEFAULT_THEME_NAME).expect("default theme should load");
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 100, 26);

        let mut default_buffer = Buffer::empty(area);
        render_app_for_test(&mut app, area, &mut default_buffer, &mut cache);
        let default_slash_fg = default_buffer[(5, 2)].fg;

        theme::set_active_theme("github-light").expect("builtin theme should load");
        let mut themed_buffer = Buffer::empty(area);
        render_app_for_test(&mut app, area, &mut themed_buffer, &mut cache);

        assert_eq!(themed_buffer[(5, 2)].fg, theme::accent_color());
        assert_ne!(themed_buffer[(5, 2)].fg, default_slash_fg);

        theme::set_active_theme(theme::DEFAULT_THEME_NAME).expect("default theme should load");
    }

    #[tokio::test]
    async fn render_app_shows_startup_model_without_provider_prefix() {
        let mut app = App::new();
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"), true);
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 180, 26);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let metadata_row = (0..area.height)
            .map(|row| row_text(&buffer, area, row))
            .find(|row| row.contains("model:"))
            .expect("startup metadata row");
        assert!(metadata_row.contains("model: anthropic/claude-sonnet-4.5"));
        assert!(!metadata_row.contains("openrouter/"));
        assert!(!metadata_row.contains("custom/"));
    }

    #[tokio::test]
    async fn render_app_keeps_startup_commands_visible_at_standard_height() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 100, 24);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let text = buffer_text(&buffer);
        let version = format!("version: v{}", env!("CARGO_PKG_VERSION"));
        assert!(text.contains(&version));
        assert!(text.contains("dir:"));
        assert!(text.contains("/ available commands"));
        assert!(text.contains("@ search for a file or a folder"));
        assert!(text.contains("! shell command"));
        assert!(text.contains("? show help"));
    }

    #[tokio::test]
    async fn render_app_shows_startup_context_and_project_skills() {
        let temp = tempfile::tempdir().expect("temp dir");
        std::fs::write(temp.path().join("AGENTS.md"), "Use focused tests.")
            .expect("write AGENTS.md");
        let skill_dir = temp.path().join(".mimir/skills/ms-rust");
        std::fs::create_dir_all(&skill_dir).expect("create skill dir");
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: ms-rust\ndescription: Rust guidance\n---\n\n# Rust",
        )
        .expect("write skill");
        let mut app = app_for_cwd(temp.path());
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 120, 28);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let text = buffer_text(&buffer);
        assert!(text.contains("[Context]"));
        assert!(text.contains("AGENTS.md"));
        assert!(text.contains("[Skills]"));
        assert!(text.contains("ms-rust"));
        let help_row = (0..area.height)
            .find(|row| row_text(&buffer, area, *row).contains("? show help"))
            .expect("help row");
        let context_row = (0..area.height)
            .find(|row| row_text(&buffer, area, *row).contains("[Context]"))
            .expect("context row");
        let skills_row = (0..area.height)
            .find(|row| row_text(&buffer, area, *row).contains("[Skills]"))
            .expect("skills row");
        assert_eq!(context_row, help_row + 2);
        assert!(row_is_blank(&buffer, area, help_row + 1));
        assert!(skills_row > context_row);
        assert!(row_is_blank(&buffer, area, skills_row - 1));
    }

    #[tokio::test]
    async fn render_app_keeps_startup_splash_before_transcript_content() {
        let mut app = App::new();
        app.state.push_user("hello");
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 100, 26);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let text = buffer_text(&buffer);
        assert!(text.contains("hello"));
        assert!(text.contains("mimir coding agent"));
        assert!(text.contains("/ available commands"));
        let commands_row = (0..area.height)
            .find(|row| row_text(&buffer, area, *row).contains("? show help"))
            .expect("commands row");
        let user_row = (0..area.height)
            .find(|row| row_text(&buffer, area, *row).contains("> hello"))
            .expect("user row");
        assert!(user_row > commands_row);
        assert!(row_is_blank(&buffer, area, user_row - 1));
        assert!(row_is_blank(&buffer, area, user_row - 2));
    }

    #[tokio::test]
    async fn render_app_resets_every_root_cell_before_painting() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 40, 8);
        let mut buffer = Buffer::empty(area);
        for cell in &mut buffer.content {
            cell.set_symbol("界");
            cell.set_fg(ratatui::style::Color::Red);
            cell.set_bg(ratatui::style::Color::Blue);
            cell.set_style(Style::default().add_modifier(
                ratatui::style::Modifier::DIM | ratatui::style::Modifier::CROSSED_OUT,
            ));
        }

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        assert!(buffer.content.iter().all(|cell| cell.symbol() != "界"));
        assert!(buffer.content.iter().all(|cell| {
            !cell
                .modifier
                .intersects(ratatui::style::Modifier::DIM | ratatui::style::Modifier::CROSSED_OUT)
        }));
        assert!(buffer.content.iter().all(|cell| cell.bg == app_bg()
            || cell.bg == theme::chrome_bg()
            || cell.bg == theme::highlight_bg()
            || cell.bg == theme::accent_color()));
    }

    #[tokio::test]
    async fn render_app_places_todos_above_prompt() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![mimir_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                active_form: "Map repository".to_string(),
                status: mimir_tools::status_update::StatusItemStatus::InProgress,
                blocked_by: vec![],
            }]);
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 10);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("1 task (0 done, 1 in progress, 0 open)"));
        assert!(text.contains("▪ #1 Map repository"));
        assert!(text.contains("Ask anything…"));
        assert!(!text.contains("mimir coding agent"));
    }

    #[tokio::test]
    async fn visible_agents_widget_keeps_compact_tasks_summary() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![mimir_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                active_form: "Map repository".to_string(),
                status: mimir_tools::status_update::StatusItemStatus::InProgress,
                blocked_by: vec![],
            }]);

        app.state.begin_parent_agent_execution();
        app.state.stats.cumulative_input_tokens = 4_100;
        app.state.stats.cumulative_output_tokens = 1_200;
        insert_running_subagent(&app, "Find auth files");
        let area = Rect::new(0, 0, 80, 16);
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let tasks = prepared
            .scene
            .surfaces
            .iter()
            .find(|surface| surface.stable_id == "work-status")
            .expect("compact tasks scene");
        let agents = prepared
            .scene
            .surfaces
            .iter()
            .find(|surface| surface.stable_id == "active-subagents")
            .expect("agent scene");
        assert_eq!(tasks.area.height, 1);
        assert_eq!(
            prepared.areas.above_composer.map(|area| area.height),
            Some(3)
        );
        let text = buffer_text(&buffer);
        assert!(text.contains("1 task (0 done, 1 in progress, 0 open)"));
        assert!(text.contains("#1 Map repository"));
        assert!(text.contains("∗ #1 Map repository"), "{text}");
        assert!(!text.contains("↑ 4.1k ↓ 1.2k"));
        assert!(text.contains("● Agents"));
        assert!(text.contains("Find auth"), "{text}");
        let tasks_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("1 task"))
            .expect("tasks summary");
        let agents_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Agents"))
            .expect("agents title");
        assert_eq!(u16::try_from(tasks.area.y).unwrap(), tasks_row);
        assert_eq!(u16::try_from(agents.area.y).unwrap(), agents_row);
        assert!(tasks_row < agents_row);
    }

    #[test]
    fn inline_command_menu_owns_rows_above_composer() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![mimir_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                active_form: "Map repository".to_string(),
                status: mimir_tools::status_update::StatusItemStatus::InProgress,
                blocked_by: vec![],
            }]);
        insert_running_subagent(&app, "Hidden while commands are open");
        app.state.view.overlay = crate::state::Overlay::CommandMenu(Box::new(
            crate::commands::CommandPalette::inline(crate::commands::test_command_snapshot()),
        ));
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let area = Rect::new(0, 0, 80, 16);
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        assert!(prepared.areas.above_composer.is_none());
        assert!(prepared.scene.surfaces.iter().all(|surface| {
            surface.stable_id != "work-status" && surface.stable_id != "active-subagents"
        }));
        let menu = prepared.areas.inline_menu.expect("reserved command menu");
        assert_eq!(menu.bottom(), prepared.areas.input.top());
        let text = buffer_text(&buffer);
        assert!(!text.contains("Map repository"), "{text}");
        assert!(!text.contains("Agents"), "{text}");
        assert!(text.contains("/sessions"), "{text}");
    }

    #[tokio::test]
    async fn narrow_agents_layout_does_not_overlap_composer() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![mimir_tools::status_update::StatusItem {
                step: "A status row that the widget replaces".to_string(),
                active_form: "A status row that the widget replaces".to_string(),
                status: mimir_tools::status_update::StatusItemStatus::InProgress,
                blocked_by: vec![],
            }]);
        insert_running_subagent(
            &app,
            "A long background description that must fit a narrow terminal",
        );
        let area = Rect::new(0, 0, 36, 12);
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let tasks = prepared
            .scene
            .surfaces
            .iter()
            .find(|surface| surface.stable_id == "work-status")
            .expect("compact tasks scene");
        let agents = prepared
            .scene
            .surfaces
            .iter()
            .find(|surface| surface.stable_id == "active-subagents")
            .expect("agent scene");
        assert_eq!(prepared.areas.messages.bottom() + 1, tasks.area.y);
        assert!(row_is_blank(
            &buffer,
            area,
            prepared.areas.messages.bottom()
        ));
        assert_eq!(tasks.area.y + tasks.area.height, agents.area.y);
        let composer_status = prepared
            .areas
            .composer_status
            .expect("composer status area");
        assert_eq!(agents.area.y + agents.area.height, composer_status.top());
        assert_eq!(composer_status.bottom(), prepared.areas.input.top());
        assert!(prepared.areas.input.bottom() <= area.bottom());
        let agents_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Agents"))
            .expect("agent widget title");
        let prompt_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Ask anything…"))
            .expect("prompt placeholder");
        assert!(agents_row < prompt_row);
        let tasks_text = row_text(&buffer, area, tasks.area.y);
        assert!(
            tasks_text.trim_start().starts_with("1 task"),
            "{tasks_text}"
        );
    }

    #[tokio::test]
    async fn render_app_places_working_lifecycle_in_pre_editor_status() {
        let mut app = App::new();
        app.state.begin_stream();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 100, 12);
        let mut buffer = Buffer::empty(area);

        let mut prompt_cache = PromptRenderCache::default();
        let prepared = prepare_app_view(&mut app, area, &mut cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let composer_status = prepared
            .areas
            .composer_status
            .expect("normal composer should reserve status row");
        assert_eq!(composer_status.bottom(), prepared.areas.input.top());
        assert!(row_text(&buffer, area, composer_status.y).contains("Working"));
        assert!(row_text(&buffer, area, composer_status.y).contains("no model"));
        assert!(
            (prepared.areas.input.y..prepared.areas.input.bottom())
                .any(|row| row_text(&buffer, area, row).contains("Ask anything…"))
        );
    }

    #[tokio::test]
    async fn render_app_leaves_blank_row_between_transcript_and_idle_prompt() {
        let mut app = App::new();
        app.state.push_user("hello");
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 12);
        let mut buffer = Buffer::empty(area);

        let mut prompt_cache = PromptRenderCache::default();
        let prepared = prepare_app_view(&mut app, area, &mut cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let composer_status = prepared.areas.composer_status.expect("composer status");
        let gap_row = composer_status.y.saturating_sub(1);
        assert_eq!(prepared.areas.input.y, composer_status.bottom());
        assert_eq!(
            composer_status.y,
            prepared.areas.messages.y + prepared.areas.messages.height + 1
        );
        assert!(row_is_blank(&buffer, area, gap_row));
    }

    #[tokio::test]
    async fn render_app_keeps_composer_status_above_prompt_and_header_at_top() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 12);
        let mut buffer = Buffer::empty(area);

        let mut prompt_cache = PromptRenderCache::default();
        let prepared = prepare_app_view(&mut app, area, &mut cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let status = prepared.areas.composer_status.expect("composer status");
        assert_eq!(prepared.areas.header.y, area.y);
        assert_eq!(prepared.areas.header.height, 1);
        assert_eq!(status.bottom(), prepared.areas.input.top());
        assert_eq!(buffer[(status.x, status.y)].bg, app_bg());
        assert!(row_text(&buffer, area, prepared.areas.header.y).contains("↑0 ↓0"));
        assert!(!row_text(&buffer, area, prepared.areas.header.y).contains("no model"));
        assert!(row_text(&buffer, area, status.y).contains("no model"));
        assert!(!row_text(&buffer, area, status.y).contains("↑0 ↓0"));
    }

    #[test]
    fn root_composer_app_area_spec_layout_matrix() {
        let cases = [
            (
                "normal composer",
                Rect::new(0, 0, 80, 12),
                AppAreaSpec {
                    inline_menu_height: 0,
                    host_slots: mimir_plugin::HostSlotHeights::default(),
                    prompt_height: PROMPT_HEIGHT,
                    inline_prompt_visible: false,
                },
            ),
            (
                "work status with transcript gap",
                Rect::new(0, 0, 80, 12),
                AppAreaSpec {
                    inline_menu_height: 0,
                    host_slots: mimir_plugin::HostSlotHeights {
                        above_composer: 3,
                        ..mimir_plugin::HostSlotHeights::default()
                    },
                    prompt_height: PROMPT_HEIGHT,
                    inline_prompt_visible: false,
                },
            ),
            (
                "full-width chooser",
                Rect::new(0, 0, 80, 14),
                AppAreaSpec {
                    inline_menu_height: 0,
                    host_slots: mimir_plugin::HostSlotHeights::default(),
                    prompt_height: 7,
                    inline_prompt_visible: true,
                },
            ),
        ];
        for (case, area, spec) in cases {
            let areas = app_areas(area, spec);
            assert_eq!(areas.header, Rect::new(1, 0, 78, 1), "{case}: header");
            if case == "normal composer" {
                let panel = areas.composer_panel.expect("normal composer panel");
                let status = areas.composer_status.expect("normal composer status");
                let help = areas.composer_help.expect("normal composer help");
                assert_eq!(
                    status.bottom(),
                    areas.input.top(),
                    "{case}: status before input"
                );
                assert_eq!(
                    areas.input.bottom(),
                    help.top(),
                    "{case}: input before help"
                );
                assert_eq!(
                    panel,
                    Rect::new(0, status.y, 80, PROMPT_HEIGHT + 2),
                    "{case}: panel geometry"
                );
                assert_eq!(
                    (areas.input.x, areas.input.width),
                    (1, 78),
                    "{case}: inset input"
                );
            } else if case == "work status with transcript gap" {
                let work = areas.above_composer.expect("host slot");
                let status = areas.composer_status.expect("composer status");
                assert_eq!(
                    work.y,
                    areas.messages.bottom() + 1,
                    "{case}: blank transcript gap"
                );
                assert_eq!(status.y, work.bottom(), "{case}: status ordering");
                assert_eq!(areas.input.y, status.bottom(), "{case}: input ordering");
            } else {
                assert_eq!(
                    areas.input,
                    Rect::new(0, areas.messages.bottom() + 1, 80, 7),
                    "{case}: chooser geometry"
                );
                assert!(areas.composer_status.is_none(), "{case}: no status");
                assert!(areas.composer_panel.is_none(), "{case}: no panel");
                assert!(areas.composer_help.is_none(), "{case}: no generic help");
            }
        }
    }

    #[tokio::test]
    async fn plan_review_renders_actions_above_prompt() {
        let mut app = App::new();
        app.state.set_input_mode(crate::state::InputMode::Plan);
        app.state.plan.start_session("session-a");
        app.state
            .plan
            .review_submitted_plan(crate::plan::PlanDocument::new(
                "session-a".to_string(),
                "ship-feature".to_string(),
                "plan.md".into(),
                None,
                "# Requirements\nNeed it".to_string(),
            ));
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 20);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let action_title_row = (area.y..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Plan is ready"))
            .expect("plan action title should render");
        let prompt_row = (area.y..area.bottom())
            .find(|row| {
                let text = row_text(&buffer, area, *row);
                text.contains("> ") && text.contains("What are we planning?")
            })
            .expect("plan prompt should render");

        assert!(prompt_row > action_title_row);
        assert!(row_is_blank(&buffer, area, prompt_row.saturating_sub(2)));
    }

    #[tokio::test]
    async fn transcript_controls_stay_full_width_without_generic_composer_help() {
        let mut app = App::new();
        app.state.insert_str("draft");
        app.state.open_latest_assistant_transcript();
        let area = Rect::new(0, 0, 80, 12);
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        assert!(prepared.areas.composer_panel.is_none());
        assert!(prepared.areas.composer_help.is_none());
        assert_eq!(prepared.areas.input.x, area.x);
        assert_eq!(prepared.areas.input.width, area.width);
        let text = buffer_text(&buffer);
        assert!(text.contains("Esc to exit"));
        assert!(text.contains("Ctrl+N to show more"));
        assert!(!text.contains("Enter send"));
        assert!(!text.contains("Shift+Enter newline"));
    }

    #[tokio::test]
    async fn mention_picker_reserves_rows_and_touches_input() {
        let mut app = App::new();
        app.state.prompt.insert_str("@");
        let token = app
            .state
            .prompt
            .active_reference_token()
            .expect("active mention token");
        app.state.mentions.open_or_update(token);
        let area = Rect::new(0, 0, 60, 14);
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let menu = prepared.areas.inline_menu.expect("mention menu");
        assert!(prepared.areas.composer_status.is_none());
        assert_eq!(menu.bottom(), prepared.areas.input.top());
        assert!(!row_text(&buffer, area, menu.y).contains("no model"));
        assert_eq!(buffer[(menu.x, menu.y)].bg, app_bg());
    }

    #[tokio::test]
    async fn slash_menu_reserves_rows_and_touches_input() {
        let mut app = App::new();
        app.state.view.overlay = crate::state::Overlay::CommandMenu(Box::new(
            crate::commands::CommandPalette::inline(crate::commands::test_command_snapshot()),
        ));
        let area = Rect::new(0, 0, 60, 14);
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let menu = prepared.areas.inline_menu.expect("slash menu");
        assert!(prepared.areas.composer_status.is_none());
        assert_eq!(menu.bottom(), prepared.areas.input.top());
        let menu_text = (menu.top()..menu.bottom())
            .map(|row| row_text(&buffer, area, row))
            .collect::<String>();
        assert!(!menu_text.contains("no model"), "{menu_text:?}");
        assert!(!menu_text.trim().is_empty(), "{menu_text:?}");
    }

    #[tokio::test]
    async fn tiny_terminal_composer_clipping_matrix() {
        let cases = [
            ("single cell", Rect::new(0, 0, 1, 1), vec![" "]),
            (
                "two by three",
                Rect::new(0, 0, 2, 3),
                vec!["  ", "  ", "  "],
            ),
            (
                "eight by four",
                Rect::new(0, 0, 8, 4),
                vec!["  ↑0 ↓0 ", "   cli  ", "        ", " ┌─>  ┐ "],
            ),
        ];
        for (case, area, expected_rows) in cases {
            let mut app = App::new();
            let mut cache = TranscriptRenderCache::default();
            let mut first = Buffer::empty(area);
            render_app_for_test(&mut app, area, &mut first, &mut cache);
            let actual = (area.top()..area.bottom())
                .map(|row| row_text(&first, area, row))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected_rows, "{case}: deterministic clipping");
            assert_eq!(
                first.content.len(),
                usize::from(area.width) * usize::from(area.height),
                "{case}: every cell in bounds"
            );
            let mut second = Buffer::empty(area);
            render_app_for_test(&mut app, area, &mut second, &mut cache);
            assert_eq!(first, second, "{case}: stable repaint");
        }
    }

    #[tokio::test]
    async fn render_app_hides_work_status_in_plan_view() {
        let mut app = App::new();
        app.state.plan.start_session("session-a");
        app.state
            .set_status_items(vec![mimir_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                active_form: "Map repository".to_string(),
                status: mimir_tools::status_update::StatusItemStatus::InProgress,
                blocked_by: vec![],
            }]);
        app.state.plan.set_document(crate::plan::PlanDocument::new(
            "session-a".to_string(),
            "ship-feature".to_string(),
            "plan.md".into(),
            None,
            "# Requirements\nNeed it".to_string(),
        ));
        app.state.plan.open_view();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 12);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("Plan · ship-feature"));
        assert!(!text.contains("1 task (0 done, 1 in progress, 0 open)"));
        assert!(!text.contains("▪ #1 Map repository"));
    }
}
