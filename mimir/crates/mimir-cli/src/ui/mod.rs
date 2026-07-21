mod action_chooser;
pub(crate) mod clipboard;
mod file_reference;
mod highlight;
mod hyperlink;
mod inline_menu;
mod layout;
mod markdown;
mod overlays;
mod plan_view;
mod prompt;
mod splash;
mod status;
mod status_band;
pub(crate) mod subagents;
pub(crate) mod terminal;
mod text;
pub(crate) mod theme;
mod transcript;

use ratatui::{
    buffer::{Buffer, CellDiffOption},
    layout::{Constraint, Layout, Rect},
    style::Style,
    widgets::{Paragraph, Widget},
};

use crate::app::App;
use crate::state::SelectionSnapshot;

use self::file_reference::render_mention_picker;
use self::layout::{STATUS_HEIGHT, inset_x};
use self::overlays::render_overlay;
use self::plan_view::{
    PreparedPlanView, prepare_plan_view, prepare_plan_view_readonly, render_plan_view,
};
use self::prompt::{
    PromptRenderCache, prompt_area_height_cached, prompt_area_uses_full_width, prompt_area_width,
    render_prompt_area_cached,
};
use self::status::{render_status_area, render_working_status_area};
use self::status_band::{MAX_STATUS_HEIGHT, render_compact_status, render_status_band};
use self::theme::{app_bg, text_color, text_selection_style};
use self::transcript::{
    PreparedTranscriptViewport, TranscriptRenderCache, prepare_transcript_viewport,
    transcript_total_height,
};

const WORKING_TOP_GAP_HEIGHT: u16 = 1;
const WORKING_PROMPT_GAP_HEIGHT: u16 = 1;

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
    messages: Rect,
    work_status: Option<Rect>,
    working_status: Option<Rect>,
    agents: Option<Rect>,
    input: Rect,
    status: Rect,
}

pub(crate) struct PreparedAppFrame {
    areas: AppAreas,
    agents: Option<subagents::PreparedAgentsWidget>,
    content: PreparedContent,
}

enum PreparedContent {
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
    let (areas, agents) = prepare_app_layout(app, area, prompt_cache);
    app.state.view.messages_area = Some(areas.messages);
    app.state.view.root_area = Some(areas.root);

    let content = if app.state.plan.is_view_open() {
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

    PreparedAppFrame {
        areas,
        agents,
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

pub(crate) fn mark_input_and_streaming_transcript_for_repaint(
    app: &App,
    prepared: &PreparedAppFrame,
    buffer: &mut Buffer,
) {
    mark_area_for_repaint(prepared.areas.input, buffer);
    if app.state.view.is_streaming {
        mark_area_for_repaint(prepared.areas.messages, buffer);
    }
}

fn mark_area_for_repaint(area: Rect, buffer: &mut Buffer) {
    let area = area.intersection(buffer.area);
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            if let Some(cell) = buffer.cell_mut((x, y))
                && cell.diff_option == CellDiffOption::None
            {
                cell.set_diff_option(CellDiffOption::AlwaysUpdate);
            }
        }
    }
}

fn render_app(
    app: &App,
    prepared: &PreparedAppFrame,
    prompt_cache: &mut PromptRenderCache,
    buf: &mut Buffer,
) {
    buf.set_style(
        prepared.areas.root,
        Style::default().fg(text_color()).bg(app_bg()),
    );

    match &prepared.content {
        PreparedContent::Plan(plan) => {
            render_plan_view(app, plan, buf);
            render_prepared_agents(prepared, buf);
            render_optional_working_status(app, prepared.areas.working_status, buf);
            render_prompt_area_cached(app, prepared.areas.input, prompt_cache, buf);
            render_status_area(app, prepared.areas.status, buf);
            render_mention_picker(
                &app.state.mentions,
                prepared.areas.root,
                prepared.areas.input,
                buf,
            );
            render_overlay(
                &app.state.view.overlay,
                prepared.areas.root,
                prepared.areas.input,
                true,
                buf,
            );
        }
        PreparedContent::Transcript(messages) => {
            render_app_parts(app, messages, prepared, prompt_cache, buf);
        }
    }
}

fn prepare_app_view_readonly(
    app: &App,
    area: Rect,
    transcript_cache: &mut TranscriptRenderCache,

    prompt_cache: &mut PromptRenderCache,
) -> PreparedAppFrame {
    let (areas, agents) = prepare_app_layout(app, area, prompt_cache);

    let content = if app.state.plan.is_view_open() {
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
        agents,
        content,
    }
}

fn prepare_app_layout(
    app: &App,
    area: Rect,
    prompt_cache: &mut PromptRenderCache,
) -> (AppAreas, Option<subagents::PreparedAgentsWidget>) {
    let prompt_full_width = prompt_area_uses_full_width(app);
    let prompt_width = prompt_area_width(area.width, prompt_full_width);
    let agents = subagents::prepare(app, area);
    let full_status_height = work_status_height(app);
    let work_status_height = if agents.is_some() && full_status_height > 0 {
        1
    } else {
        full_status_height
    };
    let working_status_visible = app.state.view.is_streaming || app.is_compressing_context();
    let prompt_gap_height = idle_prompt_gap_height(
        work_status_height,
        prompt_full_width,
        working_status_visible,
    );
    let areas = app_areas(
        area,
        AppAreaSpec {
            work_status_height,
            agents_height: agents
                .as_ref()
                .map_or(0, subagents::PreparedAgentsWidget::height),
            prompt_gap_height,
            prompt_height: prompt_area_height_cached(app, prompt_width, prompt_cache),
            prompt_full_width,
            working_status_visible,
            inline_prompt_visible: prompt_full_width,
        },
    );
    (areas, agents)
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

    render_optional_work_status(app, areas.work_status, prepared.agents.is_some(), buf);
    render_prepared_agents(prepared, buf);
    render_optional_working_status(app, areas.working_status, buf);
    render_prompt_area_cached(app, areas.input, prompt_cache, buf);
    render_status_area(app, areas.status, buf);
    render_mention_picker(&app.state.mentions, areas.root, areas.input, buf);
    render_overlay(&app.state.view.overlay, areas.root, areas.input, true, buf);
}

fn render_prepared_agents(prepared: &PreparedAppFrame, buf: &mut Buffer) {
    if let Some(agents) = &prepared.agents {
        agents.render(prepared.areas.agents, buf);
    }
}

fn render_optional_work_status(app: &App, area: Option<Rect>, compact: bool, buf: &mut Buffer) {
    if let Some(area) = area {
        if compact {
            render_compact_status(&app.state.status, area, buf);
        } else {
            render_status_band(&app.state.status, area, buf);
        }
    }
}

fn render_optional_working_status(app: &App, area: Option<Rect>, buf: &mut Buffer) {
    if let Some(area) = area {
        render_working_status_area(app, area, buf);
    }
}

fn work_status_height(app: &App) -> u16 {
    if app.state.plan.is_view_open() {
        0
    } else {
        app.state.status.visible_height(MAX_STATUS_HEIGHT)
    }
}

const fn idle_prompt_gap_height(
    work_status_height: u16,
    prompt_full_width: bool,
    working_status_visible: bool,
) -> u16 {
    if work_status_height == 0 && !prompt_full_width && !working_status_visible {
        1
    } else {
        0
    }
}

#[derive(Debug, Clone, Copy)]
struct AppAreaSpec {
    work_status_height: u16,
    agents_height: u16,
    prompt_gap_height: u16,
    prompt_height: u16,
    prompt_full_width: bool,
    working_status_visible: bool,
    inline_prompt_visible: bool,
}

fn app_areas(area: Rect, spec: AppAreaSpec) -> AppAreas {
    let AppAreaSpec {
        work_status_height,
        agents_height,
        prompt_gap_height,
        prompt_height,
        prompt_full_width,
        working_status_visible,
        inline_prompt_visible,
    } = spec;
    let mut constraints = vec![Constraint::Min(1)];
    if work_status_height > 0 {
        constraints.push(Constraint::Length(work_status_height));
    }
    if agents_height > 0 {
        constraints.push(Constraint::Length(agents_height));
    }
    if working_status_visible {
        constraints.extend([
            Constraint::Length(WORKING_TOP_GAP_HEIGHT),
            Constraint::Length(STATUS_HEIGHT),
            Constraint::Length(WORKING_PROMPT_GAP_HEIGHT),
        ]);
    } else {
        if work_status_height > 0 {
            constraints.push(Constraint::Length(1));
        }
        if prompt_gap_height > 0 {
            constraints.push(Constraint::Length(prompt_gap_height));
        }
    }
    constraints.push(Constraint::Length(prompt_height));
    if !inline_prompt_visible {
        constraints.push(Constraint::Length(STATUS_HEIGHT));
    }
    let chunks = Layout::vertical(constraints).split(area);
    let messages = chunks[0];
    let mut index = 1;
    let work_status = if work_status_height > 0 {
        let area = chunks[index];
        index += 1;
        Some(inset_x(area, 1))
    } else {
        None
    };
    let agents = if agents_height > 0 {
        let area = chunks[index];
        index += 1;
        Some(inset_x(area, 1))
    } else {
        None
    };
    let working_status = if working_status_visible {
        index += 1;
        let area = chunks[index];
        index += 2;
        Some(inset_x(area, 1))
    } else {
        if work_status_height > 0 {
            index += 1;
        }
        if prompt_gap_height > 0 {
            index += 1;
        }
        None
    };
    let input_area = chunks[index];
    let input = if prompt_full_width {
        input_area
    } else {
        inset_x(input_area, 1)
    };
    let status = if inline_prompt_visible {
        Rect::new(area.x, input_area.bottom(), area.width, 0)
    } else {
        chunks[index + 1]
    };

    AppAreas {
        root: area,
        messages: inset_x(messages, 1),
        work_status,
        working_status,
        agents,
        input,
        status: inset_x(status, 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ConfigStore;
    use crate::llm::connection::Connection;
    use crate::session::SessionConfig;
    use crate::ui::layout::PROMPT_HEIGHT;
    use cersei_provider::registry::{AuthStore, ModelSpec, ProviderRegistry};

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
        let session_config = SessionConfig::with_id(cwd, cersei_memory::new_session_id());
        App::new_with_config_store(
            crate::app::events::EventHandler::new_for_test(),
            session_config,
            ConfigStore::for_test(),
            Vec::new(),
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
        app.subagents
            .insert_snapshot_for_test(crate::subagents::runs::SubagentSnapshot {
                id: "agent-ui-test".to_string(),
                nickname: "Atlas".to_string(),
                agent: "explore".to_string(),
                model: String::new(),
                description: description.to_string(),
                status: crate::subagents::runs::SubagentStatus::Running,
                background: true,
                parent_tool_call_id: None,
                turns: 3,
                timeout: std::time::Duration::from_mins(30),
                remaining: std::time::Duration::from_mins(15),
                phase: "implement".to_string(),
                tool_uses: 2,
                tokens: 12_400,
                context_percent: 8.0,
                compactions: 0,
                elapsed: std::time::Duration::from_secs(4),
                activity: "searching".to_string(),
            });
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

    fn has_cell_with_fg(buffer: &Buffer, symbol: &str, fg: ratatui::style::Color) -> bool {
        buffer
            .content
            .iter()
            .any(|cell| cell.symbol() == symbol && cell.fg == fg)
    }

    #[tokio::test]
    async fn streaming_marks_transcript_and_input_cells_for_repaint() {
        let mut app = App::new();
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);

        app.state.begin_stream();
        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);
        let forced_width = std::num::NonZeroU16::new(3).expect("forced width is non-zero");
        let forced_cell = (prepared.areas.messages.x, prepared.areas.messages.y);
        buffer[forced_cell].set_diff_option(CellDiffOption::ForcedWidth(forced_width));
        mark_input_and_streaming_transcript_for_repaint(&app, &prepared, &mut buffer);

        assert_eq!(
            buffer[forced_cell].diff_option,
            CellDiffOption::ForcedWidth(forced_width)
        );

        for y in prepared.areas.messages.top()..prepared.areas.messages.bottom() {
            for x in prepared.areas.messages.left()..prepared.areas.messages.right() {
                if (x, y) != forced_cell {
                    assert_eq!(buffer[(x, y)].diff_option, CellDiffOption::AlwaysUpdate);
                }
            }
        }
        for y in prepared.areas.input.top()..prepared.areas.input.bottom() {
            for x in prepared.areas.input.left()..prepared.areas.input.right() {
                assert_eq!(buffer[(x, y)].diff_option, CellDiffOption::AlwaysUpdate);
            }
        }
        assert_eq!(
            buffer[(prepared.areas.status.x, prepared.areas.status.y)].diff_option,
            CellDiffOption::None
        );
    }

    #[tokio::test]
    async fn completed_shell_frame_still_marks_input_cells_for_repaint() {
        let mut app = App::new();
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);

        app.state.begin_stream();
        app.state
            .push_shell_transcript("printf done", "done", false, None);
        app.state.view.finish_stream("Shell completed");
        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);
        mark_input_and_streaming_transcript_for_repaint(&app, &prepared, &mut buffer);

        assert!(!app.state.view.is_streaming);
        for y in prepared.areas.input.top()..prepared.areas.input.bottom() {
            for x in prepared.areas.input.left()..prepared.areas.input.right() {
                assert_eq!(buffer[(x, y)].diff_option, CellDiffOption::AlwaysUpdate);
            }
        }
        assert_eq!(
            buffer[(prepared.areas.messages.x, prepared.areas.messages.y)].diff_option,
            CellDiffOption::None
        );
    }

    #[tokio::test]
    async fn render_app_shows_startup_splash_for_empty_session() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 100, 26);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let text = buffer_text(&buffer);
        let version = format!("version: v{}", env!("CARGO_PKG_VERSION"));
        assert!(text.contains("mimir coding agent"));
        assert!(text.contains(&version));
        assert!(text.contains("dir:"));
        assert!(!text.contains("model:"));
        assert!(text.contains("/ available commands"));
        assert!(text.contains("@ search for a file or a folder"));
        assert!(text.contains("! shell command"));
        assert!(text.contains("? show help"));
        assert!(text.contains("Type a prompt and press Enter"));
        assert!(!text.contains("abhinand"));
        assert!(!text.contains("other-setup"));
        for row in 0_u16..1 {
            assert_eq!(buffer[(2, row)].symbol(), " ");
        }
        assert_eq!(buffer[(1, 1)].symbol(), " ");
        assert_eq!(buffer[(5, 1)].symbol(), "/");
        assert_eq!(buffer[(5, 1)].fg, theme::accent_color());
        assert!(has_cell_with_fg(
            &buffer,
            "/",
            theme::info_highlight_color()
        ));
        for symbol in ["/", "@", "!", "?"] {
            assert!(has_cell_with_fg(&buffer, symbol, theme::link_color()));
        }
    }

    #[tokio::test]
    async fn startup_splash_cache_refreshes_after_theme_switch() {
        theme::set_active_theme(theme::DEFAULT_THEME_NAME).expect("default theme should load");
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 100, 26);

        let mut default_buffer = Buffer::empty(area);
        render_app_for_test(&mut app, area, &mut default_buffer, &mut cache);
        let default_slash_fg = default_buffer[(5, 1)].fg;

        theme::set_active_theme("github-light").expect("builtin theme should load");
        let mut themed_buffer = Buffer::empty(area);
        render_app_for_test(&mut app, area, &mut themed_buffer, &mut cache);

        assert_eq!(themed_buffer[(5, 1)].fg, theme::accent_color());
        assert_ne!(themed_buffer[(5, 1)].fg, default_slash_fg);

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
    async fn render_app_paints_every_root_cell_with_app_background() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 40, 8);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        assert!(buffer.content.iter().all(|cell| cell.bg == app_bg()
            || cell.bg == theme::prompt_bg()
            || cell.bg == theme::accent_color()));
    }

    #[tokio::test]
    async fn render_app_places_todos_above_prompt() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![cersei_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                status: cersei_tools::status_update::StatusItemStatus::InProgress,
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
        assert!(text.contains("Tasks  0/1"));
        assert!(text.contains("● Map repository"));
        assert!(text.contains("Type a prompt and press Enter"));
        assert!(!text.contains("mimir coding agent"));
    }

    #[tokio::test]
    async fn visible_agents_widget_keeps_compact_tasks_summary() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![cersei_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                status: cersei_tools::status_update::StatusItemStatus::InProgress,
            }]);
        insert_running_subagent(&app, "Find auth files");
        let area = Rect::new(0, 0, 80, 16);
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let mut buffer = Buffer::empty(area);

        let prepared = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        assert!(prepared.agents.is_some());
        assert!(prepared.areas.agents.is_some());
        let tasks = prepared.areas.work_status.expect("compact tasks area");
        assert_eq!(tasks.height, 1);
        let text = buffer_text(&buffer);
        assert!(text.contains("Tasks  0/1 · ● Map repository"));
        assert!(text.contains("● Agents"));
        assert!(text.contains("Find auth"), "{text}");
        let tasks_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Tasks"))
            .expect("tasks summary");
        let agents_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Agents"))
            .expect("agents title");
        assert!(tasks_row < agents_row);
    }

    #[test]
    fn hidden_agents_widget_keeps_work_status_layout() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![cersei_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                status: cersei_tools::status_update::StatusItemStatus::InProgress,
            }]);
        insert_running_subagent(&app, "Hidden while commands are open");
        app.state.view.overlay =
            crate::state::Overlay::CommandMenu(Box::new(crate::commands::CommandPalette::inline()));
        let mut transcript_cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();

        let prepared = prepare_app_view(
            &mut app,
            Rect::new(0, 0, 80, 16),
            &mut transcript_cache,
            &mut prompt_cache,
        );

        assert!(prepared.agents.is_none());
        assert!(prepared.areas.agents.is_none());
        assert!(prepared.areas.work_status.is_some());
    }

    #[tokio::test]
    async fn narrow_agents_layout_does_not_overlap_composer() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![cersei_tools::status_update::StatusItem {
                step: "A status row that the widget replaces".to_string(),
                status: cersei_tools::status_update::StatusItemStatus::InProgress,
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

        let agents = prepared.areas.agents.expect("agent widget area");
        let tasks = prepared.areas.work_status.expect("compact tasks area");
        assert_eq!(prepared.areas.messages.bottom(), tasks.top());
        assert_eq!(tasks.bottom(), agents.top());
        assert!(agents.bottom() <= prepared.areas.input.top());
        assert!(prepared.areas.input.bottom() <= prepared.areas.status.top());
        assert!(prepared.areas.status.bottom() <= area.bottom());
        let agents_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Agents"))
            .expect("agent widget title");
        let prompt_row = (area.top()..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Type a prompt"))
            .expect("prompt placeholder");
        assert!(agents_row < prompt_row);
        assert!(buffer_text(&buffer).contains("Tasks  0/1 · ● A status"));
    }

    #[tokio::test]
    async fn render_app_places_working_status_above_prompt() {
        let mut app = App::new();
        app.state.begin_stream();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 12);
        let mut buffer = Buffer::empty(area);

        let mut prompt_cache = PromptRenderCache::default();
        let prepared = prepare_app_view(&mut app, area, &mut cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let working_status = prepared
            .areas
            .working_status
            .expect("streaming should reserve a working status row");
        let status_top_gap = working_status.y.saturating_sub(1);
        let prompt_gap = working_status.y + STATUS_HEIGHT;
        assert_eq!(
            working_status.y,
            prepared.areas.messages.y + prepared.areas.messages.height + 1
        );
        assert_eq!(prepared.areas.input.y, prompt_gap + 1);
        assert_eq!(
            prepared.areas.status.y,
            prepared.areas.input.y + PROMPT_HEIGHT
        );
        assert!(row_is_blank(&buffer, area, status_top_gap));
        assert!(row_is_blank(&buffer, area, prompt_gap));
        assert!(row_text(&buffer, area, working_status.y).contains("Working"));
        assert!(!row_text(&buffer, area, prepared.areas.status.y).contains("Working"));
        assert!(row_text(&buffer, area, prepared.areas.status.y).contains("no model"));
        assert!(
            !(prepared.areas.input.y..prepared.areas.input.bottom())
                .any(|row| row_text(&buffer, area, row).contains("Ctrl-C to cancel"))
        );
        assert!(
            (prepared.areas.input.y..prepared.areas.input.bottom())
                .any(|row| row_text(&buffer, area, row).contains("Type a prompt"))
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

        let gap_row = prepared.areas.input.y.saturating_sub(1);
        assert_eq!(
            prepared.areas.input.y,
            prepared.areas.messages.y + prepared.areas.messages.height + 1
        );
        assert!(row_is_blank(&buffer, area, gap_row));
    }

    #[tokio::test]
    async fn render_app_keeps_footer_separate_from_prompt_surface() {
        let mut app = App::new();
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 12);
        let mut buffer = Buffer::empty(area);

        let mut prompt_cache = PromptRenderCache::default();
        let prepared = prepare_app_view(&mut app, area, &mut cache, &mut prompt_cache);
        render_app(&app, &prepared, &mut prompt_cache, &mut buffer);

        let status = prepared.areas.status;
        assert_eq!(status.y, prepared.areas.input.bottom());
        assert_eq!(status.bottom(), area.bottom());
        assert_eq!(buffer[(status.x, status.y)].bg, app_bg());
        assert!((status.x..status.right()).all(|column| buffer[(column, status.y)].bg == app_bg()));
        assert_ne!(buffer[(status.x, status.y)].symbol(), "▌");
        assert!(row_text(&buffer, area, status.y).contains("↑0 ↓0"));
        assert!(row_text(&buffer, area, status.y).contains("no model"));
    }

    #[test]
    fn app_areas_place_status_below_prompt_without_gap() {
        let areas = app_areas(
            Rect::new(0, 0, 80, 12),
            AppAreaSpec {
                work_status_height: 0,
                agents_height: 0,
                prompt_gap_height: 0,
                prompt_height: PROMPT_HEIGHT,
                prompt_full_width: false,
                working_status_visible: false,
                inline_prompt_visible: false,
            },
        );

        assert!(areas.working_status.is_none());
        assert_eq!(areas.status.y, areas.input.y + PROMPT_HEIGHT);
        assert_eq!(areas.input.x, 1);
        assert_eq!(areas.input.width, 78);
    }

    #[test]
    fn app_areas_leave_blank_row_between_work_status_and_prompt() {
        let areas = app_areas(
            Rect::new(0, 0, 80, 12),
            AppAreaSpec {
                work_status_height: 3,
                agents_height: 0,
                prompt_gap_height: 0,
                prompt_height: PROMPT_HEIGHT,
                prompt_full_width: false,
                working_status_visible: false,
                inline_prompt_visible: false,
            },
        );
        let status = areas.work_status.expect("status should be visible");

        assert_eq!(areas.input.y, status.y + status.height + 1);
        assert_eq!(areas.status.y, areas.input.y + PROMPT_HEIGHT);
    }

    #[test]
    fn app_areas_use_dynamic_full_width_prompt_for_choosers() {
        let chooser_height = 7;
        let areas = app_areas(
            Rect::new(0, 0, 80, 14),
            AppAreaSpec {
                work_status_height: 0,
                agents_height: 0,
                prompt_gap_height: 0,
                prompt_height: chooser_height,
                prompt_full_width: true,
                working_status_visible: false,
                inline_prompt_visible: true,
            },
        );

        assert_eq!(areas.input.x, 0);
        assert_eq!(areas.input.width, 80);
        assert_eq!(areas.input.height, chooser_height);
        assert_eq!(areas.input.y, areas.messages.y + areas.messages.height);
        assert_eq!(areas.status.y, areas.input.y + chooser_height);
        assert_eq!(areas.status.height, 0);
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
            .find(|row| row_text(&buffer, area, *row).contains("Plan >"))
            .expect("plan prompt should render");

        assert!(prompt_row > action_title_row);
        assert!(row_is_blank(&buffer, area, prompt_row.saturating_sub(2)));
    }

    #[tokio::test]
    async fn render_app_hides_work_status_in_plan_view() {
        let mut app = App::new();
        app.state.plan.start_session("session-a");
        app.state
            .set_status_items(vec![cersei_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                status: cersei_tools::status_update::StatusItemStatus::InProgress,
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
        let area = Rect::new(0, 0, 80, 10);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let text = buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect::<String>();
        assert!(text.contains("Plan · ship-feature"));
        assert!(!text.contains("Tasks  0/1"));
        assert!(!text.contains("● Map repository"));
    }
}
