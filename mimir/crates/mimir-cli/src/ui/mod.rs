mod action_chooser;
pub(crate) mod clipboard;
mod file_reference;

mod goal_view;
mod highlight;
mod hyperlink;
pub(crate) use hyperlink::{LinkArea, link_at};
mod layout;
mod markdown;
mod overlays;
pub(crate) use overlays::{dialog_page_rows, dialog_too_small, model_details_available};
mod path;
mod plan_view;
pub(crate) use plan_view::PlanViewBody;
mod prompt;
pub(crate) mod scenes;
mod splash;
mod status;
mod status_band;
pub(crate) mod subagents;
mod tabs;
pub(crate) mod terminal;
mod text;
pub(crate) use text::terminal_text;
pub(crate) mod theme;
mod transcript;

pub(crate) use prompt::{PromptVerticalDirection, prompt_vertical_target};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    widgets::{Clear, Paragraph, Widget},
};

use crate::app::App;
use crate::state::SelectionSnapshot;

use self::file_reference::{mention_picker_height, render_mention_picker};
use self::layout::{STATUS_HEIGHT, inset_x};

use self::goal_view::{PreparedGoalView, prepare as prepare_goal_view, render as render_goal_view};
use self::overlays::{command_menu_height, render_inline_command_menu};
use self::plan_view::{PreparedPlanView, prepare_plan_view, render_plan_view};
use self::prompt::{
    PromptRenderCache, prompt_area_height_cached, prompt_area_uses_full_width, prompt_area_width,
    render_composer_help, render_pending_inputs, render_prompt_area_cached, warnings_notice_area,
};
use self::status::{render_composer_status, render_header};
use self::theme::{app_bg, text_color, text_selection_style};
use self::transcript::{
    PreparedTranscriptViewport, prepare_transcript_viewport, transcript_total_height,
};

pub(crate) use self::transcript::TranscriptRenderCache;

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
    pending_inputs: Option<Rect>,
    #[cfg(test)]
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
    widget_markers: Vec<(String, mimir_plugin::SceneRect)>,
}

enum PreparedContent {
    Plugin,
    Goal(PreparedGoalView),
    Plan(PreparedPlanView),
    Transcript(PreparedTranscriptViewport),
}

#[cfg(test)]
pub(crate) fn render_app_for_test(app: &mut App, area: Rect, buf: &mut Buffer) {
    let mut transcript_cache = TranscriptRenderCache::default();
    let mut prompt_cache = PromptRenderCache::default();
    let prepared = prepare_app_view(app, area, &mut transcript_cache, &mut prompt_cache);
    render_app(app, &prepared, &mut prompt_cache, buf);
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
    let switch_prepare = app
        .prepared_transcript_cache
        .is_some()
        .then(std::time::Instant::now);
    if let Some(prepared) = app.prepared_transcript_cache.take() {
        *transcript_cache = *prepared;
    }
    let (areas, mut scene, widget_markers) = prepare_app_layout(app, area, prompt_cache);

    for anchor in app.tui_broker().take_inline_boundaries() {
        if anchor.turn == app.state.transcript.turns.len() {
            app.state
                .transcript
                .split_progressing_at_inline_boundary(anchor.part);
        }
    }
    app.state.view.messages_area = Some(areas.messages);
    app.state.view.input_area = Some(prompt::prompt_selection_area(
        app,
        areas.input,
        prompt_cache,
    ));
    app.state.view.root_area = Some(areas.root);
    app.state.view.warnings_notice_area = areas
        .composer_help
        .and_then(|help| warnings_notice_area(app.state.view.warnings.len(), help));

    let navigation_width = prompt::prompt_navigation_width(app, areas.input.width);
    app.state.prompt.set_visual_width(navigation_width);

    let content = if matches!(
        scene.selected_view,
        Some(mimir_plugin::ViewExtent::Content | mimir_plugin::ViewExtent::Terminal)
    ) {
        PreparedContent::Plugin
    } else if app.goal_view().is_some() {
        PreparedContent::Goal(prepare_goal_view(app, areas.messages))
    } else if app.state.plan.is_view_open() {
        PreparedContent::Plan(prepare_plan_view(app, areas.messages))
    } else {
        transcript_cache.prepare_history_window(app, areas.messages.width, areas.messages.height);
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

    if let PreparedContent::Transcript(transcript) = &content {
        let relative_messages = Rect::new(
            areas.messages.x.saturating_sub(areas.root.x),
            areas.messages.y.saturating_sub(areas.root.y),
            areas.messages.width,
            areas.messages.height,
        );
        app.tui_broker()
            .place_inline_surfaces(&mut scene, &transcript.inline_placements(relative_messages));
    }

    app.state.view.pending_tool_animation_visible = !app.state.view.overlay.is_open()
        && !app.state.mentions.is_active()
        && matches!(
            &content,
            PreparedContent::Transcript(transcript)
                if transcript.pending_headers.iter().any(|row| {
                    scenes::pending_marker_visible(
                        &scene,
                        areas.messages.x.saturating_sub(area.x),
                        areas.messages.y.saturating_sub(area.y).saturating_add(u16::try_from(*row).unwrap_or(u16::MAX)),
                    )
                })
        );
    app.state.view.visible_subagent_ids = widget_markers.iter().map(|(id, _)| id.clone()).collect();

    let mut links = match &content {
        PreparedContent::Transcript(transcript) => hyperlink::link_areas(
            areas.messages,
            &transcript.visible_lines,
            &transcript.annotations,
        ),
        PreparedContent::Plan(plan) => plan.links.clone(),
        PreparedContent::Plugin | PreparedContent::Goal(_) => Vec::new(),
    };
    if let Some(menu) = areas.inline_menu {
        links.retain(|link| !link.area.intersects(menu));
    }
    app.state.view.links = scenes::visible_links(&scene, areas.root, links);

    if let Some(phase) = switch_prepare {
        tracing::debug!(target: "mimir::session_switch", phase = "first_prepare_view", elapsed_us = %phase.elapsed().as_micros());
    }
    PreparedAppFrame {
        areas,
        scene,
        content,
        widget_markers,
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

    let snapshot = if app.state.view.overlay.is_open()
        || prepared.scene.selected_view == Some(mimir_plugin::ViewExtent::Terminal)
    {
        SelectionSnapshot::from_buffer(buffer, prepared.areas.root)
    } else if let Some(area) = app.state.view.input_area
        && app.state.view.text_selection.is_screen_selection_in(area)
    {
        SelectionSnapshot::from_buffer(buffer, area)
    } else {
        match &prepared.content {
            PreparedContent::Plugin | PreparedContent::Goal(_) | PreparedContent::Plan(_) => {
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

    if prepared
        .scene
        .native_region_visible(mimir_plugin::HostRegion::Header)
    {
        render_header(app, prepared.areas.header, buf);
    }

    match &prepared.content {
        PreparedContent::Plugin => {
            render_composer(app, prepared.areas, prompt_cache, buf);
            scenes::render(app, &prepared.scene, prepared.areas.root, buf);
        }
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
    if !app.state.view.overlay.is_open() && !app.state.mentions.is_active() {
        let elapsed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        for (_, marker) in &prepared.widget_markers {
            let area = scenes::absolute_rect(*marker, prepared.areas.root);
            buf[(area.x, area.y)].set_char(subagents::spinner_frame(elapsed));
        }
    }
    // Only links left visible above every layer take OSC 8, as they are clicked.
    hyperlink::mark_links(buf, &app.state.view.links);
}

fn prepare_app_layout(
    app: &App,
    area: Rect,
    prompt_cache: &mut PromptRenderCache,
) -> (
    AppAreas,
    mimir_plugin::PreparedScene,
    Vec<(String, mimir_plugin::SceneRect)>,
) {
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
) -> (
    AppAreas,
    mimir_plugin::PreparedScene,
    Vec<(String, mimir_plugin::SceneRect)>,
) {
    let prompt_full_width = prompt_area_uses_full_width(app);
    let host_input = app
        .state
        .view
        .host_input_state(&app.state.plan, &app.state.transcript);
    let prompt_width = prompt_area_width(main_width, prompt_full_width);
    let prompt_height = prompt_area_height_cached(app, prompt_width, prompt_cache);
    let inline_menu_open = inline_menu_open(app);
    let transcript_gap_height = if prompt_full_width || inline_menu_open {
        TRANSCRIPT_BOTTOM_GAP_HEIGHT
    } else {
        u16::try_from(
            prompt::pending_input_lines(
                app.state.transcript.pending_inputs(),
                main_width.saturating_sub(2),
            )
            .len(),
        )
        .unwrap_or(u16::MAX)
        .min(area.height / 2)
        .max(TRANSCRIPT_BOTTOM_GAP_HEIGHT)
    };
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
    let (scene, markers) = scenes::prepare(
        app,
        area,
        mimir_plugin::HostFrame {
            host_input: host_input.user_request || host_input.plan_review,
            header_height: STATUS_HEIGHT,
            input_height: prompt_height,
            composer_status_height: u16::from(!prompt_full_width && !inline_menu_open),
            footer_height: u16::from(!prompt_full_width),
            inline_menu_height,
            transcript_gap_height,
            min_transcript_height: 1,

            transcript_turns: app.state.transcript.turns.len(),
            progressing_parts: app.state.transcript.progressing_parts().len(),
        },
    );
    let areas = app_areas(area, &scene, prompt_full_width);
    (areas, scene, markers)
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
    if !prompt_area_uses_full_width(app)
        && !inline_menu_open(app)
        && let Some(area) = areas.pending_inputs
    {
        render_pending_inputs(app.state.transcript.pending_inputs(), area, buf);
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

fn app_areas(root: Rect, scene: &mimir_plugin::PreparedScene, full_width: bool) -> AppAreas {
    let frame = scene.frame;
    let absolute = |rect| scenes::absolute_rect(rect, root);
    let inset = |rect| inset_x(absolute(rect), 1);
    let optional = |rect: mimir_plugin::SceneRect| (rect.height > 0).then(|| inset(rect));
    let composer_hidden = matches!(
        scene.selected_view,
        Some(mimir_plugin::ViewExtent::Terminal | mimir_plugin::ViewExtent::Composer)
    );
    let input = if composer_hidden {
        Rect::default()
    } else if full_width {
        absolute(frame.input)
    } else {
        inset(frame.input)
    };
    // The host allocates the measured pending preview above the composer.
    // It remains outside history and cannot consume the last transcript row.
    let gap_end = frame
        .above_composer
        .y
        .saturating_sub(scene.host_slots.below_transcript);
    let gap_start = frame.messages.y.saturating_add(frame.messages.height);
    let pending_inputs = mimir_plugin::SceneRect {
        y: gap_start,
        height: gap_end.saturating_sub(gap_start),
        ..frame.messages
    };
    AppAreas {
        root,
        header: inset(frame.header),
        messages: inset(frame.messages),
        inline_menu: optional(frame.inline_menu),
        pending_inputs: optional(pending_inputs),
        #[cfg(test)]
        above_composer: optional(frame.above_composer),
        composer_panel: (!full_width && !composer_hidden).then(|| {
            let top = if frame.composer_status.height > 0 {
                frame.composer_status.y
            } else {
                frame.input.y
            };
            absolute(mimir_plugin::SceneRect {
                x: 0,
                y: top,
                width: scene.host_view.width,
                height: frame.footer.y + frame.footer.height - top,
            })
        }),
        composer_status: scene
            .native_region_visible(mimir_plugin::HostRegion::ComposerStatus)
            .then(|| optional(frame.composer_status))
            .flatten(),
        composer_help: scene
            .native_region_visible(mimir_plugin::HostRegion::Footer)
            .then(|| optional(frame.footer))
            .flatten(),
        input,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::connection::Connection;
    use crate::session::SessionConfig;
    use mimir_provider::registry::{AuthStore, ModelSpec, ProviderRegistry};

    fn model_connection(model: &str) -> Connection {
        let mut provider = ProviderRegistry::builtin()
            .provider("openrouter")
            .expect("openrouter provider should exist")
            .clone();
        provider.default_model = model.to_string();
        std::sync::Arc::make_mut(&mut provider.models).push(ModelSpec::new(model));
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
                attempt: 1,
                id: "agent-ui-test".to_string(),
                agent: "explore".to_string(),
                model: None,
                description: description.to_string(),

                continued: false,
                status: crate::subagents::runs::SubagentRunStatus::Running,
                background: true,
                parent_invocation_id: None,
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
                    scenes: Some(ResponsiveScenes {
                        wide: SceneSnapshot {
                            header: Vec::new(),
                            footer: Vec::new(),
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
                    }),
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
        let (areas, _, _) = prepare_app_layout(&app, area, &mut cache);
        // The panel's preferred width plus its rule and padding.
        assert_eq!(areas.input.width, 120 - (34 + 5));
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

    #[tokio::test]
    async fn overlay_selection_snapshot_includes_login_device_code_text() {
        let mut app = App::new();
        let mut login = crate::state::LoginOverlay::for_provider(
            mimir_provider::registry::ProviderRegistry::builtin()
                .provider("chatgpt")
                .expect("chatgpt provider")
                .clone(),
        );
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
        let mut model = crate::state::ModelOverlay::new(crate::state::ModelInventory::default(), 1);
        model.begin_setup(login);
        app.state.view.overlay = crate::state::Overlay::Model(Box::new(model));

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
    async fn render_app_startup_splash_has_exact_ordered_rows() {
        let temp = tempfile::tempdir().expect("splash project");
        std::fs::write(temp.path().join("AGENTS.md"), "Use focused tests.")
            .expect("splash context");
        let mut app = app_for_cwd(temp.path());
        let mut cache = TranscriptRenderCache::default();
        let splash_rows =
            splash::startup_splash_transcript_lines(app.startup_splash_info(), None, 98).len();
        let area = Rect::new(0, 0, 100, u16::try_from(splash_rows + 8).unwrap());
        let mut buffer = Buffer::empty(area);
        render_app_for_test(&mut app, area, &mut buffer, &mut cache);
        // The fixed header occupies row zero; the splash starts in the body.
        assert!(row_text(&buffer, area, 0).contains(temp.path().to_str().unwrap()));
        assert_eq!(
            row_text(&buffer, area, 1),
            " ".repeat(100),
            "{}",
            buffer_text(&buffer)
        );

        let banner = include_str!("../../assets/mimir-banner.txt")
            .trim_end_matches('\n')
            .lines()
            .map(|row| format!("  {row:<98}"))
            .collect::<Vec<_>>();
        for (source_offset, expected) in banner.iter().enumerate() {
            let row = 2 + u16::try_from(source_offset).expect("visible banner row");
            assert_eq!(
                &row_text(&buffer, area, row),
                expected,
                "banner source row {source_offset}"
            );
        }
        assert_eq!(
            row_text(&buffer, area, 10),
            " ".repeat(100),
            "banner-to-metadata gap"
        );
        let metadata = row_text(&buffer, area, 11);
        let version = format!(
            "mimir agent  •  version: v{}  •  dir: ",
            env!("CARGO_PKG_VERSION")
        );
        assert!(
            metadata.trim_start().starts_with(&version),
            "exact metadata ordering: {metadata:?}"
        );
        assert!(!metadata.contains("model:"), "unset model is omitted");
        assert_eq!(
            row_text(&buffer, area, 12),
            " ".repeat(100),
            "metadata-to-command gap"
        );
        for (offset, expected) in [
            "  / available commands",
            "  @ search for a file or a folder",
            "  ! shell command",
            "  ? keymaps",
        ]
        .iter()
        .enumerate()
        {
            let row = 13 + u16::try_from(offset).expect("command row");
            assert_eq!(
                row_text(&buffer, area, row),
                format!("{expected:<100}"),
                "command row {offset}"
            );
        }
        assert_eq!(
            buffer[(5, 2)].fg,
            theme::accent_color(),
            "logo role at first banner row"
        );
        assert_eq!(
            buffer[(2, 13)].fg,
            theme::link_color(),
            "first command symbol role"
        );
        assert_eq!(
            row_text(&buffer, area, 17),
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
        app.set_footer_model_for_test(model_connection("anthropic/claude-sonnet-4.5"));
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
        assert!(text.contains("? keymaps"));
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
            .find(|row| row_text(&buffer, area, *row).contains("? keymaps"))
            .expect("last command row");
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
        assert!(text.contains("mimir agent"));
        assert!(text.contains("/ available commands"));
        let commands_row = (0..area.height)
            .find(|row| row_text(&buffer, area, *row).contains("? keymaps"))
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
        assert!(!text.contains("mimir agent"));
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
        assert_eq!(tasks.area.y, tasks_row);
        assert_eq!(agents.area.y, agents_row);
        assert!(tasks_row < agents_row);
    }

    #[tokio::test]
    async fn inline_command_menu_owns_rows_above_composer() {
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
        assert!(row_text(&buffer, area, prepared.areas.header.y).contains("—%"));
        assert!(!row_text(&buffer, area, prepared.areas.header.y).contains("↑0 ↓0"));
        assert!(!row_text(&buffer, area, prepared.areas.header.y).contains("no model"));
        assert!(row_text(&buffer, area, status.y).contains("no model"));
        assert!(!row_text(&buffer, area, status.y).contains("↑0 ↓0"));
    }

    #[tokio::test]
    async fn plan_review_renders_actions_above_prompt() {
        let mut app = App::new();
        app.state.set_input_mode(crate::state::InputMode::Plan);
        app.state.plan.start_session("session-a");
        app.state
            .plan
            .review_sample_plan(crate::plan::tests::document(
                ("ship-feature", "ship-feature", "ship-feature"),
                crate::plan::tests::proposal("ship-feature"),
            ));
        let mut cache = TranscriptRenderCache::default();
        let area = Rect::new(0, 0, 80, 20);
        let mut buffer = Buffer::empty(area);

        render_app_for_test(&mut app, area, &mut buffer, &mut cache);

        let action_title_row = (area.y..area.bottom())
            .find(|row| row_text(&buffer, area, *row).contains("Choose next action"))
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
        assert!(!text.contains("Enter: send"));
        assert!(!text.contains("Shift+Enter: newline"));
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
    async fn pending_previews_reserve_rows_without_overlapping_the_composer() {
        let mut app = App::new();
        app.state
            .set_status_items(vec![mimir_tools::status_update::StatusItem {
                step: "Map repository".to_string(),
                active_form: "Map repository".to_string(),
                status: mimir_tools::status_update::StatusItemStatus::InProgress,
                blocked_by: vec![],
            }]);
        insert_running_subagent(&app, "Find auth files");
        app.state.begin_parent_agent_execution();
        for _ in 0..40 {
            app.state.push_system("earlier transcript row");
        }
        let geometry = |areas: &AppAreas| (areas.composer_status, areas.input);
        for (width, height, has_gap) in [
            (80, 24, true),
            (40, 12, true),
            (20, 6, false),
            (8, 4, false),
        ] {
            let area = Rect::new(0, 0, width, height);
            let mut transcript_cache = TranscriptRenderCache::default();
            let mut prompt_cache = PromptRenderCache::default();
            let idle = prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
            app.state
                .push_pending_input("steer-1", "first pending input");
            app.state
                .push_pending_input("steer-2", "second\npending   input");
            let pending =
                prepare_app_view(&mut app, area, &mut transcript_cache, &mut prompt_cache);
            let mut buffer = Buffer::empty(area);
            render_app(&app, &pending, &mut prompt_cache, &mut buffer);

            assert_eq!(geometry(&pending.areas), geometry(&idle.areas), "{area:?}");
            assert_eq!(pending.areas.pending_inputs.is_some(), has_gap, "{area:?}");
            if let Some(row) = pending.areas.pending_inputs {
                assert_eq!(row.y, pending.areas.messages.bottom(), "{area:?}");
                assert!(
                    pending
                        .areas
                        .above_composer
                        .is_none_or(|docks| docks.y == row.bottom()),
                    "{area:?}"
                );
                let text = row_text(&buffer, area, row.y);
                assert!(text.trim_start().starts_with("Messages to"), "{text:?}");
                assert!(pending.areas.messages.height <= idle.areas.messages.height);
                if width == 80 {
                    let preview = (row.y..row.bottom())
                        .map(|y| row_text(&buffer, area, y))
                        .collect::<String>();
                    assert!(preview.contains("first pending input"), "{preview}");
                    assert!(preview.contains("second"), "{preview}");
                    assert!(preview.contains("Esc"), "{preview}");
                }
            }
            let PreparedContent::Transcript(transcript) = &pending.content else {
                panic!("transcript content");
            };
            assert!(
                transcript
                    .visible_lines
                    .iter()
                    .all(|line| !line.to_string().contains("pending")),
                "{area:?}"
            );
            assert!(app.state.discard_pending_input("steer-1"));
            assert!(app.state.discard_pending_input("steer-2"));
        }
        let wide = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(wide);
        app.state
            .push_pending_input("steer-3", "only pending input");
        render_app_for_test(
            &mut app,
            wide,
            &mut buffer,
            &mut TranscriptRenderCache::default(),
        );
        assert!(buffer_text(&buffer).contains("only pending input"));
        assert!(buffer_text(&buffer).contains("Esc to interrupt and send now"));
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
                vec![" ... —% ", " ╭────╮ ", " │ >  │ ", " ╰────╯ "],
            ),
        ];
        for (case, area, expected_rows) in cases {
            let mut app = App::new();
            app.state.push_user("cli");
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
    async fn composer_view_renders_below_transcript_and_restores_draft_after_escape() {
        use mimir_plugin::{
            ResponsiveScenes, SceneBlock, SceneBounds, SceneSnapshot, SceneSpan,
            SurfaceContribution, SurfaceKind, TuiOwner, ViewExtent,
        };
        let mut app = App::new();
        app.state.push_user("Main conversation remains visible");
        app.state.insert_str("untouched draft");
        let draft = app.state.prompt.draft_snapshot().unwrap();
        let owner = TuiOwner::guest("temporary", "test");
        let view = |text: &str| SurfaceContribution {
            stable_id: "temporary".into(),
            author_order: 0,
            kind: SurfaceKind::View {
                title: "Temporary".into(),
                extent: ViewExtent::Composer,
            },
            scenes: Some(ResponsiveScenes {
                wide: SceneSnapshot {
                    bounds: SceneBounds {
                        min_width: 1,
                        preferred_width: 40,
                        min_height: 1,
                        max_height: 100,
                    },
                    callbacks: vec![],
                    header: vec![],
                    footer: vec![],
                    blocks: vec![SceneBlock::Paragraph(vec![SceneSpan::plain(text)])],
                },
                narrow: None,
                tiny: None,
            }),
        };
        app.tui_broker()
            .sync_owner(owner.clone(), vec![view("Loading answer…")])
            .unwrap();
        let generation = app.tui_broker().snapshot()[0].1;
        app.tui_broker().present(&owner, generation).unwrap();
        let mut cache = TranscriptRenderCache::default();
        let mut prompt_cache = PromptRenderCache::default();
        let area = Rect::new(0, 0, 80, 20);
        for (text, height) in [
            ("Loading answer…", 4),
            (
                "First answer line\nSecond answer line\nThird answer line",
                6,
            ),
        ] {
            app.tui_broker()
                .sync_owner(owner.clone(), vec![view(text)])
                .unwrap();
            let prepared = prepare_app_view(&mut app, area, &mut cache, &mut prompt_cache);
            assert!(matches!(prepared.content, PreparedContent::Transcript(_)));
            assert_eq!(prepared.areas.input, Rect::default());
            assert!(prepared.areas.composer_panel.is_none());
            assert!(prepared.areas.composer_status.is_none());
            assert!(prepared.areas.composer_help.is_none());
            assert!(prepared.areas.inline_menu.is_none());
            let surface = prepared
                .scene
                .surfaces
                .iter()
                .find(|surface| surface.owner == owner)
                .unwrap();
            assert_eq!(surface.area.height, height);
            assert!(surface.area.y >= prepared.areas.messages.bottom());
            let mut buffer = Buffer::empty(area);
            render_app(&app, &prepared, &mut prompt_cache, &mut buffer);
            assert!(buffer_text(&buffer).contains("Main conversation remains visible"));
            assert!(buffer_text(&buffer).contains(text.lines().next().unwrap()));
            assert!(!buffer_text(&buffer).contains("untouched draft"));
        }
        assert_eq!(
            app.tui_broker()
                .route_input(mimir_plugin::TuiInput::Paste("not native".into()))
                .await
                .unwrap(),
            mimir_plugin::InputOutcome::Consumed
        );
        assert_eq!(
            app.tui_broker()
                .route_input(mimir_plugin::TuiInput::Key {
                    key: mimir_plugin::InputKey::Escape,
                    modifiers: mimir_plugin::InputModifiers::default(),
                })
                .await
                .unwrap(),
            mimir_plugin::InputOutcome::Consumed
        );
        let after = app.state.prompt.draft_snapshot().unwrap();
        assert_eq!(
            (after.text, after.cursor, after.revision),
            (draft.text, draft.cursor, draft.revision)
        );
        let mut buffer = Buffer::empty(area);
        render_app_for_test(&mut app, area, &mut buffer, &mut cache);
        assert!(buffer_text(&buffer).contains("untouched draft"));
        assert!(!buffer_text(&buffer).contains("First answer line"));
    }

    #[tokio::test]
    async fn plugin_view_opens_over_saved_plan_and_restores_native_view_and_draft() {
        use mimir_plugin::{
            ResponsiveScenes, SceneBlock, SceneBounds, SceneSnapshot, SceneSpan,
            SurfaceContribution, SurfaceKind, TuiOwner, ViewExtent,
        };
        let mut app = App::new();
        app.state.insert_str("keep my draft");
        app.state.plan.start_session("session-a");
        let mut proposal = crate::plan::tests::proposal("Saved plan");
        proposal.tabs[0].body = "Keep the native plan".into();
        app.state.plan.set_document(crate::plan::tests::document(
            ("saved-plan", "saved-plan", "Saved plan"),
            proposal,
        ));
        app.state.plan.open_view();
        let area = Rect::new(0, 0, 80, 20);
        let mut cache = TranscriptRenderCache::default();
        for extent in [
            ViewExtent::Content,
            ViewExtent::Terminal,
            ViewExtent::Composer,
        ] {
            let owner = TuiOwner::guest("catalog", "test");
            let registrations = app
                .tui_broker()
                .commit(
                    owner.clone(),
                    vec![SurfaceContribution {
                        stable_id: "catalog".into(),
                        author_order: 0,
                        kind: SurfaceKind::View {
                            title: "Catalog".into(),
                            extent,
                        },
                        scenes: Some(ResponsiveScenes {
                            wide: SceneSnapshot {
                                header: vec![],
                                footer: vec![],
                                callbacks: vec![],
                                bounds: SceneBounds {
                                    min_width: 1,
                                    preferred_width: 40,
                                    min_height: 1,
                                    max_height: 20,
                                },
                                blocks: vec![SceneBlock::Paragraph(vec![SceneSpan::plain(
                                    "Plugin catalog body",
                                )])],
                            },
                            narrow: None,
                            tiny: None,
                        }),
                    }],
                    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
                )
                .unwrap();
            let generation = registrations[0].generation();
            app.tui_broker().present(&owner, generation).unwrap();
            let mut buffer = Buffer::empty(area);
            render_app_for_test(&mut app, area, &mut buffer, &mut cache);
            assert!(buffer_text(&buffer).contains("Plugin catalog body"));
            assert_eq!(
                buffer_text(&buffer).contains("Keep the native plan"),
                extent == ViewExtent::Composer
            );
            if extent == ViewExtent::Composer {
                assert!(!buffer_text(&buffer).contains("keep my draft"));
            }

            assert_eq!(
                app.tui_broker()
                    .route_input(mimir_plugin::TuiInput::Key {
                        key: mimir_plugin::InputKey::Escape,
                        modifiers: mimir_plugin::InputModifiers::default(),
                    })
                    .await
                    .unwrap(),
                mimir_plugin::InputOutcome::Consumed
            );
            let mut buffer = Buffer::empty(area);
            render_app_for_test(&mut app, area, &mut buffer, &mut cache);
            assert!(buffer_text(&buffer).contains("Keep the native plan"));
            assert!(!buffer_text(&buffer).contains("Plugin catalog body"));
            assert_eq!(app.state.prompt.text(), "keep my draft");
            app.tui_broker()
                .withdraw_surface(&owner, generation)
                .unwrap();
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
        app.state.plan.set_document(crate::plan::tests::document(
            ("ship-feature", "ship-feature", "ship-feature"),
            crate::plan::tests::proposal("ship-feature"),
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
