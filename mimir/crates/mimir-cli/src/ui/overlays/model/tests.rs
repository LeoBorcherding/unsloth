use std::collections::HashMap;

use ratatui::{buffer::Buffer, layout::Rect, style::Modifier};

use super::super::super::theme::{DEFAULT_THEME_NAME, accent_color, app_bg, set_active_theme};
use super::super::shell::test_support::buffer_row;
use super::*;
use crate::state::{LoginOverlay, ModelInventory, ProviderEntry};

fn choice(provider: &str, name: &str, model: &str, display: &str) -> ModelChoice {
    ModelChoice::with_name(
        provider.to_string(),
        name.to_string(),
        model.to_string(),
        Some(display.to_string()),
    )
}

fn entry(id: &str, name: &str, status: ProviderStatus) -> ProviderEntry {
    ProviderEntry {
        id: id.to_string(),
        name: name.to_string(),
        status,
        eligible: true,
        search_only: false,
        spec: None,
    }
}

fn overlay() -> ModelOverlay {
    ModelOverlay::new(
        ModelInventory {
            providers: vec![
                entry("chatgpt", "ChatGPT", ProviderStatus::Configured),
                entry("ollama", "Ollama", ProviderStatus::Reachable),
                entry("acme-plugin", "acme-plugin", ProviderStatus::Plugin),
                entry("anthropic", "Anthropic", ProviderStatus::Unconfigured),
            ],
            models: vec![
                choice("chatgpt", "ChatGPT", "gpt-5.5", "GPT-5.5"),
                choice("chatgpt", "ChatGPT", "gpt-6-luna", "GPT-6 Luna"),
                choice("chatgpt", "ChatGPT", "gpt-6.1-sol", "GPT-6.1 Sol"),
                choice("ollama", "Ollama", "qwen", "Qwen"),
                choice("acme-plugin", "acme-plugin", "tool-model", "Tool model"),
            ],
            hidden_models: HashMap::from([("chatgpt".to_string(), vec!["gpt-5.5".to_string()])]),
            project_controls_visibility: false,
            current: Some(("chatgpt".to_string(), "gpt-6-luna".to_string())),
            default: Some(("chatgpt".to_string(), "gpt-6.1-sol".to_string())),
        },
        1,
    )
}

fn render(model: &ModelOverlay, width: u16, height: u16) -> (Buffer, Rect, Vec<String>) {
    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    render_model_overlay(model, area, true, &mut buffer);
    let rows = (area.top()..area.bottom())
        .map(|y| buffer_row(&buffer, area, y))
        .collect();
    (buffer, area, rows)
}

fn row<'a>(rows: &'a [String], needle: &str) -> &'a str {
    rows.iter()
        .find(|row| row.contains(needle))
        .unwrap_or_else(|| panic!("{needle} missing:\n{}", rows.join("\n")))
}

#[test]
fn responsive_frames_keep_title_query_identity_and_escape() {
    let model = overlay();
    for (width, height) in [(120, 32), (100, 30), (80, 24), (60, 18), (40, 12)] {
        let (_, _, rows) = render(&model, width, height);
        let frame = rows.join("\n");
        for expected in [
            "Models",
            "Provider or model",
            "chatgpt/gpt-6.1-sol",
            "Esc back",
        ] {
            assert!(
                frame.contains(expected),
                "{width}x{height}: {expected}\n{frame}"
            );
        }
        assert!(
            frame.contains("→ ● GPT-6.1 Sol"),
            "{width}x{height}\n{frame}"
        );
        assert!(!frame.contains('╱'), "no diagonal ornament\n{frame}");
    }
}

#[test]
fn two_panes_fit_at_80_columns_and_collapse_to_the_focused_pane_below() {
    let model = overlay();
    let (_, _, rows) = render(&model, 80, 24);
    let headings = row(&rows, "Providers");
    assert!(headings.contains("Models"), "{headings}");
    assert!(row(&rows, "Configured").contains("ChatGPT"));
    assert!(
        row(&rows, "Anthropic").contains("○ Setup"),
        "a narrow pane uses the compact word"
    );

    let (_, _, rows) = render(&model, 60, 18);
    assert!(row(&rows, "Providers › ChatGPT").contains('›'));
    assert!(!rows.iter().any(|row| row.contains("Configured")));
}

#[test]
fn provider_badges_pair_circles_with_words() {
    let (_, _, rows) = render(&overlay(), 120, 32);
    assert!(row(&rows, "● Configured").contains("ChatGPT"));
    assert!(row(&rows, "Ollama").contains("● Reachable"));
    assert!(row(&rows, "acme-plugin").contains("● Plugin"));
    assert!(row(&rows, "Anthropic").contains("○ Not configured"));
    assert!(row(&rows, "+ Custom provider").contains("+ Custom provider"));
}

#[test]
fn current_and_default_are_separate_from_highlight_and_visibility() {
    let (_, _, rows) = render(&overlay(), 100, 30);
    let sol = row(&rows, "GPT-6.1 Sol");
    assert!(sol.contains("default") && !sol.contains("current"), "{sol}");
    let luna = row(&rows, "GPT-6 Luna");
    assert!(
        luna.contains("current") && !luna.contains("default"),
        "{luna}"
    );
    assert!(luna.contains("● GPT-6 Luna"), "{luna}");
    assert!(
        !rows.iter().any(|row| row.contains("GPT-5.5")),
        "hidden rows stay out"
    );
    assert!(row(&rows, "ChatGPT · 2 visible, 1 hidden").contains("│"));
}

#[test]
fn selected_hidden_row_keeps_full_contrast_shape_and_word() {
    for theme in [DEFAULT_THEME_NAME, "github-light"] {
        set_active_theme(theme).expect("supported theme");
        let mut model = overlay();
        model.toggle_show_hidden();
        model.highlight_model("gpt-5.5".to_string());
        let (buffer, area, rows) = render(&model, 100, 30);
        let (y, text) = (area.top()..area.bottom())
            .map(|y| (y, buffer_row(&buffer, area, y)))
            .find(|(_, row)| row.contains("GPT-5.5"))
            .expect("hidden row is shown with F4");
        assert!(text.contains("→ ○ GPT-5.5"), "{text}");
        assert!(text.contains("hidden"), "{text}");
        let byte = text.find("GPT-5.5").unwrap();
        let start = u16::try_from(Span::raw(&text[..byte]).width()).unwrap();
        for x in start..start + 7 {
            let cell = &buffer[(x, y)];
            assert_eq!((cell.fg, cell.bg), (app_bg(), accent_color()), "column {x}");
            assert!(!cell.modifier.contains(Modifier::DIM), "column {x}");
        }
        assert!(row(&rows, "F4 hidden shown").contains("Models"));
    }
    set_active_theme(DEFAULT_THEME_NAME).expect("default theme");
}

#[test]
fn hidden_only_search_explains_f4_instead_of_emptiness() {
    let mut model = overlay();
    model.query.insert_str("gpt-5.5");
    let (_, _, rows) = render(&model, 100, 30);
    assert!(row(&rows, "1 hidden match. F4 shows hidden models.").contains("F4"));
    assert!(
        row(&rows, "No matches").contains("Providers") || row(&rows, "No matches").contains('│')
    );
}

#[test]
fn setup_pins_the_provider_and_too_small_terminals_explain_themselves() {
    let mut model = overlay();
    model.begin_setup(LoginOverlay::custom());
    let (_, _, rows) = render(&model, 80, 24);
    assert!(row(&rows, "Models › Connect Custom provider").contains("Connect"));
    assert!(row(&rows, "Base URL").contains("Base URL"));
    assert!(row(&rows, "Esc back").contains("validate"));

    let (_, _, rows) = render(&overlay(), 30, 7);
    assert!(rows.join("").contains("Terminal too small"));
}

#[test]
fn breakpoint_neighbors_keep_the_full_minimum_model_pane() {
    let model = overlay();
    for (width, two_panes) in [(73, false), (74, true), (75, true)] {
        let (_, _, rows) = render(&model, width, 24);
        let heading = row(&rows, "Providers");
        assert_eq!(heading.contains("Models"), two_panes, "{width}: {heading}");
        if two_panes {
            let area = Rect::new(0, 0, width, 24);
            let layout = family_layout(&model_frame(&model, area), area).unwrap();
            assert!(layout.body.width - provider_pane_width(layout.body.width) - 2 >= 40);
        }
    }
}

#[test]
fn unicode_names_keep_status_and_complete_identity_available() {
    let model_id = "vendor/模型-with-an-exact-identity";
    let name = "研究 café provider with a long descriptive name";
    let model = ModelOverlay::new(
        ModelInventory {
            providers: vec![entry("research", name, ProviderStatus::Configured)],
            models: vec![choice(
                "research",
                name,
                model_id,
                "模型 café model with a long descriptive name",
            )],
            current: Some(("research".to_string(), model_id.to_string())),
            default: Some(("research".to_string(), model_id.to_string())),
            ..ModelInventory::default()
        },
        1,
    );
    for (width, height) in [(120, 32), (80, 24), (40, 12)] {
        let (_, _, rows) = render(&model, width, height);
        assert!(row(&rows, "模型").contains('●'));
        assert!(
            rows.iter()
                .any(|row| row.contains("current") && row.contains("default"))
        );
        assert!(row(&rows, "Esc").contains("Esc"));
        if width == 120 {
            assert!(row(&rows, "Configured").contains('●'));
        }
    }
    let mut details = model;
    details.details = Some(0);
    let (_, _, rows) = render(&details, 80, 24);
    assert!(rows.join("\n").contains(model_id));
}

#[test]
fn frames_and_unicode_cells_stay_inside_the_assigned_rectangle() {
    for (width, height) in [
        (120, 32),
        (80, 24),
        (74, 24),
        (73, 24),
        (40, 12),
        (32, 8),
        (30, 7),
    ] {
        let whole = Rect::new(0, 0, width + 10, height + 6);
        let area = Rect::new(5, 3, width, height);
        let mut buffer = Buffer::empty(whole);
        for cell in &mut buffer.content {
            cell.set_symbol("~");
        }
        render_model_overlay(&overlay(), area, true, &mut buffer);
        for y in whole.top()..whole.bottom() {
            for x in whole.left()..whole.right() {
                if !area.contains(ratatui::layout::Position::new(x, y)) {
                    assert_eq!(
                        buffer[(x, y)].symbol(),
                        "~",
                        "{width}x{height} wrote outside at {x},{y}"
                    );
                }
            }
        }
    }
}

#[test]
fn usable_frames_always_expose_a_model_row_before_accepting_actions() {
    let model = overlay();
    for width in [32, 40, 80] {
        for height in 8..=12 {
            let area = Rect::new(0, 0, width, height);
            assert!(
                super::super::shell::dialog_too_small(area) || page_rows(&model, area) > 0,
                "{width}x{height} must render a selectable row or the resize notice"
            );
        }
    }
}

fn openrouter_with(model: mimir_provider::registry::ModelSpec) -> ModelOverlay {
    let mut spec = mimir_provider::registry::ProviderRegistry::builtin()
        .provider("openrouter")
        .expect("openrouter is builtin")
        .clone();
    let choice = ModelChoice::with_name(spec.id.clone(), spec.name.clone(), model.id.clone(), None);
    spec.models = vec![model].into();
    ModelOverlay::new(
        ModelInventory {
            providers: vec![ProviderEntry {
                id: spec.id.clone(),
                name: spec.name.clone(),
                status: ProviderStatus::Configured,
                eligible: true,
                search_only: false,
                spec: Some(spec),
            }],
            models: vec![choice.clone()],
            current: Some((choice.provider_id.clone(), choice.model.clone())),
            default: Some((choice.provider_id, choice.model)),
            ..ModelInventory::default()
        },
        1,
    )
}

#[test]
fn f3_is_offered_only_for_facts_the_dialog_does_not_show() {
    let (_, _, rows) = render(&overlay(), 120, 32);
    assert!(!rows.join("\n").contains("F3"), "{}", rows.join("\n"));
    assert!(!model_details_available(
        &overlay(),
        Rect::new(0, 0, 120, 32)
    ));

    let mut limits = mimir_provider::registry::ModelSpec::new("vision-model");
    limits.context_window = Some(200_000);
    limits.max_output_tokens = Some(64_000);
    limits.capabilities.vision = true;
    limits.capabilities.thinking = true;
    let mut model = openrouter_with(limits);
    let (_, _, rows) = render(&model, 120, 32);
    assert!(row(&rows, "openrouter/vision-model").contains("F3 detail"));
    assert!(row(&rows, "Esc back").contains("F3 detail"));

    model.details = Some(0);
    let (_, _, rows) = render(&model, 120, 32);
    for (label, value) in [
        ("Model ID", "openrouter/vision-model"),
        ("Context", "200k tokens"),
        ("Max output", "64k tokens"),
        ("Input", "Text and images"),
        ("Reasoning", "Supported"),
    ] {
        assert!(row(&rows, label).contains(value), "{label}");
    }
    let frame = rows.join("\n");
    for redundant in ["Status", "Default", "Current", "Visibility", "Endpoint"] {
        assert!(!frame.contains(redundant), "{redundant}\n{frame}");
    }
}

#[test]
fn custom_endpoints_show_their_address_and_offer_f6_edit() {
    let mut spec = mimir_provider::registry::ProviderRegistry::builtin()
        .provider("openrouter")
        .expect("openrouter is builtin")
        .clone();
    spec.id = "custom-local".to_string();
    spec.name = "Local".to_string();
    spec.base_url = "http://10.0.0.2:8080/v1".to_string();
    spec.api_format = mimir_provider::registry::ApiFormat::OpenAiChatCompletions;
    let mut model = ModelOverlay::new(
        ModelInventory {
            providers: vec![
                ProviderEntry {
                    id: spec.id.clone(),
                    name: spec.name.clone(),
                    status: ProviderStatus::Reachable,
                    eligible: true,
                    search_only: false,
                    spec: Some(spec),
                },
                entry("acme-plugin", "acme-plugin", ProviderStatus::Plugin),
            ],
            ..ModelInventory::default()
        },
        1,
    );
    let (_, _, rows) = render(&model, 120, 32);
    assert!(row(&rows, "Esc back").contains("F6 edit"));

    model.details = Some(0);
    let (_, _, rows) = render(&model, 120, 32);
    assert!(row(&rows, "Endpoint").contains("http://10.0.0.2:8080/v1"));
    assert!(row(&rows, "API").contains("openai-chat-completions"));

    model.details = None;
    model.move_selection(1);
    let (_, _, rows) = render(&model, 120, 32);
    let footer = row(&rows, "Esc back");
    assert!(!footer.contains("F6") && !footer.contains("F3"), "{footer}");
}

#[test]
fn custom_edit_form_keeps_the_saved_key_hidden() {
    let mut spec = mimir_provider::registry::ProviderRegistry::builtin()
        .provider("openrouter")
        .expect("openrouter is builtin")
        .clone();
    spec.id = "custom-local".to_string();
    spec.name = "Local".to_string();
    let mut model = overlay();
    model.begin_setup(LoginOverlay::edit_custom(spec));
    model.setup_mut().expect("edit form").active_field = crate::state::LoginField::ApiKey;
    let (_, _, rows) = render(&model, 80, 24);
    assert!(row(&rows, "Models › Edit Local").contains("Edit"));
    assert!(row(&rows, "unchanged").contains("unchanged"));
    assert!(row(&rows, "Esc back").contains("↵ save"));
}
