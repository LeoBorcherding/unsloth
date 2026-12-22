use std::collections::HashMap;

use ratatui::{buffer::Buffer, layout::Rect};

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
