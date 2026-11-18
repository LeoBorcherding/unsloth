//! Model listing for ChatGPT subscription accounts.

use serde::Deserialize;

use crate::{DiscoveredModel, DiscoveredModelMetadata};

/// Client version reported to the model listing. ChatGPT only lists the models a
/// client version supports, so newer models stay hidden until this is raised.
pub(crate) const CHATGPT_CLIENT_VERSION: &str = "0.170.0";

#[derive(Deserialize)]
pub(crate) struct ModelsResponse {
    models: Vec<serde_json::Value>,
}

#[derive(Deserialize)]
struct WireModel {
    slug: String,
    display_name: Option<String>,
    visibility: Option<String>,
    priority: Option<u32>,
    context_window: Option<u64>,
    input_modalities: Option<Vec<String>>,
    #[serde(default)]
    supported_reasoning_levels: Vec<WireReasoningLevel>,
}

#[derive(Deserialize)]
struct WireReasoningLevel {
    effort: String,
}

/// Returns the listing URL for a ChatGPT Responses base URL.
pub(crate) fn models_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let base = base.strip_suffix("/responses").unwrap_or(base);
    let base = base.strip_suffix("/codex").unwrap_or(base);
    format!("{base}/codex/models?client_version={CHATGPT_CLIENT_VERSION}")
}

/// Selectable models in ChatGPT's ranking. Hidden models and malformed entries are
/// skipped rather than failing the whole listing.
pub(crate) fn parse_models(response: ModelsResponse) -> Vec<DiscoveredModel> {
    let mut models = response
        .models
        .into_iter()
        .filter_map(|value| serde_json::from_value::<WireModel>(value).ok())
        .filter(|model| model.visibility.as_deref() == Some("list"))
        .filter(|model| !model.slug.trim().is_empty())
        .collect::<Vec<_>>();
    models.sort_by_key(|model| model.priority.unwrap_or(u32::MAX));

    let mut discovered = Vec::<DiscoveredModel>::with_capacity(models.len());
    for model in models {
        if discovered.iter().any(|existing| existing.id == model.slug) {
            continue;
        }
        let efforts = model
            .supported_reasoning_levels
            .into_iter()
            .map(|level| level.effort)
            .collect::<Vec<_>>();
        discovered.push(DiscoveredModel {
            id: model.slug,
            metadata: DiscoveredModelMetadata {
                name: model.display_name.filter(|name| !name.trim().is_empty()),
                rank: model.priority,
                reasoning: Some(!efforts.is_empty()),
                reasoning_efforts: Some(efforts),
                context_length: model.context_window,
                input_modalities: model.input_modalities,
                // Every ChatGPT model is an agentic text model that calls tools.
                output_modalities: Some(vec!["text".to_string()]),
                tool_call: Some(true),
                ..DiscoveredModelMetadata::default()
            },
        });
    }
    discovered
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listing_url_accepts_every_chatgpt_base_form() {
        for base in [
            "https://chatgpt.com/backend-api",
            "https://chatgpt.com/backend-api/",
            "https://chatgpt.com/backend-api/codex",
            "https://chatgpt.com/backend-api/codex/responses",
        ] {
            assert_eq!(
                models_url(base),
                format!(
                    "https://chatgpt.com/backend-api/codex/models?client_version={CHATGPT_CLIENT_VERSION}"
                ),
                "{base}"
            );
        }
    }

    #[test]
    fn listing_keeps_ranked_selectable_models_with_their_metadata() {
        let response: ModelsResponse = serde_json::from_value(serde_json::json!({
            "models": [
                {"slug": "gpt-old", "display_name": "GPT-Old", "visibility": "list", "priority": 9,
                 "context_window": 272_000, "input_modalities": ["text"],
                 "supported_reasoning_levels": [{"effort": "low"}, {"effort": "high"}]},
                {"slug": "gpt-reserve", "visibility": "hide", "priority": 2},
                {"slug": "gpt-new", "display_name": "GPT-New", "visibility": "list", "priority": 1,
                 "context_window": 500_000, "input_modalities": ["text", "image"],
                 "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "max"}, {"effort": "ultra"}]},
                {"slug": 42, "visibility": "list", "priority": 0},
                {"slug": "gpt-unranked", "visibility": "list"},
                {"slug": "gpt-new", "visibility": "list", "priority": 3}
            ]
        }))
        .unwrap();

        let models = parse_models(response);

        let ids = models
            .iter()
            .map(|model| model.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, ["gpt-new", "gpt-old", "gpt-unranked"]);
        let newest = &models[0].metadata;
        assert_eq!(newest.name.as_deref(), Some("GPT-New"));
        assert_eq!(newest.rank, Some(1));
        assert_eq!(newest.context_length, Some(500_000));
        assert_eq!(newest.vision(), Some(true));
        assert_eq!(newest.reasoning, Some(true));
        assert_eq!(
            newest.reasoning_efforts.as_deref(),
            Some(["medium", "max", "ultra"].map(String::from).as_slice())
        );
        assert_eq!(newest.tool_call, Some(true));
        let unranked = &models[2].metadata;
        assert_eq!(unranked.reasoning, Some(false));
        assert_eq!(unranked.name, None);
    }
}
