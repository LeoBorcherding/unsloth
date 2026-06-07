use serde::Deserialize;

const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Credentials {
    pub base_url: String,
    pub api_key: String,
}

impl Credentials {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Result<Self, String> {
        let base_url = normalize_base_url(&base_url.into())?;
        let api_key = api_key.into().trim().to_string();
        if api_key.is_empty() {
            return Err("API key is required".to_string());
        }

        Ok(Self { base_url, api_key })
    }
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
}

pub const fn default_base_url() -> &'static str {
    OPENAI_DEFAULT_BASE_URL
}

pub fn normalize_base_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("Base URL is required".to_string());
    }

    if trimmed.ends_with("/v1") {
        Ok(trimmed.to_string())
    } else {
        Ok(format!("{trimmed}/v1"))
    }
}

pub fn models_url(base_url: &str) -> String {
    format!("{}/models", base_url.trim_end_matches('/'))
}

pub async fn fetch_models(credentials: Credentials) -> Result<Vec<String>, String> {
    let response = reqwest::Client::new()
        .get(models_url(&credentials.base_url))
        .bearer_auth(credentials.api_key)
        .send()
        .await
        .map_err(|error| format!("Could not reach provider: {error}"))?;

    if !response.status().is_success() {
        return Err(format!("Provider returned HTTP {}", response.status()));
    }

    let body = response
        .text()
        .await
        .map_err(|error| format!("Could not read model response: {error}"))?;
    parse_models_response(&body)
}

pub fn parse_models_response(body: &str) -> Result<Vec<String>, String> {
    let response: ModelsResponse = serde_json::from_str(body)
        .map_err(|error| format!("Could not parse model response: {error}"))?;
    let mut models: Vec<String> = response
        .data
        .into_iter()
        .map(|model| model.id)
        .filter(|id| !id.trim().is_empty())
        .collect();
    models.sort();
    models.dedup();

    if models.is_empty() {
        Err("Provider returned no models".to_string())
    } else {
        Ok(models)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_base_url_to_v1() {
        assert_eq!(
            normalize_base_url("https://example.com").unwrap(),
            "https://example.com/v1"
        );
        assert_eq!(
            normalize_base_url("https://example.com/v1/").unwrap(),
            "https://example.com/v1"
        );
    }

    #[test]
    fn rejects_empty_base_url() {
        let error = normalize_base_url("   ").unwrap_err();

        assert!(error.contains("Base URL"));
    }

    #[test]
    fn parses_and_sorts_models() {
        let models = parse_models_response(
            r#"{"data":[{"id":"z-model"},{"id":"a-model"},{"id":"a-model"}]}"#,
        )
        .unwrap();

        assert_eq!(models, ["a-model", "z-model"]);
    }
}
