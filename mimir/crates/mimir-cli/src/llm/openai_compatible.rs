const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Credentials {
    pub base_url: String,
    pub api_key: String,
}

impl Credentials {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Result<Self, String> {
        let base_url = cersei::OpenAi::normalize_openai_compatible_base_url(&base_url.into())
            .map_err(|error| error.to_string())?;
        let api_key = api_key.into().trim().to_string();
        if api_key.is_empty() {
            return Err("API key is required".to_string());
        }

        Ok(Self { base_url, api_key })
    }
}

pub const fn default_base_url() -> &'static str {
    OPENAI_DEFAULT_BASE_URL
}

pub async fn fetch_models(credentials: Credentials) -> Result<Vec<String>, String> {
    let provider = cersei::OpenAi::builder()
        .openai_compatible_base_url(&credentials.base_url)
        .map_err(|error| error.to_string())?
        .api_key(credentials.api_key)
        .build()
        .map_err(|error| error.to_string())?;
    let models = provider
        .list_models()
        .await
        .map_err(|error| format!("Could not fetch models: {error}"))?;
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
            Credentials::new("https://example.com", "key")
                .unwrap()
                .base_url,
            "https://example.com/v1"
        );
        assert_eq!(
            Credentials::new("https://example.com/v1/", "key")
                .unwrap()
                .base_url,
            "https://example.com/v1"
        );
    }

    #[test]
    fn rejects_empty_base_url() {
        let error = Credentials::new("   ", "key").unwrap_err();

        assert!(error.contains("Base URL"));
    }
}
