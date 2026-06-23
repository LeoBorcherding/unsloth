//! OpenAI-compatible provider (works with OpenAI, Azure, Ollama, etc.)

use crate::*;
use cersei_types::*;
use serde::Deserialize;
use tokio::sync::mpsc;

mod request;
mod stream;

const OPENAI_API_BASE: &str = "https://api.openai.com/v1";

pub(crate) fn supports_reasoning_effort(model: &str) -> bool {
    let model = model.trim().to_ascii_lowercase();
    model.starts_with("gpt-5")
        || model.starts_with("o1")
        || model.starts_with("o3")
        || model.starts_with("o4")
}

pub struct OpenAi {
    auth: Auth,
    base_url: String,
    default_model: String,
    reasoning_content_replay: bool,
    client: reqwest::Client,
}

impl OpenAi {
    pub fn new(auth: Auth) -> Self {
        let base_url = std::env::var("OPENAI_BASE_URL")
            .ok()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| OPENAI_API_BASE.to_string());
        Self {
            auth,
            reasoning_content_replay: Self::default_reasoning_content_replay(&base_url),
            base_url,
            default_model: "gpt-4o".to_string(),
            client: reqwest::Client::new(),
        }
    }

    pub fn from_env() -> Result<Self> {
        let key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| CerseiError::Auth("OPENAI_API_KEY not set".into()))?;
        Ok(Self::new(Auth::ApiKey(key)))
    }

    pub fn builder() -> OpenAiBuilder {
        OpenAiBuilder::default()
    }

    /// Normalizes a base URL for OpenAI-compatible `/v1` APIs.
    pub fn normalize_openai_compatible_base_url(raw: &str) -> Result<String> {
        let trimmed = raw.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(CerseiError::Config("Base URL is required".to_string()));
        }

        if trimmed.ends_with("/v1") {
            Ok(trimmed.to_string())
        } else {
            Ok(format!("{trimmed}/v1"))
        }
    }

    fn default_reasoning_content_replay(base_url: &str) -> bool {
        base_url.trim_end_matches('/') != OPENAI_API_BASE
    }

    /// Lists models from the OpenAI-compatible `/models` endpoint.
    pub async fn list_models(&self) -> Result<Vec<String>> {
        #[derive(Deserialize)]
        struct ModelsResponse {
            data: Vec<ModelEntry>,
        }

        #[derive(Deserialize)]
        struct ModelEntry {
            id: String,
        }

        fn model_ids(data: Vec<ModelEntry>) -> Vec<String> {
            let mut models = data
                .into_iter()
                .map(|model| model.id)
                .filter(|id| !id.trim().is_empty())
                .collect::<Vec<_>>();
            models.sort();
            models.dedup();
            models
        }

        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let auth_header = match &self.auth {
            Auth::ApiKey(key) | Auth::Bearer(key) => format!("Bearer {key}"),
        };

        let response = self
            .client
            .get(&url)
            .header("Authorization", auth_header)
            .send()
            .await?;
        let body: ModelsResponse = parse_models_response(response).await?;
        Ok(model_ids(body.data))
    }
}

async fn parse_models_response<T>(response: reqwest::Response) -> Result<T>
where
    T: for<'de> Deserialize<'de>,
{
    let status = response.status();
    if !status.is_success() {
        let message = response.text().await.unwrap_or_else(|_| status.to_string());
        return Err(CerseiError::ProviderStatus {
            status: status.as_u16(),
            message,
        });
    }

    Ok(response.json::<T>().await?)
}

#[async_trait::async_trait]
impl Provider for OpenAi {
    fn name(&self) -> &str {
        "openai"
    }

    fn context_window(&self, model: &str) -> u64 {
        match model {
            m if m.contains("gpt-5") => 1_000_000,
            m if m.starts_with("o1") || m.starts_with("o3") => 200_000,
            m if m.contains("gpt-4o") => 128_000,
            m if m.contains("gpt-4-turbo") => 128_000,
            m if m.contains("gpt-4") => 8_192,
            m if m.contains("gpt-3.5") => 16_385,
            _ => 128_000,
        }
    }

    fn capabilities(&self, model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            vision: true,
            thinking: supports_reasoning_effort(model),
            system_prompt: true,
            caching: false,
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        let body = request::build_body(&request, &model, self.reasoning_content_replay);

        let url = format!("{}/chat/completions", self.base_url);
        let auth_header = request::auth_header(&self.auth);

        let (tx, rx) = mpsc::channel(256);

        let req = self
            .client
            .post(&url)
            .header("authorization", &auth_header)
            .header("content-type", "application/json")
            .json(&body)
            .build()
            .map_err(CerseiError::Http)?;

        stream::spawn(self.client.clone(), req, tx);

        Ok(CompletionStream::new(rx))
    }

    async fn list_models(&self) -> Result<Vec<String>> {
        OpenAi::list_models(self).await
    }
}

// ─── Builder ─────────────────────────────────────────────────────────────────

#[derive(Default)]
pub struct OpenAiBuilder {
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    reasoning_content_replay: Option<bool>,
}

impl OpenAiBuilder {
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    pub fn openai_compatible_base_url(mut self, url: impl AsRef<str>) -> Result<Self> {
        self.base_url = Some(OpenAi::normalize_openai_compatible_base_url(url.as_ref())?);
        Ok(self)
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Configures OpenAI-compatible `reasoning_content` replay.
    pub fn reasoning_content_replay(mut self, enabled: bool) -> Self {
        self.reasoning_content_replay = Some(enabled);
        self
    }

    pub fn build(self) -> Result<OpenAi> {
        let auth = if let Some(key) = self.api_key {
            Auth::ApiKey(key)
        } else {
            return Err(CerseiError::Auth(
                "No API key provided. Set OPENAI_API_KEY or use .api_key()".into(),
            ));
        };

        let base_url = self.base_url.unwrap_or_else(|| OPENAI_API_BASE.to_string());
        let reasoning_content_replay = self
            .reasoning_content_replay
            .unwrap_or_else(|| OpenAi::default_reasoning_content_replay(&base_url));

        Ok(OpenAi {
            auth,
            base_url,
            default_model: self.model.unwrap_or_else(|| "gpt-4o".to_string()),
            reasoning_content_replay,
            client: reqwest::Client::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_base_url_is_not_normalized() {
        let provider = OpenAi::builder()
            .base_url("http://localhost:11434")
            .api_key("test")
            .build()
            .expect("provider should build");

        assert_eq!(provider.base_url, "http://localhost:11434");
        assert!(provider.reasoning_content_replay);
    }

    #[test]
    fn openai_compatible_base_url_normalizes_to_v1() {
        let provider = OpenAi::builder()
            .openai_compatible_base_url("http://localhost:11434")
            .expect("base url should normalize")
            .api_key("test")
            .build()
            .expect("provider should build");

        assert_eq!(provider.base_url, "http://localhost:11434/v1");
        assert!(provider.reasoning_content_replay);
    }

    #[test]
    fn official_openai_base_disables_reasoning_content_replay_by_default() {
        let provider = OpenAi::builder()
            .api_key("test")
            .build()
            .expect("provider should build");

        assert_eq!(provider.base_url, OPENAI_API_BASE);
        assert!(!provider.reasoning_content_replay);
    }

    #[test]
    fn openai_reasoning_models_report_thinking_capability() {
        let provider = OpenAi::builder()
            .api_key("test")
            .build()
            .expect("provider should build");

        assert!(provider.capabilities("gpt-5.5").thinking);
        assert!(provider.capabilities("o3-pro").thinking);
        assert!(!provider.capabilities("gpt-4o").thinking);
    }

    #[test]
    fn reasoning_content_replay_can_be_overridden() {
        let provider = OpenAi::builder()
            .openai_compatible_base_url("http://localhost:11434")
            .expect("base url should normalize")
            .reasoning_content_replay(false)
            .api_key("test")
            .build()
            .expect("provider should build");

        assert!(!provider.reasoning_content_replay);
    }
}
