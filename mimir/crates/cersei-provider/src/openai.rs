//! OpenAI Chat Completions adapter for OpenAI-format providers.

use crate::registry::{HeaderSpec, ThinkingLevelMap};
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
        || supports_glm52_reasoning_effort(&model)
}

pub(crate) fn supports_glm52_reasoning_effort(model: &str) -> bool {
    model.trim().to_ascii_lowercase().contains("glm-5.2")
}

pub struct OpenAiChatCompletions {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    reasoning_content_replay: bool,
    thinking_level_map: Option<ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
}

impl OpenAiChatCompletions {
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
            headers: Vec::new(),
            cache_hints: ProviderCacheHintPolicy::disabled(),
            thinking_level_map: None,
            thinking_toggle: false,
            body_params: serde_json::Map::new(),
            client: reqwest::Client::new(),
        }
    }

    pub fn from_env() -> Result<Self> {
        let key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| CerseiError::Auth("OPENAI_API_KEY not set".into()))?;
        Ok(Self::new(Auth::ApiKey(key)))
    }

    pub fn builder() -> OpenAiChatCompletionsBuilder {
        OpenAiChatCompletionsBuilder::default()
    }

    /// Normalizes a base URL for OpenAI Chat Completions `/v1` APIs.
    pub fn normalize_chat_completions_base_url(raw: &str) -> Result<String> {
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

    /// Lists models from the OpenAI Chat Completions `/models` endpoint.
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
        let mut request = self.client.get(&url);
        if let Some(auth_header) = request::auth_header(&self.auth) {
            request = request.header("Authorization", auth_header);
        }
        for header in &self.headers {
            request = request.header(&header.name, &header.value);
        }

        let response = request.send().await?;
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
impl Provider for OpenAiChatCompletions {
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
            thinking: self.thinking_toggle
                || self.thinking_level_map.is_some()
                || supports_reasoning_effort(model),
            system_prompt: true,
            caching: self.cache_hints.enabled,
        }
    }

    fn cache_hint_policy(&self) -> ProviderCacheHintPolicy {
        self.cache_hints
    }

    async fn complete(&self, mut request: CompletionRequest) -> Result<CompletionStream> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        apply_cache_hint_policy(&mut request.options.cache_hints, self.cache_hints);
        let body = request::build_body_with_params(
            &request,
            &model,
            self.reasoning_content_replay,
            self.thinking_level_map.as_ref(),
            self.thinking_toggle,
            &self.body_params,
        );

        let url = format!("{}/chat/completions", self.base_url);
        let (tx, rx) = mpsc::channel(256);

        let mut req_builder = self
            .client
            .post(&url)
            .header("content-type", "application/json");
        if let Some(auth_header) = request::auth_header(&self.auth) {
            req_builder = req_builder.header("authorization", auth_header);
        }
        for header in &self.headers {
            req_builder = req_builder.header(&header.name, &header.value);
        }

        let req = req_builder.json(&body).build().map_err(CerseiError::Http)?;

        stream::spawn(self.client.clone(), req, tx);

        Ok(CompletionStream::new(rx))
    }

    async fn list_models(&self) -> Result<Vec<String>> {
        OpenAiChatCompletions::list_models(self).await
    }
}

// ─── Builder ─────────────────────────────────────────────────────────────────

#[derive(Default)]
pub struct OpenAiChatCompletionsBuilder {
    auth: Option<Auth>,
    base_url: Option<String>,
    model: Option<String>,
    headers: Vec<HeaderSpec>,
    cache_hints: ProviderCacheHintPolicy,
    reasoning_content_replay: Option<bool>,
    thinking_level_map: Option<ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: serde_json::Map<String, serde_json::Value>,
}

impl OpenAiChatCompletionsBuilder {
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.auth = Some(Auth::ApiKey(key.into()));
        self
    }

    pub fn auth(mut self, auth: Auth) -> Self {
        self.auth = Some(auth);
        self
    }

    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    pub fn chat_completions_base_url(mut self, url: impl AsRef<str>) -> Result<Self> {
        self.base_url = Some(OpenAiChatCompletions::normalize_chat_completions_base_url(
            url.as_ref(),
        )?);
        Ok(self)
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn headers(mut self, headers: Vec<HeaderSpec>) -> Self {
        self.headers = headers;
        self
    }

    /// Configures which automatic prompt-cache hints this adapter may send.
    pub fn cache_hint_policy(mut self, policy: ProviderCacheHintPolicy) -> Self {
        self.cache_hints = policy;
        self
    }

    /// Configures OpenAI Chat Completions `reasoning_content` replay.
    pub fn reasoning_content_replay(mut self, enabled: bool) -> Self {
        self.reasoning_content_replay = Some(enabled);
        self
    }

    /// Sets the provider-specific thinking effort map.
    pub fn thinking_level_map(mut self, map: Option<ThinkingLevelMap>) -> Self {
        self.thinking_level_map = map;
        self
    }

    /// Sets whether this model uses the OpenAI-compatible `enable_thinking` toggle.
    pub fn thinking_toggle(mut self, supported: bool) -> Self {
        self.thinking_toggle = supported;
        self
    }

    /// Sets static request body parameters merged into each completion.
    pub fn body_params(mut self, params: serde_json::Map<String, serde_json::Value>) -> Self {
        self.body_params = params;
        self
    }

    pub fn build(self) -> Result<OpenAiChatCompletions> {
        let auth = if let Some(auth) = self.auth {
            auth
        } else {
            return Err(CerseiError::Auth(
                "No API key provided. Set OPENAI_API_KEY or use .api_key()".into(),
            ));
        };

        let base_url = self.base_url.unwrap_or_else(|| OPENAI_API_BASE.to_string());
        let reasoning_content_replay = self
            .reasoning_content_replay
            .unwrap_or_else(|| OpenAiChatCompletions::default_reasoning_content_replay(&base_url));

        Ok(OpenAiChatCompletions {
            auth,
            base_url,
            default_model: self.model.unwrap_or_else(|| "gpt-4o".to_string()),
            headers: self.headers,
            cache_hints: self.cache_hints,
            reasoning_content_replay,
            thinking_level_map: self.thinking_level_map,
            thinking_toggle: self.thinking_toggle,
            body_params: self.body_params,
            client: reqwest::Client::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_base_url_is_not_normalized() {
        let provider = OpenAiChatCompletions::builder()
            .base_url("http://localhost:11434")
            .api_key("test")
            .build()
            .expect("provider should build");

        assert_eq!(provider.base_url, "http://localhost:11434");
        assert!(provider.reasoning_content_replay);
    }

    #[test]
    fn chat_completions_base_url_normalizes_to_v1() {
        let provider = OpenAiChatCompletions::builder()
            .chat_completions_base_url("http://localhost:11434")
            .expect("base url should normalize")
            .api_key("test")
            .build()
            .expect("provider should build");

        assert_eq!(provider.base_url, "http://localhost:11434/v1");
        assert!(provider.reasoning_content_replay);
    }

    #[test]
    fn official_openai_base_disables_reasoning_content_replay_by_default() {
        let provider = OpenAiChatCompletions::builder()
            .api_key("test")
            .build()
            .expect("provider should build");

        assert_eq!(provider.base_url, OPENAI_API_BASE);
        assert!(!provider.reasoning_content_replay);
    }

    #[test]
    fn openai_reasoning_models_report_thinking_capability() {
        let provider = OpenAiChatCompletions::builder()
            .api_key("test")
            .build()
            .expect("provider should build");

        assert!(provider.capabilities("gpt-5.5").thinking);
        assert!(provider.capabilities("o3-pro").thinking);
        assert!(provider.capabilities("glm-5.2-urg").thinking);
        assert!(!provider.capabilities("gpt-4o").thinking);
    }

    #[test]
    fn reasoning_content_replay_can_be_overridden() {
        let provider = OpenAiChatCompletions::builder()
            .chat_completions_base_url("http://localhost:11434")
            .expect("base url should normalize")
            .reasoning_content_replay(false)
            .api_key("test")
            .build()
            .expect("provider should build");

        assert!(!provider.reasoning_content_replay);
    }
}
