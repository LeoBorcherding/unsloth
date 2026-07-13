//! Google GoogleGenerativeAi provider: native GoogleGenerativeAi API client with streaming support.
//!
//! Uses Google's `generateContent` API directly rather than the OpenAI Chat Completions
//! shim, enabling access to native GoogleGenerativeAi features like safety settings,
//! grounding, and proper multimodal support.

use crate::registry::{HeaderSpec, ThinkingLevelMap};
use crate::*;
use cersei_types::*;
use tokio::sync::mpsc;

mod request;
mod stream;

const GOOGLE_GENERATIVE_AI_API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta";

// ─── GoogleGenerativeAi provider ────────────────────────────────────────────────────────

pub struct GoogleGenerativeAi {
    auth: Auth,
    base_url: String,
    default_model: String,
    headers: Vec<HeaderSpec>,
    thinking_level_map: Option<ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: serde_json::Map<String, serde_json::Value>,
    client: reqwest::Client,
}

impl GoogleGenerativeAi {
    pub fn new(api_key: impl Into<String>) -> Self {
        let base_url = std::env::var("GEMINI_BASE_URL")
            .ok()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| GOOGLE_GENERATIVE_AI_API_BASE.to_string());
        Self {
            auth: Auth::ApiKey(api_key.into()),
            base_url,
            default_model: String::new(),
            headers: Vec::new(),
            thinking_level_map: None,
            thinking_toggle: false,
            body_params: serde_json::Map::new(),
            client: reqwest::Client::new(),
        }
    }

    /// Create from `GOOGLE_API_KEY` or `GEMINI_API_KEY` environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("GOOGLE_API_KEY")
            .or_else(|_| std::env::var("GEMINI_API_KEY"))
            .map_err(|_| CerseiError::Auth("GOOGLE_API_KEY or GEMINI_API_KEY not set".into()))?;
        Ok(Self::new(key))
    }

    pub fn builder() -> GoogleGenerativeAiBuilder {
        GoogleGenerativeAiBuilder::default()
    }
}

#[async_trait::async_trait]
impl Provider for GoogleGenerativeAi {
    fn name(&self) -> &str {
        "google"
    }

    fn context_window(&self, _model: &str) -> u64 {
        0
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_use: true,
            vision: true,
            thinking: self.thinking_toggle || self.thinking_level_map.is_some(),
            system_prompt: true,
            caching: true,
        }
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionStream> {
        let model = if request.model.is_empty() {
            self.default_model.clone()
        } else {
            request.model.clone()
        };

        let body = request::build_body(
            &request,
            self.thinking_level_map.as_ref(),
            self.thinking_toggle,
            &self.body_params,
        );

        // SECURITY: never put the API key in the URL. Use the
        // `x-goog-api-key` header so that reqwest's error `Display` (which
        // prints the URL) cannot leak the secret into logs or error-wrapped
        // output.
        let url = format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.base_url, model
        );

        let (tx, rx) = mpsc::channel(256);

        let mut req_builder = self
            .client
            .post(&url)
            .header("content-type", "application/json");
        match &self.auth {
            Auth::ApiKey(key) | Auth::Bearer(key) => {
                req_builder = req_builder.header("x-goog-api-key", key);
            }
            Auth::None => {}
        }
        for header in &self.headers {
            req_builder = req_builder.header(&header.name, &header.value);
        }

        let req = req_builder.json(&body).build().map_err(CerseiError::Http)?;

        let client = self.client.clone();
        Ok(CompletionStream::spawned(
            rx,
            |transport_cancel| async move {
                tokio::select! {
                    () = transport_cancel.cancelled() => {}
                    () = stream::run(client, req, tx) => {}
                }
            },
        ))
    }
}

// ─── Builder ─────────────────────────────────────────────────────────────────

#[derive(Default)]
pub struct GoogleGenerativeAiBuilder {
    auth: Option<Auth>,
    base_url: Option<String>,
    model: Option<String>,
    headers: Vec<HeaderSpec>,
    thinking_level_map: Option<ThinkingLevelMap>,
    thinking_toggle: bool,
    body_params: serde_json::Map<String, serde_json::Value>,
}

impl GoogleGenerativeAiBuilder {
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

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn headers(mut self, headers: Vec<HeaderSpec>) -> Self {
        self.headers = headers;
        self
    }

    pub fn thinking_level_map(mut self, map: Option<ThinkingLevelMap>) -> Self {
        self.thinking_level_map = map;
        self
    }

    pub const fn thinking_toggle(mut self, supported: bool) -> Self {
        self.thinking_toggle = supported;
        self
    }

    pub fn body_params(mut self, params: serde_json::Map<String, serde_json::Value>) -> Self {
        self.body_params = params;
        self
    }

    pub fn build(self) -> Result<GoogleGenerativeAi> {
        let auth = if let Some(auth) = self.auth {
            auth
        } else {
            return Err(CerseiError::Auth(
                "No API key provided. Set GOOGLE_API_KEY or GEMINI_API_KEY or use .api_key()"
                    .into(),
            ));
        };

        Ok(GoogleGenerativeAi {
            auth,
            base_url: self
                .base_url
                .unwrap_or_else(|| GOOGLE_GENERATIVE_AI_API_BASE.to_string()),
            default_model: self.model.unwrap_or_default(),
            headers: self.headers,
            thinking_level_map: self.thinking_level_map,
            thinking_toggle: self.thinking_toggle,
            body_params: self.body_params,
            client: reqwest::Client::new(),
        })
    }
}
