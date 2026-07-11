use std::path::PathBuf;
use std::sync::Arc;

use cersei_hooks::Hook;
use cersei_memory::{MimirMemory, SessionStore};
use cersei_provider::Provider;
use cersei_tools::Tool;

use crate::{
    Agent, AgentIntegrations, CerseiError, ConversationState, Message, ModelSettings,
    PromptSettings, RuntimeSettings, SessionEvent, SessionEventHandler, TurnLimit, Usage,
    contract::SkillSummary, turn_mode::router::ModeRouter,
};

pub struct AgentBuilder {
    provider: Option<Arc<dyn Provider>>,

    summary_provider: Option<Arc<dyn Provider>>,
    summary_provider_id: Option<String>,
    summary_model: Option<String>,
    summary_max_output_tokens: Option<u32>,
    execution_provider_id: Option<String>,
    router: Option<ModeRouter>,
    tools: Vec<Box<dyn Tool>>,
    model: ModelSettings,
    prompts: PromptSettings,
    runtime: BuilderRuntimeSettings,
    integrations: BuilderIntegrations,
    conversation: BuilderConversationState,
}

struct BuilderRuntimeSettings {
    working_dir: Option<PathBuf>,
    tool_output_artifact_dir: Option<PathBuf>,
    tool_runtime: cersei_tools::ToolRuntimeState,
    cancel_token: Option<tokio_util::sync::CancellationToken>,
    build_brainstorm_enabled: bool,
    available_skills: Vec<SkillSummary>,

    project_trusted: bool,
    cache_environment: Vec<(String, String)>,
}

struct BuilderIntegrations {
    memory: Option<Arc<dyn SessionStore>>,

    mimir_memory: Option<MimirMemory>,
    hooks: Vec<Arc<dyn Hook>>,
    event_handler: Option<SessionEventHandler>,
}

#[derive(Default)]
struct BuilderConversationState {
    session_id: Option<String>,
    initial_messages: Option<Vec<Message>>,
}

impl Default for AgentBuilder {
    fn default() -> Self {
        Self {
            provider: None,

            summary_provider: None,
            summary_provider_id: None,
            summary_model: None,
            summary_max_output_tokens: None,
            execution_provider_id: None,
            router: None,
            tools: Vec::new(),
            model: ModelSettings {
                model: None,
                turn_limit: None,
                max_tokens: 16384,
                temperature: None,
                thinking_budget: None,
                reasoning_effort: None,
                openai: cersei_provider::OpenAiProviderOptions::default(),
            },
            prompts: PromptSettings::default(),
            runtime: BuilderRuntimeSettings {
                working_dir: None,
                tool_output_artifact_dir: None,
                tool_runtime: cersei_tools::ToolRuntimeState::new(),
                cancel_token: None,
                build_brainstorm_enabled: false,
                available_skills: Vec::new(),
                project_trusted: true,

                cache_environment: Vec::new(),
            },
            integrations: BuilderIntegrations {
                memory: None,

                mimir_memory: None,
                hooks: Vec::new(),
                event_handler: None,
            },
            conversation: BuilderConversationState::default(),
        }
    }
}

impl AgentBuilder {
    #[must_use]
    pub fn provider(mut self, provider: impl Provider + 'static) -> Self {
        self.provider = Some(Arc::new(provider));
        self
    }

    /// Uses an already shared provider.
    #[must_use]
    pub fn shared_provider(mut self, provider: Arc<dyn Provider>) -> Self {
        self.provider = Some(provider);
        self
    }

    /// Uses a resolved shared provider and model for all generated summaries.
    #[must_use]
    pub fn shared_summary_provider(
        mut self,
        provider: Arc<dyn Provider>,
        provider_id: impl Into<String>,
        model: impl Into<String>,
        max_output_tokens: Option<u32>,
    ) -> Self {
        self.summary_provider = Some(provider);
        self.summary_provider_id = Some(provider_id.into());
        self.summary_model = Some(model.into());
        self.summary_max_output_tokens = max_output_tokens;
        self
    }

    /// Sets the stable provider identity for main model execution.
    #[must_use]
    pub fn execution_provider_id(mut self, provider_id: impl Into<String>) -> Self {
        self.execution_provider_id = Some(provider_id.into());
        self
    }

    /// Attaches a separate shared provider and model for lightweight mode routing.
    #[must_use]
    pub fn mode_router(
        mut self,
        provider: impl Provider + 'static,
        model: impl Into<String>,
    ) -> Self {
        self.router = Some(ModeRouter::new(Arc::new(provider), model));
        self
    }

    #[must_use]
    pub fn tool(mut self, t: impl Tool + 'static) -> Self {
        self.tools.push(Box::new(t));
        self
    }

    #[must_use]
    pub fn tools(mut self, ts: Vec<Box<dyn Tool>>) -> Self {
        self.tools.extend(ts);
        self
    }

    #[must_use]
    pub fn system_prompt(mut self, s: impl Into<String>) -> Self {
        self.prompts.system_prompt = Some(s.into());
        self
    }

    /// Sets role instructions rendered separately from project guidelines.
    #[must_use]
    pub fn role_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompts.role_prompt = Some(prompt.into());
        self
    }

    #[must_use]
    pub fn model(mut self, m: impl Into<String>) -> Self {
        self.model.model = Some(m.into());
        self
    }

    /// Applies a soft wrap-up boundary with a bounded grace allowance.
    #[must_use]
    pub fn turn_limit(mut self, limit: TurnLimit) -> Self {
        self.model.turn_limit = Some(limit);
        self
    }

    #[must_use]
    pub fn max_tokens(mut self, n: u32) -> Self {
        self.model.max_tokens = n;
        self
    }

    #[must_use]
    pub fn temperature(mut self, t: f32) -> Self {
        self.model.temperature = Some(t);
        self
    }

    #[must_use]
    pub fn thinking_budget(mut self, tokens: u32) -> Self {
        self.model.thinking_budget = Some(tokens);
        self
    }

    #[must_use]
    pub fn reasoning_effort(mut self, effort: cersei_provider::registry::ReasoningEffort) -> Self {
        self.model.reasoning_effort = Some(effort);
        self
    }

    #[must_use]
    pub fn openai_options(mut self, options: cersei_provider::OpenAiProviderOptions) -> Self {
        self.model.openai = options;
        self
    }

    #[must_use]
    pub fn openai_reasoning_summary(
        mut self,
        summary: cersei_provider::OpenAiReasoningSummary,
    ) -> Self {
        self.model.openai.reasoning_summary = Some(summary);
        self
    }

    #[must_use]
    pub fn openai_text_verbosity(
        mut self,
        verbosity: cersei_provider::OpenAiTextVerbosity,
    ) -> Self {
        self.model.openai.text_verbosity = Some(verbosity);
        self
    }

    #[must_use]
    pub fn openai_service_tier(mut self, tier: cersei_provider::OpenAiServiceTier) -> Self {
        self.model.openai.service_tier = Some(tier);
        self
    }

    #[must_use]
    pub fn openai_oauth_transport(
        mut self,
        transport: cersei_provider::OpenAiOauthTransport,
    ) -> Self {
        self.model.openai.oauth_transport = Some(transport);
        self
    }

    #[must_use]
    pub fn working_dir(mut self, p: impl Into<PathBuf>) -> Self {
        self.runtime.working_dir = Some(p.into());
        self
    }

    /// Set the session directory used for tool-output artifacts.
    #[must_use]
    pub fn tool_output_artifact_dir(mut self, p: impl Into<PathBuf>) -> Self {
        self.runtime.tool_output_artifact_dir = Some(p.into());
        self
    }

    #[must_use]
    pub fn inherited_tool_runtime(mut self, state: cersei_tools::ToolRuntimeState) -> Self {
        self.runtime.tool_runtime = state;
        self
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn memory(mut self, m: impl SessionStore + 'static) -> Self {
        self.integrations.memory = Some(Arc::new(m));
        self
    }

    /// Uses an existing shared session store.
    #[must_use]
    pub fn shared_memory(mut self, memory: Arc<dyn SessionStore>) -> Self {
        self.integrations.memory = Some(memory);
        self
    }

    /// Attach the runtime-owned long-term Mimir memory store.
    #[must_use]
    pub fn mimir_memory(mut self, memory: MimirMemory) -> Self {
        self.integrations.mimir_memory = Some(memory);
        self
    }

    /// Records whether the current project is trusted for automatic learning.
    #[must_use]
    pub fn project_trusted(mut self, trusted: bool) -> Self {
        self.runtime.project_trusted = trusted;
        self
    }

    #[must_use]
    pub fn session_id(mut self, id: impl Into<String>) -> Self {
        self.conversation.session_id = Some(id.into());
        self
    }

    #[must_use]
    pub fn hook(mut self, h: impl Hook + 'static) -> Self {
        self.integrations.hooks.push(Arc::new(h));
        self
    }

    #[must_use]
    pub fn on_event(mut self, f: impl Fn(&SessionEvent) + Send + Sync + 'static) -> Self {
        self.integrations.event_handler = Some(Box::new(f));
        self
    }

    #[must_use]
    pub fn cancel_token(mut self, token: tokio_util::sync::CancellationToken) -> Self {
        self.runtime.cancel_token = Some(token);
        self
    }

    /// Enable or disable router access to brainstorm mode.
    #[must_use]
    pub fn brainstorm_mode_enabled(mut self, enabled: bool) -> Self {
        self.runtime.build_brainstorm_enabled = enabled;
        self
    }

    /// Pre-populate conversation history (for provider switching mid-session).
    #[must_use]
    pub fn with_messages(mut self, msgs: Vec<Message>) -> Self {
        self.conversation.initial_messages = Some(msgs);
        self
    }

    /// Attach active Agent Skill summaries for the model contract.
    #[must_use]
    pub fn available_skills(mut self, skills: Vec<SkillSummary>) -> Self {
        self.runtime.available_skills = skills;
        self
    }

    /// Adds a stable cache-family environment bit.
    #[must_use]
    pub fn cache_environment_bit(
        mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.runtime
            .cache_environment
            .push((key.into(), value.into()));
        self
    }

    /// Builds an agent from this configuration.
    ///
    /// # Errors
    ///
    /// Returns an error when no provider is configured.
    pub fn build(self) -> cersei_types::Result<Agent> {
        let provider = self
            .provider
            .ok_or_else(|| CerseiError::Config("Provider is required".into()))?;
        let execution_provider_id = self
            .execution_provider_id
            .unwrap_or_else(|| provider.name().to_string());
        let execution_model = self
            .model
            .model
            .clone()
            .unwrap_or_else(|| "default".to_string());
        let summary_provider = self
            .summary_provider
            .unwrap_or_else(|| Arc::clone(&provider));
        let summary_provider_id = self
            .summary_provider_id
            .unwrap_or_else(|| execution_provider_id.clone());
        let summary_model = self
            .summary_model
            .unwrap_or_else(|| execution_model.clone());
        let summary = Arc::new(crate::summary_runtime::SummaryRuntime::new(
            summary_provider,
            summary_provider_id,
            summary_model,
            self.summary_max_output_tokens,
        ));

        let working_dir = self
            .runtime
            .working_dir
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let session_id = self
            .conversation
            .session_id
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let artifact_filesystem = self
            .runtime
            .tool_output_artifact_dir
            .as_ref()
            .map(|path| crate::runner::tool_output::open_artifact_filesystem(path, &session_id))
            .transpose()?;

        Ok(Agent {
            provider,
            router: self.router,
            tools: self.tools,
            model: self.model,
            prompts: self.prompts,
            runtime: RuntimeSettings {
                working_dir,
                tool_output_artifact_dir: self.runtime.tool_output_artifact_dir,
                artifact_filesystem,
                #[cfg(test)]
                artifact_delete_fail_once: std::sync::atomic::AtomicBool::new(false),
                tool_runtime: self.runtime.tool_runtime,

                artifact_lifecycle: tokio::sync::Mutex::new(()),
                in_flight_artifacts: parking_lot::Mutex::new(std::collections::HashMap::new()),

                image_cache: parking_lot::Mutex::new(std::collections::HashMap::new()),
                history_compression: crate::history_compression::HistoryCompressionCoordinator::new(
                    execution_provider_id,
                    execution_model,
                    Arc::clone(&summary),
                ),
                summary,
                cancel_token: self.runtime.cancel_token.unwrap_or_default(),
                active_run_cancel: Arc::new(parking_lot::Mutex::new(None)),
                mode_selection: parking_lot::Mutex::new(None),
                build_brainstorm_enabled: self.runtime.build_brainstorm_enabled,
                available_skills: self.runtime.available_skills,

                project_trusted: self.runtime.project_trusted,
                cache_environment: self.runtime.cache_environment,
            },
            integrations: AgentIntegrations {
                memory: self.integrations.memory,

                mimir_memory: self.integrations.mimir_memory,
                hooks: self.integrations.hooks,
                event_handler: self.integrations.event_handler,
            },
            conversation: ConversationState {
                session_id: Some(session_id),
                messages: Arc::new(parking_lot::Mutex::new(
                    self.conversation.initial_messages.unwrap_or_default(),
                )),
                cumulative_usage: Arc::new(parking_lot::Mutex::new(Usage::default())),
            },
        })
    }
}
