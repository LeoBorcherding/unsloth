use std::{
    collections::HashMap,
    hash::BuildHasher,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use mimir_provider::{
    Provider,
    catalog::{CatalogModel, InvocationContext, ModelProviderCatalog, ProviderTerminal},
    registry::{
        ApiFormat, AuthStore, ModelRow, ProviderCredential, ProviderRegistry, ProviderSpec,
        ResolvedModel,
    },
};
use mimir_types::MimirError;

use tokio_util::sync::CancellationToken;

const MODEL_LIST_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, PartialEq)]
pub struct ConnectionDraft {
    provider: ProviderSpec,
    auth: AuthStore,
    refresh_live_models: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedModels {
    pub models: Vec<String>,
    pub live: bool,
}

#[derive(Clone)]
pub struct Connection {
    model: ConnectionModel,
}

#[derive(Clone)]
enum ConnectionModel {
    Native {
        resolved: ResolvedModel,
    },
    Contributed {
        descriptor: CatalogModel,
        catalog: ModelProviderCatalog,
    },
}

impl std::fmt::Debug for Connection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Connection")
            .field("provider", &self.provider_id())
            .field("model", &self.model())
            .finish_non_exhaustive()
    }
}

impl PartialEq for Connection {
    fn eq(&self, other: &Self) -> bool {
        self.provider_id() == other.provider_id()
            && self.model() == other.model()
            && match (&self.model, &other.model) {
                (
                    ConnectionModel::Contributed {
                        descriptor: left, ..
                    },
                    ConnectionModel::Contributed {
                        descriptor: right, ..
                    },
                ) => left.generation == right.generation && left.model == right.model,
                (ConnectionModel::Native { .. }, ConnectionModel::Native { .. }) => true,
                _ => false,
            }
    }
}

impl ConnectionDraft {
    pub fn new(provider: ProviderSpec, auth: AuthStore) -> Self {
        Self {
            provider,
            auth,
            refresh_live_models: true,
        }
    }

    pub fn use_cached_models(mut self) -> Self {
        self.refresh_live_models = false;
        self
    }

    pub fn with_provider(&self, provider: ProviderSpec) -> Self {
        Self {
            provider,
            auth: self.auth.clone(),
            refresh_live_models: self.refresh_live_models,
        }
    }

    pub fn provider_id(&self) -> &str {
        &self.provider.id
    }

    pub fn provider(&self) -> &ProviderSpec {
        &self.provider
    }

    pub fn with_model(&self, model: impl Into<String>) -> Result<Connection, String> {
        let model = model.into();
        let registry = ProviderRegistry::with_configured([self.provider.clone()]);
        let resolved = registry
            .resolve_model(&self.provider.id, &model, &self.auth)
            .map_err(|error| error.to_string())?;
        Ok(Connection::native(resolved))
    }

    pub fn status_label(&self) -> String {
        self.provider.name.clone()
    }

    pub fn model_display(&self, model: &str) -> String {
        if self.provider.id == "openrouter" {
            format!("{}/{model}", self.provider.id)
        } else {
            model.to_string()
        }
    }
}

impl Connection {
    fn native(resolved: ResolvedModel) -> Self {
        Self {
            model: ConnectionModel::Native { resolved },
        }
    }

    fn contributed(descriptor: CatalogModel, catalog: ModelProviderCatalog) -> Self {
        Self {
            model: ConnectionModel::Contributed {
                descriptor,
                catalog,
            },
        }
    }

    pub fn provider_id(&self) -> &str {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.provider_id(),
            ConnectionModel::Contributed { descriptor, .. } => &descriptor.provider_id,
        }
    }

    pub fn model(&self) -> &str {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.model_id(),
            ConnectionModel::Contributed { descriptor, .. } => &descriptor.model.id,
        }
    }

    pub fn resolved(&self) -> Option<&ResolvedModel> {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => Some(resolved),
            ConnectionModel::Contributed { .. } => None,
        }
    }

    pub fn capabilities(&self) -> mimir_provider::ProviderCapabilities {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.capabilities(),
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.capabilities,
        }
    }

    pub fn context_window(&self) -> u64 {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => {
                resolved.context_window().unwrap_or_default()
            }
            ConnectionModel::Contributed { descriptor, .. } => {
                descriptor.model.context_window.unwrap_or_default()
            }
        }
    }

    pub fn max_output_tokens(&self) -> Option<u32> {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.max_output_tokens(),
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.max_output_tokens,
        }
    }

    pub fn display_label(&self) -> String {
        format!("{}/{}", self.provider_id(), self.model())
    }

    pub async fn register_native_if_missing(
        &self,
        catalog: &ModelProviderCatalog,
        owner: impl Into<String>,
    ) -> mimir_types::Result<Option<mimir_provider::catalog::ProviderRegistration>> {
        let qualified = self.display_label();
        if catalog.models().iter().any(|model| model.id == qualified) {
            return Ok(None);
        }
        let ConnectionModel::Native { resolved } = &self.model else {
            return Err(MimirError::Provider(format!(
                "selected model `{qualified}` is no longer registered"
            )));
        };
        let model = resolved.model_id().to_string();
        let descriptor = mimir_provider::catalog::ModelDescriptor {
            id: model.clone(),
            name: Some(model),
            context_window: resolved.context_window(),
            max_output_tokens: resolved.max_output_tokens(),
            capabilities: resolved.capabilities(),
            cache_hints: resolved.cache_hints,
        };
        let provider = Arc::from(ProviderRegistry::build_provider(resolved));
        catalog
            .register(
                owner,
                resolved.provider_id(),
                Arc::new(mimir_provider::catalog::NativeProviderFactory::from_models(
                    vec![(descriptor, provider)],
                )),
            )
            .await
            .map(Some)
    }

    #[cfg(test)]

    pub fn provider(&self) -> Arc<dyn Provider> {
        self.provider_for_session(Path::new("."), None, None)
    }

    pub fn provider_for_session(
        &self,
        workspace: &Path,
        session_id: Option<&str>,
        memory: Option<Arc<mimir_memory::JsonlSessionStore>>,
    ) -> Arc<dyn Provider> {
        match &self.model {
            ConnectionModel::Native { resolved } => Arc::new(NativeCatalogProvider {
                resolved: resolved.clone(),
                catalog: ModelProviderCatalog::new(),
                registration: Arc::new(tokio::sync::OnceCell::new()),
                workspace: workspace.to_path_buf(),
                session_id: session_id.map(str::to_owned),
                memory,
            }),
            ConnectionModel::Contributed {
                descriptor,
                catalog,
            } => Arc::new(CatalogProvider {
                catalog: catalog.clone(),
                descriptor: descriptor.clone(),
                workspace: workspace.to_path_buf(),
                session_id: session_id.map(str::to_owned),
                memory,
            }),
        }
    }

    pub fn model_supports_thinking(&self) -> bool {
        self.capabilities().thinking
    }

    pub fn model_supports_image_input(&self) -> bool {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.supports_image_input(),
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.capabilities.vision,
        }
    }
}

struct NativeCatalogProvider {
    resolved: ResolvedModel,
    catalog: ModelProviderCatalog,
    registration: Arc<tokio::sync::OnceCell<Arc<mimir_provider::catalog::ProviderRegistration>>>,
    workspace: PathBuf,
    session_id: Option<String>,
    memory: Option<Arc<mimir_memory::JsonlSessionStore>>,
}

impl NativeCatalogProvider {
    async fn infer(
        &self,
        request: mimir_provider::CompletionRequest,
        context: InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let resolved = self.resolved.clone();
        let catalog = self.catalog.clone();
        let registration = self
            .registration
            .get_or_try_init(|| async move {
                let model = resolved.model_id().to_string();
                let descriptor = mimir_provider::catalog::ModelDescriptor {
                    id: model.clone(),
                    name: Some(model.clone()),
                    context_window: resolved.context_window(),
                    max_output_tokens: resolved.max_output_tokens(),
                    capabilities: resolved.capabilities(),
                    cache_hints: resolved.cache_hints,
                };
                let provider = Arc::from(ProviderRegistry::build_provider(&resolved));
                catalog
                    .register(
                        "native-connection",
                        resolved.provider_id(),
                        Arc::new(mimir_provider::catalog::NativeProviderFactory::from_models(
                            vec![(descriptor, provider)],
                        )),
                    )
                    .await
                    .map(Arc::new)
            })
            .await?;
        let qualified = format!(
            "{}/{}",
            self.resolved.provider_id(),
            self.resolved.model_id()
        );
        let inference = self
            .catalog
            .infer_exact(&qualified, registration.generation(), request, context)
            .await?;
        Ok(catalog_completion_stream(inference))
    }
}

#[async_trait::async_trait]
impl Provider for NativeCatalogProvider {
    fn name(&self) -> &str {
        self.resolved.provider_id()
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.resolved.context_window().unwrap_or_default()
    }

    fn capabilities(&self, _model: &str) -> mimir_provider::ProviderCapabilities {
        self.resolved.capabilities()
    }

    fn cache_hint_policy(&self) -> mimir_provider::ProviderCacheHintPolicy {
        self.resolved.cache_hints
    }

    async fn complete(
        &self,
        request: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let operation_id = request
            .options
            .provider_turn_id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let conversation_revision = match (&self.memory, &self.session_id) {
            (Some(memory), Some(session_id)) => memory
                .session_revision(session_id)
                .await
                .ok()
                .map(|revision| revision.generation),
            _ => None,
        };
        self.infer(
            request,
            InvocationContext {
                workspace: self.workspace.clone(),
                workspace_id: self.workspace.display().to_string(),
                session_id: self.session_id.clone(),
                conversation_revision,
                operation_id,
                deadline: None,
                cancellation: CancellationToken::new(),
            },
        )
        .await
    }

    async fn complete_with_context(
        &self,
        request: mimir_provider::CompletionRequest,
        context: InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        self.infer(request, context).await
    }
}

struct CatalogProvider {
    catalog: ModelProviderCatalog,
    descriptor: CatalogModel,
    workspace: PathBuf,
    session_id: Option<String>,
    memory: Option<Arc<mimir_memory::JsonlSessionStore>>,
}

#[async_trait::async_trait]
impl Provider for CatalogProvider {
    fn name(&self) -> &str {
        &self.descriptor.provider_id
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.descriptor.model.context_window.unwrap_or_default()
    }

    fn capabilities(&self, _model: &str) -> mimir_provider::ProviderCapabilities {
        self.descriptor.model.capabilities
    }

    fn cache_hint_policy(&self) -> mimir_provider::ProviderCacheHintPolicy {
        self.descriptor.model.cache_hints
    }

    async fn complete(
        &self,
        request: mimir_provider::CompletionRequest,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let qualified = self.descriptor.id.clone();
        let operation_id = request
            .options
            .provider_turn_id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let conversation_revision = match (&self.memory, &self.session_id) {
            (Some(memory), Some(session_id)) => {
                let target = memory.active_leaf_target(session_id).await.ok();
                match target {
                    Some(target) => memory
                        .project_session(session_id, target)
                        .await
                        .ok()
                        .map(|projection| projection.generation),
                    None => None,
                }
            }
            _ => None,
        };

        let inference = self
            .catalog
            .infer_exact(
                &qualified,
                self.descriptor.generation,
                request,
                InvocationContext {
                    workspace: self.workspace.clone(),
                    workspace_id: self.workspace.display().to_string(),
                    session_id: self.session_id.clone(),
                    conversation_revision,
                    operation_id,
                    deadline: None,
                    cancellation: CancellationToken::new(),
                },
            )
            .await?;
        Ok(catalog_completion_stream(inference))
    }
    async fn complete_with_context(
        &self,
        request: mimir_provider::CompletionRequest,
        context: InvocationContext,
    ) -> mimir_types::Result<mimir_provider::CompletionStream> {
        let inference = self
            .catalog
            .infer_exact(
                &self.descriptor.id,
                self.descriptor.generation,
                request,
                context,
            )
            .await?;
        Ok(catalog_completion_stream(inference))
    }

    async fn list_models(&self) -> mimir_types::Result<Vec<String>> {
        Ok(self
            .catalog
            .models()
            .into_iter()
            .filter(|model| model.provider_id == self.descriptor.provider_id)
            .map(|model| model.model.id)
            .collect())
    }
}

fn catalog_completion_stream(
    mut inference: mimir_provider::catalog::CatalogInference,
) -> mimir_provider::CompletionStream {
    let (sender, receiver) = tokio::sync::mpsc::channel(64);
    tokio::spawn(async move {
        while let Some(event) = inference.events.recv().await {
            if sender.send(event).await.is_err() {
                return;
            }
        }
        let terminal = (&mut inference.outcome).await;
        let failure = match terminal {
            Ok(Ok(ProviderTerminal::End(_))) => None,
            Ok(Ok(ProviderTerminal::Cancelled)) => Some(mimir_types::ProviderFailure::fatal(
                "provider request was cancelled",
                None,
            )),
            Ok(Ok(ProviderTerminal::Deadline)) => Some(mimir_types::ProviderFailure::fatal(
                "provider request deadline expired",
                None,
            )),
            Ok(Ok(ProviderTerminal::Failed(failure))) => Some(failure),
            Ok(Err(error)) => Some(mimir_types::ProviderFailure::fatal(error.to_string(), None)),
            Err(_) => Some(mimir_types::ProviderFailure::fatal(
                "provider ended without a terminal outcome",
                None,
            )),
        };
        if let Some(failure) = failure {
            let _ = sender
                .send(mimir_types::StreamEvent::Error { failure })
                .await;
        }
    });
    mimir_provider::CompletionStream::new(receiver)
}

pub fn registry_for_session(session_config: &crate::session::SessionConfig) -> ProviderRegistry {
    ProviderRegistry::with_configured(session_config.custom_providers.values().cloned())
}

const PERPLEXITY_PROVIDER_ID: &str = "perplexity";

pub(crate) fn model_provider_is_enabled<S: BuildHasher>(
    provider_id: &str,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> bool {
    provider_id != PERPLEXITY_PROVIDER_ID
        || credentials
            .get(provider_id)
            .is_some_and(ProviderCredential::has_auth_material)
}

/// Absence is valid when opening a session for non-model commands.
pub(crate) fn available_environment_connection_for_session(
    session_config: &crate::session::SessionConfig,
) -> Result<Option<Connection>, String> {
    available_environment_connection_with_auth(
        &registry_for_session(session_config),
        &AuthStore::environment(),
    )
}

fn available_environment_connection_with_auth(
    registry: &ProviderRegistry,
    auth: &AuthStore,
) -> Result<Option<Connection>, String> {
    let available = registry
        .available_providers(auth)
        .into_iter()
        .filter(|entry| entry.id != PERPLEXITY_PROVIDER_ID)
        .filter(|entry| environment_default_model(entry).is_some())
        .collect::<Vec<_>>();
    let Some(entry) = available
        .iter()
        .copied()
        .find(|entry| entry.requires_auth())
        .or_else(|| available.first().copied())
    else {
        return Ok(None);
    };
    let model = environment_default_model(entry)
        .ok_or_else(|| format!("No models registered for {}", entry.name))?;
    let resolved = registry
        .resolve_model(&entry.id, &model, auth)
        .map_err(|error| error.to_string())?;
    Ok(Some(Connection::native(resolved)))
}

pub fn saved_default_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> mimir_types::Result<Option<Connection>> {
    let Some(provider_id) = session_config.default_provider.as_deref() else {
        return Ok(None);
    };
    let Some(model) = session_config.default_model.as_deref() else {
        return Ok(None);
    };

    connection_for_saved_model(provider_id, model, session_config, credentials).map(Some)
}

pub fn classifier_connection<S: BuildHasher>(
    main: &Connection,
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> Result<Option<Connection>, String> {
    let Some(classifier) = &session_config.classifier else {
        return Ok(Some(main.clone()));
    };
    let provider_id = classifier.provider.as_deref().unwrap_or(main.provider_id());
    connection_for_saved_model(provider_id, &classifier.model, session_config, credentials)
        .map(Some)
        .map_err(|error| error.to_string())
}

pub fn configured_summary_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> (Option<Connection>, Option<String>) {
    let Some(summary_model) = &session_config.summary_model else {
        return (None, None);
    };
    match connection_for_saved_model(
        &summary_model.provider,
        &summary_model.model,
        session_config,
        credentials,
    ) {
        Ok(connection) => (Some(connection), None),
        Err(error) => (
            None,
            Some(format!(
                "summary model {}/{} unavailable; using active model: {error}",
                summary_model.provider, summary_model.model
            )),
        ),
    }
}

pub fn first_available_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> Option<Connection> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    let mut rows = registry.available_model_rows(&auth);

    rows.retain(|row| model_provider_is_enabled(&row.provider_id, credentials));
    rows.sort_by_key(|row| {
        (
            !row.is_default,
            row.provider_name.clone(),
            row.model_name
                .clone()
                .unwrap_or_else(|| row.model_id.clone()),
        )
    });
    for row in rows {
        if model_is_hidden(session_config, &row.provider_id, &row.model_id) {
            continue;
        }
        if let Ok(resolved) = registry.resolve_model(&row.provider_id, &row.model_id, &auth) {
            return Some(Connection::native(resolved));
        }
    }
    session_config
        .model_catalog
        .0
        .models()
        .into_iter()
        .find(|model| !model_is_hidden(session_config, &model.provider_id, &model.model.id))
        .map(|model| Connection::contributed(model, session_config.model_catalog.0.clone()))
}

pub fn connection_for_saved_model<SAuth: BuildHasher>(
    provider_id: &str,
    model: &str,
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> mimir_types::Result<Connection> {
    let qualified = format!("{provider_id}/{model}");
    if let Some(descriptor) = session_config
        .model_catalog
        .0
        .models()
        .into_iter()
        .find(|candidate| candidate.id == qualified)
    {
        return Ok(Connection::contributed(
            descriptor,
            session_config.model_catalog.0.clone(),
        ));
    }
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    registry
        .resolve_model(provider_id, model, &auth)
        .map(Connection::native)
}
pub async fn prepare_session_catalog<SAuth: BuildHasher>(
    session_config: &mut crate::session::SessionConfig,
    runtime_catalog: ModelProviderCatalog,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> mimir_types::Result<Vec<mimir_provider::catalog::ProviderRegistration>> {
    let catalog = ModelProviderCatalog::scoped(runtime_catalog);
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    let mut providers: HashMap<
        String,
        Vec<(
            mimir_provider::catalog::ModelDescriptor,
            Arc<dyn mimir_provider::Provider>,
        )>,
    > = HashMap::new();
    for row in registry.available_model_rows(&auth) {
        if !model_provider_is_enabled(&row.provider_id, credentials)
            || model_is_hidden(session_config, &row.provider_id, &row.model_id)
        {
            continue;
        }
        let resolved = registry.resolve_model(&row.provider_id, &row.model_id, &auth)?;
        let capabilities = resolved.capabilities();
        let descriptor = mimir_provider::catalog::ModelDescriptor {
            id: row.model_id,
            name: row.model_name,
            context_window: resolved.context_window(),
            max_output_tokens: resolved.max_output_tokens(),
            capabilities,
            cache_hints: resolved.cache_hints,
        };
        providers.entry(row.provider_id).or_default().push((
            descriptor,
            Arc::from(ProviderRegistry::build_provider(&resolved)),
        ));
    }
    let mut registrations = Vec::new();
    for (provider_id, models) in providers {
        registrations.push(
            catalog
                .register(
                    format!("native-session:{}", session_config.id),
                    provider_id,
                    Arc::new(mimir_provider::catalog::NativeProviderFactory::from_models(
                        models,
                    )),
                )
                .await?,
        );
    }
    session_config.model_catalog.0 = catalog;
    Ok(registrations)
}

pub fn selectable_model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Vec<ModelRow> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    let native_provider_ids = registry
        .providers()
        .iter()
        .map(|provider| provider.id.as_str())
        .collect::<std::collections::HashSet<_>>();
    let mut rows = registry
        .available_model_rows(&auth)
        .into_iter()
        .filter(|row| model_provider_is_enabled(&row.provider_id, credentials))
        .collect::<Vec<_>>();
    rows.extend(
        session_config
            .model_catalog
            .0
            .models()
            .into_iter()
            .filter(|model| !native_provider_ids.contains(model.provider_id.as_str()))
            .map(|model| ModelRow {
                provider_name: model.provider_id.clone(),
                provider_id: model.provider_id,
                model_id: model.model.id,
                model_name: model.model.name,
                api_format: ApiFormat::OpenAiChatCompletions,
                is_default: false,
            }),
    );
    rows
}

fn model_is_hidden(
    session_config: &crate::session::SessionConfig,
    provider_id: &str,
    model_id: &str,
) -> bool {
    session_config
        .hidden_models
        .get(provider_id)
        .is_some_and(|models| models.iter().any(|model| model == model_id))
}
pub async fn saved_default_connection_with_discovery<S: BuildHasher>(
    store: &crate::config::ConfigStore,
    session_config: &mut crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
    cancellation: &CancellationToken,
) -> mimir_types::Result<(Option<Connection>, Vec<String>)> {
    let has_saved_default =
        session_config.default_provider.is_some() && session_config.default_model.is_some();
    if has_saved_default {
        match saved_default_connection(session_config, credentials) {
            Ok(Some(connection)) => return Ok((Some(connection), Vec::new())),
            Err(error @ MimirError::Auth(_)) => return Err(error),
            _ => {}
        }
    } else if let Some(connection) = first_available_connection(session_config, credentials) {
        return Ok((Some(connection), Vec::new()));
    }

    let (settings, mut warnings) = match store.refresh_models_dev_catalog(cancellation).await {
        Ok(Some(snapshot)) => store.load_settings_with_snapshot(
            &session_config.cwd,
            session_config.project_trusted,
            &snapshot,
        ),
        Ok(None) => {
            store.load_settings_with_project(&session_config.cwd, session_config.project_trusted)
        }
        Err(_) if cancellation.is_cancelled() => return Err(MimirError::Cancelled),
        Err(error) => {
            let (settings, mut warnings) = store
                .load_settings_with_project(&session_config.cwd, session_config.project_trusted);
            warnings.push(format!("models.dev refresh failed: {error}"));
            (settings, warnings)
        }
    };
    session_config.apply_settings(settings);
    if has_saved_default {
        if let Ok(Some(connection)) = saved_default_connection(session_config, credentials) {
            return Ok((Some(connection), warnings));
        }
    } else {
        return Ok((
            first_available_connection(session_config, credentials),
            warnings,
        ));
    }

    let resolution_error = saved_default_connection(session_config, credentials)
        .and_then(|connection| {
            connection.ok_or_else(|| {
                MimirError::Config("saved provider and model must both be configured".into())
            })
        })
        .expect_err("saved default was checked before provider discovery");
    let provider_id = session_config
        .default_provider
        .as_deref()
        .expect("saved provider presence was checked");
    let registry = registry_for_session(session_config);
    let Some(provider) = registry.provider(provider_id).cloned() else {
        return Err(resolution_error);
    };
    if !supports_live_model_listing(provider.api_format) {
        return Err(resolution_error);
    }

    let draft = ConnectionDraft::new(provider.clone(), AuthStore::with_credentials(credentials));
    let models = bounded_list_provider_models(&draft, cancellation).await?;
    store.replace_discovered_provider_models(&provider, models)?;
    let (settings, refresh_warnings) =
        store.load_settings_with_project(&session_config.cwd, session_config.project_trusted);
    session_config.apply_settings(settings);
    warnings.extend(refresh_warnings);
    saved_default_connection(session_config, credentials)
        .and_then(|connection| {
            connection.ok_or_else(|| {
                MimirError::Config("saved provider and model must both be configured".into())
            })
        })
        .map(|connection| (Some(connection), warnings))
}

#[cfg(test)]
pub fn registry_model_ids(provider_id: &str) -> Result<Vec<String>, String> {
    let registry = ProviderRegistry::builtin();
    let provider = registry
        .provider(provider_id)
        .ok_or_else(|| format!("Unknown provider: '{provider_id}'"))?;
    let models = registry_model_rows(provider);
    if models.is_empty() {
        Err(format!("No models registered for {}", provider.name))
    } else {
        Ok(models)
    }
}

fn environment_default_model(entry: &ProviderSpec) -> Option<String> {
    let default_model = entry.default_model.trim();
    if !default_model.is_empty() && entry.model(default_model).is_some() {
        return Some(default_model.to_string());
    }
    entry.models.first().map(|model| model.id.clone())
}

pub async fn fetch_models_detailed(draft: ConnectionDraft) -> Result<FetchedModels, String> {
    if draft.refresh_live_models && supports_live_model_listing(draft.provider.api_format) {
        match bounded_list_provider_models(&draft, &CancellationToken::new()).await {
            Ok(models) => return Ok(FetchedModels { models, live: true }),
            Err(error) if is_auth_error(&error) => {
                return Err(format!(
                    "Could not authenticate with {} while fetching models: {error}",
                    draft.provider.name
                ));
            }
            Err(_) => {}
        }
    }

    let models = registry_model_rows(&draft.provider);
    if models.is_empty() {
        Err(format!("No models registered for {}", draft.provider.name))
    } else {
        Ok(FetchedModels {
            models,
            live: false,
        })
    }
}

pub async fn fetch_listed_models(draft: ConnectionDraft) -> Result<Vec<String>, String> {
    fetch_listed_models_cancellable(draft, &CancellationToken::new()).await
}

pub async fn fetch_listed_models_cancellable(
    draft: ConnectionDraft,
    cancellation: &CancellationToken,
) -> Result<Vec<String>, String> {
    if !supports_live_model_listing(draft.provider.api_format) {
        return Err(format!(
            "{} does not expose an OpenAI-compatible model listing",
            draft.provider.name
        ));
    }
    bounded_list_provider_models(&draft, cancellation)
        .await
        .map_err(|error| error.to_string())
}

async fn bounded_list_provider_models(
    draft: &ConnectionDraft,
    cancellation: &CancellationToken,
) -> mimir_types::Result<Vec<String>> {
    tokio::select! {
        () = cancellation.cancelled() => Err(MimirError::Cancelled),
        result = tokio::time::timeout(MODEL_LIST_TIMEOUT, list_provider_models(draft)) => {
            result.map_err(|_| MimirError::Config("provider model listing timed out".to_string()))?
        }
    }
}

async fn list_provider_models(draft: &ConnectionDraft) -> mimir_types::Result<Vec<String>> {
    let mut provider = draft.provider.clone();
    provider.api_format = ApiFormat::OpenAiChatCompletions;
    let listing = ProviderRegistry::build_provider_for_listing(&provider, &draft.auth)?;
    listing.list_models().await.map(normalize_models)
}

pub(crate) const fn supports_live_model_listing(api_format: ApiFormat) -> bool {
    matches!(
        api_format,
        ApiFormat::OpenAiChatCompletions | ApiFormat::OpenAiResponses
    )
}

fn registry_model_rows(provider: &ProviderSpec) -> Vec<String> {
    normalize_models(provider.models.iter().map(|model| model.id.clone()))
}

fn normalize_models(models: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut models = models
        .into_iter()
        .map(|model| model.trim().to_string())
        .filter(|model| !model.is_empty())
        .collect::<Vec<_>>();
    models.sort();
    models.dedup();
    models
}

fn is_auth_error(error: &MimirError) -> bool {
    matches!(
        error,
        MimirError::Auth(_)
            | MimirError::ProviderStatus {
                status: 401 | 403,
                ..
            }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_provider::registry::{AuthRequirement, ModelSpec};

    async fn model_list_server(
        status: &str,
        body: &'static str,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test server should bind");
        let address = listener
            .local_addr()
            .expect("test server address should be available");
        let status = status.to_string();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener
                .accept()
                .await
                .expect("test server should accept one request");
            let mut request = [0_u8; 2048];
            let _ = stream
                .read(&mut request)
                .await
                .expect("request should be readable");
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("response should be written");
        });
        (address, server)
    }
    fn openai_proxy_provider() -> ProviderSpec {
        ProviderSpec {
            id: "openai".to_string(),
            name: "OpenAI Proxy".to_string(),
            base_url: "http://localhost:11434/v1".to_string(),
            api_format: ApiFormat::OpenAiChatCompletions,

            credential_kind: mimir_provider::registry::CredentialKind::ApiKey,
            auth: AuthRequirement::None,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: "custom-default".to_string(),
            models: vec![ModelSpec::new("custom-default")],
        }
    }

    #[tokio::test]
    async fn responses_custom_provider_fetch_uses_live_model_listing() {
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test server should bind");
        let addr = listener
            .local_addr()
            .expect("test server address should be available");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener
                .accept()
                .await
                .expect("test server should accept one request");
            let mut request = [0_u8; 1024];
            let _ = stream
                .read(&mut request)
                .await
                .expect("request should be readable");
            let body = r#"{"data":[{"id":"live-b"},{"id":" live-a "},{"id":"live-b"},{"id":""}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("response should be written");
        });
        let mut provider = openai_proxy_provider();
        provider.id = "custom-anyllm".to_string();
        provider.name = "AnyLLM".to_string();
        provider.base_url = format!("http://{addr}/v1");
        provider.api_format = ApiFormat::OpenAiResponses;
        provider.default_model.clear();
        provider.models.clear();
        let draft = ConnectionDraft::new(provider, AuthStore::no_credentials());

        let models = fetch_models_detailed(draft)
            .await
            .expect("live model listing should be used")
            .models;

        assert_eq!(models, ["live-a", "live-b"]);
        server.await.expect("test server should finish");
    }

    #[tokio::test]
    async fn optional_auth_failure_with_credential_blocks_registered_fallback() {
        let (address, server) =
            model_list_server("401 Unauthorized", r#"{"error":{"message":"bad key"}}"#).await;
        let mut provider = openai_proxy_provider();
        provider.base_url = format!("http://{address}/v1");
        provider.auth = AuthRequirement::Optional;
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key(&provider.id, "bad-key");

        let error = fetch_models_detailed(ConnectionDraft::new(provider, auth))
            .await
            .expect_err("an authentication failure must not use registered rows");

        assert!(error.contains("Could not authenticate"), "{error}");
        server.await.expect("test server should finish");
    }

    #[tokio::test]
    async fn successful_empty_live_listing_is_authoritative() {
        let (address, server) = model_list_server("200 OK", r#"{"data":[]}"#).await;
        let mut provider = openai_proxy_provider();
        provider.base_url = format!("http://{address}/v1");

        let models =
            fetch_listed_models(ConnectionDraft::new(provider, AuthStore::no_credentials()))
                .await
                .expect("an empty successful listing should replace stale discovery");

        assert!(models.is_empty());
        server.await.expect("test server should finish");
    }

    #[tokio::test]
    async fn missing_saved_default_refreshes_catalog_before_fallback() {
        use std::fs;

        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = crate::config::ConfigStore::from_agent_dir(tempdir.path());
        fs::create_dir_all(store.models_dev_cache_path().parent().unwrap()).unwrap();
        fs::write(
            store.models_dev_cache_path(),
            r#"{"providers":{"fresh-provider":{"id":"fresh-provider","name":"Fresh Provider","env":["FRESH_API_KEY"],"api":"https://example.test/v1","npm":"@ai-sdk/openai-compatible","models":{"fresh-model":{"name":"Fresh Model","tool_call":true,"modalities":{"input":["text"],"output":["text"]},"limit":{"context":100000,"output":1000}}}}},"models":{}}"#,
        )
        .expect("combined catalog should be written");
        let mut session = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let credentials = HashMap::from([(
            "fresh-provider".to_string(),
            ProviderCredential::api_key("test-key"),
        )]);

        let (connection, warnings) = saved_default_connection_with_discovery(
            &store,
            &mut session,
            &credentials,
            &CancellationToken::new(),
        )
        .await
        .expect("catalog fallback should resolve");
        let connection = connection.expect("catalog fallback should select a model");

        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(connection.provider_id(), "fresh-provider");
        assert_eq!(connection.model(), "fresh-model");
    }

    #[tokio::test]
    async fn saved_default_discovers_alibaba_model_from_live_listing_and_canonical_catalog() {
        use std::fs;
        use tokio::{
            io::{AsyncReadExt, AsyncWriteExt},
            net::TcpListener,
        };

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test server should bind");
        let addr = listener.local_addr().expect("test server address");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("listing request");
            let mut request = [0_u8; 2048];
            let read = stream
                .read(&mut request)
                .await
                .expect("request should read");
            let request = String::from_utf8_lossy(&request[..read]);
            assert!(request.starts_with("GET /v1/models "));
            let body = r#"{"data":[{"id":"deepseek-v4-pro"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("response should write");
        });

        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let store = crate::config::ConfigStore::from_agent_dir(tempdir.path());
        fs::create_dir_all(store.models_dev_cache_path().parent().unwrap()).unwrap();
        fs::write(
            store.models_dev_cache_path(),
            format!(
                r#"{{"providers":{{"alibaba":{{"id":"alibaba","name":"Alibaba","env":["DASHSCOPE_API_KEY"],"api":"http://{addr}/v1","npm":"@ai-sdk/openai-compatible","models":{{"deepseek-v4-flash-0731":{{"name":"Flash","tool_call":true,"modalities":{{"input":["text"],"output":["text"]}}}}}}}}}},"models":{{"deepseek/deepseek-v4-pro":{{"name":"DeepSeek V4 Pro","reasoning":true,"tool_call":true,"modalities":{{"input":["text"],"output":["text"]}},"limit":{{"context":1000000,"output":384000}}}}}}}}"#
            ),
        )
        .expect("combined catalog should be written");
        store
            .save_global_default_model("alibaba", "deepseek-v4-pro")
            .expect("default should save");
        let (settings, warnings) = store.load_global_settings();
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");

        let alibaba = settings.custom_providers["alibaba"].clone();
        store
            .replace_discovered_provider_models(&alibaba, ["older-live-model".to_string()])
            .expect("fresh prior discovery should be cached");
        let mut session = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        session.apply_settings(settings);
        let mut credentials = HashMap::new();
        credentials.insert(
            "alibaba".to_string(),
            ProviderCredential::api_key("secret-test-key"),
        );

        let (connection, warnings) = saved_default_connection_with_discovery(
            &store,
            &mut session,
            &credentials,
            &CancellationToken::new(),
        )
        .await
        .expect("live saved default should resolve");
        let connection = connection.expect("saved default should be present");

        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(connection.provider_id(), "alibaba");
        assert_eq!(connection.model(), "deepseek-v4-pro");
        assert_eq!(connection.context_window(), 1_000_000);
        assert_eq!(connection.max_output_tokens(), Some(384_000));
        assert!(connection.model_supports_thinking());
        assert!(!store.models_path().exists());
        let discovery = fs::read_to_string(store.provider_discovery_cache_path()).unwrap();
        assert!(discovery.contains("deepseek-v4-pro"));
        assert!(!discovery.contains("secret-test-key"));
        server.await.expect("test server should finish");
    }

    #[tokio::test]
    async fn cancelled_live_listing_returns_without_mutating_discovery_state() {
        let mut provider = openai_proxy_provider();
        provider.base_url = "http://127.0.0.1:9/v1".to_string();
        let draft = ConnectionDraft::new(provider, AuthStore::no_credentials());
        let cancellation = CancellationToken::new();
        cancellation.cancel();

        let error = fetch_listed_models_cancellable(draft, &cancellation)
            .await
            .expect_err("cancelled listing should fail");

        assert_eq!(error, "Cancelled");
    }

    #[test]
    fn connection_preserves_raw_openrouter_model_id() {
        let mut provider = openai_proxy_provider();
        provider.id = "openrouter".to_string();
        provider.name = "OpenRouter".to_string();
        provider.default_model = "anthropic/claude-sonnet-4.5".to_string();
        provider.models = vec![ModelSpec::new("anthropic/claude-sonnet-4.5")];
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openrouter", "key");
        let draft = ConnectionDraft::new(provider, auth);

        let connection = draft.with_model("anthropic/claude-sonnet-4.5").unwrap();

        assert_eq!(connection.model(), "anthropic/claude-sonnet-4.5");
        assert_eq!(
            connection.display_label(),
            "openrouter/anthropic/claude-sonnet-4.5"
        );
        assert_eq!(
            draft.model_display("anthropic/claude-sonnet-4.5"),
            "openrouter/anthropic/claude-sonnet-4.5"
        );
    }

    #[test]
    fn selectable_rows_replace_builtin_provider_ids() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let mut provider = openai_proxy_provider();
        provider.auth = AuthRequirement::Required;
        provider.env_keys = vec!["OPENAI_API_KEY".to_string()];
        config
            .custom_providers
            .insert("openai".to_string(), provider);
        let mut credentials = HashMap::<String, ProviderCredential>::new();
        credentials.insert("openai".to_string(), ProviderCredential::api_key("key"));

        let rows = selectable_model_rows(&config, &credentials);
        let openai_models = rows
            .iter()
            .filter(|row| row.provider_id == "openai")
            .map(|row| row.model_id.as_str())
            .collect::<Vec<_>>();

        assert!(!openai_models.contains(&"gpt-4o"));
        assert!(openai_models.contains(&"custom-default"));
        assert!(rows.iter().any(|row| row.provider_id == "openai"
            && row.model_id == "custom-default"
            && row.is_default));
    }

    #[test]
    fn ambient_perplexity_provider_is_hidden_without_explicit_model_credential() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let mut provider = openai_proxy_provider();
        provider.id = "perplexity".to_string();
        provider.name = "Perplexity".to_string();
        provider.auth = AuthRequirement::Required;
        provider.env_keys = vec!["HOME".to_string()];
        config
            .custom_providers
            .insert(provider.id.clone(), provider);

        let mut credentials = HashMap::<String, ProviderCredential>::new();
        assert!(
            selectable_model_rows(&config, &credentials)
                .iter()
                .all(|row| row.provider_id != "perplexity"),
            "a web-search credential must not expose Perplexity models"
        );
        assert!(first_available_connection(&config, &credentials).is_none());

        credentials.insert(
            "perplexity".to_string(),
            ProviderCredential::api_key("explicit-model-key"),
        );
        assert!(
            selectable_model_rows(&config, &credentials)
                .iter()
                .any(|row| row.provider_id == "perplexity")
        );
    }

    #[test]
    fn first_available_connection_prefers_provider_default() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let mut provider = openai_proxy_provider();
        provider.auth = AuthRequirement::Required;
        provider.env_keys = vec!["OPENAI_API_KEY".to_string()];
        provider.cache_hints = mimir_provider::ProviderCacheHintPolicy::sticky_session();
        provider.cache_hints_configured = true;
        config
            .custom_providers
            .insert("openai".to_string(), provider);
        let mut credentials = HashMap::<String, ProviderCredential>::new();
        credentials.insert("openai".to_string(), ProviderCredential::api_key("key"));

        let connection = first_available_connection(&config, &credentials).unwrap();

        assert_eq!(connection.provider_id(), "openai");
        assert_eq!(connection.model(), "custom-default");
        assert_eq!(
            connection.resolved().expect("native model").api_format,
            ApiFormat::OpenAiChatCompletions
        );
        assert_eq!(
            connection.provider().cache_hint_policy(),
            mimir_provider::ProviderCacheHintPolicy::sticky_session()
        );
    }

    #[test]
    fn classifier_connection_defaults_to_main_connection() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        config
            .custom_providers
            .insert("openai".to_string(), openai_proxy_provider());
        let auth = HashMap::<String, ProviderCredential>::new();
        let main = connection_for_saved_model("openai", "custom-default", &config, &auth)
            .expect("main connection should resolve");

        let classifier = classifier_connection(&main, &config, &auth)
            .expect("classifier connection should resolve")
            .expect("classifier should default to the main connection");

        assert_eq!(classifier, main);
    }
    #[test]
    fn absent_summary_connection_preserves_active_model_fallback() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let auth = HashMap::<String, ProviderCredential>::new();

        let (summary, warning) = configured_summary_connection(&config, &auth);

        assert!(summary.is_none());
        assert!(warning.is_none());
    }

    #[test]
    fn explicit_summary_connection_uses_configured_saved_model() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let main_provider = openai_proxy_provider();
        let mut summary_provider = openai_proxy_provider();
        summary_provider.id = "summary-provider".to_string();
        summary_provider.name = "Summary Provider".to_string();
        summary_provider.default_model = "summary-model".to_string();
        let mut summary_model = ModelSpec::new("summary-model");
        summary_model.max_output_tokens = Some(128);
        summary_provider.models = vec![summary_model];
        config
            .custom_providers
            .insert(main_provider.id.clone(), main_provider);
        config
            .custom_providers
            .insert(summary_provider.id.clone(), summary_provider);
        config.summary_model = Some(crate::session::SummaryModelSettings {
            provider: "summary-provider".to_string(),
            model: "summary-model".to_string(),
            thinking_effort: None,
        });
        let auth = HashMap::<String, ProviderCredential>::new();
        let main = connection_for_saved_model("openai", "custom-default", &config, &auth)
            .expect("main connection should resolve");

        let (summary, warning) = configured_summary_connection(&config, &auth);
        let summary = summary.expect("explicit summary model should resolve");

        assert_eq!(summary.provider_id(), "summary-provider");
        assert_eq!(summary.model(), "summary-model");
        assert_eq!(summary.max_output_tokens(), Some(128));
        assert!(warning.is_none());
        assert_eq!(main.provider_id(), "openai");
        assert_eq!(main.model(), "custom-default");
    }

    #[test]
    fn invalid_explicit_summary_connection_warns_and_preserves_active_model_fallback() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        config.summary_model = Some(crate::session::SummaryModelSettings {
            provider: "missing-provider".to_string(),
            model: "missing-model".to_string(),
            thinking_effort: None,
        });
        let auth = HashMap::<String, ProviderCredential>::new();

        let (summary, warning) = configured_summary_connection(&config, &auth);

        assert!(summary.is_none());
        assert_eq!(
            warning.as_deref(),
            Some(
                "summary model missing-provider/missing-model unavailable; using active model: Configuration error: Unknown provider: 'missing-provider'"
            )
        );
    }

    #[test]
    fn builtin_transport_profiles_do_not_invent_models() {
        let error = registry_model_ids("openrouter").unwrap_err();

        assert!(error.contains("No models registered"));
    }

    #[test]
    fn listing_provider_builds_without_registered_models() {
        let mut provider = openai_proxy_provider();
        provider.default_model.clear();
        provider.models.clear();

        let listing_provider =
            ProviderRegistry::build_provider_for_listing(&provider, &AuthStore::no_credentials());

        assert!(listing_provider.is_ok());
    }

    #[test]
    fn environment_default_model_comes_from_catalog_metadata() {
        let entry = openai_proxy_provider();

        assert_eq!(
            environment_default_model(&entry).as_deref(),
            Some("custom-default")
        );
    }

    #[test]
    fn credentialed_provider_without_models_is_not_an_environment_default() {
        let mut provider = openai_proxy_provider();
        provider.default_model.clear();
        provider.models.clear();
        let registry = ProviderRegistry::with_configured([provider]);
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openai", "key");

        let connection = available_environment_connection_with_auth(&registry, &auth)
            .expect("an absent default is valid for command-only sessions");

        assert!(connection.is_none(), "an empty provider must be skipped");
    }

    #[test]
    fn auth_errors_are_detected() {
        let error = MimirError::ProviderStatus {
            status: 401,
            message: "missing auth".to_string(),
        };

        assert!(is_auth_error(&error));
    }

    #[test]
    fn non_auth_errors_are_not_detected_as_authentication_failures() {
        let error = MimirError::ProviderStatus {
            status: 503,
            message: "try later".to_string(),
        };

        assert!(!is_auth_error(&error));
    }

    #[tokio::test]
    async fn refreshed_contributed_metadata_forces_next_preparation_to_use_new_facts() {
        use mimir_provider::catalog::{
            InvocationContext, ModelDescriptor, ProviderExecution, ProviderFactory,
        };
        use std::sync::Mutex;

        struct RefreshFactory(Mutex<ModelDescriptor>);

        #[async_trait::async_trait]
        impl ProviderFactory for RefreshFactory {
            async fn discover(&self) -> mimir_types::Result<Vec<ModelDescriptor>> {
                Ok(vec![self.0.lock().unwrap().clone()])
            }

            async fn start(
                &self,
                _request: mimir_provider::CompletionRequest,
                _context: InvocationContext,
            ) -> mimir_types::Result<ProviderExecution> {
                unreachable!("metadata refresh does not start inference")
            }
        }

        let factory = Arc::new(RefreshFactory(Mutex::new(ModelDescriptor {
            id: "model".into(),
            name: Some("Before".into()),
            context_window: Some(4_096),
            max_output_tokens: Some(128),
            capabilities: mimir_provider::ProviderCapabilities::default(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
        })));
        let catalog = ModelProviderCatalog::new();
        let registration = catalog
            .register("fixture", "bridge", factory.clone())
            .await
            .unwrap();
        let mut session = crate::session::SessionConfig::with_id(".", "session-a");
        session.model_catalog.0 = catalog;
        let credentials = HashMap::<String, ProviderCredential>::new();
        let before = connection_for_saved_model("bridge", "model", &session, &credentials).unwrap();

        *factory.0.lock().unwrap() = ModelDescriptor {
            id: "model".into(),
            name: Some("After".into()),
            context_window: Some(32_768),
            max_output_tokens: Some(1_024),
            capabilities: mimir_provider::ProviderCapabilities {
                thinking: true,
                vision: true,
                ..Default::default()
            },
            cache_hints: mimir_provider::ProviderCacheHintPolicy::openai_responses(),
        };
        registration.refresh().await.unwrap();
        let after = connection_for_saved_model("bridge", "model", &session, &credentials).unwrap();

        assert_ne!(
            before, after,
            "refreshed metadata must rebuild the generation"
        );
        assert_eq!(after.context_window(), 32_768);
        assert_eq!(after.max_output_tokens(), Some(1_024));
        assert!(after.model_supports_thinking());
        assert!(after.model_supports_image_input());
        assert_eq!(
            before.provider().cache_hint_policy(),
            mimir_provider::ProviderCacheHintPolicy::disabled()
        );
        assert_eq!(
            after.provider().cache_hint_policy(),
            mimir_provider::ProviderCacheHintPolicy::openai_responses()
        );
    }

    #[tokio::test]
    async fn contributed_models_share_selection_and_inference_without_native_credentials() {
        use mimir_provider::catalog::{
            InvocationContext, ModelDescriptor, ProviderExecution, ProviderFactory,
            ProviderTerminal,
        };
        use std::sync::Mutex;
        use tokio::sync::{mpsc, oneshot};

        struct Fixture {
            calls: Arc<Mutex<Vec<InvocationContext>>>,
        }

        #[async_trait::async_trait]
        impl ProviderFactory for Fixture {
            async fn discover(&self) -> mimir_types::Result<Vec<ModelDescriptor>> {
                Ok(vec![ModelDescriptor {
                    id: "bridge-model".into(),
                    name: Some("Bridge model".into()),
                    context_window: Some(32_000),
                    max_output_tokens: Some(512),
                    capabilities: mimir_provider::ProviderCapabilities {
                        streaming: true,
                        tool_use: true,
                        ..Default::default()
                    },
                    cache_hints: mimir_provider::ProviderCacheHintPolicy::sticky_session(),
                }])
            }

            async fn start(
                &self,
                request: mimir_provider::CompletionRequest,
                context: InvocationContext,
            ) -> mimir_types::Result<ProviderExecution> {
                assert_eq!(request.model, "bridge-model");
                self.calls.lock().unwrap().push(context);
                let (events, receiver) = mpsc::channel(1);
                let (finished, outcome) = oneshot::channel();
                tokio::spawn(async move {
                    events
                        .send(mimir_types::StreamEvent::MessageStop)
                        .await
                        .unwrap();
                    let _ =
                        finished.send(Ok(ProviderTerminal::End(mimir_types::StopReason::EndTurn)));
                });
                Ok(ProviderExecution::new(receiver, outcome))
            }
        }

        let temp = tempfile::tempdir().unwrap();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let catalog = ModelProviderCatalog::new();
        let _registration = catalog
            .register(
                "fixture",
                "bridge",
                Arc::new(Fixture {
                    calls: Arc::clone(&calls),
                }),
            )
            .await
            .unwrap();
        let mut session = crate::session::SessionConfig::with_id(temp.path(), "session-a");
        session.model_catalog.0 = catalog;
        let credentials = HashMap::<String, ProviderCredential>::new();

        let rows = selectable_model_rows(&session, &credentials);
        assert!(
            rows.iter()
                .any(|row| { row.provider_id == "bridge" && row.model_id == "bridge-model" })
        );
        let connection =
            connection_for_saved_model("bridge", "bridge-model", &session, &credentials).unwrap();
        let memory = Arc::new(mimir_memory::JsonlSessionStore::with_cwd(
            session.dir.clone(),
            &session.cwd,
        ));
        let provider =
            connection.provider_for_session(&session.cwd, Some(&session.id), Some(memory));
        assert_eq!(
            provider.cache_hint_policy(),
            mimir_provider::ProviderCacheHintPolicy::sticky_session()
        );
        for operation in ["request-1", "request-2"] {
            let mut request = mimir_provider::CompletionRequest::new("bridge-model");
            request.options.provider_turn_id = Some(operation.into());
            let mut stream = provider.complete(request).await.unwrap();
            assert!(matches!(
                stream.recv().await,
                Some(mimir_types::StreamEvent::MessageStop)
            ));
        }

        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert!(calls.iter().all(|call| call.workspace == session.cwd));
        assert!(
            calls
                .iter()
                .all(|call| call.session_id.as_deref() == Some("session-a"))
        );
        assert_eq!(calls[0].operation_id, "request-1");
        assert_eq!(calls[1].operation_id, "request-2");
    }
}
