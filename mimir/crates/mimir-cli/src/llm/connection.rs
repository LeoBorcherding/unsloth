use std::{collections::HashMap, hash::BuildHasher, sync::Arc, time::Duration};

use mimir_provider::{
    DiscoveredModel,
    catalog::{CatalogModel, ModelProviderCatalog},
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
    models: ModelSource,
}

/// Where setup discovery takes a draft's models from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelSource {
    /// The models already known for the provider, without a request.
    Known,
    /// A live listing, falling back to known models unless authentication failed.
    LiveOrKnown,
    /// Only a live listing, because it validates an endpoint the known models never reached.
    Live,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedModels {
    pub models: Vec<DiscoveredModel>,
    pub live: bool,
}

#[derive(Clone)]
pub struct Connection {
    model: ConnectionModel,
}

#[derive(Clone)]
enum ConnectionModel {
    Native { resolved: Box<ResolvedModel> },
    Contributed { descriptor: Box<CatalogModel> },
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
            models: ModelSource::LiveOrKnown,
        }
    }

    pub fn use_cached_models(mut self) -> Self {
        self.models = ModelSource::Known;
        self
    }

    pub fn require_live_models(mut self) -> Self {
        self.models = ModelSource::Live;
        self
    }

    pub fn provider_id(&self) -> &str {
        &self.provider.id
    }

    pub fn provider(&self) -> &ProviderSpec {
        &self.provider
    }

    #[cfg(test)]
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
}

impl Connection {
    fn native(resolved: ResolvedModel) -> Self {
        Self {
            model: ConnectionModel::Native {
                resolved: Box::new(resolved),
            },
        }
    }

    fn contributed(descriptor: CatalogModel) -> Self {
        Self {
            model: ConnectionModel::Contributed {
                descriptor: Box::new(descriptor),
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

    #[cfg(test)]
    pub fn resolved(&self) -> Option<&ResolvedModel> {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => Some(resolved),
            ConnectionModel::Contributed { .. } => None,
        }
    }

    pub fn thinking_level_map(&self) -> Option<&mimir_provider::registry::ThinkingLevelMap> {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.model.thinking_level_map.as_ref(),
            ConnectionModel::Contributed { descriptor, .. } => {
                descriptor.model.thinking_level_map.as_ref()
            }
        }
    }

    pub fn thinking_toggle(&self) -> bool {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.model.thinking_toggle,
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.thinking_toggle,
        }
    }

    pub fn capabilities(&self) -> mimir_provider::ProviderCapabilities {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.capabilities(),
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.capabilities,
        }
    }

    #[cfg(test)]
    pub fn cache_hint_policy(&self) -> mimir_provider::ProviderCacheHintPolicy {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.cache_hints,
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.cache_hints,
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

    /// Only host-native selections may be reconstructed from configuration.
    /// A retired plugin descriptor must not turn into a same-named native model.
    pub(crate) fn native_selection(&self) -> Option<(&str, &str)> {
        if let ConnectionModel::Contributed { descriptor } = &self.model
            && !descriptor.owner.starts_with("native-session:")
        {
            return None;
        }
        Some((self.provider_id(), self.model()))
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
        if self.provider_id() == crate::runtime::studio_local::PROVIDER {
            return Err(MimirError::Provider(
                "This Studio local model is not available. Refresh models and try again.".into(),
            ));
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
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            thinking_toggle: resolved.model.thinking_toggle,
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

    pub fn model_supports_image_input(&self) -> bool {
        match &self.model {
            ConnectionModel::Native { resolved, .. } => resolved.supports_image_input(),
            ConnectionModel::Contributed { descriptor, .. } => descriptor.model.capabilities.vision,
        }
    }
}

pub fn registry_for_session(session_config: &crate::session::SessionConfig) -> ProviderRegistry {
    ProviderRegistry::with_configured(session_config.custom_providers.values().cloned())
}

pub(crate) fn provider_is_externally_registered(
    session_config: &crate::session::SessionConfig,
    provider_id: &str,
) -> bool {
    session_config
        .model_catalog
        .0
        .provider_owner(provider_id)
        .is_some_and(|owner| !owner.starts_with("native-session:"))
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

pub fn configured_summary_connection<S: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, S>,
) -> (Option<Connection>, Option<String>) {
    let Some(summary_model) = &session_config.summary_model else {
        return (None, None);
    };
    let connection = match session_config.summary_default {
        crate::session::SummaryDefault::Inherit => connection_for_saved_model(
            &summary_model.provider,
            &summary_model.model,
            session_config,
            credentials,
        ),
        // A hosted session can execute only registrations in its prepared catalog.
        // Resolving a hidden or withdrawn model from disk would break the primary agent build.
        crate::session::SummaryDefault::Hosted(_) => session_config
            .model_catalog
            .0
            .model(&format!(
                "{}/{}",
                summary_model.provider, summary_model.model
            ))
            .map(Connection::contributed)
            .ok_or_else(|| MimirError::Provider("not in the session catalog".into())),
    };
    match connection {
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

    rows.retain(|row| {
        row.provider_id != crate::runtime::studio_local::PROVIDER
            && !provider_is_externally_registered(session_config, &row.provider_id)
            && model_provider_is_enabled(&row.provider_id, credentials)
    });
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
        .map(Connection::contributed)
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
        return Ok(Connection::contributed(descriptor));
    }
    if provider_is_externally_registered(session_config, provider_id) {
        return Err(MimirError::Provider(
            "selected external model is unavailable".into(),
        ));
    }
    let registry = registry_for_session(session_config);
    if provider_id == crate::runtime::studio_local::PROVIDER {
        return Err(MimirError::Provider(
            "Selected Studio local model is unavailable; refresh and explicitly retry.".into(),
        ));
    }
    let auth = AuthStore::with_credentials(credentials);
    registry
        .resolve_model(provider_id, model, &auth)
        .map(Connection::native)
}

/// Each provider's registered models with the provider that serves them.
type ProviderModels = Vec<(
    mimir_provider::catalog::ModelDescriptor,
    Arc<dyn mimir_provider::Provider>,
)>;

pub async fn prepare_session_catalog<SAuth: BuildHasher>(
    session_config: &mut crate::session::SessionConfig,
    runtime_catalog: ModelProviderCatalog,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
    selected: Option<(&str, &str)>,
    studio: Option<&crate::runtime::studio_local::StudioLocal>,
) -> mimir_types::Result<Vec<mimir_provider::catalog::ProviderRegistration>> {
    let external_catalog = runtime_catalog.clone();
    if external_catalog
        .provider_owner(crate::runtime::studio_local::PROVIDER)
        .is_some()
    {
        return Err(MimirError::Provider(
            "Plugins cannot provide the Studio local provider.".into(),
        ));
    }
    let catalog = ModelProviderCatalog::scoped(runtime_catalog);
    let registry = registry_for_session(session_config);
    let mut auth = AuthStore::with_credentials(credentials);
    if let Some(provider) = registry.provider(crate::runtime::studio_local::PROVIDER) {
        studio
            .ok_or_else(|| {
                MimirError::Provider("Studio local models are not available here.".into())
            })?
            .authenticate_native(provider, &mut auth)
            .map_err(MimirError::Provider)?;
    }
    let mut providers: HashMap<String, ProviderModels> = HashMap::new();
    let mut rows = registry.available_model_rows(&auth);
    rows.retain(|row| {
        external_catalog.provider_owner(&row.provider_id).is_none()
            && model_provider_is_enabled(&row.provider_id, credentials)
            && !model_is_hidden(session_config, &row.provider_id, &row.model_id)
    });
    // Explicit selection requires valid local metadata/auth, not a reachable
    // endpoint. Rebuild native registrations in the destination session instead
    // of trying to reuse a source session's catalog-backed connection.
    if let Some((provider, model)) = selected
        && external_catalog.provider_owner(provider).is_none()
        && catalog.model(&format!("{provider}/{model}")).is_none()
        && !rows
            .iter()
            .any(|row| row.provider_id == provider && row.model_id == model)
        && let Some(row) = registry
            .model_rows()
            .into_iter()
            .find(|row| row.provider_id == provider && row.model_id == model)
    {
        rows.push(row);
    }
    for row in rows {
        let resolved = registry.resolve_model(&row.provider_id, &row.model_id, &auth)?;
        let capabilities = resolved.capabilities();
        let descriptor = mimir_provider::catalog::ModelDescriptor {
            id: row.model_id,
            name: row.model_name,
            context_window: resolved.context_window(),
            max_output_tokens: resolved.max_output_tokens(),
            capabilities,
            thinking_level_map: resolved.model.thinking_level_map.clone(),
            thinking_toggle: resolved.model.thinking_toggle,
            cache_hints: resolved.cache_hints,
        };
        providers.entry(row.provider_id).or_default().push((
            descriptor,
            Arc::from(ProviderRegistry::build_provider(&resolved)),
        ));
    }
    let mut registrations = Vec::new();
    for (provider_id, models) in providers {
        let native: Arc<dyn mimir_provider::catalog::ProviderFactory> = Arc::new(
            mimir_provider::catalog::NativeProviderFactory::from_models(models),
        );
        let factory = if provider_id == crate::runtime::studio_local::PROVIDER {
            studio
                .ok_or_else(|| {
                    MimirError::Provider("Studio local models are not available here.".into())
                })?
                .guard(
                    native,
                    session_config.id.clone(),
                    registry
                        .provider(&provider_id)
                        .expect("native provider resolved"),
                )
        } else {
            native
        };
        registrations.push(
            catalog
                .register(
                    format!("native-session:{}", session_config.id),
                    provider_id,
                    factory,
                )
                .await?,
        );
    }
    session_config.model_catalog.0 = catalog;
    Ok(registrations)
}

/// Rows of reachable native providers plus plugin catalogs. Probes unauthenticated endpoints
/// synchronously, so it must not run on the UI thread.
pub fn selectable_model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Vec<ModelRow> {
    model_rows(
        session_config,
        credentials,
        ProviderRegistry::available_model_rows,
    )
}

/// Rows of every authenticated native provider plus plugin catalogs, without probing endpoints.
/// The model dialog verifies reachability separately and in the background.
pub fn authenticated_model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
) -> Vec<ModelRow> {
    model_rows(
        session_config,
        credentials,
        ProviderRegistry::authenticated_model_rows,
    )
}

fn model_rows<SAuth: BuildHasher>(
    session_config: &crate::session::SessionConfig,
    credentials: &HashMap<String, ProviderCredential, SAuth>,
    native_rows: fn(&ProviderRegistry, &AuthStore) -> Vec<ModelRow>,
) -> Vec<ModelRow> {
    let registry = registry_for_session(session_config);
    let auth = AuthStore::with_credentials(credentials);
    let native_provider_ids = registry
        .providers()
        .iter()
        .filter(|provider| !provider_is_externally_registered(session_config, &provider.id))
        .map(|provider| provider.id.as_str())
        .collect::<std::collections::HashSet<_>>();
    let mut rows = native_rows(&registry, &auth)
        .into_iter()
        .filter(|row| {
            !provider_is_externally_registered(session_config, &row.provider_id)
                && model_provider_is_enabled(&row.provider_id, credentials)
        })
        .collect::<Vec<_>>();
    // Studio inventory is validated host metadata, not an ambient credential probe.
    // Only prepare_session_catalog can inject its private key into the guarded factory.
    for row in registry
        .model_rows()
        .into_iter()
        .filter(|row| row.provider_id == crate::runtime::studio_local::PROVIDER)
    {
        if !rows.iter().any(|existing| {
            existing.provider_id == row.provider_id && existing.model_id == row.model_id
        }) {
            rows.push(row);
        }
    }
    rows.extend(
        session_config
            .model_catalog
            .0
            .models()
            .into_iter()
            .filter(|model| {
                !model.owner.starts_with("native-session:")
                    && !native_provider_ids.contains(model.provider_id.as_str())
            })
            .map(|model| ModelRow {
                provider_name: model.provider_display_name,
                provider_id: model.provider_id,
                model_id: model.model.id,
                model_name: model.model.name,
                api_format: ApiFormat::OpenAiChatCompletions,
                is_default: false,
            }),
    );
    rows
}

pub(crate) fn model_is_hidden(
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
            Err(error)
                if session_config.default_provider.as_deref()
                    == Some(crate::runtime::studio_local::PROVIDER) =>
            {
                return Err(error);
            }
            Err(error @ MimirError::Auth(_)) => return Err(error),
            _ => {}
        }
    } else if let Some(connection) = first_available_connection(session_config, credentials) {
        return Ok((Some(connection), Vec::new()));
    }

    let (settings, mut warnings) = match store.refresh_models_dev_catalog(cancellation).await {
        Ok(Some(snapshot)) => session_config.load_settings(store, Some(&snapshot)),
        Ok(None) => session_config.load_settings(store, None),
        Err(_) if cancellation.is_cancelled() => return Err(MimirError::Cancelled),
        Err(error) => {
            let (settings, mut warnings) = session_config.load_settings(store, None);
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
    let (settings, refresh_warnings) = session_config.load_settings(store, None);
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
    if draft.models != ModelSource::Known && supports_live_model_listing(draft.provider.api_format)
    {
        match bounded_list_provider_models(&draft, &CancellationToken::new()).await {
            Ok(models) => return Ok(FetchedModels { models, live: true }),
            Err(error) if is_auth_error(&error) => {
                return Err(format!(
                    "Could not authenticate with {} while fetching models: {error}",
                    draft.provider.name
                ));
            }
            Err(error) if draft.models == ModelSource::Live => {
                return Err(format!(
                    "Could not list models from {}: {error}",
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
            models: models
                .into_iter()
                .map(|id| DiscoveredModel {
                    id,
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                })
                .collect(),
            live: false,
        })
    }
}

pub async fn fetch_listed_models_cancellable(
    draft: ConnectionDraft,
    cancellation: &CancellationToken,
) -> Result<Vec<DiscoveredModel>, String> {
    if !supports_live_model_listing(draft.provider.api_format) {
        return Err(format!(
            "{} does not support live model listing",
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
) -> mimir_types::Result<Vec<DiscoveredModel>> {
    tokio::select! {
        () = cancellation.cancelled() => Err(MimirError::Cancelled),
        result = tokio::time::timeout(MODEL_LIST_TIMEOUT, list_provider_models(draft)) => {
            result.map_err(|_| MimirError::Config("provider model listing timed out".to_string()))?
        }
    }
}

async fn list_provider_models(
    draft: &ConnectionDraft,
) -> mimir_types::Result<Vec<DiscoveredModel>> {
    let mut provider = draft.provider.clone();
    // OpenAI Responses endpoints share the chat-completions `/models` listing.
    if provider.api_format == ApiFormat::OpenAiResponses {
        provider.api_format = ApiFormat::OpenAiChatCompletions;
    }
    let listing = ProviderRegistry::build_provider_for_listing(&provider, &draft.auth)?;
    listing.list_models().await
}

pub(crate) const fn supports_live_model_listing(api_format: ApiFormat) -> bool {
    matches!(
        api_format,
        ApiFormat::OpenAiChatCompletions
            | ApiFormat::OpenAiResponses
            | ApiFormat::ChatGptResponses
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
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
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
            models: vec![ModelSpec::new("custom-default")].into(),
        }
    }

    #[tokio::test]
    async fn selected_catalog_registration_keeps_unselected_offline_models_hidden() {
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let mut provider = openai_proxy_provider();
        provider.id = "offline-native".into();
        provider.base_url = format!("http://{}/v1", socket.local_addr().unwrap());
        Arc::make_mut(&mut provider.models).push(ModelSpec::new("unselected"));
        let mut other = provider.clone();
        other.id = "other-offline".into();
        let mut config = crate::session::SessionConfig::with_id(".", "selected-native");
        config.custom_providers =
            HashMap::from([(provider.id.clone(), provider), (other.id.clone(), other)]);
        let registrations = prepare_session_catalog(
            &mut config,
            ModelProviderCatalog::new(),
            &HashMap::new(),
            Some(("offline-native", "custom-default")),
            None,
        )
        .await
        .unwrap();
        assert_eq!(registrations.len(), 1);
        assert_eq!(
            config
                .model_catalog
                .0
                .models()
                .iter()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            ["offline-native/custom-default"]
        );
        for registration in registrations {
            registration.retire().await.unwrap();
        }
        assert!(config.model_catalog.0.models().is_empty());
    }

    #[tokio::test]
    async fn selected_catalog_registration_still_requires_native_credentials() {
        let mut provider = openai_proxy_provider();
        provider.id = "requires-auth".into();
        provider.auth = AuthRequirement::Required;
        let mut config = crate::session::SessionConfig::with_id(".", "selected-auth");
        config
            .custom_providers
            .insert(provider.id.clone(), provider);
        assert!(
            prepare_session_catalog(
                &mut config,
                ModelProviderCatalog::new(),
                &HashMap::new(),
                Some(("requires-auth", "custom-default")),
                None,
            )
            .await
            .is_err()
        );
        assert!(config.model_catalog.0.models().is_empty());
    }

    #[tokio::test]
    async fn selected_catalog_registration_preserves_contributed_owner_and_removal() {
        let catalog = ModelProviderCatalog::new();
        let registration = catalog
            .register(
                "runtime-owner",
                "contributed",
                Arc::new(mimir_provider::catalog::NativeProviderFactory::new(
                    Arc::new(mimir_test_support::NoopProvider::new()),
                    vec!["only-model".into()],
                )),
            )
            .await
            .unwrap();
        let original = catalog.model("contributed/only-model").unwrap();
        let mut config = crate::session::SessionConfig::with_id(".", "selected-contributed");
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let mut native = openai_proxy_provider();
        native.id = "contributed".into();
        native.models = vec![ModelSpec::new("only-model")].into();
        native.base_url = format!("http://{}/v1", socket.local_addr().unwrap());
        config.custom_providers.insert(native.id.clone(), native);
        let registrations = prepare_session_catalog(
            &mut config,
            catalog.clone(),
            &HashMap::new(),
            Some(("contributed", "only-model")),
            None,
        )
        .await
        .unwrap();
        assert!(registrations.is_empty());
        let descriptor = config
            .model_catalog
            .0
            .model("contributed/only-model")
            .unwrap();
        assert_eq!(descriptor.owner, "runtime-owner");
        assert_eq!(descriptor.generation, original.generation);
        let connection = Connection::contributed(descriptor);
        registration.retire().await.unwrap();
        assert!(connection.native_selection().is_none());
        let registrations = prepare_session_catalog(
            &mut config,
            catalog,
            &HashMap::new(),
            connection.native_selection(),
            None,
        )
        .await
        .unwrap();
        assert!(registrations.is_empty());
        assert!(
            connection
                .register_native_if_missing(&config.model_catalog.0, "must-not-resurrect")
                .await
                .is_err()
        );
        config.custom_providers.clear();
        assert!(
            connection_for_saved_model("contributed", "only-model", &config, &HashMap::new())
                .is_err()
        );
        assert!(config.model_catalog.0.models().is_empty());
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
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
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
        Arc::make_mut(&mut provider.models).clear();
        let draft = ConnectionDraft::new(provider, AuthStore::no_credentials());

        let models = fetch_models_detailed(draft)
            .await
            .expect("live model listing should be used")
            .models;

        assert_eq!(
            models
                .iter()
                .map(|model| model.id.as_str())
                .collect::<Vec<_>>(),
            [" live-a ", "live-b"]
        );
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
    async fn public_model_listing_retains_sparse_gateway_metadata() {
        let (address, server) = model_list_server("200 OK", r#"{"data":[
            {"id":"bare"},
            {"id":"text","architecture":{"input_modalities":["text"]},"reasoning":false,"tool_call":false},
            {"id":"route/rich","context_length":200000,"max_input_tokens":190000,"top_provider":{"max_completion_tokens":8192},"architecture":{"input_modalities":["text","image"],"output_modalities":["text"]},"reasoning":true,"supported_parameters":["reasoning"]}
        ]}"#).await;
        let mut provider = openai_proxy_provider();
        provider.base_url = format!("http://{address}/v1");
        let models = fetch_listed_models_cancellable(
            ConnectionDraft::new(provider, AuthStore::no_credentials()),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(models[0].id, "bare");
        assert_eq!(
            models[0].metadata,
            mimir_provider::DiscoveredModelMetadata::default()
        );
        let rich = &models[1];
        assert_eq!(rich.id, "route/rich");
        assert_eq!(rich.metadata.context_length, Some(200_000));
        assert_eq!(rich.metadata.max_input_tokens, Some(190_000));
        assert_eq!(rich.metadata.max_output_tokens, Some(8192));
        assert_eq!(
            rich.metadata.input_modalities,
            Some(vec!["text".into(), "image".into()])
        );
        assert_eq!(rich.metadata.reasoning, Some(true));
        assert_eq!(rich.metadata.tool_call, None);
        assert_eq!(models[2].metadata.vision(), Some(false));
        assert_eq!(models[2].metadata.reasoning, Some(false));
        assert_eq!(models[2].metadata.tool_call, Some(false));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn successful_empty_live_listing_is_authoritative() {
        let (address, server) = model_list_server("200 OK", r#"{"data":[]}"#).await;
        let mut provider = openai_proxy_provider();
        provider.base_url = format!("http://{address}/v1");

        let models = fetch_listed_models_cancellable(
            ConnectionDraft::new(provider, AuthStore::no_credentials()),
            &CancellationToken::new(),
        )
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
            let (mut stream, _) = mimir_test_support::accept_request(&listener).await;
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
            .replace_discovered_provider_models(
                &alibaba,
                [mimir_provider::DiscoveredModel {
                    id: "older-live-model".into(),
                    metadata: mimir_provider::DiscoveredModelMetadata::default(),
                }],
            )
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
        assert!(connection.capabilities().thinking);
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
        provider.models = vec![ModelSpec::new("anthropic/claude-sonnet-4.5")].into();
        let mut auth = AuthStore::no_credentials();
        auth.insert_provider_key("openrouter", "key");
        let draft = ConnectionDraft::new(provider, auth);

        let connection = draft.with_model("anthropic/claude-sonnet-4.5").unwrap();

        assert_eq!(connection.model(), "anthropic/claude-sonnet-4.5");
        assert_eq!(
            connection.display_label(),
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
    fn selectable_rows_need_a_reachable_endpoint_and_authenticated_rows_do_not() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let closed = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
        let port = closed.local_addr().expect("listener address").port();
        drop(closed);
        let mut config = crate::session::SessionConfig::with_id(tempdir.path(), "session-a");
        let mut provider = openai_proxy_provider();
        provider.id = "local-closed".to_string();
        provider.auth = AuthRequirement::None;
        provider.base_url = format!("http://127.0.0.1:{port}/v1");
        config
            .custom_providers
            .insert(provider.id.clone(), provider);
        let credentials = HashMap::<String, ProviderCredential>::new();
        let listed = |rows: Vec<ModelRow>| rows.iter().any(|row| row.provider_id == "local-closed");

        assert!(!listed(selectable_model_rows(&config, &credentials)));
        assert!(listed(authenticated_model_rows(&config, &credentials)));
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
            connection.cache_hint_policy(),
            mimir_provider::ProviderCacheHintPolicy::sticky_session()
        );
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
        summary_provider.models = vec![summary_model].into();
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

        config.summary_default =
            crate::session::SummaryDefault::Hosted(config.summary_model.clone());
        let (hosted, warning) = configured_summary_connection(&config, &auth);
        assert!(hosted.is_none());
        assert!(warning.unwrap().contains("not in the session catalog"));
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
        Arc::make_mut(&mut provider.models).clear();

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
        Arc::make_mut(&mut provider.models).clear();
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
        use mimir_provider::{
            CompletionStream,
            catalog::{InvocationContext, ModelDescriptor, ProviderFactory},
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
            ) -> mimir_types::Result<CompletionStream> {
                unreachable!("metadata refresh does not start inference")
            }
        }

        let factory = Arc::new(RefreshFactory(Mutex::new(ModelDescriptor {
            id: "model".into(),
            name: Some("Before".into()),
            context_window: Some(4_096),
            max_output_tokens: Some(128),
            capabilities: mimir_provider::ProviderCapabilities::default(),
            thinking_level_map: None,
            thinking_toggle: false,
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
            thinking_level_map: None,
            thinking_toggle: false,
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
        assert!(after.capabilities().thinking);
        assert!(after.model_supports_image_input());
        assert_eq!(
            before.cache_hint_policy(),
            mimir_provider::ProviderCacheHintPolicy::disabled()
        );
        assert_eq!(
            after.cache_hint_policy(),
            mimir_provider::ProviderCacheHintPolicy::openai_responses()
        );
    }

    mod contributed_model_fixture {
        use mimir_provider::{
            CompletionOutcome, CompletionStream,
            catalog::{InvocationContext, ModelDescriptor, ProviderFactory},
        };
        use std::sync::{Arc, Mutex};
        use tokio::sync::mpsc;

        pub(super) struct Fixture {
            pub(super) calls: Arc<Mutex<Vec<InvocationContext>>>,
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
                    thinking_level_map: None,
                    thinking_toggle: false,
                    cache_hints: mimir_provider::ProviderCacheHintPolicy::sticky_session(),
                }])
            }

            async fn start(
                &self,
                request: mimir_provider::CompletionRequest,
                context: InvocationContext,
            ) -> mimir_types::Result<CompletionStream> {
                assert_eq!(request.model, "bridge-model");
                let cancellation = context.cancellation.clone();
                self.calls.lock().unwrap().push(context);
                let (events, receiver) = mpsc::channel(1);
                let (stream, finished) = CompletionStream::pending(receiver, cancellation);
                tokio::spawn(async move {
                    events
                        .send(mimir_types::StreamEvent::MessageStop)
                        .await
                        .unwrap();
                    finished.finish(CompletionOutcome::end(
                        mimir_types::StopReason::EndTurn,
                        None,
                    ));
                });
                Ok(stream)
            }
        }
    }

    #[tokio::test]
    async fn contributed_models_share_selection_and_inference_without_native_credentials() {
        use contributed_model_fixture::Fixture;
        use mimir_provider::catalog::InvocationContext;
        use std::sync::Mutex;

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
        assert_eq!(
            connection.cache_hint_policy(),
            mimir_provider::ProviderCacheHintPolicy::sticky_session()
        );
        for operation in ["request-1", "request-2"] {
            let mut request = mimir_provider::CompletionRequest::new("bridge-model");
            request.options.provider_turn_id = Some(operation.into());
            let descriptor = session
                .model_catalog
                .0
                .model("bridge/bridge-model")
                .expect("catalog model must remain visible");
            let inference = session
                .model_catalog
                .0
                .infer_exact(
                    &descriptor.id,
                    descriptor.generation,
                    descriptor.revision,
                    request,
                    InvocationContext {
                        workspace: session.cwd.clone(),
                        workspace_id: session.cwd.display().to_string(),
                        session_id: Some(session.id.clone()),
                        conversation_revision: None,
                        operation_id: operation.to_string(),
                        deadline: None,
                        cancellation: CancellationToken::new(),
                    },
                )
                .await
                .unwrap();
            let mut inference = inference;
            assert!(matches!(
                inference.recv().await,
                Some(mimir_types::StreamEvent::MessageStop)
            ));
            assert!(matches!(
                inference.finish().await.terminal,
                mimir_provider::CompletionTerminal::End(_)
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
