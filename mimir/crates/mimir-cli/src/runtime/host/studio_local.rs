//! Private, host-owned Studio lifecycle HTTP. No plugin or inference-time loading.
mod bootstrap;
#[cfg(test)]
mod tests;
pub(crate) use bootstrap::Bootstrap;
use mimir_provider::{
    CompletionRequest, CompletionStream,
    catalog::{InvocationContext, ModelDescriptor, ProviderFactory},
    registry::{ApiFormat, AuthRequirement, CredentialKind, ModelSpec, ProviderSpec},
};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

pub(crate) const PROVIDER: &str = "studio-local";
const TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub(crate) struct StudioLocal(Arc<Inner>);
struct Inner {
    origin: String,
    key: String,
    incarnation: String,
    client: reqwest::Client,
    operations: Mutex<HashMap<String, Protection>>,
}
impl std::fmt::Debug for StudioLocal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StudioLocal").finish_non_exhaustive()
    }
}
#[derive(Clone, Debug)]
pub(crate) struct Protection {
    pub(crate) operation_id: String,
    pub(crate) model_id: String,
    pub(crate) api_model: String,
    pub(crate) protected: bool,
    pub(crate) request_id: String,
    inferences: Arc<Mutex<Inferences>>,
}
#[derive(Default)]
struct Inferences {
    accepting: bool,
    starting: usize,
    transports: Vec<(
        tokio_util::sync::CancellationToken,
        mimir_provider::CompletionSettlement,
    )>,
}
impl std::fmt::Debug for Inferences {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inferences")
            .field("accepting", &self.accepting)
            .field("starting", &self.starting)
            .field("transports", &self.transports.len())
            .finish()
    }
}
struct InferenceStart(Arc<Mutex<Inferences>>);
impl Drop for InferenceStart {
    fn drop(&mut self) {
        self.0.lock().expect("Studio inferences poisoned").starting -= 1;
    }
}
#[derive(Deserialize)]
struct Catalog {
    id: String,
    name: String,
    models: Vec<CatalogModel>,
}
#[derive(Deserialize)]
struct CatalogModel {
    id: String,
    name: String,
    api_model: String,
    reasoning: String,
    default_reasoning: Option<String>,
}
#[derive(Deserialize)]
struct Acquired {
    token: String,
    model_id: String,
    api_model: String,
}
#[derive(Deserialize)]
struct Inspected {
    state: String,
    model_id: Option<String>,
    api_model: Option<String>,
}

impl StudioLocal {
    pub(crate) fn new(origin: &str, key: String, incarnation: String) -> Result<Self, String> {
        let url = url::Url::parse(origin).map_err(|_| "Studio local origin is invalid.")?;
        let loopback = match url.host() {
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            _ => false,
        };
        if !loopback
            || url.scheme() != "http"
            || url.port_or_known_default().is_none_or(|port| port == 0)
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || url.path() != "/"
            || key.trim().is_empty()
            || uuid::Uuid::parse_str(&incarnation).is_err()
        {
            return Err("Studio local requires a trusted loopback HTTP origin, workflow key and incarnation UUID.".into());
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(TIMEOUT)
            .build()
            .map_err(|_| "Studio local HTTP setup failed.")?;
        Ok(Self(Arc::new(Inner {
            origin: origin.trim_end_matches('/').into(),
            key,
            incarnation,
            client,
            operations: Mutex::new(HashMap::new()),
        })))
    }
    pub(crate) async fn catalog(&self) -> Result<ProviderSpec, String> {
        let response = self
            .0
            .client
            .get(format!("{}/api/coding/local-models/catalog", self.0.origin))
            .bearer_auth(&self.0.key)
            .send()
            .await
            .map_err(|_| "Studio local catalog is unavailable.")?;
        if !response.status().is_success() {
            return Err(status_error(response.status()));
        }
        let catalog: Catalog = response
            .json()
            .await
            .map_err(|_| "Studio local catalog is invalid.")?;
        if catalog.id != PROVIDER || catalog.name != "Studio local" {
            return Err("Studio local catalog identity is invalid.".into());
        }
        let mut models = Vec::new();
        for row in catalog.models {
            if row.id.trim().is_empty()
                || row.api_model.trim().is_empty()
                || row.reasoning != "unsupported"
                || row.default_reasoning.is_some()
                || models.iter().any(|model: &ModelSpec| model.id == row.id)
            {
                return Err("Studio local catalog model identity is invalid.".into());
            }
            let mut model = ModelSpec::new(row.id);
            model.name = Some(row.name);
            model.api_model_id = Some(row.api_model);
            models.push(model);
        }
        Ok(ProviderSpec {
            id: PROVIDER.into(),
            name: "Studio local".into(),
            base_url: format!("{}/v1", self.0.origin),
            api_format: ApiFormat::OpenAiChatCompletions,
            credential_kind: CredentialKind::ApiKey,
            auth: AuthRequirement::Required,
            env_keys: Vec::new(),
            headers: Vec::new(),
            cache_hints: mimir_provider::ProviderCacheHintPolicy::disabled(),
            cache_hints_configured: false,
            default_model: models
                .first()
                .map_or_else(String::new, |model| model.id.clone()),
            models,
        })
    }
    pub(crate) fn authenticate_native(
        &self,
        provider: &ProviderSpec,
        auth: &mut mimir_provider::registry::AuthStore,
    ) -> Result<(), String> {
        if provider.base_url != format!("{}/v1", self.0.origin)
            || provider.api_format != ApiFormat::OpenAiChatCompletions
            || provider.auth != AuthRequirement::Required
            || !provider.headers.is_empty()
            || provider.models.iter().any(|model| {
                model.api_format.is_some()
                    || !model.headers.is_empty()
                    || !model.body_params.is_empty()
                    || model.thinking_toggle
                    || model.thinking_level_map.is_some()
            })
        {
            return Err("Studio local transport configuration cannot be overridden.".into());
        }
        auth.insert_provider_key(PROVIDER, self.0.key.clone());
        Ok(())
    }
    pub(crate) fn protection(&self, conversation: &str) -> Option<Protection> {
        self.0
            .operations
            .lock()
            .expect("Studio operations poisoned")
            .get(conversation)
            .cloned()
    }
    async fn post(
        &self,
        endpoint: &str,
        body: serde_json::Value,
    ) -> Result<reqwest::Response, String> {
        let response = self
            .0
            .client
            .post(format!(
                "{}/api/coding/local-models/{endpoint}",
                self.0.origin
            ))
            .bearer_auth(&self.0.key)
            .json(&body)
            .send()
            .await
            .map_err(|_| "Studio local operation outcome is unknown; retry cleanup.".to_string())?;
        if !response.status().is_success() {
            return Err(status_error(response.status()));
        }
        Ok(response)
    }
    fn operation_body(&self, operation: &Protection) -> serde_json::Value {
        json!({"incarnation": self.0.incarnation, "operation_id": operation.operation_id})
    }
    async fn inspect(&self, operation: &Protection) -> Result<Inspected, String> {
        self.post("inspect", self.operation_body(operation))
            .await?
            .json()
            .await
            .map_err(|_| "Studio local inspection outcome is unknown.".into())
    }
    fn exact(operation: &Protection, inspection: &Inspected) -> bool {
        inspection.model_id.as_deref() == Some(&operation.model_id)
            && inspection.api_model.as_deref() == Some(&operation.api_model)
    }
    pub(crate) async fn acquire(
        &self,
        conversation: &str,
        request: &str,
        model: &str,
        api_model: &str,
    ) -> Result<(), String> {
        let operation = Protection {
            operation_id: uuid::Uuid::new_v4().to_string(),
            model_id: model.into(),
            api_model: api_model.into(),
            protected: false,
            request_id: request.into(),
            inferences: Arc::new(Mutex::new(Inferences::default())),
        };
        {
            let mut operations = self
                .0
                .operations
                .lock()
                .expect("Studio operations poisoned");
            if operations.contains_key(conversation) {
                return Err(
                    "Studio local cleanup is pending; retry cleanup before another request.".into(),
                );
            }
            operations.insert(conversation.into(), operation.clone());
        }
        let result = self.post("acquire", json!({"incarnation": self.0.incarnation, "operation_id": operation.operation_id, "conversation_id": conversation, "request_id": request, "model_id": model, "api_model": api_model})).await;
        let failure = match result {
            Ok(response) => match response.json::<Acquired>().await {
                Ok(acquired)
                    if acquired.token == operation.operation_id
                        && acquired.model_id == model
                        && acquired.api_model == api_model =>
                {
                    self.mark_protected(conversation);
                    return Ok(());
                }
                _ => "Studio local admission identity is invalid.".to_string(),
            },
            Err(error) => error,
        };
        // Never interpret a lost reply as non-admission. Reconcile this exact UUID.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(120);
        loop {
            let inspected = self.inspect(&operation).await?;
            match inspected.state.as_str() {
                "protected" if Self::exact(&operation, &inspected) => {
                    self.mark_protected(conversation);
                    return Ok(());
                }
                "released" | "failed" => {
                    self.0
                        .operations
                        .lock()
                        .expect("Studio operations poisoned")
                        .remove(conversation);
                    return Err(failure);
                }
                // Missing is not a terminal tombstone: an in-flight acquire may arrive later.
                "pending" if tokio::time::Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                _ => return Err(failure),
            }
        }
    }
    fn mark_protected(&self, conversation: &str) {
        if let Some(operation) = self
            .0
            .operations
            .lock()
            .expect("Studio operations poisoned")
            .get_mut(conversation)
        {
            operation.protected = true;
            operation
                .inferences
                .lock()
                .expect("Studio inferences poisoned")
                .accepting = true;
        }
    }
    pub(crate) fn close_inference_admission(&self, conversation: &str) {
        if let Some(operation) = self.protection(conversation) {
            let mut inferences = operation
                .inferences
                .lock()
                .expect("Studio inferences poisoned");
            inferences.accepting = false;
            for (cancel, _) in &inferences.transports {
                cancel.cancel();
            }
        }
    }
    async fn settle_inferences(&self, operation: &Protection) -> Result<(), String> {
        let settle = async {
            loop {
                let ready = operation
                    .inferences
                    .lock()
                    .expect("Studio inferences poisoned")
                    .starting
                    == 0;
                if ready {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            let transports = operation
                .inferences
                .lock()
                .expect("Studio inferences poisoned")
                .transports
                .clone();
            for (cancel, _) in &transports {
                cancel.cancel();
            }
            futures::future::join_all(
                transports
                    .into_iter()
                    .map(|(_, settlement)| settlement.wait()),
            )
            .await;
        };
        tokio::time::timeout(Duration::from_secs(5), settle)
            .await
            .map_err(|_| {
                "Studio local inference cleanup did not settle; protection remains owned.".into()
            })
    }
    pub(crate) async fn release(&self, conversation: &str) -> Result<(), String> {
        let Some(operation) = self.protection(conversation) else {
            return Ok(());
        };
        self.close_inference_admission(conversation);
        self.settle_inferences(&operation).await?;
        // Studio release awaits any original load and tombstones unknown UUIDs,
        // fencing a delayed acquire. Always use this exact retained operation.
        // Explicit successful release or a retained released tombstone is required.
        match self.post("release", self.operation_body(&operation)).await {
            Ok(_) => {}
            Err(_) => {
                if self.inspect(&operation).await?.state != "released" {
                    return Err("Studio local protection release failed; retry cleanup.".into());
                }
            }
        }
        self.0
            .operations
            .lock()
            .expect("Studio operations poisoned")
            .remove(conversation);
        Ok(())
    }
    pub(crate) fn guard(
        &self,
        native: Arc<dyn ProviderFactory>,
        conversation: String,
        provider: &ProviderSpec,
    ) -> Arc<dyn ProviderFactory> {
        Arc::new(ProtectedNative {
            native,
            studio: self.clone(),
            conversation,
            api_models: provider
                .models
                .iter()
                .map(|model| {
                    (
                        model.id.clone(),
                        model
                            .api_model_id
                            .clone()
                            .unwrap_or_else(|| model.id.clone()),
                    )
                })
                .collect(),
        })
    }
}
fn status_error(status: reqwest::StatusCode) -> String {
    match status.as_u16() {
        409 => "Studio local is busy; wait for the existing workload, then retry.",
        401 | 403 => "Studio local authentication failed; reconnect Studio.",
        _ => "Studio local is unavailable; retry when serving is available.",
    }
    .into()
}
struct ProtectedNative {
    native: Arc<dyn ProviderFactory>,
    studio: StudioLocal,
    conversation: String,
    api_models: HashMap<String, String>,
}
#[async_trait::async_trait]
impl ProviderFactory for ProtectedNative {
    async fn discover(&self) -> mimir_types::Result<Vec<ModelDescriptor>> {
        self.native.discover().await
    }
    async fn start(
        &self,
        request: CompletionRequest,
        context: InvocationContext,
    ) -> mimir_types::Result<CompletionStream> {
        let unavailable = || {
            mimir_types::MimirError::Provider(
                "Studio local model has no active request protection.".into(),
            )
        };
        let operation = self
            .studio
            .protection(&self.conversation)
            .ok_or_else(unavailable)?;
        if !operation.protected
            || operation.model_id != request.model
            || self.api_models.get(&request.model) != Some(&operation.api_model)
        {
            return Err(unavailable());
        }
        {
            let mut inferences = operation
                .inferences
                .lock()
                .expect("Studio inferences poisoned");
            if !inferences.accepting {
                return Err(unavailable());
            }
            inferences.starting += 1;
        }
        let _start = InferenceStart(operation.inferences.clone());
        let stream = self.native.start(request, context).await?;
        let settlement = stream.settlement().ok_or_else(|| {
            mimir_types::MimirError::Provider(
                "Studio native transport has no cleanup witness.".into(),
            )
        })?;
        let cancel = stream.cancellation_token().ok_or_else(|| {
            mimir_types::MimirError::Provider("Studio native transport is not cancellable.".into())
        })?;
        let mut inferences = operation
            .inferences
            .lock()
            .expect("Studio inferences poisoned");
        if !inferences.accepting {
            cancel.cancel();
        }
        inferences.transports.push((cancel, settlement));
        drop(inferences);
        Ok(stream)
    }
}

impl super::RuntimeHost {
    pub(crate) async fn prepare_studio_selection(
        &self,
        config: &mut crate::session::SessionConfig,
    ) -> Result<Vec<mimir_provider::catalog::ProviderRegistration>, String> {
        self.refresh_studio_catalog(config).await?;
        let (credentials, _) = self.config_store().load_auth();
        crate::llm::connection::prepare_session_catalog(
            config,
            self.model_catalog().clone(),
            &credentials,
            None,
            self.studio_local.as_ref().ok().and_then(Option::as_ref),
        )
        .await
        .map_err(|_| {
            "Selected Studio local model cannot be configured. Refresh models, then retry.".into()
        })
    }

    pub(crate) async fn refresh_studio_catalog(
        &self,
        config: &mut crate::session::SessionConfig,
    ) -> Result<(), String> {
        match &self.studio_local {
            Ok(Some(studio)) => {
                config
                    .custom_providers
                    .insert(PROVIDER.into(), studio.catalog().await?);
            }
            Ok(None) => {
                config.custom_providers.remove(PROVIDER);
            }
            Err(error) => return Err(error.clone()),
        }
        Ok(())
    }
}
