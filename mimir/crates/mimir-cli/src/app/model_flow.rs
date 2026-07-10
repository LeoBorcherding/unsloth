use cersei_provider::registry::{AuthStore, OAuthCredential, ProviderCredential};
use color_eyre::eyre::{Result, eyre};
use std::process::{Command, Stdio};

use crate::llm::connection::{self, Connection};
use crate::state::{LoginOverlay, ModelChoice, ModelOverlay, Overlay};

use crate::oauth::chatgpt::DeviceCodeInfo;

use tokio_util::sync::CancellationToken;

use super::{App, CatalogRefreshTask, ChatGptOAuthRequest};

const CHATGPT_PROVIDER_ID: &str = "chatgpt";
// Refresh before expiry so a provider is not built with a token that expires mid-request.
const OAUTH_REFRESH_SKEW_MILLIS: u64 = 5 * 60 * 1000;

fn now_unix_millis() -> u64 {
    let Ok(duration) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) else {
        return 0;
    };
    duration
        .as_secs()
        .saturating_mul(1000)
        .saturating_add(u64::from(duration.subsec_millis()))
}

fn open_browser(target: &str) -> bool {
    let mut command = if cfg!(target_os = "macos") {
        let mut command = Command::new("open");
        command.arg(target);
        command
    } else if cfg!(windows) {
        let mut command = Command::new("rundll32");
        command.args(["url.dll,FileProtocolHandler", target]);
        command
    } else {
        let mut command = Command::new("xdg-open");
        command.arg(target);
        command
    };

    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .is_ok()
}

impl App {
    pub(crate) fn schedule_models_dev_refresh(&mut self) {
        if self.catalog_refresh.is_some() {
            return;
        }
        let cancellation = CancellationToken::new();
        let task_cancellation = cancellation.clone();
        let store = self.config_store.clone();
        let sender = self.events.sender();
        let handle = tokio::spawn(async move {
            let result = store.refresh_models_dev_catalog(&task_cancellation).await;
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ModelsDevCatalogRefreshed { result },
            ));
        });
        self.catalog_refresh = Some(CatalogRefreshTask {
            cancellation,
            handle,
        });
    }

    pub(super) async fn handle_models_dev_catalog_refreshed(
        &mut self,
        result: Result<Option<crate::config::ModelsDevCatalogSnapshot>, String>,
    ) {
        if let Some(task) = self.catalog_refresh.take() {
            let _ = task.handle.await;
        }
        let snapshot = match result {
            Ok(Some(snapshot)) => snapshot,
            Ok(None) => return,
            Err(error) => {
                if !error.contains("cancelled") {
                    self.state
                        .set_status(format!("Model catalog refresh failed: {error}"));
                }
                return;
            }
        };

        let selected = self
            .session_config
            .default_provider
            .clone()
            .zip(self.session_config.default_model.clone());
        let (settings, warnings) = self.config_store.load_settings_with_snapshot(
            &self.session_config.cwd,
            self.session_config.project_trusted,
            &snapshot,
        );
        self.session_config.apply_settings(settings);
        if let Some((provider_id, model)) = selected
            && connection::connection_for_saved_model(
                &provider_id,
                &model,
                &self.session_config,
                &self.provider_credentials,
            )
            .is_ok()
        {
            self.session_config.default_provider = Some(provider_id);
            self.session_config.default_model = Some(model);
        }

        let choices = self.selectable_model_choices();
        if let Overlay::Model(overlay) = &mut self.state.view.overlay {
            overlay.replace_choices(choices, self.session_config.hidden_models.clone());
        }
        if let Some(warning) = warnings.first() {
            self.state
                .set_status(format!("Model catalog warning: {warning}"));
        }
        self.state.request_redraw();
    }

    pub(crate) async fn attach_saved_default_model(&mut self) {
        let saved =
            connection::saved_default_connection(&self.session_config, &self.provider_credentials);
        let saved_error = saved.as_ref().err().map(ToString::to_string);
        let connection = saved.ok().flatten().or_else(|| {
            connection::first_available_connection(&self.session_config, &self.provider_credentials)
        });

        let Some(connection) = connection else {
            if let Some(error) = saved_error {
                self.state
                    .set_status(format!("Saved model unavailable: {error}"));
            }
            return;
        };

        let connection = match self.refreshed_connection_for_attach(connection).await {
            Ok(connection) => connection,
            Err(error) => {
                self.state
                    .set_status(format!("Saved model unavailable: {error}"));
                return;
            }
        };

        match self.attach_connection(connection.clone()) {
            Ok(()) => {
                self.state
                    .set_status(format!("Connected · {}", connection.display_label()));
                self.start_next_follow_up_if_idle();
            }
            Err(error) => self
                .state
                .set_status(format!("Saved model unavailable: {error}")),
        }
    }
    pub(super) fn open_model_settings(&mut self) {
        let warnings = self.reload_model_config();
        let choices = self.selectable_model_choices();
        let selected_provider = self.session_config.default_provider.as_deref();
        let selected_model = self.session_config.default_model.as_deref();
        let mut overlay = ModelOverlay::new(
            choices,
            self.session_config.hidden_models.clone(),
            selected_provider,
            selected_model,
        );
        for warning in warnings {
            overlay.add_error(warning);
        }
        self.state.view.overlay = Overlay::Model(Box::new(overlay));
        self.state.set_status("Select model");
    }

    pub(super) fn refresh_custom_provider_models(&mut self) {
        let auth = AuthStore::with_credentials(&self.provider_credentials);
        let drafts = self
            .session_config
            .custom_providers
            .values()
            .filter(|provider| provider.id.starts_with("custom-"))
            .filter(|provider| connection::supports_live_model_listing(provider.api_format))
            .map(|provider| {
                (
                    provider.id.clone(),
                    connection::ConnectionDraft::new(provider.clone(), auth.clone())
                        .accept_listed_models(),
                )
            })
            .collect::<Vec<_>>();
        if drafts.is_empty() {
            if let Overlay::Model(overlay) = &mut self.state.view.overlay {
                overlay.message = Some("No refreshable configured providers".to_string());
            }
            self.state.request_redraw();
            return;
        }

        let request_id = self.next_background_request_id();
        if let Overlay::Model(overlay) = &mut self.state.view.overlay {
            overlay.begin_provider_refresh(request_id, drafts.len());
        }
        self.state.request_redraw();
        let sender = self.events.sender();
        tokio::spawn(async move {
            const MAX_CONCURRENT_REFRESHES: usize = 4;
            let permits =
                std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_REFRESHES));
            let mut tasks = tokio::task::JoinSet::new();
            for (provider_id, draft) in drafts {
                let permits = std::sync::Arc::clone(&permits);
                tasks.spawn(async move {
                    let result = match permits.acquire_owned().await {
                        Ok(_permit) => connection::fetch_listed_models(draft).await,
                        Err(error) => Err(format!("model refresh cancelled: {error}")),
                    };
                    (provider_id, result)
                });
            }
            let mut results = Vec::new();
            while let Some(result) = tasks.join_next().await {
                match result {
                    Ok(result) => results.push(result),
                    Err(error) => results.push((
                        "provider refresh".to_string(),
                        Err(format!("model refresh task failed: {error}")),
                    )),
                }
            }
            results.sort_unstable_by(|left, right| left.0.cmp(&right.0));
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ProviderModelsRefreshed {
                    request_id,
                    results,
                },
            ));
        });
    }

    pub(super) fn handle_provider_models_refreshed(
        &mut self,
        request_id: u64,
        results: Vec<(String, Result<Vec<String>, String>)>,
    ) {
        let mut added = 0;
        let mut refreshed = 0;
        let mut errors = Vec::new();
        for (provider_id, result) in results {
            match result {
                Ok(models) => match self
                    .config_store
                    .merge_discovered_provider_models(&provider_id, &models)
                {
                    Ok(count) => {
                        added += count;
                        refreshed += 1;
                    }
                    Err(error) => errors.push(format!("{provider_id}: {error}")),
                },
                Err(error) => errors.push(format!("{provider_id}: {error}")),
            }
        }

        let mut warnings = self.reload_model_config();
        errors.append(&mut warnings);
        let choices = self.selectable_model_choices();
        let hidden_models = self.session_config.hidden_models.clone();
        let message = if added == 0 {
            format!("Provider models are up to date ({refreshed} refreshed)")
        } else {
            format!("Added {added} provider models ({refreshed} refreshed)")
        };
        let error_count = errors.len();
        if let Overlay::Model(overlay) = &mut self.state.view.overlay
            && overlay.accepts_provider_refresh(request_id)
        {
            overlay.finish_provider_refresh(choices, hidden_models, message.clone(), errors);
        }
        if error_count == 0 {
            self.state.set_status(message);
        } else {
            self.state.set_status(format!(
                "Provider model refresh completed with {error_count} errors"
            ));
        }
        self.state.request_redraw();
    }

    pub(super) async fn connect_model_choice(
        &mut self,
        choice: ModelChoice,
    ) -> color_eyre::Result<()> {
        let connection = match self.connection_for_choice(&choice) {
            Ok(connection) => connection,
            Err(error) => {
                self.show_model_connection_error(error);
                return Ok(());
            }
        };
        let connection = match self.refreshed_connection_for_attach(connection).await {
            Ok(connection) => connection,
            Err(error) => {
                self.show_model_connection_error(error.to_string());
                return Ok(());
            }
        };

        if let Err(error) = self.attach_connection(connection.clone()) {
            self.show_model_connection_error(error.to_string());
            return Ok(());
        }
        self.state.view.overlay = Overlay::None;
        self.save_default_choice(&choice, &connection);
        self.start_next_follow_up_if_idle();
        Ok(())
    }
    fn reload_model_config(&mut self) -> Vec<String> {
        let (settings, mut warnings) = self.config_store.load_settings_with_project(
            &self.session_config.cwd,
            self.session_config.project_trusted,
        );
        self.session_config.apply_settings(settings);
        let (auth, auth_warnings) = self.config_store.load_auth();
        self.provider_credentials = auth;
        warnings.extend(auth_warnings);
        warnings
    }

    fn selectable_model_choices(&self) -> Vec<ModelChoice> {
        let mut choices = Vec::new();
        choices.extend(
            connection::selectable_model_rows(&self.session_config, &self.provider_credentials)
                .into_iter()
                .map(|row| {
                    ModelChoice::with_name(
                        row.provider_id,
                        row.provider_name,
                        row.model_id,
                        row.model_name,
                    )
                }),
        );

        choices.sort_by_key(ModelChoice::display_label);
        choices
    }

    fn connection_for_choice(&self, choice: &ModelChoice) -> Result<Connection, String> {
        connection::connection_for_saved_model(
            &choice.provider_id,
            &choice.model,
            &self.session_config,
            &self.provider_credentials,
        )
    }

    fn show_model_connection_error(&mut self, error: impl Into<String>) {
        if let Overlay::Model(model) = &mut self.state.view.overlay {
            model.add_error(error.into());
        }
        self.state.set_status("Model unavailable");
    }

    fn save_default_choice(&mut self, choice: &ModelChoice, connection: &Connection) {
        self.session_config.default_provider = Some(choice.provider_id.clone());
        self.session_config.default_model = Some(choice.model.clone());
        let save_result = self
            .config_store
            .save_global_default_model(&choice.provider_id, &choice.model);
        if let Err(error) = save_result {
            self.state
                .set_status(format!("Connected · save error: {error}"));
        } else if self.trusted_project_overrides_default_model(&choice.provider_id, &choice.model) {
            self.state
                .set_status("Connected · project settings override saved default");
        } else {
            self.state
                .set_status(format!("Connected · {}", connection.display_label()));
        }
    }

    pub(super) fn open_provider_connector(&mut self) {
        let mut providers = connection::registry_for_session(&self.session_config)
            .providers()
            .to_vec();
        providers.sort_by_cached_key(|provider| {
            let configured = self
                .provider_credentials
                .get(provider.id.as_str())
                .is_some_and(ProviderCredential::has_auth_material)
                || (provider.requires_auth() && provider.api_key_from_env().is_some());
            (!configured, provider.name.to_lowercase())
        });
        let mut login = LoginOverlay::with_provider_credentials_and_providers(
            0,
            self.provider_credentials.clone(),
            providers,
        );
        login.open_provider_list();
        self.state.view.overlay = Overlay::Login(Box::new(login));
        self.state.set_status("Connect provider");
        self.spawn_provider_reachability_checks();
    }

    pub(super) fn fetch_login_models(&mut self) {
        let stage = match &self.state.view.overlay {
            Overlay::Login(login) => login.stage,
            _ => return,
        };
        let draft = match stage {
            crate::state::LoginStage::ProviderList => match &mut self.state.view.overlay {
                Overlay::Login(login) => match login.selected_provider_connection_draft() {
                    Ok(draft) => draft,
                    Err(error) => {
                        login.show_error(error);
                        self.state.set_status("Provider error");
                        return;
                    }
                },
                _ => return,
            },
            crate::state::LoginStage::ProviderApiKey => {
                if self.save_entered_provider_key().is_err() {
                    return;
                }
                match &mut self.state.view.overlay {
                    Overlay::Login(login) => match login.selected_provider_connection_draft() {
                        Ok(draft) => draft,
                        Err(error) => {
                            login.show_error(error);
                            self.state.set_status("Provider error");
                            return;
                        }
                    },
                    _ => return,
                }
            }
            crate::state::LoginStage::CustomCredentials => match &mut self.state.view.overlay {
                Overlay::Login(login) => match login.custom_connection_draft() {
                    Ok(draft) => draft,
                    Err(error) => {
                        login.error = Some(error);
                        self.state.set_status("Provider error");
                        return;
                    }
                },
                _ => return,
            },
            _ => return,
        };

        let request_id = self.next_background_request_id();
        if let Overlay::Login(login) = &mut self.state.view.overlay {
            login.begin_validating(request_id, draft.clone());
        } else {
            return;
        }
        self.state.request_redraw();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let result = connection::fetch_models(draft).await;
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::LoginModelsFetched { request_id, result },
            ));
        });
    }

    pub(super) fn handle_login_models_fetched(
        &mut self,
        request_id: u64,
        result: std::result::Result<Vec<String>, String>,
    ) {
        let Overlay::Login(login) = &mut self.state.view.overlay else {
            return;
        };
        if login.request_id != request_id || login.stage != crate::state::LoginStage::Validating {
            return;
        }
        match result {
            Ok(models) => {
                login.show_models(models);
                self.state.set_status("Select model");
            }
            Err(error) => {
                login.show_error(error);
                self.state.set_status("Provider error");
            }
        }
    }

    fn spawn_provider_reachability_checks(&self) {
        let providers = connection::registry_for_session(&self.session_config)
            .providers()
            .iter()
            .filter(|entry| !entry.requires_auth())
            .cloned()
            .collect::<Vec<_>>();
        if providers.is_empty() {
            return;
        }
        let sender = self.events.sender();
        tokio::task::spawn_blocking(move || {
            for provider in providers {
                let reachable = provider.is_reachable();
                let _ = sender.send(crate::app::events::Event::App(
                    crate::app::events::AppEvent::ProviderReachabilityResolved {
                        provider_id: provider.id,
                        reachable,
                    },
                ));
            }
        });
    }

    pub(super) fn handle_provider_reachability_resolved(
        &mut self,
        provider_id: &str,
        reachable: bool,
    ) {
        let Overlay::Login(login) = &mut self.state.view.overlay else {
            return;
        };
        login.update_provider_reachability(provider_id, reachable);
        self.state.request_redraw();
    }

    pub(super) fn toggle_model_visibility(&mut self, choice: &ModelChoice) {
        match self
            .config_store
            .toggle_hidden_model(&choice.provider_id, &choice.model)
        {
            Ok(hidden) => {
                let (settings, warnings) = self.config_store.load_settings_with_project(
                    &self.session_config.cwd,
                    self.session_config.project_trusted,
                );
                self.session_config.hidden_models = settings.hidden_models;
                let effective_hidden = self
                    .session_config
                    .hidden_models
                    .get(&choice.provider_id)
                    .is_some_and(|models| models.iter().any(|model| model == &choice.model));
                if let Overlay::Model(model) = &mut self.state.view.overlay {
                    model
                        .hidden_models
                        .clone_from(&self.session_config.hidden_models);
                    model.clamp_selection();
                }
                if let Some(warning) = warnings.into_iter().next() {
                    self.state.set_status(format!("Config warning: {warning}"));
                } else if effective_hidden != hidden {
                    self.state
                        .set_status("Project settings override model visibility");
                } else if hidden {
                    self.state.set_status("Model hidden");
                } else {
                    self.state.set_status("Model shown");
                }
            }
            Err(error) => {
                if let Overlay::Model(model) = &mut self.state.view.overlay {
                    model.add_error(error.to_string());
                }
                self.state.set_status("Model visibility error");
            }
        }
    }

    pub(super) async fn refreshed_connection_for_attach(
        &mut self,
        connection: Connection,
    ) -> color_eyre::Result<Connection> {
        self.refresh_oauth_for_provider_if_needed(connection.provider_id())
            .await
            .map_err(|error| eyre!(error))?;
        connection::connection_for_saved_model(
            connection.provider_id(),
            connection.model(),
            &self.session_config,
            &self.provider_credentials,
        )
        .map_err(|error| eyre!(error))
    }

    async fn refresh_oauth_for_provider_if_needed(
        &mut self,
        provider_id: &str,
    ) -> std::result::Result<(), String> {
        match provider_id {
            CHATGPT_PROVIDER_ID => self.refresh_chatgpt_oauth_if_needed().await,
            _ => Ok(()),
        }
    }

    async fn refresh_chatgpt_oauth_if_needed(&mut self) -> std::result::Result<(), String> {
        let Some(oauth) = self.chatgpt_oauth_credential() else {
            return Ok(());
        };
        if oauth.expires() > now_unix_millis().saturating_add(OAUTH_REFRESH_SKEW_MILLIS) {
            return Ok(());
        }
        let client = reqwest::Client::new();
        let refreshed = crate::oauth::chatgpt::refresh_token(&client, oauth.refresh()).await?;
        self.config_store
            .save_provider_credential(CHATGPT_PROVIDER_ID, &refreshed)
            .map_err(|error| error.to_string())?;
        self.provider_credentials
            .insert(CHATGPT_PROVIDER_ID.to_string(), refreshed);
        Ok(())
    }
    fn chatgpt_oauth_credential(&self) -> Option<OAuthCredential> {
        match self.provider_credentials.get(CHATGPT_PROVIDER_ID)? {
            ProviderCredential::OAuth(oauth) => Some(oauth.clone()),
            ProviderCredential::ApiKey(_) => None,
        }
    }

    fn save_entered_provider_key(&mut self) -> std::result::Result<(), ()> {
        let (provider_id, api_key) = match &mut self.state.view.overlay {
            Overlay::Login(login) => match login.entered_provider_api_key() {
                Ok(key) => key,
                Err(error) => {
                    login.error = Some(error);
                    self.state.set_status("Provider error");
                    return Err(());
                }
            },
            _ => return Err(()),
        };

        match self
            .config_store
            .save_provider_api_key(&provider_id, &api_key)
        {
            Ok(()) => {
                self.provider_credentials.insert(
                    provider_id.clone(),
                    ProviderCredential::api_key(api_key.clone()),
                );
                if let Overlay::Login(login) = &mut self.state.view.overlay {
                    login.remember_provider_api_key(provider_id, api_key);
                }
                Ok(())
            }
            Err(error) => {
                if let Overlay::Login(login) = &mut self.state.view.overlay {
                    login.error = Some(error.to_string());
                }
                self.state.set_status("Provider save error");
                Err(())
            }
        }
    }
    fn start_chatgpt_oauth_request(&mut self, request_id: u64) -> CancellationToken {
        self.cancel_chatgpt_oauth_login();
        let cancellation = CancellationToken::new();
        self.pending_chatgpt_oauth = Some(ChatGptOAuthRequest {
            request_id,
            cancellation: cancellation.clone(),
        });
        cancellation
    }

    pub(super) fn cancel_chatgpt_oauth_login(&mut self) {
        if let Some(request) = self.pending_chatgpt_oauth.take() {
            request.cancellation.cancel();
        }
    }

    fn clear_chatgpt_oauth_request(&mut self, request_id: u64) {
        if self
            .pending_chatgpt_oauth
            .as_ref()
            .is_some_and(|request| request.request_id == request_id)
        {
            self.pending_chatgpt_oauth = None;
        }
    }

    pub(super) fn begin_chatgpt_device_oauth_login(&mut self) {
        let request_id = self.next_background_request_id();
        if let Overlay::Login(login) = &mut self.state.view.overlay {
            login.begin_oauth_device_login(request_id);
        } else {
            return;
        }
        let cancellation = self.start_chatgpt_oauth_request(request_id);
        self.state.set_status("ChatGPT login");
        self.state.request_redraw();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let client = reqwest::Client::new();
            let result = async {
                let session = crate::oauth::chatgpt::start_device_code_session_with_cancellation(
                    &client,
                    &cancellation,
                )
                .await?;
                let info = session.info.clone();
                sender
                    .send(crate::app::events::Event::App(
                        crate::app::events::AppEvent::ChatGptOAuthDeviceCodeStarted {
                            request_id,
                            info,
                        },
                    ))
                    .map_err(|error| error.to_string())?;
                crate::oauth::chatgpt::poll_device_code_session_with_cancellation(
                    &client,
                    &session,
                    |duration| Box::pin(tokio::time::sleep(duration)),
                    &cancellation,
                )
                .await
            }
            .await;
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ChatGptOAuthFinished { request_id, result },
            ));
        });
    }
    pub(super) fn start_chatgpt_browser_oauth_login(&mut self) {
        let request_id = self.next_background_request_id();
        let flow = crate::oauth::chatgpt::create_authorization_flow();
        let authorization_url = flow.url.clone();
        let verifier = flow.verifier.clone();
        let expected_state = Some(flow.state.clone());
        let listener = match crate::oauth::chatgpt::bind_browser_callback_listener() {
            Ok(listener) => listener,
            Err(error) => {
                if let Overlay::Login(login) = &mut self.state.view.overlay {
                    login.show_error(error);
                }
                self.state.set_status("ChatGPT login error");
                self.state.request_redraw();
                return;
            }
        };
        if let Overlay::Login(login) = &mut self.state.view.overlay {
            login.begin_oauth_browser_login(request_id, flow);
        } else {
            return;
        }
        let cancellation = self.start_chatgpt_oauth_request(request_id);
        let status = if open_browser(&authorization_url) {
            "ChatGPT browser login · browser opened"
        } else {
            "ChatGPT browser login · open URL"
        };
        self.state.set_status(status);
        self.state.request_redraw();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let client = reqwest::Client::new();
            let result = async {
                let input = crate::oauth::chatgpt::wait_for_browser_callback_on_listener(
                    listener,
                    std::time::Duration::from_mins(15),
                    &cancellation,
                )
                .await?;
                crate::oauth::chatgpt::exchange_browser_authorization_callback_with_cancellation(
                    &client,
                    input,
                    &verifier,
                    expected_state.as_deref(),
                    &cancellation,
                )
                .await
            }
            .await;
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ChatGptOAuthFinished { request_id, result },
            ));
        });
    }
    pub(super) fn submit_chatgpt_browser_oauth_login(
        &mut self,
        input: String,
        verifier: String,
        expected_state: Option<String>,
    ) {
        let request_id = match &self.state.view.overlay {
            Overlay::Login(login) => login.request_id,
            _ => return,
        };
        self.cancel_chatgpt_oauth_login();
        let cancellation = self.start_chatgpt_oauth_request(request_id);
        self.state.set_status("ChatGPT token exchange");
        self.state.request_redraw();
        let sender = self.events.sender();
        tokio::spawn(async move {
            let client = reqwest::Client::new();
            let result =
                crate::oauth::chatgpt::exchange_browser_authorization_input_with_cancellation(
                    &client,
                    &input,
                    &verifier,
                    expected_state.as_deref(),
                    &cancellation,
                )
                .await;
            let _ = sender.send(crate::app::events::Event::App(
                crate::app::events::AppEvent::ChatGptOAuthFinished { request_id, result },
            ));
        });
    }
    pub(super) fn handle_chatgpt_oauth_device_code_started(
        &mut self,
        request_id: u64,
        info: DeviceCodeInfo,
    ) {
        let Overlay::Login(login) = &mut self.state.view.overlay else {
            return;
        };
        login.show_oauth_device_code(request_id, info);
        self.state.set_status("ChatGPT login · waiting");
        self.state.request_redraw();
    }

    pub(super) fn handle_chatgpt_oauth_finished(
        &mut self,
        request_id: u64,
        result: std::result::Result<ProviderCredential, String>,
    ) {
        let should_handle = match &self.state.view.overlay {
            Overlay::Login(login) => {
                login.request_id == request_id
                    && matches!(
                        login.stage,
                        crate::state::LoginStage::OAuthDeviceCode
                            | crate::state::LoginStage::OAuthBrowserCode
                    )
            }
            _ => false,
        };
        if !should_handle {
            return;
        }
        self.clear_chatgpt_oauth_request(request_id);
        match result {
            Ok(credential) => self.complete_chatgpt_oauth_login(credential),
            Err(error) => {
                if let Overlay::Login(login) = &mut self.state.view.overlay {
                    login.show_error(error);
                }
                self.state.set_status("ChatGPT login error");
            }
        }
    }
    fn complete_chatgpt_oauth_login(&mut self, credential: ProviderCredential) {
        let Overlay::Login(login) = &mut self.state.view.overlay else {
            return;
        };
        if let Err(error) = self
            .config_store
            .save_provider_credential("chatgpt", &credential)
        {
            login.show_error(error.to_string());
            self.state.set_status("Provider save error");
            return;
        }
        self.provider_credentials
            .insert("chatgpt".to_string(), credential.clone());
        login.remember_provider_credential("chatgpt".to_string(), credential);
        login.open_provider_list();
        if let Some(index) = login
            .providers()
            .iter()
            .position(|entry| entry.id == "chatgpt")
        {
            login.selected_provider = index;
        }
        self.state.set_status("ChatGPT connected");
        self.fetch_login_models();
    }

    pub(super) fn save_custom_provider_from_login(
        &mut self,
        model: &str,
    ) -> Result<Option<String>> {
        let Overlay::Login(login) = &self.state.view.overlay else {
            return Ok(None);
        };
        let Some(draft) = &login.pending_connection else {
            return Ok(None);
        };
        if !draft.provider_id().starts_with("custom-") {
            return Ok(None);
        }
        let provider_id = login.custom_provider_id().map_err(|error| eyre!(error))?;
        let name = login.custom_provider_name().map_err(|error| eyre!(error))?;
        let base_url = draft.provider().base_url.clone();
        let api_key = login.custom_api_key();
        let auth = draft.provider().auth;
        let mut models = login.models.clone();
        if !models.iter().any(|candidate| candidate == model) {
            models.push(model.to_string());
        }
        models.sort();
        models.dedup();

        let saved_api_key = if let Some(api_key) = api_key {
            self.config_store
                .save_provider_api_key(&provider_id, &api_key)?;
            Some(api_key)
        } else {
            None
        };
        self.config_store
            .save_custom_provider(&provider_id, &name, &base_url, auth, &models)?;
        if let Some(api_key) = saved_api_key {
            self.provider_credentials
                .insert(provider_id.clone(), ProviderCredential::api_key(api_key));
        }
        self.reload_saved_connection_settings();
        Ok(Some(provider_id))
    }
}
