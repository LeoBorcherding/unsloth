use cersei_provider::registry::ProviderRegistry;
use color_eyre::eyre::{Result, eyre};

use crate::llm::connection::{self, Connection};
use crate::state::{LoginOverlay, ModelChoice, ModelOverlay, Overlay};

use super::App;

impl App {
    pub(crate) async fn attach_saved_default_model(&mut self) {
        let saved =
            connection::saved_default_connection(&self.session_config, &self.provider_api_keys);
        let saved_error = saved.as_ref().err().map(ToString::to_string);
        let connection = saved.ok().flatten().or_else(|| {
            connection::first_configured_connection(&self.session_config, &self.provider_api_keys)
        });

        let Some(connection) = connection else {
            if let Some(error) = saved_error {
                self.state
                    .set_status(format!("Saved model unavailable: {error}"));
            }
            return;
        };

        match self.attach_connection(connection.clone()).await {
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
        let choices = self.configured_model_choices();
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

    pub(super) async fn connect_model_choice(
        &mut self,
        choice: ModelChoice,
    ) -> color_eyre::Result<()> {
        let connection = self
            .connection_for_choice(&choice)
            .map_err(|error| eyre!(error))?;

        self.attach_connection(connection.clone()).await?;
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
        self.provider_api_keys = auth;
        warnings.extend(auth_warnings);
        warnings
    }

    fn configured_model_choices(&self) -> Vec<ModelChoice> {
        let mut choices = Vec::new();
        choices.extend(
            connection::configured_provider_rows(
                &self.session_config.custom_providers,
                &self.provider_api_keys,
            )
            .into_iter()
            .map(|row| {
                ModelChoice::with_name(
                    row.provider_id,
                    row.provider_name,
                    row.model_id,
                    row.model_name,
                    row.context_window,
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
            &self.session_config.custom_providers,
            &self.provider_api_keys,
        )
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
        let mut login = LoginOverlay::with_provider_api_keys(0, self.provider_api_keys.clone());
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
        let providers = ProviderRegistry::builtin()
            .providers()
            .iter()
            .filter(|entry| !entry.requires_key())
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
                self.provider_api_keys
                    .insert(provider_id.clone(), api_key.clone());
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
            self.provider_api_keys.insert(provider_id.clone(), api_key);
        }
        self.reload_saved_connection_settings();
        Ok(Some(provider_id))
    }
}
