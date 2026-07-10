use crate::state::{Overlay, OverlayEffect, OverlayInputAction, SubmittedPrompt};

use super::super::App;

impl App {
    pub(super) async fn handle_overlay_key_events(
        &mut self,
        action: OverlayInputAction,
    ) -> color_eyre::Result<()> {
        let effect = self.state.view.overlay.handle_input(action);
        self.apply_overlay_effect(effect).await?;

        self.state.view.dirty = true;
        Ok(())
    }

    async fn apply_overlay_effect(&mut self, effect: OverlayEffect) -> color_eyre::Result<()> {
        match effect {
            OverlayEffect::None => {}
            OverlayEffect::Close => {
                self.cancel_chatgpt_oauth_login();
                self.close_overlay();
            }
            OverlayEffect::OpenCommands => self.open_commands(),
            OverlayEffect::OpenSessions => {
                self.open_sessions();
            }
            OverlayEffect::OpenTree => self.open_tree(),
            OverlayEffect::OpenModel => self.open_model_settings(),
            OverlayEffect::RefreshProviderModels => self.refresh_custom_provider_models(),
            OverlayEffect::OpenSettings => self.open_settings(),
            OverlayEffect::OpenAgents => self.open_agents(),
            OverlayEffect::OpenProviderConnector => self.open_provider_connector(),
            OverlayEffect::ConnectModelChoice(choice) => {
                self.connect_model_choice(choice).await?;
            }
            OverlayEffect::ToggleModelVisibility(choice) => self.toggle_model_visibility(&choice),
            OverlayEffect::SetWebSearchProvider(provider) => {
                self.set_web_search_provider(provider);
            }
            OverlayEffect::SetTheme(theme_name) => {
                self.set_theme(&theme_name);
            }
            OverlayEffect::SetSubagentSettings { settings, changed } => {
                self.set_subagent_settings(settings, changed);
            }
            OverlayEffect::StopSubagent(run_id) => self.stop_subagent(&run_id),
            OverlayEffect::SteerSubagent { run_id, message } => {
                self.steer_subagent(&run_id, message);
            }
            OverlayEffect::RefreshSubagents => self.refresh_subagents(),
            OverlayEffect::SubmitInitPrompt(focus) => {
                self.state.view.overlay = Overlay::None;
                self.submit_init_prompt(&focus);
            }
            OverlayEffect::SubmitModePrompt(prompt) => {
                self.state.view.overlay = Overlay::None;
                self.submit_prompt(SubmittedPrompt::new(
                    format!("/plan {prompt}"),
                    Vec::new(),
                    Vec::new(),
                ));
            }

            OverlayEffect::SubmitRawPrompt(prompt) => {
                self.state.view.overlay = Overlay::None;
                self.submit_prompt(SubmittedPrompt::new(prompt, Vec::new(), Vec::new()));
            }
            OverlayEffect::TogglePlanMode => {
                self.state.view.overlay = Overlay::None;
                self.toggle_plan_mode();
            }
            OverlayEffect::CompactContext(instructions) => {
                self.state.view.overlay = Overlay::None;
                self.start_context_compaction_with_custom_instructions(instructions);
            }
            OverlayEffect::NewSession => self.start_new_session()?,
            OverlayEffect::Quit => {
                self.state.view.overlay = Overlay::None;
                self.events.send(crate::app::events::AppEvent::Quit);
            }
            OverlayEffect::BeginTreeAction(target) => {
                self.state.view.overlay = Overlay::None;
                self.state.start_tree_action(target);
                self.state.set_status("Tree action");
            }
            OverlayEffect::ShowHelp => self.show_help(),
            OverlayEffect::SubmitLogin => self.submit_login(),

            OverlayEffect::CancelChatGptOAuth => self.cancel_chatgpt_oauth_login(),

            OverlayEffect::BeginChatGptDeviceOAuth => self.begin_chatgpt_device_oauth_login(),
            OverlayEffect::StartChatGptBrowserOAuth => self.start_chatgpt_browser_oauth_login(),
            OverlayEffect::SubmitChatGptBrowserOAuth {
                input,
                verifier,
                expected_state,
            } => {
                self.submit_chatgpt_browser_oauth_login(input, verifier, expected_state);
            }
            OverlayEffect::ConnectModel(model) => self.connect_model(&model).await?,
            OverlayEffect::ResumeSession(session) => self.resume_session(session).await?,
        }
        Ok(())
    }
}
