use crate::session::load_sessions;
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
            OverlayEffect::Close => self.close_overlay(),
            OverlayEffect::OpenCommands => self.open_commands(),
            OverlayEffect::OpenSessions => {
                let sessions = load_sessions(&self.session_config.dir).await;
                self.open_sessions(sessions);
            }
            OverlayEffect::OpenTree => self.open_tree().await?,
            OverlayEffect::OpenModel => self.open_model_settings(),
            OverlayEffect::OpenSettings => self.open_settings(),
            OverlayEffect::OpenProviderConnector => self.open_provider_connector(),
            OverlayEffect::ConnectModelChoice(choice) => {
                self.connect_model_choice(choice).await?;
            }
            OverlayEffect::ToggleModelVisibility(choice) => self.toggle_model_visibility(&choice),
            OverlayEffect::SetModelSettings(model) => {
                self.set_model_settings(model).await?;
            }
            OverlayEffect::SubmitInitPrompt(focus) => {
                self.state.view.overlay = Overlay::None;
                self.submit_init_prompt(&focus);
            }
            OverlayEffect::SubmitPlanPrompt(prompt) => {
                self.state.view.overlay = Overlay::None;
                self.submit_prompt(SubmittedPrompt::new(
                    format!("/plan {prompt}"),
                    Vec::new(),
                    Vec::new(),
                ));
            }
            OverlayEffect::TogglePlanMode => {
                self.state.view.overlay = Overlay::None;
                self.toggle_plan_mode();
            }
            OverlayEffect::CompactContext => {
                self.state.view.overlay = Overlay::None;
                self.start_context_compaction();
            }
            OverlayEffect::NewSession => self.start_new_session().await?,
            OverlayEffect::Quit => {
                self.state.view.overlay = Overlay::None;
                self.state.quit();
            }
            OverlayEffect::BeginTreeAction(target) => {
                self.state.view.overlay = Overlay::None;
                self.state.start_tree_action(target);
                self.state.set_status("Tree action");
            }
            OverlayEffect::ShowHelp => self.show_help(),
            OverlayEffect::SubmitLogin => self.submit_login().await,
            OverlayEffect::ConnectModel(model) => self.connect_model(&model).await?,
            OverlayEffect::ResumeSession(session) => self.resume_session(session).await?,
        }
        Ok(())
    }
}
