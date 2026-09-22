use crate::{
    commands::CommandPalette,
    state::{Overlay, OverlayEffect, OverlayInputAction},
};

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

    #[expect(
        clippy::too_many_lines,
        reason = "the overlay effect dispatcher explicitly covers each UI transition"
    )]
    async fn apply_overlay_effect(&mut self, effect: OverlayEffect) -> color_eyre::Result<()> {
        match effect {
            OverlayEffect::None => {}
            OverlayEffect::Extensions(action) => self.run_extension_action(action),
            OverlayEffect::Close => {
                self.cancel_chatgpt_oauth_login();
                self.close_overlay();
            }
            OverlayEffect::Back => {
                self.cancel_chatgpt_oauth_login();
                if let Some(commands) = self.state.view.command_palette_return.take() {
                    self.state.view.overlay = Overlay::Commands(commands);
                    self.state.set_status("Commands");
                } else {
                    self.close_overlay();
                }
            }

            OverlayEffect::ContinueInlineCommand { text, cursor } => {
                self.continue_inline_command(&text, cursor).await;
            }
            OverlayEffect::OpenModel => {
                let command_palette_return = self.current_command_palette_return();
                self.open_model_settings();
                self.state.view.command_palette_return = command_palette_return;
            }
            OverlayEffect::RefreshProviderModels => self.force_refresh_provider_models(),
            OverlayEffect::OpenProviderConnector => self.open_provider_connector(),
            OverlayEffect::ConnectModelChoice(choice) => {
                self.connect_model_choice(&choice);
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
            OverlayEffect::SteerSubagent {
                run_id,
                attempt,
                message,
            } => {
                self.steer_subagent(&run_id, attempt, message);
            }
            OverlayEffect::RefreshSubagents => self.refresh_subagents(),
            OverlayEffect::ExecuteCommand(command) => {
                let command_palette_return = self.current_command_palette_return();
                self.state.view.overlay = Overlay::None;
                self.execute_accepted_command(command, None).await;
                self.state.view.command_palette_return = if matches!(
                    self.state.view.overlay,
                    Overlay::Model(_)
                        | Overlay::Settings(_)
                        | Overlay::Sessions(_)
                        | Overlay::Stats(_)
                        | Overlay::Extensions(_)
                        | Overlay::Agents(_)
                ) {
                    command_palette_return
                } else {
                    None
                };
            }
            OverlayEffect::RejectCommand(message) => {
                self.state.view.overlay = Overlay::None;
                self.state.push_system(message);
                self.state.set_status("Command rejected");
            }

            OverlayEffect::NavigateTree(selection) => {
                let already_at_point = matches!(
                    &self.state.view.overlay,
                    Overlay::Tree(tree) if tree.selected_is_active_point()
                );
                if already_at_point {
                    self.state.view.overlay = Overlay::None;
                    self.state.set_status("Already at this point");
                } else {
                    if let Overlay::Tree(tree) = &mut self.state.view.overlay {
                        tree.mode = crate::state::TreeMode::Busy;
                        tree.error = None;
                    }
                    self.start_tree_navigation(selection);
                }
            }
            OverlayEffect::ForkTree(target) => {
                if let Overlay::Tree(tree) = &mut self.state.view.overlay {
                    tree.mode = crate::state::TreeMode::Busy;
                }
                self.start_tree_fork(target).await;
            }
            OverlayEffect::CancelTreeOperation => {
                if !self.cancel_tree_fork() {
                    self.state.cancel_stream();
                }
            }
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
            OverlayEffect::ConnectModel(model) => self.connect_model(&model)?,
            OverlayEffect::ResumeSession(session) => self.resume_session(session),
        }
        Ok(())
    }

    fn current_command_palette_return(&self) -> Option<Box<CommandPalette>> {
        match &self.state.view.overlay {
            Overlay::Commands(commands) => Some(commands.clone()),
            Overlay::CommandMenu(_) => None,
            _ => self.state.view.command_palette_return.clone(),
        }
    }
}
