use std::sync::Arc;

use cersei::prelude::{Message, Role};
use cersei::tools::submit_plan::{SubmittedPlan, plan_from_details};

use crate::agent;
use crate::plan::{PlanStore, extract_plan_markdown, extract_printed_submit_plan, slug_for_prompt};
use crate::session::SessionConfig;
use crate::state::{PlanAction, PromptMode};

use super::{App, CLEAR_CONTEXT_PLAN_PREFIX, PLAN_FORMAT_STATUS};

impl App {
    pub(super) async fn handle_plan_action(
        &mut self,
        action: PlanAction,
    ) -> color_eyre::Result<()> {
        match action {
            PlanAction::Implement => self.implement_current_plan(false).await,
            PlanAction::ClearContextAndImplement => self.implement_current_plan(true).await,
            PlanAction::StayInPlan => {
                self.state.plan.close_actions();
                self.state.plan.close_view();
                self.set_prompt_mode(PromptMode::Plan);
                self.state.set_status("Plan Mode");
                Ok(())
            }
        }
    }

    async fn implement_current_plan(&mut self, clear_context: bool) -> color_eyre::Result<()> {
        let Some(plan) = self
            .state
            .plan
            .document
            .as_ref()
            .map(|plan| plan.markdown.clone())
        else {
            self.state.set_status("No plan available");
            return Ok(());
        };

        self.state.plan.close_actions();
        self.state.plan.close_view();
        self.set_prompt_mode(PromptMode::Chat);

        if clear_context {
            self.start_fresh_session().await?;
        }

        let prompt = if clear_context {
            format!("{CLEAR_CONTEXT_PLAN_PREFIX}\n\n{plan}")
        } else {
            format!("Implement the accepted plan below.\n\n{plan}")
        };
        self.start_agent_prompt(&prompt);
        Ok(())
    }

    async fn start_fresh_session(&mut self) -> color_eyre::Result<()> {
        self.session.cancel();
        self.session_config = SessionConfig::for_cwd(self.session_config.cwd.clone());
        self.plan_store = PlanStore::for_cwd(&self.session_config.cwd);
        self.state.replace_history(&[]);

        if let Some(provider) = &self.connected_provider {
            let agent =
                agent::build_agent(&provider.credentials, &provider.model, &self.session_config)
                    .await?;
            self.session.attach_agent(Arc::new(agent));
        } else {
            self.session.detach_agent();
        }

        self.sync_agent_mode();
        Ok(())
    }

    pub(super) fn handle_assistant_completion(&mut self) {
        if !self.state.is_plan_mode() {
            return;
        }

        if self.structured_plan_submitted_this_turn {
            self.structured_plan_submitted_this_turn = false;
            self.state.plan.open_view();
            self.state.plan.show_actions();
            if let Some(path) = self
                .state
                .plan
                .document
                .as_ref()
                .map(|plan| plan.path.display().to_string())
            {
                self.state.set_status(format!("Plan saved · {path}"));
            }
            return;
        }

        let Some(plan_text) = self.latest_assistant_text() else {
            return;
        };
        if let Some(plan) = extract_printed_submit_plan(&plan_text) {
            self.save_submitted_plan(&plan);
            return;
        }
        let Some(plan_markdown) = extract_plan_markdown(&plan_text) else {
            self.state.plan.close_actions();
            self.state.set_status(PLAN_FORMAT_STATUS);
            return;
        };
        let slug = self
            .current_plan_slug
            .clone()
            .unwrap_or_else(|| slug_for_prompt("plan"));

        match self
            .plan_store
            .save(&self.session_config.id, &slug, &plan_markdown)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.current_plan_slug = Some(document.slug.clone());
                self.state.plan.set_document(document);
                self.state.plan.open_view();
                self.state.plan.show_actions();
                self.state.set_status(format!("Plan saved · {path}"));
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }

    pub(super) fn handle_submit_plan_details(&mut self, details: &serde_json::Value) {
        let Some(plan) = plan_from_details(details) else {
            self.state
                .push_system("SubmitPlan completed without structured plan details");
            self.state.set_status("Plan save failed");
            return;
        };
        self.save_submitted_plan(&plan);
    }

    fn save_submitted_plan(&mut self, plan: &SubmittedPlan) {
        match self
            .plan_store
            .save_submitted(&self.session_config.id, plan)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.current_plan_slug = Some(document.slug.clone());
                self.structured_plan_submitted_this_turn = true;
                self.state.plan.set_document(document);
                self.state.plan.open_view();
                self.state.plan.show_actions();
                self.state.set_status(format!("Plan saved · {path}"));
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }

    fn latest_assistant_text(&self) -> Option<String> {
        self.state
            .transcript
            .turns
            .iter()
            .rev()
            .find(|turn| turn.role == crate::state::TurnRole::Assistant)
            .map(crate::state::Turn::text_content)
            .filter(|text| !text.trim().is_empty())
    }

    pub(super) fn restore_plan_from_messages(
        &mut self,
        messages: &[Message],
    ) -> color_eyre::Result<()> {
        if let Some(plan) = cersei::tools::submit_plan::latest_plan_from_messages(messages) {
            let document = self
                .plan_store
                .save_submitted(&self.session_config.id, &plan)?;
            self.current_plan_slug = Some(document.slug.clone());
            self.state.plan.set_document(document);
            self.state.plan.close_view();
            self.state.plan.close_actions();
            return Ok(());
        }

        if let Some(plan) = latest_printed_submit_plan_from_messages(messages) {
            let document = self
                .plan_store
                .save_submitted(&self.session_config.id, &plan)?;
            self.current_plan_slug = Some(document.slug.clone());
            self.state.plan.set_document(document);
            self.state.plan.close_view();
            self.state.plan.close_actions();
            return Ok(());
        }

        let Some(plan_markdown) = latest_proposed_plan_markdown(messages) else {
            self.current_plan_slug = None;
            self.state.plan.clear_document();
            return Ok(());
        };
        let slug = slug_for_first_user_message(messages);
        let document = self
            .plan_store
            .save(&self.session_config.id, &slug, &plan_markdown)?;
        self.current_plan_slug = Some(document.slug.clone());
        self.state.plan.set_document(document);
        self.state.plan.close_view();
        self.state.plan.close_actions();
        Ok(())
    }

    pub(super) fn show_plan_path(&mut self) {
        if let Some(plan) = &self.state.plan.document {
            self.state
                .set_status(format!("Plan · {}", plan.path.display()));
        } else {
            self.state.set_status("No plan yet");
        }
    }

    pub(super) fn save_current_plan(&mut self) {
        let Some(plan) = self.state.plan.document.as_ref() else {
            self.state.set_status("No plan yet");
            return;
        };

        match self
            .plan_store
            .save(&self.session_config.id, &plan.slug, &plan.markdown)
        {
            Ok(document) => {
                let path = document.path.display().to_string();
                self.state.plan.set_document(document);
                self.state.set_status(format!("Plan saved · {path}"));
            }
            Err(error) => {
                self.state
                    .push_system(format!("Error saving plan: {error}"));
                self.state.set_status("Plan save failed");
            }
        }
    }
}

fn latest_proposed_plan_markdown(messages: &[Message]) -> Option<String> {
    messages
        .iter()
        .rev()
        .filter(|message| message.role() == Role::Assistant)
        .find_map(|message| extract_plan_markdown(&message.get_all_text()))
}

fn latest_printed_submit_plan_from_messages(messages: &[Message]) -> Option<SubmittedPlan> {
    messages
        .iter()
        .rev()
        .filter(|message| message.role() == Role::Assistant)
        .find_map(|message| extract_printed_submit_plan(&message.get_all_text()))
}

fn slug_for_first_user_message(messages: &[Message]) -> String {
    messages
        .iter()
        .filter(|message| message.role() == Role::User)
        .map(Message::get_all_text)
        .find(|text| !text.trim().is_empty())
        .map_or_else(|| slug_for_prompt("plan"), |text| slug_for_prompt(&text))
}
