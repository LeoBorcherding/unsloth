use super::{GuestStore, bindings, guest_skill_loader, track_prompt_recovery};

fn wit_prompt_stability(
    stability: bindings::mimir::plugin_runtime::prompt_context::SectionStability,
) -> mimir_tools::prompt_context::PromptStability {
    match stability {
        bindings::mimir::plugin_runtime::prompt_context::SectionStability::Stable => {
            mimir_tools::prompt_context::PromptStability::Stable
        }
        bindings::mimir::plugin_runtime::prompt_context::SectionStability::RequestLocal => {
            mimir_tools::prompt_context::PromptStability::RequestLocal
        }
    }
}

fn guest_section(
    name: String,
    content: String,
    stability: bindings::mimir::plugin_runtime::prompt_context::SectionStability,
    order: i32,
) -> mimir_tools::prompt_context::PromptSectionSpec {
    mimir_tools::prompt_context::PromptSectionSpec {
        local_name: name,
        content,
        stability: wit_prompt_stability(stability),
        layer: mimir_tools::prompt_context::PromptLayer::Plugin,
        order,
    }
}

fn guest_skill(
    name: String,
    description: String,
    order: i32,
) -> mimir_tools::prompt_context::SkillDescriptor {
    mimir_tools::prompt_context::SkillDescriptor {
        local_name: name,
        description,
        source_path: None,
        bundled: false,
        layer: mimir_tools::prompt_context::PromptLayer::Plugin,
        order,
    }
}

impl bindings::mimir::plugin_runtime::prompt_context::Host for GuestStore {
    fn add_section(
        &mut self,
        name: String,
        content: String,
        stability: bindings::mimir::plugin_runtime::prompt_context::SectionStability,
        order: i32,
    ) -> Result<u64, String> {
        let owner = self.activation().prompt_owner.clone();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .add_section(owner, guest_section(name, content, stability, order))
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        let recovery_id = track_prompt_recovery(activation, &contribution, None)?;
        tracked.add(generation, contribution, recovery_id);
        Ok(generation)
    }

    fn replace_section(
        &mut self,
        expected_generation: u64,
        name: String,
        content: String,
        stability: bindings::mimir::plugin_runtime::prompt_context::SectionStability,
        order: i32,
    ) -> Result<u64, String> {
        let owner = self.activation().prompt_owner.clone();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        tracked.expected(expected_generation)?;
        let expected = tracked
            .active
            .get(&expected_generation)
            .expect("replacement was checked while holding the contribution lock");
        let expected_contribution = expected.contribution.generation();
        let replaced_recovery = expected.recovery_id;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .replace_section(
                owner,
                expected_contribution,
                guest_section(name, content, stability, order),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        let recovery_id =
            track_prompt_recovery(activation, &contribution, Some(replaced_recovery))?;
        tracked.replace(expected_generation, generation, contribution, recovery_id);
        Ok(generation)
    }

    fn add_skill(&mut self, name: String, description: String, order: i32) -> Result<u64, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable".to_string())?
            .lazy_skill
            .ok_or_else(|| "guest did not export a lazy-skill handler".to_string())?;
        let owner = self.activation().prompt_owner.clone();
        let guest = self.activation().interceptor();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .add_skill(
                owner,
                guest_skill(name.clone(), description, order),
                guest_skill_loader(callback, name, guest),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        let recovery_id = track_prompt_recovery(activation, &contribution, None)?;
        tracked.add(generation, contribution, recovery_id);
        Ok(generation)
    }

    fn replace_skill(
        &mut self,
        expected_generation: u64,
        name: String,
        description: String,
        order: i32,
    ) -> Result<u64, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable".to_string())?
            .lazy_skill
            .ok_or_else(|| "guest did not export a lazy-skill handler".to_string())?;
        let owner = self.activation().prompt_owner.clone();
        let guest = self.activation().interceptor();
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        tracked.expected(expected_generation)?;
        let expected = tracked
            .active
            .get(&expected_generation)
            .expect("replacement was checked while holding the contribution lock");
        let expected_contribution = expected.contribution.generation();
        let replaced_recovery = expected.recovery_id;
        let contribution = activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .replace_skill(
                owner,
                expected_contribution,
                guest_skill(name.clone(), description, order),
                guest_skill_loader(callback, name, guest),
            )
            .map_err(|error| error.to_string())?;
        let generation = contribution.generation().get();
        let recovery_id =
            track_prompt_recovery(activation, &contribution, Some(replaced_recovery))?;
        tracked.replace(expected_generation, generation, contribution, recovery_id);
        Ok(generation)
    }

    fn withdraw(&mut self, generation: u64) -> Result<(), String> {
        let activation = self.activation();
        let mut tracked = activation
            .prompt_contributions
            .lock()
            .map_err(|_| "prompt contribution state is unavailable".to_string())?;
        let contribution = tracked
            .active
            .get(&generation)
            .ok_or_else(|| format!("prompt generation {generation} is not active"))?;
        let recovery_id = contribution.recovery_id;
        activation
            .prompt_context
            .as_ref()
            .expect("declared prompt context service is available")
            .withdraw(&contribution.contribution)
            .map_err(|error| error.to_string())?;
        activation
            .recovery_ledger
            .lock()
            .map_err(|_| "guest recovery ledger is unavailable".to_string())?
            .remove(recovery_id)
            .ok_or_else(|| format!("prompt generation {generation} has no recovery"))?;
        tracked.remove(generation);
        Ok(())
    }
}
