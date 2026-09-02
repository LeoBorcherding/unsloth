use mimir_plugin::{
    HumanCommandArgument as GuestArgument, HumanCommandDescriptor as GuestDescriptor,
    HumanCommandRegistration, HumanCommandsService, human_command_handler,
};

use super::{
    CommandArgument, CommandDescriptor, CommandGeneration, CommandOutcome, CommandOwner,
    HumanCommandRegistry,
};

/// Bridges guest descriptors and callbacks into the session's authoritative registry.
pub(crate) fn service(registry: HumanCommandRegistry) -> HumanCommandsService {
    HumanCommandsService::new(
        move |plugin_id, activation, handler_id, descriptor, expected, guest, activation_gate| {
            if handler_id.trim().is_empty() {
                return Err("guest command handler ID cannot be empty".to_string());
            }
            let owner = CommandOwner::guest(plugin_id, &activation);
            let descriptor = descriptor_from_guest(descriptor);
            let callback_handler = handler_id.clone();

            let retiring_guest = guest.clone();
            let contribution = registry
                .register_guest(
                    owner.clone(),
                    descriptor,
                    expected.map(CommandGeneration::from_raw),
                    move |tail, deadline| {
                        let guest = guest.clone();
                        let handler_id = callback_handler.clone();
                        async move {
                            guest
                                .execute_accepted_command(handler_id, tail, deadline)
                                .await
                                .map(outcome_from_guest)
                        }
                    },
                    activation_gate,
                )
                .map_err(|error| error.to_string())?;
            let generation = contribution.generation();
            let retirement_registry = registry.clone();
            Ok(HumanCommandRegistration::new(
                generation.get(),
                move || async move {
                    let registry_result = retirement_registry
                        .withdraw(&owner, generation)
                        .await
                        .map_err(|error| error.to_string());
                    let guest_result = retiring_guest.retire().await;
                    registry_result.and(guest_result)
                },
            ))
        },
    )
}

fn descriptor_from_guest(descriptor: GuestDescriptor) -> CommandDescriptor {
    CommandDescriptor::new(
        descriptor.name,
        descriptor.description,
        match descriptor.argument {
            GuestArgument::None => CommandArgument::None,
            GuestArgument::Optional(hint) => CommandArgument::optional(hint),
        },
        descriptor.order,
    )
    .aliases(descriptor.aliases)
}

fn outcome_from_guest(outcome: human_command_handler::Outcome) -> CommandOutcome {
    match outcome {
        human_command_handler::Outcome::Display(message) => CommandOutcome::Display(message),
        human_command_handler::Outcome::Prompt(prompt) => CommandOutcome::Prompt(prompt),
    }
}
