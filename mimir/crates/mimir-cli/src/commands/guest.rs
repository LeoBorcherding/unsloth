use mimir_plugin::{
    GuestHumanCommandCallback, HumanCommandArgument as GuestArgument,
    HumanCommandAvailability as GuestAvailability, HumanCommandDescriptor as GuestDescriptor,
    HumanCommandRegistration, HumanCommandsService, human_command_handler,
};

use super::{
    CommandArgument, CommandAvailability, CommandDescriptor, CommandGeneration, CommandOutcome,
    CommandOwner, HumanCommandRegistry,
};

/// Bridges guest descriptors and callbacks into the session's authoritative registry.
pub(crate) fn service(registry: HumanCommandRegistry) -> HumanCommandsService {
    HumanCommandsService::new(
        move |plugin_id,
              activation,
              callback,
              descriptor,
              expected,
              guest,
              activation_gate,
              publication| {
            let owner = CommandOwner::guest(plugin_id, &activation);
            let descriptor = descriptor_from_guest(descriptor);

            let command_name = descriptor.name.clone();
            let contribution = registry
                .register_guest(
                    owner.clone(),
                    descriptor,
                    expected.map(CommandGeneration::from_raw),
                    move |generation, tail, invocation| {
                        let guest = guest.clone();
                        let callback: GuestHumanCommandCallback = callback;

                        let command_name = command_name.clone();
                        async move {
                            guest
                                .execute_accepted_command(
                                    callback,
                                    generation.get(),
                                    command_name,
                                    tail,
                                    invocation,
                                )
                                .await
                                .and_then(outcome_from_guest)
                        }
                    },
                    activation_gate,
                    publication,
                )
                .map_err(|error| error.to_string())?;
            let generation = contribution.generation();
            let retirement_registry = registry.clone();
            Ok(HumanCommandRegistration::new(generation.get(), move || {
                let retirement = retirement_registry.withdraw(&owner, generation);
                async move { retirement.await.map_err(|error| error.to_string()) }
            }))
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
    .availability(match descriptor.availability {
        GuestAvailability::IdleOnly => CommandAvailability::IdleOnly,
        GuestAvailability::Any => CommandAvailability::Any,
    })
}

fn outcome_from_guest(outcome: human_command_handler::Outcome) -> Result<CommandOutcome, String> {
    Ok(match outcome {
        human_command_handler::Outcome::Display(message) => CommandOutcome::Display(message),
        human_command_handler::Outcome::Handled => CommandOutcome::Handled,
        human_command_handler::Outcome::Submit(submission) => CommandOutcome::Submit {
            input: Box::new(crate::runtime::controller::plugin_input(submission.input)?),
            delivery: match submission.delivery {
                mimir_plugin::session_control::Delivery::Start => {
                    crate::runtime::controller::InputDelivery::Start
                }
                mimir_plugin::session_control::Delivery::FollowUp => {
                    crate::runtime::controller::InputDelivery::FollowUp
                }
            },
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_availability_is_preserved_in_host_descriptor() {
        for (guest, expected) in [
            (GuestAvailability::IdleOnly, CommandAvailability::IdleOnly),
            (GuestAvailability::Any, CommandAvailability::Any),
        ] {
            let descriptor = descriptor_from_guest(GuestDescriptor {
                name: "loop".into(),
                description: "Repeat work".into(),
                aliases: vec!["proactive".into()],
                argument: GuestArgument::Optional("stop|status".into()),
                order: 40,
                availability: guest,
            });
            assert_eq!(descriptor.availability, expected);
            assert_eq!(descriptor.aliases, ["proactive"]);
        }
    }
}
