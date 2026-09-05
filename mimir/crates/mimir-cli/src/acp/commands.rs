use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        AvailableCommand, AvailableCommandInput, AvailableCommandsUpdate, SessionId,
        SessionNotification, SessionUpdate, UnstructuredCommandInput,
    },
};

use crate::commands::{CommandArgument, CommandSnapshot};

pub(super) fn available_commands(snapshot: &CommandSnapshot) -> Vec<AvailableCommand> {
    snapshot
        .descriptors()
        .map(|descriptor| {
            let command = AvailableCommand::new(&descriptor.name, &descriptor.description);
            match &descriptor.argument {
                CommandArgument::None => command,
                CommandArgument::Optional { hint, .. } => command.input(
                    AvailableCommandInput::Unstructured(UnstructuredCommandInput::new(hint)),
                ),
            }
        })
        .collect()
}

pub(super) fn advertise(
    connection: &ConnectionTo<Client>,
    session_id: SessionId,
    snapshot: &CommandSnapshot,
) -> agent_client_protocol::Result<()> {
    connection.send_notification(SessionNotification::new(
        session_id,
        SessionUpdate::AvailableCommandsUpdate(AvailableCommandsUpdate::new(available_commands(
            snapshot,
        ))),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_is_a_protocol_projection_of_the_live_registry() {
        let registry = crate::commands::HumanCommandRegistry::new();
        crate::commands::register_native_commands(&registry, crate::runtime::SessionFrontend::Acp)
            .unwrap();
        registry
            .add(
                crate::commands::CommandOwner::guest("com.example.browser", "activation-1"),
                crate::commands::CommandDescriptor::new(
                    "remote",
                    "Open browser",
                    CommandArgument::None,
                    20,
                ),
                |_| async {
                    Ok(crate::commands::CommandOutcome::Display(
                        "opened".to_string(),
                    ))
                },
            )
            .unwrap();
        let snapshot = registry.snapshot();
        let projected = available_commands(&snapshot);
        assert!(projected.iter().any(|command| command.name == "remote"));
        assert!(projected.iter().all(|command| !command.name.contains(':')));
        let descriptors = snapshot.descriptors().collect::<Vec<_>>();
        assert_eq!(projected.len(), descriptors.len());
        for (command, descriptor) in projected.iter().zip(descriptors) {
            assert_eq!(command.name, descriptor.name);
            assert_eq!(command.description, descriptor.description);
            match (command.input.as_ref(), &descriptor.argument) {
                (None, CommandArgument::None) => {}
                (
                    Some(AvailableCommandInput::Unstructured(input)),
                    CommandArgument::Optional { hint, .. },
                ) => assert_eq!(&input.hint, hint),
                other => panic!("metadata mismatch: {other:?}"),
            }
        }
    }
}
