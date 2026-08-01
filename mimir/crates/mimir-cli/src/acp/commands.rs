use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        AvailableCommand, AvailableCommandInput, AvailableCommandsUpdate, SessionId,
        SessionNotification, SessionUpdate, UnstructuredCommandInput,
    },
};

use crate::commands::{SESSION_COMMAND_SPECS, SessionCommandArgument};

pub(super) fn available_commands() -> Vec<AvailableCommand> {
    SESSION_COMMAND_SPECS
        .iter()
        .map(|spec| {
            let command = AvailableCommand::new(spec.name, spec.description);
            match spec.argument {
                SessionCommandArgument::None => command,
                SessionCommandArgument::Optional { hint } => command.input(
                    AvailableCommandInput::Unstructured(UnstructuredCommandInput::new(hint)),
                ),
            }
        })
        .collect()
}

pub(super) fn advertise(
    connection: &ConnectionTo<Client>,
    session_id: SessionId,
) -> agent_client_protocol::Result<()> {
    connection.send_notification(SessionNotification::new(
        session_id,
        SessionUpdate::AvailableCommandsUpdate(AvailableCommandsUpdate::new(available_commands())),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_is_a_protocol_only_projection_of_shared_specs() {
        let projected = available_commands();
        assert_eq!(projected.len(), SESSION_COMMAND_SPECS.len());
        for (command, spec) in projected.iter().zip(SESSION_COMMAND_SPECS) {
            assert_eq!(command.name, spec.name);
            assert_eq!(command.description, spec.description);
            match (command.input.as_ref(), spec.argument) {
                (None, SessionCommandArgument::None) => {}
                (
                    Some(AvailableCommandInput::Unstructured(input)),
                    SessionCommandArgument::Optional { hint },
                ) => assert_eq!(input.hint, hint),
                other => panic!("metadata mismatch: {other:?}"),
            }
        }
    }
}
