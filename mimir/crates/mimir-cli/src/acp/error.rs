use agent_client_protocol::{Error, ErrorCode};

pub(crate) fn invalid_params(message: impl Into<String>) -> Error {
    Error::new(ErrorCode::InvalidParams.into(), message)
}

pub(crate) fn invalid_request(message: impl Into<String>) -> Error {
    Error::new(ErrorCode::InvalidRequest.into(), message)
}

pub(crate) fn internal(message: impl Into<String>) -> Error {
    Error::new(ErrorCode::InternalError.into(), message)
}

pub(super) fn configuration(error: crate::runtime::config::ConfigurationError) -> Error {
    use crate::runtime::config::ConfigurationError;
    match error {
        ConfigurationError::InvalidSelection(message) => invalid_params(message),
        ConfigurationError::InvalidState(message) => invalid_request(message),
        ConfigurationError::Setup(error) => setup(&error),
    }
}

fn setup(error: &color_eyre::eyre::Report) -> Error {
    use mimir_types::MimirError;
    match error.downcast_ref::<MimirError>() {
        Some(
            MimirError::Auth(_)
            | MimirError::ProviderStatus {
                status: 401 | 403, ..
            },
        ) => Error::new(
            ErrorCode::AuthRequired.into(),
            "Provider credentials are missing or rejected; configure authentication on the host running Mimir, and restart any service to inherit environment changes.",
        ),
        Some(MimirError::Config(_)) => invalid_request(
            "Provider configuration is unavailable; check provider and model settings on the host running Mimir.",
        ),
        Some(
            MimirError::Provider(_)
            | MimirError::ProviderStatus { .. }
            | MimirError::ProviderStream { .. }
            | MimirError::Http(_)
            | MimirError::RateLimit { .. },
        ) => internal(
            "The provider request failed; check provider availability and logs on the host running Mimir, then retry.",
        ),
        _ => internal(
            "Mimir could not initialize the session; check configuration and logs on the host running Mimir.",
        ),
    }
}

pub(super) fn prompt(error: crate::runtime::controller::PromptError) -> Error {
    use crate::runtime::controller::PromptError;
    match error {
        PromptError::InvalidInput(message) => invalid_params(message),
        PromptError::InvalidState(message) => invalid_request(message),
        PromptError::NoModel => invalid_request(
            "No model is selected; choose a provider and model, and configure any required credentials on the host running Mimir.",
        ),
        PromptError::Configuration(error) => configuration(error),
        PromptError::Failed(_) => internal(
            "Mimir could not complete the request; check the provider and logs on the host running Mimir, then retry.",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_and_prompt_causes_are_actionable_without_private_diagnostics() {
        use crate::runtime::{config::ConfigurationError, controller::PromptError};
        use mimir_types::MimirError;
        let private =
            "Authorization: Bearer sk-private; https://user:password@example.test?token=secret";
        for (cause, code, message) in [
            (
                MimirError::Auth(private.into()),
                ErrorCode::AuthRequired,
                "credentials",
            ),
            (
                MimirError::ProviderStatus {
                    status: 401,
                    message: private.into(),
                },
                ErrorCode::AuthRequired,
                "credentials",
            ),
            (
                MimirError::Config(private.into()),
                ErrorCode::InvalidRequest,
                "configuration",
            ),
            (
                MimirError::Provider(private.into()),
                ErrorCode::InternalError,
                "provider request failed",
            ),
        ] {
            let report = color_eyre::eyre::Report::new(cause).wrap_err(private);
            let error = configuration(ConfigurationError::from(report));
            assert_eq!(error.code, code);
            assert!(error.message.to_lowercase().contains(message));
            assert!(error.message.contains("host running Mimir"));
            let wire = serde_json::to_string(&error).unwrap();
            assert!(!wire.contains("sk-private"));
            assert!(!wire.contains("password"));
            assert!(!wire.contains("secret"));
            assert!(error.data.is_none());
        }
        let no_model = prompt(PromptError::NoModel);
        assert_eq!(no_model.code, ErrorCode::InvalidRequest);
        assert!(no_model.message.contains("choose a provider and model"));
        let failed = prompt(PromptError::Failed(private.into()));
        assert_eq!(failed.code, ErrorCode::InternalError);
        assert!(
            !serde_json::to_string(&failed)
                .unwrap()
                .contains("sk-private")
        );
        let unknown = setup(&color_eyre::eyre::eyre!(private));
        assert!(
            !serde_json::to_string(&unknown)
                .unwrap()
                .contains("sk-private")
        );
        let selection = configuration(ConfigurationError::InvalidSelection(
            "selected model is unavailable".into(),
        ));
        assert_eq!(selection.code, ErrorCode::InvalidParams);
        assert_eq!(selection.message, "selected model is unavailable");
    }

    #[test]
    fn actionable_causes_are_in_the_json_rpc_message() {
        for (error, code, message) in [
            (
                invalid_params("select an available model"),
                -32602,
                "select an available model",
            ),
            (
                invalid_request("initialize the connection first"),
                -32600,
                "initialize the connection first",
            ),
            (
                internal("session cleanup failed; retry closing the session"),
                -32603,
                "session cleanup failed; retry closing the session",
            ),
        ] {
            let wire = serde_json::to_value(error).unwrap();
            assert_eq!(wire["code"], code);
            assert_eq!(wire["message"], message);
            assert!(wire.get("data").is_none());
        }
    }
}
