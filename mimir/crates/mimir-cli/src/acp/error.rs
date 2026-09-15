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
        Some(error) => failure(mimir_types::FailureDiagnostic::from(error)),
        _ => internal(
            "Mimir could not initialize the session; check configuration and logs on the host running Mimir.",
        ),
    }
}

// Only typed metadata crosses the ACP boundary, never the private error text.
fn failure(diagnostic: mimir_types::FailureDiagnostic) -> Error {
    use mimir_types::FailureDiagnostic;
    match diagnostic {
        FailureDiagnostic::Authentication => Error::new(
            ErrorCode::AuthRequired.into(),
            "Provider credentials are missing or rejected; configure authentication on the host running Mimir, and restart any service to inherit environment changes.",
        ),
        FailureDiagnostic::ProviderHttp { status } => {
            let (code, action) = match status {
                401 | 403 => (
                    ErrorCode::AuthRequired,
                    "Provider credentials or access were rejected; check authentication and model access on the host running Mimir.",
                ),
                429 => (
                    ErrorCode::InternalError,
                    "Provider rate limit or quota reached; wait before retrying and check provider usage limits.",
                ),
                413 => (
                    ErrorCode::InternalError,
                    "Provider request is too large; reduce image attachments or start a fresh session with less context.",
                ),
                400 | 422 => (
                    ErrorCode::InternalError,
                    "Provider rejected the model request; check the selected model's image/tool support and request settings on the host running Mimir.",
                ),
                500..=599 => (
                    ErrorCode::InternalError,
                    "Provider service failed; retry later or select another provider.",
                ),
                _ => (
                    ErrorCode::InternalError,
                    "Provider request failed; check the endpoint and model settings on the host running Mimir.",
                ),
            };
            Error::new(code.into(), format!("{action} (HTTP {status})"))
        }
        FailureDiagnostic::RateLimit => internal(
            "Provider rate limit reached; wait before retrying and check provider usage limits.",
        ),
        FailureDiagnostic::ContextOverflow => internal(
            "The model's context limit was exceeded; compress the conversation or start a fresh session with fewer attachments.",
        ),
        FailureDiagnostic::ProviderStream => internal(
            "The provider response stream failed; retry or select another provider. For local diagnostics, enable MIMIR_AGENT_TRACE=1 on the host running Mimir before reproducing.",
        ),
        FailureDiagnostic::Provider => internal(
            "The provider request failed; check provider availability on the host running Mimir. For local diagnostics, enable MIMIR_AGENT_TRACE=1 before reproducing.",
        ),
        FailureDiagnostic::Timeout => internal(
            "The provider request timed out; check connectivity on the host running Mimir, then retry or select another provider.",
        ),
        FailureDiagnostic::Configuration => invalid_request(
            "Model or input configuration is invalid; check provider/model settings and image inputs on the host running Mimir.",
        ),
        FailureDiagnostic::Io => internal(
            "Mimir could not read or write a required local resource; check file availability and permissions on the host running Mimir.",
        ),
        FailureDiagnostic::Internal => internal(
            "Mimir could not complete the request; enable MIMIR_AGENT_TRACE=1 on the host running Mimir and reproduce to capture local diagnostics.",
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
        PromptError::RunFailed { .. } | PromptError::Failed(_) => {
            failure(error.failure_diagnostic())
        }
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
    #[expect(
        clippy::too_many_lines,
        reason = "the privacy matrix keeps every public diagnostic and its wire assertions together"
    )]
    fn prompt_diagnostics_are_actionable_without_echoing_provider_text() {
        use crate::runtime::controller::PromptError;
        use mimir_types::FailureDiagnostic;

        let private = "HTTP 401: Authorization: Bearer sk-private; https://user:password@example.test?token=secret";
        for (diagnostic, code, expected) in [
            (
                FailureDiagnostic::Authentication,
                ErrorCode::AuthRequired,
                "credentials",
            ),
            (
                FailureDiagnostic::ProviderHttp { status: 400 },
                ErrorCode::InternalError,
                "HTTP 400",
            ),
            (
                FailureDiagnostic::ProviderHttp { status: 401 },
                ErrorCode::AuthRequired,
                "HTTP 401",
            ),
            (
                FailureDiagnostic::ProviderHttp { status: 403 },
                ErrorCode::AuthRequired,
                "HTTP 403",
            ),
            (
                FailureDiagnostic::ProviderHttp { status: 404 },
                ErrorCode::InternalError,
                "HTTP 404",
            ),
            (
                FailureDiagnostic::ProviderHttp { status: 413 },
                ErrorCode::InternalError,
                "too large",
            ),
            (
                FailureDiagnostic::ProviderHttp { status: 422 },
                ErrorCode::InternalError,
                "image/tool support",
            ),
            (
                FailureDiagnostic::ProviderHttp { status: 429 },
                ErrorCode::InternalError,
                "rate limit",
            ),
            (
                FailureDiagnostic::ProviderHttp { status: 503 },
                ErrorCode::InternalError,
                "HTTP 503",
            ),
            (
                FailureDiagnostic::RateLimit,
                ErrorCode::InternalError,
                "wait before retrying",
            ),
            (
                FailureDiagnostic::ContextOverflow,
                ErrorCode::InternalError,
                "context limit",
            ),
            (
                FailureDiagnostic::ProviderStream,
                ErrorCode::InternalError,
                "stream failed",
            ),
            (
                FailureDiagnostic::Provider,
                ErrorCode::InternalError,
                "provider request failed",
            ),
            (
                FailureDiagnostic::Timeout,
                ErrorCode::InternalError,
                "timed out",
            ),
            (
                FailureDiagnostic::Configuration,
                ErrorCode::InvalidRequest,
                "configuration",
            ),
            (
                FailureDiagnostic::Io,
                ErrorCode::InternalError,
                "permissions",
            ),
            (
                FailureDiagnostic::Internal,
                ErrorCode::InternalError,
                "MIMIR_AGENT_TRACE=1",
            ),
        ] {
            let error = prompt(PromptError::RunFailed {
                message: private.into(),
                diagnostic,
            });
            assert_eq!(error.code, code);
            assert!(error.message.contains(expected), "{}", error.message);
            let wire = serde_json::to_string(&error).unwrap();
            for secret in ["sk-private", "password", "secret", "example.test"] {
                assert!(!wire.contains(secret));
            }
            assert!(error.data.is_none());
        }
        // Unclassified infrastructure failures must not be guessed from private text.
        let unknown = prompt(PromptError::Failed(private.into()));
        assert_eq!(unknown.code, ErrorCode::InternalError);
        assert!(!unknown.message.contains("HTTP 401"));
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
