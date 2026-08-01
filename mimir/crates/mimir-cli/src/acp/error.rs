use agent_client_protocol::Error;

pub(crate) fn invalid_params(message: impl Into<String>) -> Error {
    let message = message.into();
    Error::invalid_params().data(message)
}

pub(crate) fn invalid_request(message: impl Into<String>) -> Error {
    let message = message.into();
    Error::invalid_request().data(message)
}

pub(crate) fn internal(message: impl Into<String>) -> Error {
    let message = message.into();
    Error::internal_error().data(message)
}
