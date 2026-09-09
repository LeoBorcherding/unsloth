//! Connection-scoped standard forms; the native tool owns the only answer waiter.

use agent_client_protocol::{
    Client, ConnectionTo,
    schema::v1::{
        CreateElicitationRequest, ElicitationAction, ElicitationFormMode, ElicitationSchema,
        ElicitationSessionScope, SessionId, ToolCallId,
    },
};
use mimir_tools::{
    ToolContext,
    ask_user::{AskUserAnswer, AskUserResponse, UserRequest, UserResponder},
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

const TEXT_LIMIT: usize = 4096;

/// ACP-only question contract, including capability-absent connections.
#[derive(Clone, Copy)]
pub(crate) struct QuestionPolicy(pub bool);

impl QuestionPolicy {
    pub(crate) fn guidance(self) -> &'static str {
        if self.0 {
            "ACP questions: use ask_user for ordinary clarification. Form answers are public to the attached client and may be persisted. Never request access or payment credentials through a form (passwords, API keys, tokens, private keys, payment card details or login verification codes). Authentication must be configured on the host running Mimir, not collected in a form."
        } else {
            "This ACP client cannot display question forms. When clarification is needed, ask in ordinary text and wait for the next user prompt; do not call ask_user. Authentication must be configured on the host running Mimir."
        }
    }
}

#[derive(Clone)]
pub(super) struct FormResponder {
    connection: ConnectionTo<Client>,
    session_id: SessionId,
    detached: CancellationToken,
}

impl FormResponder {
    pub(super) fn new(connection: ConnectionTo<Client>, session_id: SessionId) -> Self {
        Self {
            connection,
            session_id,
            detached: CancellationToken::new(),
        }
    }

    pub(super) fn detach(&self) {
        self.detached.cancel();
    }
}

#[async_trait::async_trait]
impl UserResponder for FormResponder {
    async fn respond(
        &self,
        request: &UserRequest,
        ctx: &ToolContext,
    ) -> Result<AskUserResponse, String> {
        if self.detached.is_cancelled() || ctx.cancel_token.is_cancelled() {
            return Err("Question cancelled before the form was sent".into());
        }
        let invocation = ctx
            .invocation_id
            .as_ref()
            .ok_or("Cannot ask a form question without its tool invocation identity")?;
        let schema = form_schema(request)?;
        let scope = ElicitationSessionScope::new(self.session_id.clone())
            .tool_call_id(ToolCallId::new(invocation.clone()));
        let rpc = self.connection.send_request(CreateElicitationRequest::new(
            ElicitationFormMode::new(scope, schema),
            "Answer these clarification questions. Answers are shared with Mimir and may be saved by your client. Do not enter access or payment credentials.",
        )).block_task();
        let response = tokio::select! {
            biased;
            () = self.detached.cancelled() => return Err("Question cancelled because the ACP attachment closed".into()),
            () = ctx.cancel_token.cancelled() => return Err("Question cancelled".into()),
            response = rpc => response.map_err(|_| "The client could not complete the question form. Ask in ordinary text or retry the question.".to_string())?,
        };
        match response.action {
            ElicitationAction::Accept(accepted) => {
                let content = serde_json::to_value(accepted.content)
                    .map_err(|_| "Invalid question form response")?;
                parse_answers(request, &content)
            }
            ElicitationAction::Decline => {
                Err("The user declined the question; no answer was supplied".into())
            }
            ElicitationAction::Cancel => {
                Err("The user dismissed the question; no answer was supplied".into())
            }
            _ => Err(
                "The client returned an unsupported question action; ask in ordinary text".into(),
            ),
        }
    }
}

// Deliberately limited to direct collection requests, not discussion of authentication.
fn requests_credentials(prompt: &str) -> bool {
    let prompt = prompt.trim().to_lowercase();
    let prompt = prompt.strip_prefix("please ").unwrap_or(&prompt);
    let Some(value) = [
        "enter ", "paste ", "provide ", "share ", "send ", "what is ", "what's ",
    ]
    .iter()
    .find_map(|prefix| prompt.strip_prefix(prefix)) else {
        return false;
    };
    let value = ["your ", "the ", "a ", "an "]
        .iter()
        .find_map(|prefix| value.strip_prefix(prefix))
        .unwrap_or(value);
    [
        "password",
        "api key",
        "api_key",
        "access token",
        "refresh token",
        "private key",
        "secret key",
        "credit card number",
        "credit card",
        "card number",
        "cvv",
        "one-time code",
        "verification code",
        "recovery code",
    ]
    .iter()
    .any(|name| {
        value.strip_prefix(name).is_some_and(|suffix| {
            suffix.is_empty()
                || suffix.starts_with(['?', '.', '!', ':'])
                || [" here", " below", " for ", " to ", " so "]
                    .iter()
                    .any(|ending| suffix.starts_with(ending))
        })
    })
}

fn form_schema(request: &UserRequest) -> Result<ElicitationSchema, String> {
    let mut properties = serde_json::Map::new();
    let mut required = Vec::new();
    for (index, question) in request.questions.iter().enumerate() {
        if requests_credentials(&question.prompt) {
            return Err("ACP forms must not collect access or payment credentials. Configure authentication on the host running Mimir instead.".into());
        }
        let key = format!("q{index}");
        required.push(key.clone());
        let field = if question.options.is_empty() {
            json!({"type":"string", "title":question.prompt, "minLength":1, "maxLength":TEXT_LIMIT})
        } else {
            let mut options = question.options.iter().enumerate().map(|(option, value)| json!({"const":format!("o{option}"), "title":value.label, "description":value.description})).collect::<Vec<_>>();
            options.push(json!({"const":"none", "title":"None of the above"}));
            properties.insert(
                format!("q{index}_note"),
                json!({"type":"string", "title":"Optional note", "maxLength":TEXT_LIMIT}),
            );
            if question.allow_multiple {
                json!({"type":"array", "title":question.prompt, "items":{"anyOf":options}, "minItems":1, "maxItems":question.options.len(), "uniqueItems":true})
            } else {
                json!({"type":"string", "title":question.prompt, "oneOf":options})
            }
        };
        properties.insert(key, field);
    }
    serde_json::from_value(json!({"type":"object", "properties":properties, "required":required}))
        .map_err(|_| "Cannot represent this question as an ACP form".into())
}

fn parse_answers(request: &UserRequest, content: &Value) -> Result<AskUserResponse, String> {
    let invalid = || {
        "The client returned an invalid question form response. Retry the question or ask in ordinary text.".to_string()
    };
    let object = content.as_object().ok_or_else(invalid)?;
    let mut allowed = std::collections::HashSet::new();
    let mut answers = Vec::new();
    for (index, question) in request.questions.iter().enumerate() {
        let key = format!("q{index}");
        allowed.insert(key.clone());
        let value = object.get(&key).ok_or_else(invalid)?;
        let mut answer = AskUserAnswer {
            question_id: question.id.clone(),
            selected_options: Vec::new(),
            freeform_text: None,
            none_of_above: false,
        };
        if question.options.is_empty() {
            let text = value
                .as_str()
                .filter(|text| !text.trim().is_empty() && text.chars().count() <= TEXT_LIMIT)
                .ok_or_else(invalid)?;
            answer.freeform_text = Some(text.to_string());
        } else {
            let note_key = format!("q{index}_note");
            allowed.insert(note_key.clone());
            if let Some(note) = object.get(&note_key) {
                let note = note
                    .as_str()
                    .filter(|text| text.chars().count() <= TEXT_LIMIT)
                    .ok_or_else(invalid)?;
                answer.freeform_text = Some(note.to_string());
            }
            let selected = if question.allow_multiple {
                value
                    .as_array()
                    .ok_or_else(invalid)?
                    .iter()
                    .map(|value| value.as_str().ok_or_else(invalid))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                vec![value.as_str().ok_or_else(invalid)?]
            };
            if selected.is_empty() || selected.len() > question.options.len() {
                return Err(invalid());
            }
            let mut seen = std::collections::HashSet::new();
            for selected in &selected {
                if !seen.insert(*selected) {
                    return Err(invalid());
                }
                if *selected == "none" {
                    answer.none_of_above = true;
                } else {
                    let option = question
                        .options
                        .iter()
                        .enumerate()
                        .find(|(index, _)| *selected == format!("o{index}"))
                        .map(|(_, option)| option)
                        .ok_or_else(invalid)?;
                    answer.selected_options.push(option.label.clone());
                }
            }
            if answer.none_of_above && selected.len() != 1 {
                return Err(invalid());
            }
        }
        answers.push(answer);
    }
    if object.keys().any(|key| !allowed.contains(key)) {
        return Err(invalid());
    }
    Ok(AskUserResponse { answers })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_tools::ask_user::{AskUserOption, AskUserQuestion};

    fn request(multiple: bool) -> UserRequest {
        UserRequest {
            id: "native-uuid".into(),
            questions: vec![AskUserQuestion {
                id: "choice".into(),
                prompt: "Which approach?".into(),
                allow_multiple: multiple,
                options: vec![
                    AskUserOption {
                        label: "Same".into(),
                        description: "First".into(),
                    },
                    AskUserOption {
                        label: "Same".into(),
                        description: "Second".into(),
                    },
                ],
            }],
        }
    }

    #[tokio::test]
    async fn detached_forms_cannot_send_or_accept_late_replies() {
        use agent_client_protocol::{Agent, Responder, schema::v1::CreateElicitationResponse};
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        for already_detached in [true, false] {
            let detached = CancellationToken::new();
            let calls = Arc::new(AtomicUsize::new(0));
            let observed = calls.clone();
            let client_detached = detached.clone();
            let client = Client.builder().on_receive_request(
                async move |_: CreateElicitationRequest,
                            responder: Responder<CreateElicitationResponse>,
                            _: ConnectionTo<Agent>| {
                    observed.fetch_add(1, Ordering::SeqCst);
                    // Both cancellation and a reply are ready before the owner resumes.
                    client_detached.cancel();
                    responder.respond(
                        serde_json::from_value(json!({"action":"accept","content":{"q0":"o0"}}))
                            .unwrap(),
                    )
                },
                agent_client_protocol::on_receive_request!(),
            );
            let run = Agent
                .builder()
                .connect_with(client, async move |connection| {
                    let service = FormResponder {
                        connection,
                        session_id: SessionId::new("session"),
                        detached,
                    };
                    if already_detached {
                        service.detach();
                    }
                    let ctx = ToolContext {
                        working_dir: std::env::current_dir().unwrap(),
                        session_id: "session".into(),
                        cancel_token: CancellationToken::new(),
                        tool_call_id: Some("provider-id".into()),
                        invocation_id: Some("durable-invocation".into()),
                        invocation_deadline: None,
                        session_mode: mimir_types::SessionMode::Build,
                        tool_runtime: mimir_tools::ToolRuntimeState::default(),
                        extensions: mimir_tools::Extensions::default(),
                    };
                    let result = service.respond(&request(false), &ctx).await;
                    assert!(result.unwrap_err().contains("cancelled"));
                    assert_eq!(calls.load(Ordering::SeqCst), usize::from(!already_detached));
                    Ok(())
                });
            tokio::time::timeout(std::time::Duration::from_secs(10), run)
                .await
                .unwrap()
                .unwrap();
        }
    }

    #[test]
    fn schema_and_answers_preserve_native_semantics() {
        for multiple in [false, true] {
            let request = request(multiple);
            let schema = serde_json::to_value(form_schema(&request).unwrap()).unwrap();
            assert_eq!(schema["required"], json!(["q0"]));
            let selection = if multiple {
                json!(["o0", "o1"])
            } else {
                json!("o1")
            };
            let answer = parse_answers(
                &request,
                &json!({"q0":selection,"q0_note":"  preserve me  "}),
            )
            .unwrap();
            assert_eq!(
                answer.answers[0].freeform_text.as_deref(),
                Some("  preserve me  ")
            );
            assert_eq!(
                answer.answers[0].selected_options.len(),
                if multiple { 2 } else { 1 }
            );
        }
    }

    #[test]
    fn malformed_answers_never_become_user_answers() {
        let request = request(true);
        for value in [
            json!({}),
            json!({"q0":[]}),
            json!({"q0":["o9"]}),
            json!({"q0":["o0","o0"]}),
            json!({"q0":["none","o1"]}),
            json!({"q0":"o0"}),
            json!({"q0":["o0"],"q0_note":false}),
            json!({"q0":["o0"],"extra":"unexpected"}),
        ] {
            assert!(parse_answers(&request, &value).is_err(), "{value}");
        }
        assert!(
            parse_answers(&request, &json!({"q0":["none"]}))
                .unwrap()
                .answers[0]
                .none_of_above
        );
    }

    #[test]
    fn only_direct_credential_collection_is_rejected() {
        for prompt in [
            "Enter your password",
            "Paste the API key",
            "Provide your credit card number",
            "What is your verification code?",
        ] {
            assert!(requests_credentials(prompt), "{prompt}");
        }
        for prompt in [
            "What is your name?",
            "Enter your email address",
            "Provide your username",
            "Should we add an API key field?",
            "Which authentication code should I edit?",
            "Provide an example of password validation code",
            "Which file should provide the API key validation code?",
            "Provide the password validation code example",
        ] {
            assert!(!requests_credentials(prompt), "{prompt}");
        }
    }
}
