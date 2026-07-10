//! Lightweight mode router for fresh Build requests.

use cersei_provider::{CompletionRequest, Provider};
use cersei_types::{
    BuildSubmode, Message, ModeSelection, Result, TurnMode, text::truncate_end_with_marker,
};

use crate::RunInput;

const ROUTER_MAX_TASK_CHARS: usize = 6_000;
const ROUTER_MAX_RECENT_MESSAGES: usize = 6;
const ROUTER_MAX_RECENT_MESSAGE_CHARS: usize = 1_000;
const ROUTER_MAX_TOKENS: u32 = 128;

/// Classifier provider and model used for mode routing.
pub struct ModeRouter {
    provider: Box<dyn Provider>,
    model: String,
}

impl ModeRouter {
    /// Creates a mode router.
    #[must_use]
    pub fn new(provider: Box<dyn Provider>, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
        }
    }

    /// Returns the classifier provider name.
    #[must_use]
    pub fn provider_name(&self) -> &str {
        self.provider.name()
    }

    /// Returns the classifier model.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Classifies one fresh Build request into one active mode.
    ///
    /// # Errors
    /// Returns provider errors. Unparseable responses safely fall back to Code.
    pub async fn classify(
        &self,
        input: &RunInput,
        messages: &[Message],
        brainstorm_enabled: bool,
    ) -> Result<ModeSelection> {
        let response = crate::collect_completion(
            self.provider.as_ref(),
            CompletionRequest {
                model: self.model.clone(),
                messages: vec![Message::user(router_user_message(input, messages))],
                system: Some(router_system_prompt(brainstorm_enabled)),
                request_context: None,
                tools: Vec::new(),
                max_tokens: ROUTER_MAX_TOKENS,
                temperature: Some(0.0),
                stop_sequences: Vec::new(),
                options: cersei_provider::ProviderOptions::default(),
            },
        )
        .await?;
        Ok(parse_router_response(
            &response.message.display_text(),
            brainstorm_enabled,
        ))
    }
}

fn router_user_message(input: &RunInput, messages: &[Message]) -> String {
    let mut text = String::new();
    text.push_str("## CURRENT USER REQUEST\n");
    text.push_str(&truncate_end_with_marker(
        input.visible_text(),
        ROUTER_MAX_TASK_CHARS,
        "\n...[truncated]",
    ));
    let recent = messages
        .iter()
        .rev()
        .take(ROUTER_MAX_RECENT_MESSAGES)
        .collect::<Vec<_>>();
    if !recent.is_empty() {
        text.push_str("\n\n## RECENT TRANSCRIPT TAIL\n");
        for message in recent.into_iter().rev() {
            let role = match message {
                Message::User(_) => "user",
                Message::Assistant(_) => "assistant",
                Message::System(_) => "system",
                Message::ToolResult(_) => "tool",
            };
            text.push_str("\n### ");
            text.push_str(role);
            text.push('\n');
            text.push_str(&truncate_end_with_marker(
                &message.display_text(),
                ROUTER_MAX_RECENT_MESSAGE_CHARS,
                "\n...[truncated]",
            ));
            text.push('\n');
        }
    }
    text
}

fn router_system_prompt(brainstorm_enabled: bool) -> String {
    let brainstorm_mode = if brainstorm_enabled {
        "- [BRAINSTORM]: large feature/specification work with unclear requirements.\n"
    } else {
        ""
    };
    let brainstorm_rule = if brainstorm_enabled {
        "- Select [BRAINSTORM] only when the user is asking to develop a specification before implementation.\n"
    } else {
        "- Select [CODE] for large unclear feature work; brainstorm mode is unavailable.\n"
    };
    format!(
        r"You are Mimir's mode router. Select exactly one active mode for the current request.

Return ONLY one line:
MODE: [MODE]

Known modes:
- [CHAT]: greetings, small talk, direct general answers, and quick questions that do not need project context.
- [ADVANCED_CHAT]: read-only project explanations, analysis, advice, option comparison, or codebase questions.
{brainstorm_mode}- [FAST_CODE]: trivial project edit that can finish in 1-3 steps.
- [CODE]: project implementation, fixes, tests, refactors, or ambiguous coding work.
- [RUN_VERIFY]: run app/tests/commands to collect evidence; no source edits.
- [SETUP]: build/install/configure environment or infrastructure.
- [NICHE]: specialized forensic/reverse-engineering/recovery/security work.

Rules:
- Select [CHAT] for greetings, small talk, quick general answers, or direct questions that do not need project context.
- Select [ADVANCED_CHAT] for read-only project questions, explanations, advice, option comparison, or codebase analysis.
- Select [RUN_VERIFY] only when the request is verification or command execution without requested source changes.
- Select [SETUP] for installation, configuration, infrastructure, or build-environment work.
{brainstorm_rule}- Select [FAST_CODE] only for an obviously trivial edit requiring no investigation.
- Select [NICHE] only for clearly specialized forensic, reverse-engineering, recovery, or security work.
- Select [CODE] for ordinary implementation and whenever coding scope is ambiguous."
    )
}

fn parse_router_response(text: &str, brainstorm_enabled: bool) -> ModeSelection {
    let mode =
        mode_from_response(text, brainstorm_enabled).unwrap_or(TurnMode::Build(BuildSubmode::Code));
    ModeSelection::single(mode)
}

fn mode_from_response(text: &str, brainstorm_enabled: bool) -> Option<TurnMode> {
    let mode_lines = text
        .lines()
        .filter(|line| line.to_ascii_uppercase().contains("MODE"))
        .collect::<Vec<_>>();
    if mode_lines.is_empty() {
        return None;
    }
    first_mode(&mode_lines.join("\n"), brainstorm_enabled)
}

fn first_mode(text: &str, brainstorm_enabled: bool) -> Option<TurnMode> {
    let upper = text.to_ascii_uppercase();
    [
        BuildSubmode::Chat,
        BuildSubmode::AdvancedChat,
        BuildSubmode::Brainstorm,
        BuildSubmode::FastCode,
        BuildSubmode::Code,
        BuildSubmode::RunVerify,
        BuildSubmode::Setup,
        BuildSubmode::Niche,
    ]
    .into_iter()
    .filter(|submode| brainstorm_enabled || *submode != BuildSubmode::Brainstorm)
    .filter_map(|submode| {
        let label = format!("[{}]", submode.mode_id());
        upper
            .find(&label)
            .map(|position| (position, TurnMode::Build(submode)))
    })
    .min_by_key(|(position, _)| *position)
    .map(|(_, mode)| mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_resolves_exactly_one_mode() {
        let cases = [
            ("MODE: [RUN_VERIFY]", true, "run_verify"),
            ("MODE: [CHAT]", true, "chat"),
            ("MODE: [ADVANCED_CHAT]", true, "advanced_chat"),
            ("MODE: [SETUP]", true, "setup"),
            ("MODE: [FAST_CODE]", true, "fast_code"),
            (
                "reason: [CHAT]\nMODE: [RUN_VERIFY] [CODE]",
                true,
                "run_verify",
            ),
            ("MODE: [BRAINSTORM] [CODE]", false, "code"),
            ("not a valid response", true, "code"),
        ];

        for (response, brainstorm_enabled, expected_label) in cases {
            let selection = parse_router_response(response, brainstorm_enabled);

            assert_eq!(selection.mode_labels(), vec![expected_label]);
            assert!(selection.single_mode().is_some());
        }
    }
}
