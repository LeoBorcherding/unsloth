//! Lightweight mode router for fresh Build requests.

use cersei_provider::{CompletionRequest, Provider};
use cersei_types::{
    BuildSubmode, CerseiError, Message, ModeSelection, Result, TurnMode,
    text::truncate_end_with_marker,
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

    /// Classifies one fresh Build request.
    ///
    /// # Errors
    /// Returns provider or response parsing errors. Callers may fall back.
    pub async fn classify(
        &self,
        input: &RunInput,
        messages: &[Message],
        brainstorm_enabled: bool,
    ) -> Result<ModeSelection> {
        let response = self
            .provider
            .complete_blocking(CompletionRequest {
                model: self.model.clone(),
                messages: vec![Message::user(router_user_message(input, messages))],
                system: Some(router_system_prompt(brainstorm_enabled)),
                tools: Vec::new(),
                max_tokens: ROUTER_MAX_TOKENS,
                temperature: Some(0.0),
                stop_sequences: Vec::new(),
                options: cersei_provider::ProviderOptions::default(),
            })
            .await?;
        parse_router_response(&response.message.display_text(), brainstorm_enabled)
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
        "- For large unclear features that need a spec before implementation, return MODES: [BRAINSTORM] [CODE].\n"
    } else {
        "- For large unclear features that need a spec before implementation, select [CODE]; brainstorm mode is not available in this session.\n"
    };
    format!(
        r"You are Mimir's mode router. Classify the current fresh Build request into the selected-mode set the main model may choose from once.

Return ONLY one line:
MODES: [MODE] [MODE] ...

Known modes:
- [CHAT]: greetings, small talk, direct general answers, and quick questions that do not need project context.
- [ADVANCED_CHAT]: read-only project explanations, analysis, advice, option comparison, or codebase questions.
{brainstorm_mode}- [FAST_CODE]: trivial project edit that can finish in 1-3 steps.
- [CODE]: project implementation, fixes, tests, refactors, or ambiguous coding work.
- [RUN_VERIFY]: run app/tests/commands to collect evidence; no source edits.
- [SETUP]: build/install/configure environment or infrastructure.
- [NICHE]: specialized forensic/reverse-engineering/recovery/security work.

Rules:
- For greetings, small talk, quick general answers, or direct questions that do not need project context, return MODES: [CHAT].
- For read-only project questions that need repository context, explanations, advice, option comparison, or codebase analysis, return MODES: [ADVANCED_CHAT].
- For ordinary coding tasks, return MODES: [FAST_CODE] [CODE] [RUN_VERIFY] [SETUP] [NICHE].
- For trivial edits that appear finishable in 1-3 steps, return the ordinary coding mode set.
- For verification-only prompts such as 'run tests' or 'verify it', return MODES: [RUN_VERIFY] [CODE].
- For setup/configuration/install/build-environment prompts, return MODES: [SETUP] [CODE].
{brainstorm_rule}- Use [NICHE] only for clearly specialized forensic/reverse-engineering/recovery/security tasks; include [CODE] when implementation may be needed.
- If no specific rule above matches, return the ordinary coding mode set."
    )
}

fn parse_router_response(text: &str, brainstorm_enabled: bool) -> Result<ModeSelection> {
    let modes = mode_set(text, brainstorm_enabled);
    if modes.is_empty() {
        return Ok(ModeSelection::code_task());
    }
    ModeSelection::try_new(modes).map_err(CerseiError::Config)
}

fn mode_set(text: &str, brainstorm_enabled: bool) -> Vec<TurnMode> {
    let mode_lines = text
        .lines()
        .filter(|line| line.to_ascii_uppercase().contains("MODES"))
        .collect::<Vec<_>>();
    if mode_lines.is_empty() {
        return Vec::new();
    }
    extract_modes(&mode_lines.join("\n"), brainstorm_enabled)
}

fn extract_modes(text: &str, brainstorm_enabled: bool) -> Vec<TurnMode> {
    let mut modes = Vec::new();
    for submode in [
        BuildSubmode::Chat,
        BuildSubmode::AdvancedChat,
        BuildSubmode::Brainstorm,
        BuildSubmode::FastCode,
        BuildSubmode::Code,
        BuildSubmode::RunVerify,
        BuildSubmode::Setup,
        BuildSubmode::Niche,
    ] {
        if submode == BuildSubmode::Brainstorm && !brainstorm_enabled {
            continue;
        }
        let label = format!("[{}]", submode.mode_id());
        if text.to_ascii_uppercase().contains(&label) && !modes.contains(&TurnMode::Build(submode))
        {
            modes.push(TurnMode::Build(submode));
        }
    }
    modes.sort_by_key(|mode| mode_order(*mode));
    modes
}

const fn mode_order(mode: TurnMode) -> u8 {
    match mode {
        TurnMode::Plan => 0,
        TurnMode::Build(BuildSubmode::Chat) => 1,
        TurnMode::Build(BuildSubmode::AdvancedChat) => 2,
        TurnMode::Build(BuildSubmode::Brainstorm) => 3,
        TurnMode::Build(BuildSubmode::FastCode) => 4,
        TurnMode::Build(BuildSubmode::Code) => 5,
        TurnMode::Build(BuildSubmode::RunVerify) => 6,
        TurnMode::Build(BuildSubmode::Setup) => 7,
        TurnMode::Build(BuildSubmode::Niche) => 8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_extracts_code_task_set() {
        let selection = parse_router_response(
            "MODES: [FAST_CODE] [CODE] [RUN_VERIFY] [SETUP] [NICHE]",
            true,
        )
        .expect("valid router response");

        assert_eq!(
            selection.mode_labels(),
            vec!["fast_code", "code", "run_verify", "setup", "niche"]
        );
    }

    #[test]
    fn parser_accepts_chat_route() {
        let selection = parse_router_response("MODES: [CHAT]", true).expect("valid chat route");

        assert_eq!(
            selection.single_mode(),
            Some(TurnMode::Build(BuildSubmode::Chat))
        );
        assert_eq!(selection.mode_labels(), vec!["chat"]);
    }

    #[test]
    fn parser_falls_back_for_empty_response() {
        let selection = parse_router_response("nope", true).expect("fallback should be valid");

        assert_eq!(selection, ModeSelection::code_task());
    }

    #[test]
    fn router_prompt_omits_brainstorm_label_when_disabled() {
        let enabled = router_system_prompt(true);
        let disabled = router_system_prompt(false);

        assert!(enabled.contains("[BRAINSTORM]"));
        assert!(!disabled.contains("[BRAINSTORM]"));
        assert!(disabled.contains("brainstorm mode is not available"));
        assert!(!enabled.contains("ask-mode"));
        assert!(!disabled.contains("ask-mode"));
    }

    #[test]
    fn parser_accepts_multimode_set() {
        let selection = parse_router_response("MODES: [ADVANCED_CHAT] [CODE]", true)
            .expect("valid router response");

        assert_eq!(selection.mode_labels(), vec!["advanced_chat", "code"]);
    }

    #[test]
    fn parser_sorts_setup_set_deterministically() {
        let selection =
            parse_router_response("MODES: [SETUP] [CODE]", true).expect("valid router response");

        assert_eq!(selection.mode_labels(), vec!["code", "setup"]);
    }

    #[test]
    fn parser_sorts_fast_code_set_deterministically() {
        let selection = parse_router_response("MODES: [FAST_CODE] [CODE]", true)
            .expect("valid router response");

        assert_eq!(selection.mode_labels(), vec!["fast_code", "code"]);
    }

    #[test]
    fn parser_sorts_chat_set_deterministically() {
        let selection = parse_router_response("MODES: [ADVANCED_CHAT] [CHAT]", true)
            .expect("valid router response");

        assert_eq!(selection.mode_labels(), vec!["chat", "advanced_chat"]);
    }

    #[test]
    fn parser_extracts_only_modes_line() {
        let selection = parse_router_response("reason: [CHAT]\nMODES: [RUN_VERIFY] [CODE]", true)
            .expect("valid router response");

        assert_eq!(selection.mode_labels(), vec!["code", "run_verify"]);
    }

    #[test]
    fn parser_ignores_brainstorm_when_disabled() {
        let selection = parse_router_response("MODES: [BRAINSTORM] [CODE]", false)
            .expect("valid fallback route");

        assert_eq!(
            selection.single_mode(),
            Some(TurnMode::Build(BuildSubmode::Code))
        );
        assert_eq!(selection.mode_labels(), vec!["code"]);
    }
}
