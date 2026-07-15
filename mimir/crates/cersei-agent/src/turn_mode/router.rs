//! Lightweight mode router for fresh Build requests.

use cersei_provider::{CompletionRequest, Provider, ProviderOptions};
use cersei_types::{
    BuildSubmode, Message, Result, SelectedMode, TurnMode, text::truncate_end_with_marker,
};
use std::{fmt::Write as _, sync::Arc};

use super::spec::{BUILD_MODE_SPECS, decision_ordered_specs, default_build_selection};
use crate::RunInput;

const ROUTER_MAX_TASK_CHARS: usize = 6_000;
const ROUTER_MAX_RECENT_MESSAGES: usize = 6;
const ROUTER_MAX_RECENT_MESSAGE_CHARS: usize = 1_000;
const ROUTER_MAX_TOKENS: u32 = 128;

/// Classifier provider and model used for mode routing.
pub struct ModeRouter {
    provider: Arc<dyn Provider>,
    model: String,
    options: ProviderOptions,
}

impl ModeRouter {
    /// Creates a mode router.
    #[must_use]
    pub fn new(
        provider: Arc<dyn Provider>,
        model: impl Into<String>,
        options: ProviderOptions,
    ) -> Self {
        Self {
            provider,
            model: model.into(),
            options,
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
        active_selection: Option<&SelectedMode>,
        brainstorm_enabled: bool,
    ) -> Result<TurnMode> {
        let response = crate::collect_completion(
            self.provider.as_ref(),
            CompletionRequest {
                model: self.model.clone(),
                messages: vec![Message::user(router_user_message(
                    input,
                    messages,
                    active_selection,
                ))],
                system: Some(router_system_prompt(brainstorm_enabled)),
                request_context: None,
                tools: Vec::new(),
                max_tokens: ROUTER_MAX_TOKENS,
                temperature: Some(0.0),
                stop_sequences: Vec::new(),
                options: self.options.clone(),
            },
        )
        .await?;
        Ok(parse_router_response(
            &response.message.display_text(),
            brainstorm_enabled,
        ))
    }
}

fn router_user_message(
    input: &RunInput,
    messages: &[Message],
    active_selection: Option<&SelectedMode>,
) -> String {
    let mut text = String::new();
    text.push_str("## CURRENT USER REQUEST\n");
    text.push_str(&truncate_end_with_marker(
        input.visible_text(),
        ROUTER_MAX_TASK_CHARS,
        "\n...[truncated]",
    ));
    text.push_str("\n\n## ACTIVE TASK CONTEXT\nRequest kind: ");
    text.push_str(prompt_intent_label(input.prompt_intent()));
    text.push_str("\nCurrent mode: ");
    if let Some(mode) = active_selection.map(|selection| selection.mode()) {
        text.push('[');
        text.push_str(mode.mode_id());
        text.push(']');
    } else {
        text.push_str("none");
    }

    let recent = messages
        .iter()
        .rev()
        .filter_map(|message| {
            let role = match message {
                Message::User(_) => "user",
                Message::Assistant(_) => "assistant",
                Message::System(_) | Message::ToolResult(_) => return None,
            };
            let content = message.display_text();
            (!content.trim().is_empty()).then_some((role, content))
        })
        .take(ROUTER_MAX_RECENT_MESSAGES)
        .collect::<Vec<_>>();
    if !recent.is_empty() {
        text.push_str("\n\n## RECENT TASK TRANSCRIPT\n");
        for (role, content) in recent.into_iter().rev() {
            text.push_str("\n### ");
            text.push_str(role);
            text.push('\n');
            text.push_str(&truncate_end_with_marker(
                &content,
                ROUTER_MAX_RECENT_MESSAGE_CHARS,
                "\n...[truncated]",
            ));
            text.push('\n');
        }
    }
    text
}

const fn prompt_intent_label(intent: cersei_types::PromptIntent) -> &'static str {
    match intent {
        cersei_types::PromptIntent::Fresh => "fresh",
        cersei_types::PromptIntent::Ask => "ask",
        cersei_types::PromptIntent::Continue => "continue",
        cersei_types::PromptIntent::RealtimeFollowUp => "realtime_follow_up",
    }
}

fn router_system_prompt(brainstorm_enabled: bool) -> String {
    let mut known_modes = String::new();
    for spec in decision_ordered_specs()
        .into_iter()
        .filter(|spec| brainstorm_enabled || spec.mode != BuildSubmode::Brainstorm)
    {
        write!(
            known_modes,
            "\n- [{}] - {}: {}.",
            spec.mode.mode_id(),
            spec.title,
            spec.router_trigger
        )
        .expect("writing to a String cannot fail");
    }
    let brainstorm_fallback = if brainstorm_enabled {
        ""
    } else {
        "\n- Brainstorm mode is unavailable; select [CODE] for large unclear feature work."
    };
    format!(
        "You are Mimir's mode router. Select exactly one active mode for the current request.\n\n\
         Return ONLY one line:\nMODE: [MODE]\n\n\
         Known modes:{known_modes}\n\n\
         Rules:\n\
         - The current mode is continuity context, not a lock. Preserve it when the request corrects, refines, or follows up on the active task; switch only when the user clearly changes the kind of work.\n\
         - Select the narrowest mode whose trigger matches the request.\n\
         - Select [FAST_CODE] only when no investigation is required.\n\
         - Select [NICHE] only as a last resort for clearly specialized work.\n\
         - Select [CODE] for ordinary implementation and whenever coding scope is ambiguous.{brainstorm_fallback}"
    )
}

fn parse_router_response(text: &str, brainstorm_enabled: bool) -> TurnMode {
    mode_from_response(text, brainstorm_enabled).unwrap_or_else(|| {
        default_build_selection()
            .single_mode()
            .expect("the default Build candidate set contains one mode")
    })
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
    BUILD_MODE_SPECS
        .iter()
        .filter(|spec| brainstorm_enabled || spec.mode != BuildSubmode::Brainstorm)
        .filter_map(|spec| {
            let label = format!("[{}]", spec.mode.mode_id());
            upper
                .find(&label)
                .map(|position| (position, TurnMode::Build(spec.mode)))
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

            assert_eq!(selection.as_str(), expected_label);
        }
    }

    #[test]
    fn router_known_modes_are_rendered_from_catalog() {
        let enabled = router_system_prompt(true);
        let disabled = router_system_prompt(false);

        for spec in BUILD_MODE_SPECS {
            let marker = format!(
                "[{}] - {}: {}",
                spec.mode.mode_id(),
                spec.title,
                spec.router_trigger
            );
            assert!(enabled.contains(&marker));
            assert_eq!(
                enabled
                    .matches(&format!("[{}] -", spec.mode.mode_id()))
                    .count(),
                1
            );
        }
        assert!(!disabled.contains("[BRAINSTORM] -"));
        assert!(disabled.contains("Brainstorm mode is unavailable"));
    }

    #[test]
    fn router_context_preserves_active_mode_without_tool_noise() {
        let input = RunInput::new("also run the focused tests").realtime_follow_up();
        let active = SelectedMode::new(
            TurnMode::Build(BuildSubmode::Code),
            cersei_types::ModeSelectionOrigin::Persisted,
        );
        let messages = vec![
            Message::user("implement the parser change"),
            Message::assistant("I found the parser and started editing."),
            Message::tool_result("tool-1", "read_file", "large tool output", false),
            Message::system("internal lifecycle state"),
        ];

        let context = router_user_message(&input, &messages, Some(&active));

        assert!(context.contains("Request kind: realtime_follow_up"));
        assert!(context.contains("Current mode: [CODE]"));
        assert!(context.contains("implement the parser change"));
        assert!(context.contains("I found the parser and started editing."));
        assert!(!context.contains("large tool output"));
        assert!(!context.contains("internal lifecycle state"));
    }
}
