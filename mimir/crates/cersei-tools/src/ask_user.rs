//! `ask_user` prompts the user during agent execution.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolDisplayLabels,
    ToolPresentation, ToolPreviewPolicy, ToolResult, ToolUseScope,
};

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskUserInput {
    pub questions: Vec<AskUserQuestion>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskUserQuestion {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub allow_multiple: bool,
    #[serde(default)]
    pub options: Vec<AskUserOption>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AskUserOption {
    pub label: String,
    pub description: String,
}

pub struct AskUserQuestionTool;

#[async_trait]
impl Tool for AskUserQuestionTool {
    fn name(&self) -> &str {
        crate::tool_names::ASK_USER
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::UserRequest
    }

    fn presentation(&self) -> ToolPresentation {
        ToolPresentation::new(ToolDisplayKind::UserRequest)
            .with_labels(
                ToolDisplayLabels::new()
                    .running("Awaiting user response")
                    .success("Asked user")
                    .error("User request failed")
                    .empty("Asked user"),
            )
            .with_preview(ToolPreviewPolicy::Compact)
    }

    fn description(&self) -> &'static str {
        "Ask up to three structured clarification questions. Prefer predefined choices, put the recommended choice first, and do not add redundant Other options."
    }
    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::None
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "description": "One to three questions. Use options when the answer space is bounded.",
                    "minItems": 1,
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "id": { "type": "string", "description": "Stable snake_case identifier for this question." },
                            "prompt": { "type": "string", "description": "Single-sentence question." },
                            "allow_multiple": { "type": "boolean", "description": "Whether more than one option may be selected.", "default": false },
                            "options": {
                                "type": "array",
                                "description": "Two to four meaningful options when useful. Put the recommended option first. Do not include Other/Something else.",
                                "minItems": 2,
                                "maxItems": 4,
                                "items": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "properties": {
                                        "label": { "type": "string" },
                                        "description": { "type": "string", "description": "Impact/trade-off. Architecture options may include a compact Mermaid diagram." }
                                    },
                                    "required": ["label", "description"]
                                }
                            }
                        },
                        "required": ["id", "prompt"]
                    }
                }
            },
            "required": ["questions"],
            "additionalProperties": false
        })
    }

    fn contract(&self) -> ToolContract {
        ToolContract {
            name: self.name().to_string(),
            summary: "Ask structured clarification questions and wait for the user's reply.".to_string(),
            usage: "Use ask_user only when the answer cannot be discovered from the request or project. Ask at most three questions. Prefer predefined choices over open-ended questions; options are for bounded choices, max four per question, with the recommended option first and no '(recommended)' suffix. Set allow_multiple only when the user may reasonably pick more than one option. Architecture-choice options must include Mermaid diagrams.".to_string(),
            schema: self.input_schema(),
            permission_level: self.permission_level(),
            mode_scope: ToolUseScope::AllModes,
            examples: vec![
                r#"{"questions":[{"id":"target_file","prompt":"Which file should I edit?","options":[{"label":"Current file","description":"Use the file already under discussion."},{"label":"Nearest match","description":"Use the closest codebase match."}]}]}"#.to_string(),
            ],
            recovery: "If validation fails, remove Other-style choices, keep option counts to two to four, use snake_case ids, and add Mermaid diagrams for architecture choices.".to_string(),
        }
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        let input: AskUserInput = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {e}")),
        };

        if let Err(error) = validate_input(&input) {
            return ToolResult::error(error);
        }

        let response_rx = match ctx
            .tool_runtime
            .begin_ask_user(&ctx.session_id, input.questions.clone())
        {
            Ok(response_rx) => response_rx,
            Err(error) => return ToolResult::error(error).with_presentation(self.presentation()),
        };
        let _guard = AskUserRequestGuard {
            runtime: ctx.tool_runtime.clone(),
            session_id: ctx.session_id.clone(),
        };

        match response_rx.await {
            Ok(response) => ToolResult::success(format!("User replied:\n{response}"))
                .with_metadata(serde_json::json!({
                    "questions": input.questions,
                    "response": response,
                }))
                .with_presentation(self.presentation()),
            Err(_) => ToolResult::error("ask_user was cancelled before the user replied")
                .with_metadata(serde_json::json!({ "questions": input.questions }))
                .with_presentation(self.presentation()),
        }
    }
}

struct AskUserRequestGuard {
    runtime: crate::ToolRuntimeState,
    session_id: String,
}

impl Drop for AskUserRequestGuard {
    fn drop(&mut self) {
        self.runtime.clear_ask_user(&self.session_id);
    }
}

fn validate_input(input: &AskUserInput) -> std::result::Result<(), String> {
    if input.questions.is_empty() || input.questions.len() > 3 {
        return Err("ask_user requires between one and three questions".to_string());
    }
    for question in &input.questions {
        if question.id.trim().is_empty() || question.prompt.trim().is_empty() {
            return Err("ask_user questions require non-empty id and prompt".to_string());
        }
        if !is_snake_case_identifier(&question.id) {
            return Err("ask_user question id must be snake_case".to_string());
        }
        if question.options.len() == 1 || question.options.len() > 4 {
            return Err(
                "ask_user options must be omitted or contain two to four choices".to_string(),
            );
        }
        if question
            .options
            .iter()
            .any(|option| option.label.trim().is_empty() || option.description.trim().is_empty())
        {
            return Err("ask_user options require non-empty label and description".to_string());
        }
        if question
            .options
            .iter()
            .any(|option| is_redundant_other_label(&option.label))
        {
            return Err(
                "ask_user options must not include Other/Something else choices".to_string(),
            );
        }
        if is_architecture_choice(question)
            && question
                .options
                .iter()
                .any(|option| !contains_mermaid_diagram(&option.description))
        {
            return Err(
                "ask_user architecture-choice options must include Mermaid diagrams".to_string(),
            );
        }
    }

    Ok(())
}

fn is_snake_case_identifier(value: &str) -> bool {
    let mut previous_underscore = false;
    let mut saw_char = false;
    for ch in value.chars() {
        match ch {
            'a'..='z' | '0'..='9' => {
                previous_underscore = false;
                saw_char = true;
            }
            '_' if saw_char && !previous_underscore => {
                previous_underscore = true;
            }
            _ => return false,
        }
    }
    saw_char && !previous_underscore
}

fn is_architecture_choice(question: &AskUserQuestion) -> bool {
    let id = question.id.to_ascii_lowercase();
    let prompt = question.prompt.to_ascii_lowercase();
    id.contains("architecture") || prompt.contains("architecture")
}

fn contains_mermaid_diagram(value: &str) -> bool {
    let normalized = value.to_ascii_lowercase();
    normalized.contains("```mermaid")
        || normalized.contains("graph td")
        || normalized.contains("graph lr")
        || normalized.contains("flowchart")
        || normalized.contains("sequencediagram")
}

fn is_redundant_other_label(label: &str) -> bool {
    let normalized = label.trim().to_ascii_lowercase();
    matches!(
        normalized.as_str(),
        "other" | "something else" | "i'll specify myself" | "ill specify myself" | "you tell"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ask_user_waits_for_runtime_response() {
        let tool = AskUserQuestionTool;
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let runtime = ctx.tool_runtime.clone();
        let session_id = ctx.session_id.clone();
        let task = tokio::spawn(async move {
            tool.execute(
                serde_json::json!({
                    "questions": [{
                        "id": "target_file",
                        "prompt": "Which file should I edit?",
                        "options": [
                            {"label": "Current file", "description": "Use the file already under discussion."},
                            {"label": "Nearest match", "description": "Use the closest codebase match."}
                        ]
                    }]
                }),
                &ctx,
            )
            .await
        });
        tokio::task::yield_now().await;
        assert!(runtime.answer_ask_user(&session_id, "Current file"));
        let result = task.await.expect("ask_user task should finish");

        assert!(!result.is_error);
        assert_eq!(result.content, "User replied:\nCurrent file");
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("response"))
                .and_then(Value::as_str),
            Some("Current file")
        );
        assert_eq!(
            result
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get("questions"))
                .and_then(Value::as_array)
                .and_then(|questions| questions.first())
                .and_then(|question| question.get("prompt"))
                .and_then(Value::as_str),
            Some("Which file should I edit?")
        );
        assert_eq!(
            result
                .presentation
                .as_ref()
                .map(|presentation| presentation.display_kind),
            Some(ToolDisplayKind::UserRequest)
        );
    }

    #[tokio::test]
    async fn ask_user_rejects_architecture_options_without_mermaid() {
        let tool = AskUserQuestionTool;
        let ctx = crate::test_support::tool_context(std::env::temp_dir());

        let result = tool
            .execute(
                serde_json::json!({
                    "questions": [{
                        "id": "architecture_choice",
                        "prompt": "Which architecture should we use?",
                        "options": [
                            {"label": "Single service", "description": "Keep one deployable."},
                            {"label": "Split service", "description": "Split write and read paths."}
                        ]
                    }]
                }),
                &ctx,
            )
            .await;

        assert!(result.is_error);
        assert!(result.content.contains("Mermaid diagrams"));
    }
}
