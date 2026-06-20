use crate::{ToolContext, ToolResult, ToolRetryPolicy};
use serde_json::{Value, json};

use super::args;
use super::client::CodebaseMemoryClient;
use super::composite::{
    execute_check_code_impact, execute_find_code_context, execute_open_code_context,
};
use super::kind::CodebaseToolKind;

pub(super) async fn execute_codebase_tool(
    kind: CodebaseToolKind,
    input: Value,
    ctx: &ToolContext,
) -> ToolResult {
    let client = match CodebaseMemoryClient::for_context(ctx).await {
        Ok(client) => client,
        Err(error) => return ToolResult::error(error),
    };

    match kind {
        CodebaseToolKind::FindCodeContext => {
            return execute_find_code_context(&client, input).await;
        }
        CodebaseToolKind::ReadCodeContext => {
            return execute_open_code_context(&client, input).await;
        }
        CodebaseToolKind::CheckCodeImpact => {
            return execute_check_code_impact(&client, input).await;
        }
        CodebaseToolKind::FindCode
        | CodebaseToolKind::FindCallers
        | CodebaseToolKind::SearchText
        | CodebaseToolKind::OpenSymbol
        | CodebaseToolKind::TraceSymbol => {}
    }

    let mut args = match args::build_args(kind, &client, input) {
        Ok(args) => args,
        Err(error) => return codebase_contract_error(error),
    };

    let regex_auto_enabled = normalize_omitted_text_regex(kind, &mut args);
    let result = client.call(kind, args).await;
    if regex_auto_enabled {
        return mark_regex_auto_enabled(result);
    }
    result
}

fn codebase_contract_error(message: impl Into<String>) -> ToolResult {
    ToolResult::error(message).with_retry_policy(ToolRetryPolicy::ContractRejected)
}

fn normalize_omitted_text_regex(kind: CodebaseToolKind, args: &mut Value) -> bool {
    if kind != CodebaseToolKind::SearchText || args.get("regex").is_some() {
        return false;
    }
    let Some(pattern) = args.get("pattern").and_then(Value::as_str) else {
        return false;
    };
    if !args::text_pattern_has_regex_syntax(pattern) {
        return false;
    }
    args["regex"] = json!(true);
    true
}

fn mark_regex_auto_enabled(mut result: ToolResult) -> ToolResult {
    if let Some(metadata) = result.metadata.as_mut().and_then(Value::as_object_mut) {
        metadata.insert("regex_auto_enabled".to_string(), json!(true));
    }
    result.content = format!(
        "search_text detected regex syntax and used regex=true because regex was omitted.\nHint: set regex=false to search those characters literally.\n{}",
        result.content
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_search_auto_enables_regex_only_when_omitted() {
        let mut omitted = json!({"pattern": "queue|Queue"});
        assert!(normalize_omitted_text_regex(
            CodebaseToolKind::SearchText,
            &mut omitted
        ));
        assert_eq!(omitted["regex"], true);

        let mut explicit_literal = json!({"pattern": "queue|Queue", "regex": false});
        assert!(!normalize_omitted_text_regex(
            CodebaseToolKind::SearchText,
            &mut explicit_literal
        ));
        assert_eq!(explicit_literal["regex"], false);
    }

    #[test]
    fn text_search_auto_regex_ignores_literal_patterns() {
        let mut args = json!({"pattern": "Graph Mode setup failed"});

        assert!(!normalize_omitted_text_regex(
            CodebaseToolKind::SearchText,
            &mut args
        ));
        assert!(args.get("regex").is_none());
    }

    #[test]
    fn regex_auto_enabled_marks_result_metadata_and_content() {
        let result = mark_regex_auto_enabled(
            ToolResult::success("search_text results")
                .with_metadata(json!({"format": "codebase_text_search"})),
        );

        assert!(
            result
                .content
                .starts_with("search_text detected regex syntax")
        );
        let metadata = result.metadata.expect("metadata should be present");
        assert_eq!(metadata["regex_auto_enabled"], true);
    }
}
