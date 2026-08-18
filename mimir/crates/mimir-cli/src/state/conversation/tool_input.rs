use cersei_tools::ask_user::AskUserQuestion;
use cersei_tools::status_update::StatusItem;
use cersei_types::text::{take_chars, truncate_end_with_marker};
use serde_json::Value;

use super::{McpInvocation, SubagentToolInput, ToolInput};

const TOOL_INPUT_PREVIEW_CHARS: usize = 80;
const MCP_ARGUMENT_PREVIEW_CHARS: usize = 200;

impl ToolInput {
    pub(crate) fn from_arguments(arguments: &Value) -> Self {
        let patch = string_argument(arguments, "patch");
        let ask_questions = ask_questions_argument(arguments);
        let question = string_argument(arguments, "question").or_else(|| {
            ask_questions
                .first()
                .map(|question| question.prompt.clone())
        });
        let file_paths = file_paths_argument(arguments);
        let tool_path_arg = string_argument(arguments, "file_path")
            .or_else(|| string_argument(arguments, "path"))
            .or_else(|| single_file_path(&file_paths));
        let search_path = string_argument(arguments, "path");
        let glob = string_argument(arguments, "glob");
        let pattern = string_argument(arguments, "pattern");
        let query = string_argument(arguments, "query");
        let command = string_argument(arguments, "command");
        let shell_action = string_argument(arguments, "action");

        let session_id = u32_argument(arguments, "session_id");
        let url = string_argument(arguments, "url");
        let plan_name = string_argument(arguments, "name");
        let plan_update =
            plan_name.is_none() && arguments.as_object().is_some_and(serde_json::Map::is_empty);
        let status_items = status_items_argument(arguments);
        let subagent = subagent_argument(arguments);
        let mcp_invocation = mcp_invocation_argument(arguments);
        let summary = patch
            .as_deref()
            .and_then(summarize_patch_input)
            .or_else(|| summarize_file_paths(&file_paths))
            .or_else(|| {
                [
                    "command",
                    "file_path",
                    "path",
                    "pattern",
                    "query",
                    "qualified_name",
                    "function_name",
                    "name_pattern",
                    "url",
                    "glob",
                    "name",
                    "description",
                    "agent",
                    "question",
                ]
                .iter()
                .find_map(|key| string_argument(arguments, key))
                .map(|value| take_chars(&value, TOOL_INPUT_PREVIEW_CHARS))
            })
            .unwrap_or_default();
        let patch_paths = patch.as_deref().map(patch_paths).unwrap_or_default();

        Self {
            summary,
            command,
            shell_action,

            session_id,
            question,
            ask_questions,
            path: tool_path_arg,
            file_paths,
            search_path,
            glob,
            pattern,
            query,
            url,
            patch,
            patch_paths,
            status_items,
            plan_name,
            plan_update,
            subagent,
            mcp_invocation,
            offset: usize_argument(arguments, "offset"),
            limit: usize_argument(arguments, "limit"),
        }
    }
}

fn mcp_invocation_argument(arguments: &Value) -> Option<McpInvocation> {
    if arguments.get("action").and_then(Value::as_str) != Some("call_tool") {
        return None;
    }
    Some(McpInvocation {
        server: string_argument(arguments, "server")?,
        tool: string_argument(arguments, "tool")?,
        arguments: mcp_arguments_preview(arguments.get("arguments")),
    })
}

fn mcp_arguments_preview(arguments: Option<&Value>) -> String {
    let rendered = match arguments {
        None | Some(Value::Null) => "{}".to_string(),
        Some(arguments) => arguments.to_string(),
    };
    truncate_end_with_marker(&rendered, MCP_ARGUMENT_PREVIEW_CHARS, "...")
}

fn subagent_argument(arguments: &Value) -> Option<SubagentToolInput> {
    let object = arguments.as_object()?;
    if object.contains_key("message") {
        return Some(SubagentToolInput::Message {
            agent_id: string_argument(arguments, "agent_id"),
        });
    }
    if object.contains_key("agent_id") || object.contains_key("wait") {
        return Some(SubagentToolInput::Result {
            agent_id: string_argument(arguments, "agent_id"),
            wait: arguments
                .get("wait")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        });
    }
    let operation = object.get("operation").and_then(Value::as_object);
    if operation.is_some()
        || object.contains_key("brief")
        || object.contains_key("description")
        || object.contains_key("run_in_background")
    {
        return Some(SubagentToolInput::Launch {
            agent: operation
                .and_then(|operation| operation.get("agent"))
                .and_then(Value::as_str)
                .map(ToString::to_string),
            description: string_argument(arguments, "description")
                .map(|description| take_chars(&description, TOOL_INPUT_PREVIEW_CHARS)),
            handle: operation
                .and_then(|operation| operation.get("handle"))
                .and_then(Value::as_str)
                .map(ToString::to_string),
            background: arguments
                .get("run_in_background")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        });
    }
    None
}

fn summarize_patch_input(patch: &str) -> Option<String> {
    patch_paths(patch)
        .into_iter()
        .next()
        .or_else(|| Some("unified diff".to_string()))
}

fn patch_paths(patch: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch.lines() {
        let Some(file_path) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
            .or_else(|| line.strip_prefix("*** Update File: "))
            .or_else(|| line.strip_prefix("*** Add File: "))
            .or_else(|| line.strip_prefix("*** Delete File: "))
            .map(clean_patch_path)
            .filter(|path| !path.is_empty() && *path != "/dev/null")
        else {
            continue;
        };
        if !paths.iter().any(|existing| existing == file_path) {
            paths.push(file_path.to_string());
        }
    }
    paths
}

fn clean_patch_path(path: &str) -> &str {
    let path = path.split('\t').next().unwrap_or(path);
    path.strip_prefix("b/")
        .or_else(|| path.strip_prefix("a/"))
        .unwrap_or(path)
}

fn file_paths_argument(arguments: &Value) -> Vec<String> {
    let mut paths = arguments
        .get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|file| file.get("path").and_then(Value::as_str))
        .filter(|path| !path.is_empty())
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    paths.extend(
        arguments
            .get("paths")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|path| !path.is_empty())
            .map(ToOwned::to_owned),
    );
    paths
}

fn single_file_path(paths: &[String]) -> Option<String> {
    match paths {
        [path] => Some(path.clone()),
        [] | [_, ..] => None,
    }
}

fn summarize_file_paths(paths: &[String]) -> Option<String> {
    match paths {
        [] => None,
        [path] => Some(path.clone()),
        paths => Some(format!("{} files", paths.len())),
    }
}

fn string_argument(arguments: &Value, key: &str) -> Option<String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn u32_argument(arguments: &Value, key: &str) -> Option<u32> {
    arguments
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn usize_argument(arguments: &Value, key: &str) -> Option<usize> {
    arguments
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn status_items_argument(arguments: &Value) -> Option<Vec<StatusItem>> {
    serde_json::from_value(arguments.get("items")?.clone()).ok()
}

fn ask_questions_argument(arguments: &Value) -> Vec<AskUserQuestion> {
    serde_json::from_value(arguments.get("questions").cloned().unwrap_or(Value::Null))
        .unwrap_or_default()
}
