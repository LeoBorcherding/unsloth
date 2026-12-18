//! Built-in tool name constants.

/// Built-in tool names used by Mimir toolsets and runtime policy.
pub const READ_FILE: &str = "read_file";
pub const WRITE_FILE: &str = "write_file";
pub const EDIT_FILE: &str = "edit_file";
pub const GLOB: &str = "search_paths_by_glob";
pub const GREP: &str = "search_contents_by_grep";
pub const SKILL: &str = "read_skill";
pub const SHELL: &str = "shell";
pub const WEB_FETCH: &str = "fetch_url";
pub const WEB_SEARCH: &str = "web_search";

pub const VIEW_IMAGE: &str = "view_image";

pub const UPDATE_STATUS: &str = "update_status";

pub const AGENT: &str = "agent";
pub const GET_SUBAGENT_RESULT: &str = "get_subagent_result";
pub const SEND_SUBAGENT_MESSAGE: &str = "send_subagent_message";

pub const UPDATE_GOAL: &str = "update_goal";

pub const FINISH_GOAL: &str = "finish_goal";
pub const ASK_USER: &str = "ask_user";

/// Suggest the available tool when a model calls a common alias.
const FOREIGN_NAMES: &[(&str, &str)] = &[
    ("bash", SHELL),
    ("sh", SHELL),
    ("terminal", SHELL),
    ("exec_command", SHELL),
    ("execute_command", SHELL),
    ("run_command", SHELL),
    ("run_shell_command", SHELL),
    ("read", READ_FILE),
    ("view", READ_FILE),
    ("cat", READ_FILE),
    ("open_file", READ_FILE),
    ("read_many_files", READ_FILE),
    ("grep", GREP),
    ("rg", GREP),
    ("search", GREP),
    ("search_file_content", GREP),
    ("glob", GLOB),
    ("find", GLOB),
    ("ls", GLOB),
    ("list", GLOB),
    ("list_dir", GLOB),
    ("list_directory", GLOB),
    ("list_files", GLOB),
    ("edit", EDIT_FILE),
    ("replace", EDIT_FILE),
    ("str_replace", EDIT_FILE),
    ("str_replace_editor", EDIT_FILE),
    ("str_replace_based_edit_tool", EDIT_FILE),
    ("apply_patch", EDIT_FILE),
    ("multiedit", EDIT_FILE),
    ("write", WRITE_FILE),
    ("create_file", WRITE_FILE),
    ("todowrite", UPDATE_STATUS),
    ("todo_write", UPDATE_STATUS),
    ("update_plan", UPDATE_STATUS),
    ("webfetch", WEB_FETCH),
    ("web_fetch", WEB_FETCH),
    ("websearch", WEB_SEARCH),
];

/// The corrective result for a call to a tool that is not available: the
/// likely intended tool, when there is one, and the available names.
#[must_use]
pub fn unknown_tool_message(name: &str, available: &[String]) -> String {
    let mut available = available.to_vec();
    available.sort();
    let suggestion = suggested_tool(name, &available)
        .map(|tool| format!(" Did you mean \"{tool}\"?"))
        .unwrap_or_default();
    format!(
        "There is no tool named \"{name}\"; nothing ran.{suggestion} Available tools: {}.",
        available.join(", ")
    )
}

fn suggested_tool<'a>(name: &str, available: &'a [String]) -> Option<&'a str> {
    // `functions.read_file` and `default_api:read_file` name the tool after a namespace.
    let bare = name.rsplit(['.', ':', '/']).next().unwrap_or(name);
    let normalized = bare.trim().to_ascii_lowercase().replace('-', "_");
    let find = |target: &str| {
        available
            .iter()
            .find(|tool| tool.as_str() == target)
            .map(String::as_str)
    };
    find(&normalized).or_else(|| {
        FOREIGN_NAMES
            .iter()
            .find(|(foreign, _)| *foreign == normalized)
            .and_then(|(_, tool)| find(tool))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn available() -> Vec<String> {
        [SHELL, READ_FILE, EDIT_FILE, GREP, GLOB]
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    #[test]
    fn unknown_tools_suggest_the_mimir_equivalent() {
        for (name, expected) in [
            ("bash", Some(SHELL)),
            ("Bash", Some(SHELL)),
            ("functions.read_file", Some(READ_FILE)),
            ("default_api:shell", Some(SHELL)),
            ("str_replace_editor", Some(EDIT_FILE)),
            ("grep", Some(GREP)),
            ("list-dir", Some(GLOB)),
            ("write", None),
            ("agent", None),
        ] {
            assert_eq!(suggested_tool(name, &available()), expected, "{name}");
        }
    }

    #[test]
    fn unknown_tool_message_lists_the_available_tools() {
        assert_eq!(
            unknown_tool_message("bash", &available()),
            "There is no tool named \"bash\"; nothing ran. Did you mean \"shell\"? Available tools: edit_file, read_file, search_contents_by_grep, search_paths_by_glob, shell."
        );
        assert_eq!(
            unknown_tool_message("agent", &available()),
            "There is no tool named \"agent\"; nothing ran. Available tools: edit_file, read_file, search_contents_by_grep, search_paths_by_glob, shell."
        );
    }
}
