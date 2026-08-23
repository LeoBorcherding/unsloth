//! Built-in tool name constants.

/// Built-in tool names used by Mimir toolsets and runtime policy.
pub const READ_FILE: &str = "read_file";
pub const CREATE: &str = "create";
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

pub const SET_GOAL_PLAN: &str = "set_goal_plan";
pub const UPDATE_GOAL: &str = "update_goal";

pub const FINISH_GOAL: &str = "finish_goal";
pub const SUBMIT: &str = "submit";
pub const INTERMEDIATE_ANSWER: &str = "intermediate_answer";
pub const ASK_USER: &str = "ask_user";
pub const REPORT_SUBAGENT_RESULT: &str = "report_subagent_result";
