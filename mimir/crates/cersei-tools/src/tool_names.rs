//! Built-in tool name constants.

/// Built-in tool names used by Mimir toolsets and runtime policy.
pub const READ_FILE: &str = "read_file";
pub const CREATE: &str = "create";
pub const EDIT_FILE: &str = "edit_file";
pub const GLOB: &str = "search_paths_by_glob";
pub const GREP: &str = "search_contents_by_grep";
pub const CODE_SEARCH: &str = "search_code";
pub const LSP: &str = "lsp";
pub const SKILL: &str = "read_skill";
pub const NOTEBOOK_EDIT: &str = "edit_notebook";
pub const SHELL: &str = "shell";
pub const WEB_FETCH: &str = "fetch_url";
pub const WEB_SEARCH: &str = "web_search";

pub const VIEW_IMAGE: &str = "view_image";

pub const MEMORY_WRITE: &str = "memory_write";
pub const MEMORY_READ: &str = "memory_read";
pub const UPDATE_STATUS: &str = "update_status";
pub const SUBMIT: &str = "submit";
pub const INTERMEDIATE_ANSWER: &str = "intermediate_answer";
pub const CRON_CREATE: &str = "create_cron";
pub const CRON_LIST: &str = "list_crons";
pub const CRON_DELETE: &str = "delete_cron";
pub const SLEEP: &str = "sleep";
pub const REMOTE_TRIGGER: &str = "remote_trigger";
pub const ASK_USER: &str = "ask_user";
pub const SYNTHETIC_OUTPUT: &str = "synthetic_output";
pub const CONFIG: &str = "config";
