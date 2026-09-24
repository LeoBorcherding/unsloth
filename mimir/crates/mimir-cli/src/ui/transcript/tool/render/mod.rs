mod activity;
mod agent;

mod body;
mod diff;
mod file_change;
mod layout;
mod read;
mod search;
mod shell;
mod user_request;

pub(in crate::ui::transcript) use agent::grouped_subagent_lines;

pub(super) use activity::{ActivitySummary, tool_activity_lines};
pub(super) use body::tool_output_lines;
pub(super) use file_change::file_change_lead_lines;
pub(super) use layout::{
    TOOL_HEADER_PREFIX, plain_output_lines, preview_output_rows, tool_clipped_lines,
    tool_footer_line, tool_header_lines_for_status, tool_lead_lines, tool_truncation_line,
};
pub(super) use search::search_result_output_lines;
pub(in crate::ui::transcript) use shell::shell_lines;
pub(super) use user_request::answered_user_request_lines;
