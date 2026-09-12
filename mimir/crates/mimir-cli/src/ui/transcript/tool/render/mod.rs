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

pub(super) use body::tool_output_lines;
pub(super) use file_change::file_change_lead_lines;
pub(super) use layout::{
    styled_tool_footer_line, styled_tool_lead_line, tool_clipped_lines, tool_footer_line,
    tool_header_lines_for_status, tool_lead_lines, tool_truncation_line,
};
pub(super) use search::search_result_output_lines;
pub(super) use shell::{
    ActivitySummary, shell_command_detail_lines, shell_command_title_lines, tool_activity_lines,
};
pub(super) use user_request::answered_user_request_lines;
