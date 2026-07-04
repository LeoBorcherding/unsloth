/// Returns the prompt used by the Markdown session summarizer.
#[must_use]
pub fn summary_system_prompt() -> &'static str {
    "You write durable Mimir memory as Markdown. Read the sanitized session delta and \
     extract only useful decisions, project patterns, user preferences, corrections, \
     and follow-ups. Return Markdown only with these exact headings: \
     ### Decisions, ### Project Patterns, ### Notes, ### Follow-ups. Use concise bullet \
     points. If a section has nothing durable, write '- None.'. Do not include secrets, \
     raw code, file contents, or one-off activity summaries."
}
