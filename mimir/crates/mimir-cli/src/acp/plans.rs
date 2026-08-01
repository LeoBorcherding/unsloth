use agent_client_protocol::schema::v1::{Plan, PlanEntry, PlanEntryPriority, PlanEntryStatus};
use cersei_types::PlanProposal;

const MAX_ENTRY: usize = 16 * 1024;
const MAX_ENTRIES: usize = 256;
const MAX_PROPOSAL_BYTES: usize = 256 * 1024;
const PROPOSAL_TRUNCATION_MARKER: &str = "\n…[proposal truncated]";

pub(crate) fn status_snapshot(input: &serde_json::Value) -> Option<Plan> {
    let items = input.get("items")?.as_array()?;
    let entries = items
        .iter()
        .take(MAX_ENTRIES)
        .filter_map(|item| {
            let content = item.get("step")?.as_str()?;
            let status = match item.get("status").and_then(serde_json::Value::as_str) {
                Some("in_progress") => PlanEntryStatus::InProgress,
                Some("completed") => PlanEntryStatus::Completed,
                Some("pending" | "failed" | "cancelled") | None => PlanEntryStatus::Pending,
                Some(_) => PlanEntryStatus::Pending,
            };
            Some(PlanEntry::new(
                bounded(content),
                PlanEntryPriority::Medium,
                status,
            ))
        })
        .collect();
    Some(Plan::new(entries))
}

pub(crate) fn proposal_snapshot(proposal: &PlanProposal) -> Plan {
    let entries = proposal
        .tabs
        .iter()
        .map(|tab| {
            PlanEntry::new(
                bounded(&format!("{} — {}", tab.title, tab.body)),
                PlanEntryPriority::High,
                PlanEntryStatus::Completed,
            )
        })
        .chain(proposal.delivery_steps.iter().map(|stage| {
            PlanEntry::new(
                bounded(&format!("{} — {}", stage.title, stage.body)),
                PlanEntryPriority::Medium,
                PlanEntryStatus::Pending,
            )
        }))
        .take(MAX_ENTRIES)
        .collect();
    Plan::new(entries)
}

pub(crate) fn proposal_message_chunks(proposal: &PlanProposal) -> Vec<String> {
    let text = render_proposal(proposal);
    let mut chunks = Vec::with_capacity(text.len().div_ceil(MAX_ENTRY));
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + MAX_ENTRY).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        chunks.push(text[start..end].to_string());
        start = end;
    }
    chunks
}

fn render_proposal(proposal: &PlanProposal) -> String {
    let mut text = String::with_capacity(MAX_PROPOSAL_BYTES.min(4096));
    for part in ["# ", proposal.name.trim(), "\n"] {
        if !push_proposal_part(&mut text, part) {
            return text;
        }
    }
    for tab in &proposal.tabs {
        for part in ["\n## ", tab.title.trim(), "\n", tab.body.trim(), "\n"] {
            if !push_proposal_part(&mut text, part) {
                return text;
            }
        }
    }
    if !proposal.delivery_steps.is_empty() {
        if !push_proposal_part(&mut text, "\n## Delivery\n") {
            return text;
        }
        for (index, stage) in proposal.delivery_steps.iter().enumerate() {
            let number = format!("\n{}. **", index + 1);
            for part in [
                number.as_str(),
                stage.title.trim(),
                "**\n",
                stage.body.trim(),
                "\n",
            ] {
                if !push_proposal_part(&mut text, part) {
                    return text;
                }
            }
        }
    }
    text
}

fn push_proposal_part(text: &mut String, part: &str) -> bool {
    let content_limit = MAX_PROPOSAL_BYTES - PROPOSAL_TRUNCATION_MARKER.len();
    let remaining = content_limit.saturating_sub(text.len());
    if part.len() <= remaining {
        text.push_str(part);
        return true;
    }
    text.push_str(cersei_types::text::prefix_bytes_on_char_boundary(
        part, remaining,
    ));
    text.push_str(PROPOSAL_TRUNCATION_MARKER);
    false
}

fn bounded(value: &str) -> String {
    const MARKER: &str = "\n…[truncated]";

    if value.len() <= MAX_ENTRY {
        return value.to_string();
    }
    let mut end = MAX_ENTRY - MARKER.len();
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{MARKER}", &value[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_updates_are_complete_replacement_snapshots() {
        let plan = status_snapshot(&serde_json::json!({"items": [
            {"step":"inspect","status":"completed"},
            {"step":"implement","status":"in_progress"},
            {"step":"verify","status":"failed"}
        ]}))
        .unwrap();
        assert_eq!(plan.entries.len(), 3);
        assert_eq!(plan.entries[0].status, PlanEntryStatus::Completed);
        assert_eq!(plan.entries[1].status, PlanEntryStatus::InProgress);
        assert_eq!(plan.entries[2].status, PlanEntryStatus::Pending);
    }

    #[test]
    fn bounded_entries_include_the_marker_within_the_byte_limit() {
        let value = "界".repeat(MAX_ENTRY);
        let bounded = bounded(&value);
        assert!(bounded.ends_with("\n…[truncated]"));
        assert!(bounded.len() <= MAX_ENTRY);
        assert!(bounded.is_char_boundary(bounded.len()));
    }
}
