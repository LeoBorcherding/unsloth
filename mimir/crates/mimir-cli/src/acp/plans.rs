use agent_client_protocol::schema::v1::{Plan, PlanEntry, PlanEntryPriority, PlanEntryStatus};
use cersei_tools::status_update::StatusItemStatus;
use cersei_types::PlanProposal;

const MAX_ENTRY: usize = 16 * 1024;
const MAX_ENTRIES: usize = 256;

pub(crate) fn status_snapshot(input: &serde_json::Value) -> Option<Plan> {
    let snapshot = cersei_tools::status_update::validated_snapshot(input.clone()).ok()?;
    let entries = snapshot
        .items
        .into_iter()
        .take(MAX_ENTRIES)
        .map(|item| {
            let (content, status) = match item.status {
                StatusItemStatus::Pending => (item.step, PlanEntryStatus::Pending),
                StatusItemStatus::InProgress => (item.active_form, PlanEntryStatus::InProgress),
                StatusItemStatus::Completed => (item.step, PlanEntryStatus::Completed),
                StatusItemStatus::Failed => {
                    (format!("Failed: {}", item.step), PlanEntryStatus::Completed)
                }
                StatusItemStatus::Cancelled => (
                    format!("Cancelled: {}", item.step),
                    PlanEntryStatus::Completed,
                ),
            };
            let content = if item.blocked_by.is_empty() {
                content
            } else {
                let blockers = item
                    .blocked_by
                    .iter()
                    .map(|index| format!("#{index}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{content} (blocked by {blockers})")
            };
            PlanEntry::new(bounded(&content), PlanEntryPriority::Medium, status)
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

pub(crate) fn proposal_acknowledgment(proposal: &PlanProposal) -> String {
    let count = proposal.delivery_steps.len();
    let unit = if count == 1 { "step" } else { "steps" };
    bounded(&format!(
        "Plan “{}” is ready ({count} {unit}).",
        proposal.name.trim()
    ))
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
    fn status_updates_are_complete_replacement_snapshots_with_rich_outcomes() {
        let plan = status_snapshot(&serde_json::json!({"items": [
            {"step":"inspect","active_form":"inspecting","status":"completed","blocked_by":[]},
            {"step":"implement","active_form":"implementing now","status":"in_progress","blocked_by":[]},
            {"step":"verify","active_form":"verifying","status":"failed","blocked_by":[]},
            {"step":"clean up","active_form":"cleaning","status":"cancelled","blocked_by":[]},
            {"step":"ship","active_form":"shipping","status":"pending","blocked_by":[2, 4]}
        ]}))
        .unwrap();
        assert_eq!(plan.entries.len(), 5);
        assert_eq!(plan.entries[0].status, PlanEntryStatus::Completed);
        assert_eq!(plan.entries[1].status, PlanEntryStatus::InProgress);
        assert_eq!(plan.entries[1].content, "implementing now");
        assert_eq!(plan.entries[2].status, PlanEntryStatus::Completed);
        assert_eq!(plan.entries[2].content, "Failed: verify");
        assert_eq!(plan.entries[3].status, PlanEntryStatus::Completed);
        assert_eq!(plan.entries[3].content, "Cancelled: clean up");
        assert_eq!(plan.entries[4].status, PlanEntryStatus::Pending);
        assert_eq!(plan.entries[4].content, "ship (blocked by #2, #4)");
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
