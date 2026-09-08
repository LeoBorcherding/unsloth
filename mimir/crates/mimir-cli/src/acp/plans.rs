use std::fmt::Write as _;

use agent_client_protocol::schema::v1::{
    ContentBlock, EmbeddedResource, EmbeddedResourceResource, Plan, PlanEntry, PlanEntryPriority,
    PlanEntryStatus, TextResourceContents, ToolCallContent,
};
use mimir_tools::status_update::StatusItemStatus;
use mimir_types::PlanProposal;

use crate::observability::redact_text;

const MAX_ENTRY: usize = 256;
const MAX_ENTRIES: usize = 256;
const MAX_ANALYSIS: usize = 2 * 1024;
const MAX_OUTLINE: usize = 4 * 1024;
const MAX_DOCUMENT: usize = 64 * 1024;
const TRUNCATION_NOTICE: &str = "…[truncated]";

pub(crate) fn status_snapshot(input: &serde_json::Value) -> Option<Plan> {
    let snapshot = mimir_tools::status_update::validated_snapshot(input.clone()).ok()?;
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
            let blockers = if item.blocked_by.is_empty() {
                String::new()
            } else {
                let indexes = item
                    .blocked_by
                    .iter()
                    .map(|index| format!("#{index}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                bounded(&format!(" (blocked by {indexes})"), MAX_ENTRY / 2)
            };
            // Keep dependency information even when the authored work item is long.
            let content = format!(
                "{}{}",
                compact(&content, MAX_ENTRY - blockers.len()),
                blockers
            );
            PlanEntry::new(content, PlanEntryPriority::Medium, status)
        })
        .collect();
    Some(Plan::new(entries))
}

/// Material findings belong in public text, not extra completed checklist rows.
/// The attachment reducer deduplicates this independently of the plan snapshot.
pub(crate) fn status_analysis(input: &serde_json::Value) -> Option<String> {
    let snapshot = mimir_tools::status_update::validated_snapshot(input.clone()).ok()?;
    let notice = [snapshot.analysis.as_deref(), snapshot.next_step.as_deref()]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    (!notice.is_empty()).then(|| bounded(&redact_text(&notice), MAX_ANALYSIS))
}

pub(crate) fn proposal_snapshot(proposal: &PlanProposal) -> Plan {
    Plan::new(
        proposal
            .delivery_steps
            .iter()
            .take(MAX_ENTRIES)
            .map(|stage| {
                PlanEntry::new(
                    compact(&stage.title, MAX_ENTRY),
                    PlanEntryPriority::Medium,
                    PlanEntryStatus::Pending,
                )
            })
            .collect(),
    )
}

/// Content for the actual submit invocation, never a synthetic tool or a second
/// assistant acknowledgment. The URI identifies that invocation's saved document.
pub(crate) fn proposal_content(
    proposal: &PlanProposal,
    document_uri: &str,
) -> Vec<ToolCallContent> {
    let mut outline = format!("Plan: {}\n", compact(&proposal.name, MAX_ENTRY));
    for tab in &proposal.tabs {
        let _ = writeln!(outline, "- {}", compact(&tab.title, MAX_ENTRY));
        if outline.len() > MAX_OUTLINE {
            break;
        }
    }
    let _ = write!(
        outline,
        "\n{} delivery steps. Proposal document attached below.",
        proposal.delivery_steps.len()
    );

    let mut document = format!("# {}\n", compact(&proposal.name, MAX_ENTRY));
    for tab in &proposal.tabs {
        let _ = write!(
            document,
            "\n## {}\n\n{}\n",
            compact(&tab.title, MAX_ENTRY),
            super::tools::public_text(&tab.body)
        );
        if document.len() > MAX_DOCUMENT {
            break;
        }
    }
    if document.len() <= MAX_DOCUMENT {
        document.push_str("\n## Delivery plan\n");
        for (index, stage) in proposal.delivery_steps.iter().enumerate() {
            let _ = write!(
                document,
                "\n### {}. {}\n\n{}\n",
                index + 1,
                compact(&stage.title, MAX_ENTRY),
                super::tools::public_text(&stage.body)
            );
            if document.len() > MAX_DOCUMENT {
                break;
            }
        }
    }
    if document.len() > MAX_DOCUMENT {
        let recovery = "\nThe attached preview is truncated; consult the saved proposal artifact for the complete document.";
        outline = bounded(&outline, MAX_OUTLINE - recovery.len());
        outline.push_str(recovery);
    }
    vec![
        ToolCallContent::from(bounded(&outline, MAX_OUTLINE)),
        ToolCallContent::from(ContentBlock::Resource(EmbeddedResource::new(
            EmbeddedResourceResource::TextResourceContents(
                TextResourceContents::new(
                    bounded(&document, MAX_DOCUMENT),
                    bounded(&redact_text(document_uri), MAX_OUTLINE),
                )
                .mime_type("text/markdown"),
            ),
        ))),
    ]
}

fn compact(value: &str, max: usize) -> String {
    bounded(
        &redact_text(value)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "),
        max,
    )
}

fn bounded(value: &str, max: usize) -> String {
    if value.len() <= max {
        return value.to_string();
    }
    let prefix = mimir_types::text::prefix_bytes_on_char_boundary(
        value,
        max.saturating_sub(TRUNCATION_NOTICE.len()),
    );
    format!("{prefix}{TRUNCATION_NOTICE}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::{PlanDeliveryStage, PlanTab};

    fn proposal() -> PlanProposal {
        PlanProposal {
            name: "semantic-ux".into(),
            tabs: vec![PlanTab {
                title: "Design".into(),
                body: "Detailed proposal prose.".into(),
            }],
            delivery_steps: vec![PlanDeliveryStage {
                title: "Implement projection".into(),
                body: "Implementation detail and verification.".into(),
            }],
        }
    }

    #[test]
    fn status_updates_are_complete_replacement_snapshots_with_rich_outcomes() {
        let plan = status_snapshot(&serde_json::json!({"items": [
            {"step":"inspect","active_form":"inspecting","status":"completed","blocked_by":[]},
            {"step":"implement","active_form":"implementing now","status":"in_progress","blocked_by":[]},
            {"step":"verify","active_form":"verifying","status":"failed","blocked_by":[]},
            {"step":"clean up","active_form":"cleaning","status":"cancelled","blocked_by":[]},
            {"step":"ship","active_form":"shipping","status":"pending","blocked_by":[2]}
        ]})).unwrap();
        assert_eq!(plan.entries.len(), 5);
        assert_eq!(plan.entries[0].status, PlanEntryStatus::Completed);
        assert_eq!(plan.entries[1].status, PlanEntryStatus::InProgress);
        assert_eq!(plan.entries[1].content, "implementing now");
        assert_eq!(plan.entries[2].status, PlanEntryStatus::Completed);
        assert_eq!(plan.entries[2].content, "Failed: verify");
        assert_eq!(plan.entries[3].status, PlanEntryStatus::Completed);
        assert_eq!(plan.entries[3].content, "Cancelled: clean up");
        assert_eq!(plan.entries[4].status, PlanEntryStatus::Pending);
        assert_eq!(plan.entries[4].content, "ship (blocked by #2)");
    }

    #[test]
    fn proposal_prose_is_not_a_completed_checklist() {
        let proposal = proposal();
        let plan = proposal_snapshot(&proposal);
        assert_eq!(plan.entries.len(), 1);
        assert_eq!(plan.entries[0].content, "Implement projection");
        assert_eq!(plan.entries[0].status, PlanEntryStatus::Pending);
        let content =
            serde_json::to_value(proposal_content(&proposal, "file:///repo/plan.md")).unwrap();
        assert_eq!(content.as_array().unwrap().len(), 2);
        assert!(!content[0].to_string().contains("Detailed proposal prose"));
        assert_eq!(
            content[1]["content"]["resource"]["uri"],
            "file:///repo/plan.md"
        );
        let document = content[1]["content"]["resource"]["text"].as_str().unwrap();
        assert!(document.contains("Detailed proposal prose."));
        assert!(document.contains("Implementation detail and verification."));
        assert_eq!(document.matches("Detailed proposal prose.").count(), 1);
    }

    #[test]
    fn bounded_entries_are_single_line_utf8_and_redacted() {
        let value = format!("{}\nnext line", "界".repeat(MAX_ENTRY));
        let bounded = compact(&value, MAX_ENTRY);
        assert!(bounded.ends_with(TRUNCATION_NOTICE));
        assert!(bounded.len() <= MAX_ENTRY);
        assert!(!bounded.contains('\n'));
        assert!(!compact("token=sk-private", MAX_ENTRY).contains("sk-private"));
    }

    #[test]
    fn proposal_document_is_bounded_and_redacted_with_visible_recovery() {
        let mut proposal = proposal();
        proposal.tabs[0].body = format!("password=secret-value\n{}", "界".repeat(MAX_DOCUMENT));
        let content =
            serde_json::to_value(proposal_content(&proposal, "file:///repo/plan.md")).unwrap();
        assert!(!content.to_string().contains("secret-value"));
        assert!(
            content[0]["content"]["text"]
                .as_str()
                .unwrap()
                .contains("saved proposal artifact")
        );
        let document = content[1]["content"]["resource"]["text"].as_str().unwrap();
        assert!(document.len() <= MAX_DOCUMENT);
        assert!(document.ends_with(TRUNCATION_NOTICE));
    }

    #[test]
    fn material_analysis_is_preserved_separately_and_invalid_snapshots_are_rejected() {
        let input = serde_json::json!({"analysis": "Blocked by unavailable dependency", "items": [
            {"step": "Build", "active_form": "Building", "status": "pending"}
        ]});
        assert_eq!(
            status_analysis(&input).as_deref(),
            Some("Blocked by unavailable dependency")
        );
        assert_eq!(status_snapshot(&input).unwrap().entries.len(), 1);
        assert!(status_analysis(&serde_json::json!({"analysis": "unvalidated"})).is_none());
    }
}
