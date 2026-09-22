//! Bounded, source-derived review excerpts; the full proposal remains authoritative.
use mimir_memory::PlanNoticeKind;
use mimir_types::{PlanDeliveryStage, PlanTab};
use pulldown_cmark::{Event, Parser, Tag, TagEnd};

use crate::plan::{PlanDocument, display_title};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanReadyPreview {
    pub notice_kind: PlanNoticeKind,
    pub name: String,
    pub overview: String,
    pub steps: Vec<PlanDeliveryStage>,
    pub total_steps: usize,
    pub notes: Vec<PlanTab>,
}

impl PlanReadyPreview {
    pub(crate) fn from_document(document: &PlanDocument, notice_kind: PlanNoticeKind) -> Self {
        let proposal = &document.proposal;
        let overview = proposal
            .tabs
            .iter()
            .find(|tab| {
                matches!(
                    display_title(&tab.title).to_lowercase().as_str(),
                    "overview" | "summary"
                )
            })
            .or_else(|| {
                proposal
                    .tabs
                    .iter()
                    .find(|tab| note_label(&tab.title).is_none())
            });
        let notes = ["Risks", "Breaking changes", "Verification"]
            .into_iter()
            .filter_map(|label| {
                let tab = proposal
                    .tabs
                    .iter()
                    .find(|tab| note_label(&tab.title) == Some(label))?;
                let body = excerpt(&tab.body);
                (!body.is_empty()).then(|| PlanTab {
                    title: label.into(),
                    body,
                })
            })
            .collect();
        Self {
            notice_kind,
            name: document.display_name(),
            overview: overview.map_or_else(String::new, |tab| excerpt(&tab.body)),
            steps: proposal
                .delivery_steps
                .iter()
                .take(5)
                .map(|stage| PlanDeliveryStage {
                    title: display_title(&stage.title),
                    body: excerpt(&stage.body),
                })
                .collect(),
            total_steps: proposal.delivery_steps.len(),
            notes,
        }
    }
}

fn note_label(title: &str) -> Option<&'static str> {
    match display_title(title).to_lowercase().as_str() {
        "risks" => Some("Risks"),
        "breaking changes" => Some("Breaking changes"),
        "testing" | "verification" | "test plan" => Some("Verification"),
        _ => None,
    }
}

/// Keep the first prose block, without Markdown chrome or executable examples.
fn excerpt(markdown: &str) -> String {
    let mut text = String::new();
    let mut skip = false;
    for event in Parser::new(markdown) {
        match event {
            Event::Start(Tag::Heading { .. } | Tag::CodeBlock(_)) => skip = true,
            Event::End(TagEnd::Heading(_) | TagEnd::CodeBlock) => skip = false,
            Event::Text(value) | Event::Code(value) if !skip => {
                text.extend(
                    value
                        .chars()
                        .take(321_usize.saturating_sub(text.chars().count())),
                );
            }
            Event::SoftBreak | Event::HardBreak if !skip => text.push(' '),
            Event::End(TagEnd::Paragraph | TagEnd::Item) if !text.trim().is_empty() => break,
            _ => {}
        }
        if text.chars().count() > 320 {
            text = text.chars().take(320).collect();
            text.push('…');
            break;
        }
    }
    display_title(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn review_uses_source_excerpts_and_only_explicit_optional_notes() {
        let temp = tempfile::tempdir().unwrap();
        let store = crate::plan::PlanStore::for_cwd(temp.path());
        let mut proposal = crate::plan::tests::proposal("Review");
        proposal.tabs = vec![
            PlanTab {
                title: "Requirements".into(),
                body: "Detailed requirements.".into(),
            },
            PlanTab {
                title: "Summary".into(),
                body: "Improve **review** clarity.\n\nMore detail.".into(),
            },
            PlanTab {
                title: "Breaking changes".into(),
                body: "Remove the old API.\n\nMigration instructions.".into(),
            },
            PlanTab {
                title: "Risks".into(),
                body: "Migration needs review.".into(),
            },
            PlanTab {
                title: "Testing".into(),
                body: "Run the lifecycle tests.".into(),
            },
        ];
        let document = store.save_submitted("review", &proposal).unwrap();
        let preview = PlanReadyPreview::from_document(&document, PlanNoticeKind::Submitted);
        assert_eq!(preview.overview, "Improve review clarity.");
        assert_eq!(
            preview
                .notes
                .iter()
                .map(|note| note.title.as_str())
                .collect::<Vec<_>>(),
            ["Risks", "Breaking changes", "Verification"]
        );
        assert_eq!(preview.notes[1].body, "Remove the old API.");
        assert_eq!(document.proposal, proposal);
        proposal.tabs.truncate(1);
        let document = store.save_submitted("review", &proposal).unwrap();
        let preview = PlanReadyPreview::from_document(&document, PlanNoticeKind::Submitted);
        assert_eq!(preview.overview, "Detailed requirements.");
        assert!(preview.notes.is_empty());
    }

    #[test]
    fn excerpts_keep_prose_and_inline_labels_without_full_details() {
        assert_eq!(
            excerpt(
                "# Outcome\n\nUse **one** [renderer](https://example.com) and `tests`.\n\nFull details."
            ),
            "Use one renderer and tests."
        );
        assert_eq!(
            excerpt("```sh\nrm example\n```\n\nReview safely."),
            "Review safely."
        );
        assert_eq!(
            excerpt("- First outcome.\n- Another outcome."),
            "First outcome."
        );
        assert_eq!(excerpt("```sh\necho only-code\n```"), "");
        assert_eq!(excerpt(&"界".repeat(400)).chars().count(), 321);
    }
}
