//! A `<proposed_plan>` block from an assistant answer. The transcript shows it
//! as its own card, rendered from what the model wrote.
use mimir_tools::status_update::{StatusItem, StatusItemStatus};
use mimir_types::proposed_plan::{self, PlanSegment};

use super::{TextPart, TurnPart};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanCard {
    pub markdown: String,
    /// False while the block is still streaming, or when it was cut off.
    pub complete: bool,
    /// Per-stage progress while this plan is implemented; empty otherwise.
    pub progress: Vec<Option<StatusItemStatus>>,
    /// A later answer proposed another plan, so this one is history.
    pub superseded: bool,
}

impl PlanCard {
    fn new(markdown: &str, complete: bool) -> Self {
        Self {
            markdown: markdown.to_string(),
            complete,
            progress: Vec::new(),
            superseded: false,
        }
    }

    /// Matches task-list items to this plan's stages by title. Returns whether
    /// the marks changed.
    pub(crate) fn track(&mut self, items: &[StatusItem]) -> bool {
        let Some(plan) = mimir_types::PlanProposal::from_markdown(&self.markdown) else {
            return false;
        };
        let progress = plan
            .delivery_steps
            .iter()
            .map(|stage| {
                items
                    .iter()
                    .find(|item| item.step.trim() == stage.title.trim())
                    .map(|item| item.status)
            })
            .collect::<Vec<_>>();
        let progress = if progress.iter().any(Option::is_some) {
            progress
        } else {
            Vec::new()
        };
        if progress == self.progress {
            return false;
        }
        self.progress = progress;
        true
    }
}

/// Splits assistant text at plan blocks: prose stays text, each block becomes
/// a card. A block cut off by the output limit continues in the next text part
/// (the continuation response), so the two are joined first.
pub(crate) fn split_plan_blocks(parts: Vec<TurnPart>) -> Vec<TurnPart> {
    let mut joined: Vec<TurnPart> = Vec::with_capacity(parts.len());
    for part in parts {
        // The continuation may open with its own reasoning; the text still
        // continues the block.
        if let TurnPart::Text(text) = &part
            && let Some(TurnPart::Text(open)) = joined
                .iter_mut()
                .rev()
                .find(|part| !matches!(part, TurnPart::Thinking(_)))
            && ends_inside_plan(open.content())
        {
            *open = TextPart::from(format!("{}{}", open.content(), text.content()));
            continue;
        }
        joined.push(part);
    }
    let mut split = Vec::with_capacity(joined.len());
    for part in joined {
        let TurnPart::Text(text) = &part else {
            split.push(part);
            continue;
        };
        let segments = proposed_plan::segments(text.content());
        if !segments
            .iter()
            .any(|segment| matches!(segment, PlanSegment::Plan { .. }))
        {
            split.push(part);
            continue;
        }
        for segment in segments {
            split.push(match segment {
                PlanSegment::Prose(prose) => {
                    TurnPart::Text(TextPart::from(prose.trim().to_string()))
                }
                PlanSegment::Plan { markdown, complete } => {
                    TurnPart::Plan(PlanCard::new(markdown, complete))
                }
            });
        }
    }
    split
}

/// Whether `text` ends inside an unterminated plan block.
pub(crate) fn ends_inside_plan(text: &str) -> bool {
    text.contains(proposed_plan::OPEN_TAG)
        && matches!(
            proposed_plan::segments(text).last(),
            Some(PlanSegment::Plan {
                complete: false,
                ..
            })
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(step: &str, status: StatusItemStatus) -> StatusItem {
        StatusItem {
            step: step.into(),
            active_form: step.into(),
            status,
            blocked_by: Vec::new(),
        }
    }

    #[test]
    fn a_block_cut_by_the_output_limit_joins_its_continuation() {
        let parts = split_plan_blocks(vec![
            TurnPart::Text(TextPart::from(
                "Plan below.\n<proposed_plan>\n# Ship\n## Delivery Plan\n### 1. Bu".to_string(),
            )),
            TurnPart::Text(TextPart::from(
                "ild\nDo it.\n</proposed_plan>\nDone.".to_string(),
            )),
        ]);
        assert_eq!(parts.len(), 3, "{parts:#?}");
        let TurnPart::Plan(card) = &parts[1] else {
            panic!("expected a card: {parts:#?}");
        };
        assert!(card.complete);
        assert!(card.markdown.contains("### 1. Build\nDo it."));
        assert!(matches!(&parts[2], TurnPart::Text(text) if text.content() == "Done."));
    }

    #[test]
    fn plan_blocks_split_out_of_assistant_text() {
        let parts = split_plan_blocks(vec![TurnPart::Text(TextPart::from(
            "Here is the plan.\n<proposed_plan>\n# Ship\n## Delivery Plan\n### 1. Build\nDo it.\n</proposed_plan>\n"
                .to_string(),
        ))]);
        assert!(matches!(&parts[..], [
            TurnPart::Text(lead),
            TurnPart::Plan(card),
        ] if lead.content() == "Here is the plan."
            && card.complete
            && card.markdown.starts_with("# Ship")));
        let plain = split_plan_blocks(vec![TurnPart::Text(TextPart::from(
            "No plan, just `<proposed_plan>` inline.".to_string(),
        ))]);
        assert!(matches!(&plain[..], [TurnPart::Text(_)]));
    }

    #[test]
    fn progress_follows_stage_titles_not_positions() {
        let mut card = PlanCard::new(
            "# Ship\n## Delivery Plan\n### 1. Build\nDo it.\n### 2. Verify\nTest it.",
            true,
        );
        assert!(card.track(&[
            item("Verify", StatusItemStatus::Pending),
            item("Build", StatusItemStatus::Completed),
        ]));
        assert_eq!(
            card.progress,
            [
                Some(StatusItemStatus::Completed),
                Some(StatusItemStatus::Pending)
            ]
        );
        assert!(!card.track(&[
            item("Build", StatusItemStatus::Completed),
            item("Verify", StatusItemStatus::Pending),
        ]));
        assert!(card.track(&[item("Unrelated", StatusItemStatus::InProgress)]));
        assert!(card.progress.is_empty());
    }
}
