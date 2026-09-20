//! Runtime context is part of canonical history, not a mutable provider tail.
//!
//! Reconstruct from the actual request projection. No separate cache survives a
//! rewind, compaction, failed append, or session reopen.
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use mimir_types::{ContentBlock, Message, MessageContent, MimirError, Result, SystemMessage};
use serde::{Deserialize, Serialize};

use crate::contract::ContractBlock;

// The versioned envelope is both the model-visible protocol and the persisted
// representation. Only host/system messages can carry it; user text is not parsed.
const HEADER: &str = "Host runtime context update (v1). Apply in history order: each named section replaces its earlier value; null removes the section and expires its earlier guidance. Unmentioned sections remain active. Earlier values are historical, not current instructions. When reset is true, discard all earlier runtime sections and use this complete baseline.\n";

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Update {
    reset: bool,
    sections: BTreeMap<String, Option<String>>,
}

impl Update {
    fn message(&self) -> Message {
        Message::System(SystemMessage {
            content: MessageContent::Blocks(vec![ContentBlock::ModelContext {
                text: format!(
                    "{HEADER}{}",
                    serde_json::to_string(self).expect("runtime context is JSON text")
                ),
            }]),
        })
    }
}

fn update(message: &Message) -> Option<Update> {
    let Message::System(message) = message else {
        return None;
    };
    let MessageContent::Blocks(blocks) = &message.content else {
        return None;
    };
    let [ContentBlock::ModelContext { text }] = blocks.as_slice() else {
        return None;
    };
    serde_json::from_str(text.strip_prefix(HEADER)?).ok()
}

fn baseline(history: &[Message]) -> Option<BTreeMap<String, String>> {
    let mut baseline = None;
    for message in history {
        let Some(update) = update(message) else {
            continue;
        };
        if update.reset {
            baseline = Some(BTreeMap::new());
        }
        // A compaction may retain only a suffix of the updates. Without its
        // baseline, that suffix is not enough: emit a fresh complete reset.
        if let Some(baseline) = &mut baseline {
            for (name, content) in update.sections {
                match content {
                    Some(content) => {
                        baseline.insert(name, content);
                    }
                    None => {
                        baseline.remove(&name);
                    }
                }
            }
        }
    }
    baseline
}

pub(super) fn pending_update(history: &[Message], sections: Vec<ContractBlock>) -> Option<Message> {
    let baseline = baseline(history);
    let reset = baseline.is_none();
    let baseline = baseline.unwrap_or_default();
    let current: BTreeMap<_, _> = sections
        .into_iter()
        .map(|section| (section.name, section.content))
        .collect();
    let mut changed = BTreeMap::new();
    for (name, content) in &current {
        if baseline.get(name) != Some(content) {
            changed.insert(name.clone(), Some(content.clone()));
        }
    }
    for name in baseline.keys() {
        if !current.contains_key(name) {
            changed.insert(name.clone(), None);
        }
    }
    (reset || !changed.is_empty()).then(|| {
        Update {
            reset,
            sections: changed,
        }
        .message()
    })
}

/// Validate the retained chain after interception. Historical host updates are
/// immutable, but interception may replace or remove the newly proposed update.
/// Persist the effective value, never the pre-interception candidate.
pub(super) fn effective_update(
    previous: &[Message],
    pending: bool,
    effective: &[Message],
) -> Result<Option<Message>> {
    let history_len = previous.len().saturating_sub(usize::from(pending));
    let retained_positions = |messages: &[Message]| {
        messages
            .iter()
            .enumerate()
            .filter(|(_, message)| update(message).is_some())
            .map(|(index, message)| (index, message.clone()))
            .collect::<Vec<_>>()
    };
    let new_update = if pending {
        // Actual removal shortens the request by one. Replacement must remain
        // a valid host envelope at the canonical append boundary, not move
        // earlier or leave unpersisted text in the admitted request.
        if effective.len() == history_len {
            None
        } else if effective.len() == previous.len()
            && effective
                .last()
                .is_some_and(|message| update(message).is_some())
        {
            effective.last().cloned()
        } else {
            return Err(MimirError::Provider(
                "Interception moved or invalidated the pending runtime context update".into(),
            ));
        }
    } else {
        None
    };
    let effective_history_len = effective.len() - usize::from(new_update.is_some());
    if retained_positions(&previous[..history_len])
        != retained_positions(&effective[..effective_history_len])
    {
        return Err(MimirError::Provider(
            "Interception rewrote or reordered retained runtime context history".into(),
        ));
    }
    Ok(new_update)
}

#[cfg(test)]
pub(super) fn retained_messages(messages: &[Message]) -> Vec<Message> {
    messages
        .iter()
        .filter(|message| update(message).is_some())
        .cloned()
        .collect()
}

#[cfg(test)]
pub(super) fn text(request: &mimir_provider::CompletionRequest) -> String {
    baseline(&request.messages)
        .unwrap_or_default()
        .into_values()
        .collect::<Vec<_>>()
        .join("\n\n")
}
