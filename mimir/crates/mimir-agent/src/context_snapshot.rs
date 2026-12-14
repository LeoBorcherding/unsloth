//! Read-only, caller-bounded context selection for independent inference.
//!
//! Selection runs on the already projected (and therefore compacted) active
//! branch. It neither assembles the main agent contract nor changes its history.

use std::{collections::HashSet, io, ops::Range};

use mimir_types::{ContentBlock, Message, MessageContent};

/// Hard admission limits, not defaults imposed on plugin authors.
pub const MAX_CONTEXT_MESSAGES: u32 = 4096;
pub const MAX_CONTEXT_BYTES: u32 = 4 * 1024 * 1024;

/// Select the newest complete messages subject to both explicit limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSelection {
    pub max_messages: u32,
    /// Sum of individually JSON-encoded message sizes, not tokens or WIT bytes.
    pub max_bytes: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SelectedContext {
    pub messages: Vec<Message>,
    /// Complete messages excluded by the requested count or byte budget.
    pub omitted_messages: u64,
    /// Orphaned results and unfinished or malformed tool exchanges.
    pub incomplete_messages: u64,
    pub bytes: u64,
}

/// Select a bounded suffix without cloning the entire conversation.
///
/// A tool-calling assistant and its results are indivisible. If the next older
/// group does not fit, selection stops rather than skipping it to fill the
/// budget with less recent content. Incomplete exchanges are never returned.
/// Either zero limit requests no messages. Only selected messages are cloned.
///
/// # Errors
/// Returns an error for limits above the host maximum or unencodable messages.
pub fn select_context_messages(
    messages: &[Message],
    selection: ContextSelection,
) -> Result<SelectedContext, String> {
    if selection.max_messages > MAX_CONTEXT_MESSAGES || selection.max_bytes > MAX_CONTEXT_BYTES {
        return Err(format!(
            "context selection exceeds host limits ({MAX_CONTEXT_MESSAGES} messages, {MAX_CONTEXT_BYTES} bytes)"
        ));
    }
    let (groups, incomplete_messages) = complete_groups(messages);
    let mut selected = Vec::new();
    let mut count = 0_usize;
    let mut bytes = 0_usize;
    for group in groups.into_iter().rev() {
        if group.len() > selection.max_messages as usize - count {
            break;
        }
        let remaining = selection.max_bytes as usize - bytes;
        let mut group_bytes = 0;
        let mut fits = true;
        for message in &messages[group.clone()] {
            let Some(size) = encoded_size(message, remaining - group_bytes)? else {
                fits = false;
                break;
            };
            group_bytes += size;
        }
        if !fits {
            break;
        }
        count += group.len();
        bytes += group_bytes;
        selected.push(group);
    }
    let omitted_messages = messages.len() - incomplete_messages - count;
    Ok(SelectedContext {
        messages: selected
            .into_iter()
            .rev()
            .flat_map(|group| messages[group].iter().cloned())
            .collect(),
        omitted_messages: omitted_messages as u64,
        incomplete_messages: incomplete_messages as u64,
        bytes: bytes as u64,
    })
}

fn complete_groups(messages: &[Message]) -> (Vec<Range<usize>>, usize) {
    let mut groups = Vec::new();
    let mut incomplete = 0;
    let mut cursor = 0;
    while cursor < messages.len() {
        let start = cursor;
        cursor += 1;
        if matches!(messages[start], Message::ToolResult(_)) {
            incomplete += 1;
            continue;
        }
        let mut pending = HashSet::new();
        let mut valid = true;
        if let Message::Assistant(assistant) = &messages[start]
            && let MessageContent::Blocks(blocks) = &assistant.content
        {
            for block in blocks {
                if let ContentBlock::ToolCall { id, .. } = block {
                    valid &= pending.insert(id.as_str());
                }
            }
        }
        if pending.is_empty() {
            groups.push(start..cursor);
            continue;
        }
        while let Some(Message::ToolResult(result)) = messages.get(cursor) {
            cursor += 1;
            valid &= pending.remove(result.tool_call_id.as_str());
        }
        if valid && pending.is_empty() {
            groups.push(start..cursor);
        } else {
            incomplete += cursor - start;
        }
    }
    (groups, incomplete)
}

/// Stop encoding as soon as the remaining budget is exceeded. A large image or
/// tool result must not require allocating another unbounded serialized copy.
fn encoded_size(message: &Message, limit: usize) -> Result<Option<usize>, String> {
    struct Counter {
        bytes: usize,
        limit: usize,
        exceeded: bool,
    }
    impl io::Write for Counter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if buffer.len() > self.limit - self.bytes {
                self.exceeded = true;
                return Err(io::Error::other("context byte budget exceeded"));
            }
            self.bytes += buffer.len();
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter {
        bytes: 0,
        limit,
        exceeded: false,
    };
    match serde_json::to_writer(&mut counter, message) {
        Ok(()) => Ok(Some(counter.bytes)),
        Err(_) if counter.exceeded => Ok(None),
        Err(error) => Err(format!("cannot encode context message: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_types::{MessageMetadata, ProviderMetadata, ToolResultContent, ToolResultMessage};
    use serde_json::json;

    fn selection(max_messages: u32) -> ContextSelection {
        ContextSelection {
            max_messages,
            max_bytes: MAX_CONTEXT_BYTES,
        }
    }

    fn calls(ids: &[&str]) -> Message {
        Message::assistant_with_metadata(
            MessageContent::Blocks(
                ids.iter()
                    .map(|id| ContentBlock::ToolCall {
                        raw_arguments: None,
                        id: (*id).into(),
                        name: "read_file".into(),
                        arguments: json!({"path": "README.md"}),
                        invocation: None,
                        provider_data: json!({"opaque": 42}),
                        provider_metadata: ProviderMetadata::default(),
                    })
                    .collect(),
            ),
            MessageMetadata::default(),
        )
    }

    fn result(id: &str) -> Message {
        Message::ToolResult(ToolResultMessage {
            tool_call_id: id.into(),
            tool_name: "read_file".into(),
            invocation_id: None,
            presentation: None,
            display_content: Vec::new(),
            content: ToolResultContent::Text("result".into()),
            is_error: false,
            details: json!({"source": "fixture"}),
            outcome: None,
        })
    }

    #[test]
    fn author_selects_last_five_without_mutating_history() {
        let messages: Vec<_> = (0..20)
            .map(|i| Message::user(format!("message {i}")))
            .collect();
        let before = messages.clone();
        let selected = select_context_messages(&messages, selection(5)).unwrap();
        assert_eq!(selected.messages, messages[15..]);
        assert_eq!(selected.omitted_messages, 15);
        assert_eq!(selected.incomplete_messages, 0);
        assert_eq!(messages, before);
    }

    #[test]
    fn zero_limits_select_no_context_and_large_limits_are_rejected() {
        let messages = [Message::user("one")];
        for limits in [
            selection(0),
            ContextSelection {
                max_messages: 5,
                max_bytes: 0,
            },
        ] {
            let selected = select_context_messages(&messages, limits).unwrap();
            assert!(selected.messages.is_empty());
            assert_eq!(selected.omitted_messages, 1);
            assert_eq!(selected.bytes, 0);
        }
        for limits in [
            selection(MAX_CONTEXT_MESSAGES + 1),
            ContextSelection {
                max_messages: 5,
                max_bytes: MAX_CONTEXT_BYTES + 1,
            },
        ] {
            assert!(select_context_messages(&messages, limits).is_err());
        }
    }

    #[test]
    fn byte_budget_counts_encoded_utf8_and_escaping_exactly() {
        let messages = [Message::user("older"), Message::user("é界\n\"newest\"")];
        let size = u32::try_from(serde_json::to_vec(&messages[1]).unwrap().len()).unwrap();
        let selected = select_context_messages(
            &messages,
            ContextSelection {
                max_messages: 5,
                max_bytes: size,
            },
        )
        .unwrap();
        assert_eq!(selected.messages, messages[1..]);
        assert_eq!(selected.bytes, u64::from(size));
        let too_small = select_context_messages(
            &messages,
            ContextSelection {
                max_messages: 5,
                max_bytes: size - 1,
            },
        )
        .unwrap();
        assert!(
            too_small.messages.is_empty(),
            "do not replace newest with smaller older content"
        );
    }

    #[test]
    fn tool_exchange_never_exceeds_count_or_loses_a_result() {
        let messages = [
            Message::user("before"),
            calls(&["a", "b"]),
            result("b"),
            result("a"),
            Message::user("after"),
        ];
        let bounded = select_context_messages(&messages, selection(3)).unwrap();
        assert_eq!(bounded.messages, messages[4..]);
        assert_eq!(bounded.omitted_messages, 4);
        let complete = select_context_messages(&messages, selection(4)).unwrap();
        assert_eq!(complete.messages, messages[1..]);
        assert_eq!(complete.omitted_messages, 1);
    }

    #[test]
    fn incomplete_tool_exchange_and_orphans_are_not_model_context() {
        let messages = [
            result("orphan"),
            Message::user("safe"),
            calls(&["a", "b"]),
            result("a"),
        ];
        let selected = select_context_messages(&messages, selection(20)).unwrap();
        assert_eq!(selected.messages, [messages[1].clone()]);
        assert_eq!(selected.incomplete_messages, 3);
        assert_eq!(selected.omitted_messages, 0);
    }

    #[test]
    fn duplicate_and_wrong_tool_ids_do_not_produce_valid_exchanges() {
        for exchange in [
            vec![calls(&["a", "a"]), result("a")],
            vec![calls(&["a"]), result("a"), result("a")],
            vec![calls(&["a"]), result("wrong")],
        ] {
            let mut messages = exchange.clone();
            messages.push(Message::user("safe later message"));
            let selected = select_context_messages(&messages, selection(20)).unwrap();
            assert_eq!(selected.messages, messages[exchange.len()..]);
            assert_eq!(selected.incomplete_messages, exchange.len() as u64);
        }
    }

    #[test]
    fn byte_limit_cannot_cut_a_complete_tool_group() {
        let messages = [calls(&["a"]), result("a")];
        let size: usize = messages
            .iter()
            .map(|m| serde_json::to_vec(m).unwrap().len())
            .sum();
        let selected = select_context_messages(
            &messages,
            ContextSelection {
                max_messages: 10,
                max_bytes: u32::try_from(size - 1).unwrap(),
            },
        )
        .unwrap();
        assert!(selected.messages.is_empty());
        assert_eq!(selected.omitted_messages, 2);
        assert_eq!(selected.incomplete_messages, 0);
    }

    #[test]
    fn large_latest_message_is_bounded_without_returning_older_history() {
        let messages = [
            Message::user("small"),
            Message::user("x".repeat(1024 * 1024)),
        ];
        let selected = select_context_messages(
            &messages,
            ContextSelection {
                max_messages: 5,
                max_bytes: 128,
            },
        )
        .unwrap();
        assert!(selected.messages.is_empty());
        assert_eq!(selected.omitted_messages, 2);
        assert_eq!(selected.bytes, 0);
    }
}
