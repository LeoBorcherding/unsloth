use cersei_types::{AssistantMessage, ContentBlock, Message, MessageContent};

pub(crate) fn normalize_consecutive_assistant_messages(messages: &mut Vec<Message>) {
    let mut normalized = Vec::with_capacity(messages.len());
    for message in std::mem::take(messages) {
        push_message(&mut normalized, message);
    }
    *messages = normalized;
}

pub(crate) fn push_message(messages: &mut Vec<Message>, message: Message) {
    if let Some(Message::Assistant(existing)) = messages.last_mut()
        && let Message::Assistant(incoming) = message
    {
        merge_assistant_content(existing, incoming);
    } else {
        messages.push(message);
    }
}

fn merge_assistant_content(existing: &mut AssistantMessage, incoming: AssistantMessage) {
    let mut existing_blocks = non_empty_blocks(std::mem::replace(
        &mut existing.content,
        MessageContent::Blocks(Vec::new()),
    ));
    let incoming_blocks = non_empty_blocks(incoming.content);

    if !existing_blocks.is_empty() && visible_text_blocks(&existing_blocks, &incoming_blocks) {
        existing_blocks.push(ContentBlock::Text {
            text: "\n\n".to_string(),
        });
    }
    existing_blocks.extend(incoming_blocks);
    existing.content = MessageContent::Blocks(existing_blocks);

    if incoming.model.is_some() {
        existing.model = incoming.model;
    }
    if incoming.usage.is_some() {
        existing.usage = incoming.usage;
    }
    if incoming.stop_reason.is_some() {
        existing.stop_reason = incoming.stop_reason;
    }
    if !incoming.provider_data.is_null() {
        existing.provider_data = incoming.provider_data;
    }
}

fn non_empty_blocks(content: MessageContent) -> Vec<ContentBlock> {
    match content {
        MessageContent::Text(text) => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![ContentBlock::Text { text }]
            }
        }
        MessageContent::Blocks(blocks) => blocks
            .into_iter()
            .filter(|block| !matches!(block, ContentBlock::Text { text } if text.is_empty()))
            .collect(),
    }
}

fn visible_text_blocks(existing: &[ContentBlock], incoming: &[ContentBlock]) -> bool {
    has_visible_text(existing) && has_visible_text(incoming)
}

fn has_visible_text(blocks: &[ContentBlock]) -> bool {
    blocks
        .iter()
        .any(|block| matches!(block, ContentBlock::Text { text } if !text.is_empty()))
}

#[cfg(test)]
mod tests {
    use cersei_types::{Message, Role};

    use super::*;

    #[test]
    fn merges_consecutive_assistant_text_messages() {
        let mut messages = vec![Message::user("start"), Message::assistant("first")];

        push_message(&mut messages, Message::assistant("second"));

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].role(), Role::Assistant);
        assert_eq!(messages[1].display_text(), "first\n\nsecond");
    }

    #[test]
    fn drops_empty_consecutive_assistant_message() {
        let mut messages = vec![Message::user("start"), Message::assistant("first")];

        push_message(&mut messages, Message::assistant(""));

        assert_eq!(messages.len(), 2);
        assert_eq!(messages[1].display_text(), "first");
    }

    #[test]
    fn normalizes_loaded_history_without_crossing_user_boundaries() {
        let mut messages = vec![
            Message::user("start"),
            Message::assistant("first"),
            Message::assistant("second"),
            Message::user("next"),
            Message::assistant("third"),
        ];

        normalize_consecutive_assistant_messages(&mut messages);

        assert_eq!(messages.len(), 4);
        assert_eq!(messages[1].display_text(), "first\n\nsecond");
        assert_eq!(messages[2].role(), Role::User);
        assert_eq!(messages[3].display_text(), "third");
    }
}
