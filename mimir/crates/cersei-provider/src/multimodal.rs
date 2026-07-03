//! Multimodal request conversion helpers.

use cersei_types::{ContentBlock, ImageSource, Message, MessageContent};

const DEFAULT_IMAGE_MEDIA_TYPE: &str = "image/png";

pub(crate) fn image_block_data_url(block: &ContentBlock) -> Option<String> {
    let ContentBlock::Image { source } = block else {
        return None;
    };
    image_source_data_url(source)
}

pub(crate) fn image_source_data_url(source: &ImageSource) -> Option<String> {
    if let Some(url) = source.url.as_deref().filter(|url| !url.is_empty()) {
        return Some(url.to_string());
    }
    let data = source.data.as_deref().filter(|data| !data.is_empty())?;
    Some(format!(
        "data:{};base64,{data}",
        image_source_media_type(source)
    ))
}

pub(crate) fn image_source_media_type(source: &ImageSource) -> &str {
    source
        .media_type
        .as_deref()
        .unwrap_or(DEFAULT_IMAGE_MEDIA_TYPE)
}
pub(crate) fn responses_user_message_item(message: &Message) -> serde_json::Value {
    let image_urls = message_image_data_urls(message);
    if image_urls.is_empty() {
        return serde_json::json!({
            "role": "user",
            "content": [{
                "type": "input_text",
                "text": message.model_text(),
            }],
        });
    }

    let mut content = Vec::new();
    let text = message.model_text();
    if !text.is_empty() {
        content.push(serde_json::json!({ "type": "input_text", "text": text }));
    }
    content.extend(image_urls.into_iter().map(|url| {
        serde_json::json!({
            "type": "input_image",
            "image_url": url,
        })
    }));
    serde_json::json!({
        "role": "user",
        "content": content,
    })
}

fn message_image_data_urls(message: &Message) -> Vec<String> {
    match message.content() {
        Some(MessageContent::Blocks(blocks)) => {
            blocks.iter().filter_map(image_block_data_url).collect()
        }
        _ => Vec::new(),
    }
}
