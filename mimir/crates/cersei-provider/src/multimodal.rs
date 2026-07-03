//! Multimodal request conversion helpers.

use cersei_types::{ContentBlock, ImageSource};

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
