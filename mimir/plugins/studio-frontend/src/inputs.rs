//! The bounded Studio DTO to native input boundary. No skill bodies are loaded.
use crate::protocol::{Error, MAX_PATH};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use mimir_plugin_sdk::raw::{input, session_control as api};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Cursor;

pub const MAX_IMAGES: usize = 4;
pub const MAX_IMAGE_BYTES: usize = 512 * 1024;
const MAX_MENTIONS: usize = 64;
const MAX_IMAGE_DIMENSION: u32 = 4096;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillMention {
    pub name: String,
    pub path: Option<String>,
    pub start: u64,
    pub end: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    pub mime_type: String,
    pub data: String,
    // Optional display metadata is not a filesystem source or native identity.
    pub name: Option<String>,
}

fn skill_error() -> Error {
    Error {
        code: "invalid_skill",
        message: "Skill mentions must retain canonical identity and nonoverlapping UTF-8 byte ranges matching the visible @name.".into(),
        overlap: None,
    }
}

fn image_error() -> Error {
    Error {
        code: "invalid_image",
        message: "Images must be valid base64 PNG, JPEG, GIF or WebP matching their MIME type, at most 4096 pixels per dimension.".into(),
        overlap: None,
    }
}

fn image_limit() -> Error {
    Error {
        code: "image_limit",
        message: "Attach at most four images totaling at most 512 KiB of decoded image data. The entire request must also fit the 1 MiB frame limit.".into(),
        overlap: None,
    }
}

/// Safe discovery projection. Keep native canonical names, including qualifiers.
pub fn skills(descriptions: Vec<api::SkillDescription>) -> Value {
    json!({"skills": descriptions.into_iter().map(|skill| json!({
        "name":skill.name,"qualified_name":skill.name,"description":skill.description,
        "path":skill.path,"bundled":skill.bundled,
    })).collect::<Vec<_>>()})
}

pub fn native_input(
    text: String,
    mentions: Vec<SkillMention>,
    images: Vec<Image>,
) -> Result<input::Input, Error> {
    if mentions.len() > MAX_MENTIONS {
        return Err(skill_error());
    }
    let mut ranges = Vec::with_capacity(mentions.len());
    let mut skills = Vec::with_capacity(mentions.len());
    for mention in mentions {
        if mention.name.is_empty()
            || mention.name.len() > 1024
            || mention.name.contains(char::is_whitespace)
            || mention.name.contains('\0')
            || mention
                .path
                .as_ref()
                .is_some_and(|path| path.is_empty() || path.len() > MAX_PATH || path.contains('\0'))
        {
            return Err(skill_error());
        }
        let start = usize::try_from(mention.start).map_err(|_| skill_error())?;
        let end = usize::try_from(mention.end).map_err(|_| skill_error())?;
        let visible = text.get(start..end).ok_or_else(skill_error)?;
        if start >= end || visible != format!("@{}", mention.name) {
            return Err(skill_error());
        }
        ranges.push(start..end);
        skills.push(input::SkillSelection {
            name: mention.name,
            path: mention.path,
            visible_text: visible.to_string(),
            text_range: Some(input::TextRange {
                start: mention.start,
                end: mention.end,
            }),
        });
    }
    ranges.sort_unstable_by_key(|range| range.start);
    if ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err(skill_error());
    }
    if images.len() > MAX_IMAGES {
        return Err(image_limit());
    }
    let mut bytes_left = MAX_IMAGE_BYTES;
    let mut native_images = Vec::with_capacity(images.len());
    for image in images {
        if image
            .name
            .as_ref()
            .is_some_and(|name| name.len() > 1024 || name.contains('\0'))
        {
            return Err(image_error());
        }
        let format = match image.mime_type.as_str() {
            "image/png" => image::ImageFormat::Png,
            "image/jpeg" => image::ImageFormat::Jpeg,
            "image/gif" => image::ImageFormat::Gif,
            "image/webp" => image::ImageFormat::WebP,
            _ => return Err(image_error()),
        };
        if image.data.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
            return Err(image_limit());
        }
        let bytes = STANDARD.decode(&image.data).map_err(|_| image_error())?;
        if bytes.len() > bytes_left {
            return Err(image_limit());
        }
        bytes_left -= bytes.len();
        if image::guess_format(&bytes).ok() != Some(format) {
            return Err(image_error());
        }
        let mut reader = image::ImageReader::with_format(Cursor::new(&bytes), format);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
        limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
        limits.max_alloc = Some(64 * 1024 * 1024);
        reader.limits(limits);
        // Validate the payload, not just its extension or magic/header. Native
        // owns subsequent provider-specific preparation and vision capability.
        reader.decode().map_err(|_| image_error())?;
        native_images.push(input::Image {
            media_type: image.mime_type,
            data: bytes,
        });
    }
    Ok(input::Input {
        text,
        images: native_images,
        skills,
    })
}

#[cfg(test)]
mod tests;
