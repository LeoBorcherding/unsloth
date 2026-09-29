//! Central image preparation for model requests.
//!
//! Prompt attachments and image-returning tools store image sources. This module
//! is the single place that reads, validates, resizes, encodes, and caches those
//! sources before provider request construction sees them.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use image::{DynamicImage, GenericImageView as _, ImageFormat, imageops::FilterType};
use mimir_types::{
    ContentBlock, IMAGE_SOURCE_TYPE_BASE64, IMAGE_SOURCE_TYPE_LOCAL_PATH,
    IMAGE_SOURCE_TYPE_SESSION_ARTIFACT, ImageDetail, ImageSource, Message, MessageContent,
    MimirError, Result, ToolResultContent,
};
use sha2::{Digest, Sha256};

use crate::Agent;

const DEFAULT_MEDIA_TYPE: &str = "image/png";
const PNG_MEDIA_TYPE: &str = "image/png";
const JPEG_MEDIA_TYPE: &str = "image/jpeg";
const WEBP_MEDIA_TYPE: &str = "image/webp";

// Keep the long edge useful for UI
// critique while bounding patch count for provider token/cost stability.
const MAX_IMAGE_DIMENSION: u32 = 2048;
const PATCH_SIZE: u32 = 32;
const MAX_IMAGE_PATCHES: u32 = 1536;
// Limit inline data to 4.5 MiB across all images replayed in one request.
const MAX_REQUEST_IMAGE_BASE64_BYTES: usize = 9 * 1024 * 1024 / 2;
const MAX_MODEL_IMAGE_BYTES: usize = MAX_REQUEST_IMAGE_BASE64_BYTES / 4 * 3;
// Exceeding the replay budget evicts the oldest images down to this mark, so
// the next eviction (and its prompt-cache break) is half a budget away.
const REPLAY_LOW_WATER_BASE64_BYTES: usize = MAX_REQUEST_IMAGE_BASE64_BYTES / 2;
const JPEG_QUALITY_STEPS: &[u8] = &[85, 75, 60, 45];
const OMITTED_IMAGE_CONTEXT: &str = "[Image omitted from request replay.]";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedImageMetadata {
    pub(crate) media_type: String,
    pub(crate) bytes: usize,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedImage {
    pub(crate) source: ImageSource,
    pub(crate) metadata: PreparedImageMetadata,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ImageCacheKey {
    sha256: String,
    detail: Option<ImageDetail>,
}

/// Returns whether the active provider/model accepts image input.
pub(crate) fn model_accepts_images(agent: &Agent) -> bool {
    let model = agent.model.model.as_deref().unwrap_or("claude-sonnet-4-6");
    agent.model_capabilities(model).vision
}

/// Fails early when an image-bearing prompt reaches a text-only model.
pub(crate) fn require_image_input(agent: &Agent) -> Result<()> {
    if model_accepts_images(agent) {
        Ok(())
    } else {
        Err(MimirError::Config(
            "the selected model does not support image inputs".to_string(),
        ))
    }
}

/// Converts a source image into a prepared model-visible content block.
pub(crate) fn prepare_image_block(agent: &Agent, source: &ImageSource) -> Result<ContentBlock> {
    prepare_image(agent, source).map(|image| ContentBlock::Image {
        source: image.source,
    })
}

/// Prepares every image in request history and replays a stable subset inline.
///
/// Omitting an image rewrites the request from that image onward, which
/// invalidates the provider's cached prefix there. The subset is therefore a
/// pure function of the ordered image history (see `replay_selection`), so
/// nothing about it needs to be persisted.
pub(crate) fn prepare_message_images(agent: &Agent, messages: &mut [Message]) -> Result<()> {
    let mut images = Vec::new();
    for message in messages.iter_mut() {
        for block in content_blocks_mut(message) {
            if let ContentBlock::Image { source } = &*block {
                let prepared = prepare_image(agent, source)?;
                images.push((block, prepared));
            }
        }
    }
    let selection = replay_selection(
        &images
            .iter()
            .map(|(_, prepared)| {
                (
                    ImageCacheKey {
                        sha256: prepared.metadata.sha256.clone(),
                        detail: prepared.source.detail,
                    },
                    prepared.source.data.as_deref().map_or(0, str::len),
                )
            })
            .collect::<Vec<_>>(),
    );
    for ((block, prepared), replayed) in images.into_iter().zip(selection) {
        *block = if replayed {
            ContentBlock::Image {
                source: prepared.source,
            }
        } else {
            ContentBlock::ModelContext {
                text: OMITTED_IMAGE_CONTEXT.to_string(),
            }
        };
    }
    Ok(())
}

fn content_blocks_mut(message: &mut Message) -> &mut [ContentBlock] {
    let content = match message {
        Message::User(message) => &mut message.content,
        Message::Assistant(message) => &mut message.content,
        Message::System(message) => &mut message.content,
        Message::ToolResult(message) => {
            return match &mut message.content {
                ToolResultContent::Blocks(blocks) => blocks,
                ToolResultContent::Text(_) => &mut [],
            };
        }
    };
    match content {
        MessageContent::Blocks(blocks) => blocks,
        MessageContent::Text(_) => &mut [],
    }
}

/// Chooses, oldest first, which images (key and base64 size) replay inline.
///
/// The choice only ever advances from the oldest end, and each prefix of the
/// history decides its own images: appending an image never changes an earlier
/// decision until the window exceeds the request budget. The oldest images are
/// then evicted down to the low-water mark, so evictions (each a cache break
/// from the oldest evicted image onward) stay rare, and an omitted image stays
/// omitted. A repeated image replays once, at its first occurrence still inside
/// the window; once that copy is evicted, the next copy replays.
fn replay_selection(images: &[(ImageCacheKey, usize)]) -> Vec<bool> {
    let mut start = 0;
    let mut window = HashMap::<&ImageCacheKey, usize>::new();
    let mut bytes = 0_usize;
    for (index, (key, size)) in images.iter().enumerate() {
        let copies = window.entry(key).or_default();
        if *copies == 0 {
            bytes += size;
        }
        *copies += 1;
        if bytes > MAX_REQUEST_IMAGE_BASE64_BYTES {
            while bytes > REPLAY_LOW_WATER_BASE64_BYTES && start < index {
                let (evicted, size) = &images[start];
                let copies = window
                    .get_mut(evicted)
                    .expect("every image in the window is counted");
                *copies -= 1;
                if *copies == 0 {
                    bytes -= size;
                }
                start += 1;
            }
        }
    }
    let mut replayed = HashSet::new();
    images
        .iter()
        .enumerate()
        .map(|(index, (key, _))| index >= start && replayed.insert(key))
        .collect()
}

/// Converts a source image into an optimized base64 image source.
pub(crate) fn prepare_image(agent: &Agent, source: &ImageSource) -> Result<PreparedImage> {
    let requested_detail = source.detail;
    let source_bytes = read_source_bytes(agent, source)?;
    let sha256 = sha256_hex(&source_bytes.bytes);
    let key = ImageCacheKey {
        sha256: sha256.clone(),
        detail: requested_detail,
    };
    if let Some(cached) = agent.runtime.image_cache.lock().get(&key).cloned() {
        return Ok(cached);
    }

    let prepared = prepare_image_bytes(
        &source_bytes.bytes,
        source_bytes.media_type.as_deref(),
        requested_detail,
        sha256,
    )?;
    agent
        .runtime
        .image_cache
        .lock()
        .insert(key, prepared.clone());
    Ok(prepared)
}

fn read_source_bytes(agent: &Agent, source: &ImageSource) -> Result<SourceBytes> {
    match source.source_type.as_str() {
        IMAGE_SOURCE_TYPE_BASE64 => source_bytes_from_base64(source),
        IMAGE_SOURCE_TYPE_LOCAL_PATH => read_image_file(&resolve_local_path(agent, source)?),
        IMAGE_SOURCE_TYPE_SESSION_ARTIFACT => read_session_artifact(agent, source),
        other => Err(MimirError::Config(format!(
            "unsupported image source type `{other}`"
        ))),
    }
}

#[derive(Debug)]
struct SourceBytes {
    bytes: Vec<u8>,
    media_type: Option<String>,
}

fn source_bytes_from_base64(source: &ImageSource) -> Result<SourceBytes> {
    let data = source
        .data
        .as_deref()
        .filter(|data| !data.trim().is_empty())
        .ok_or_else(|| MimirError::Config("base64 image source is missing data".to_string()))?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.as_bytes())
        .map_err(|error| MimirError::Config(format!("invalid base64 image data: {error}")))?;
    Ok(SourceBytes {
        bytes,
        media_type: source.media_type.clone(),
    })
}

fn resolve_local_path(agent: &Agent, source: &ImageSource) -> Result<PathBuf> {
    let path = source
        .local_source_path()
        .ok_or_else(|| MimirError::Config("local image source is missing a path".to_string()))?;
    let path = PathBuf::from(path);
    if path.is_absolute() {
        Ok(path)
    } else {
        Ok(agent.runtime.tools.working_dir.join(path))
    }
}
fn read_session_artifact(agent: &Agent, source: &ImageSource) -> Result<SourceBytes> {
    let path = source.local_source_path().ok_or_else(|| {
        MimirError::Config("session image artifact is missing a path".to_string())
    })?;
    let path = PathBuf::from(path);
    if path.is_absolute() {
        return Err(MimirError::Config(
            "session image artifact path must be relative".to_string(),
        ));
    }
    let filesystem = agent
        .runtime
        .tools
        .artifact_filesystem
        .as_ref()
        .ok_or_else(|| {
            MimirError::Config("session image artifacts are unavailable for this agent".to_string())
        })?;
    let bytes = filesystem.root.read(&path).map_err(|error| {
        MimirError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "failed to read session image artifact {}: {error}",
                path.display()
            ),
        ))
    })?;
    Ok(SourceBytes {
        media_type: media_type_from_path(&path).map(str::to_string),
        bytes,
    })
}

fn read_image_file(path: &Path) -> Result<SourceBytes> {
    let metadata = std::fs::metadata(path).map_err(|error| {
        MimirError::Io(std::io::Error::new(
            error.kind(),
            format!(
                "failed to read image metadata for {}: {error}",
                path.display()
            ),
        ))
    })?;
    if !metadata.is_file() {
        return Err(MimirError::Config(format!(
            "image path {} is not a regular file",
            path.display()
        )));
    }
    let bytes = std::fs::read(path).map_err(|error| {
        MimirError::Io(std::io::Error::new(
            error.kind(),
            format!("failed to read image {}: {error}", path.display()),
        ))
    })?;
    Ok(SourceBytes {
        media_type: media_type_from_path(path).map(str::to_string),
        bytes,
    })
}

fn prepare_image_bytes(
    bytes: &[u8],
    media_type_hint: Option<&str>,
    detail: Option<ImageDetail>,
    sha256: String,
) -> Result<PreparedImage> {
    let format = image::guess_format(bytes).map_err(|error| {
        MimirError::Config(format!(
            "image bytes are not a supported PNG, JPEG, WebP, or GIF: {error}"
        ))
    })?;
    let image = image::load_from_memory(bytes).map_err(|error| {
        MimirError::Config(format!("image bytes could not be decoded: {error}"))
    })?;
    let (width, height) = image.dimensions();
    let media_type = media_type_for_format(format)
        .or(media_type_hint)
        .unwrap_or(DEFAULT_MEDIA_TYPE);

    if preserves_original(format, width, height, bytes.len()) {
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        return Ok(PreparedImage {
            source: ImageSource::base64(media_type, data, detail),
            metadata: PreparedImageMetadata {
                media_type: media_type.to_string(),
                bytes: bytes.len(),
                width,
                height,
                sha256,
            },
        });
    }

    let resized = resize_for_budget(image);
    let (resized_width, resized_height) = resized.dimensions();
    let encoded = encode_for_model(&resized)?;
    Ok(PreparedImage {
        source: ImageSource::base64(encoded.media_type, encoded.data, detail),
        metadata: PreparedImageMetadata {
            media_type: encoded.media_type.to_string(),
            bytes: encoded.byte_len,
            width: resized_width,
            height: resized_height,
            sha256,
        },
    })
}

fn preserves_original(format: ImageFormat, width: u32, height: u32, bytes: usize) -> bool {
    matches!(
        format,
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP
    ) && bytes <= MAX_MODEL_IMAGE_BYTES
        && dimensions_within_budget(width, height)
}

fn dimensions_within_budget(width: u32, height: u32) -> bool {
    width <= MAX_IMAGE_DIMENSION
        && height <= MAX_IMAGE_DIMENSION
        && patch_count(width, height) <= MAX_IMAGE_PATCHES
}

fn resize_for_budget(image: DynamicImage) -> DynamicImage {
    let (width, height) = image.dimensions();
    if dimensions_within_budget(width, height) {
        return image;
    }

    let max_edge = width.max(height).max(1);
    let (target_width, target_height) = if max_edge > MAX_IMAGE_DIMENSION {
        (
            scaled_dimension(width, max_edge),
            scaled_dimension(height, max_edge),
        )
    } else {
        (width, height)
    };
    let (target_width, target_height) = fit_dimensions_to_patch_budget(target_width, target_height);
    image.resize_exact(target_width, target_height, FilterType::Lanczos3)
}

fn scaled_dimension(value: u32, max_edge: u32) -> u32 {
    let scaled = u64::from(value).saturating_mul(u64::from(MAX_IMAGE_DIMENSION))
        / u64::from(max_edge.max(1));
    u32::try_from(scaled)
        .unwrap_or(MAX_IMAGE_DIMENSION)
        .clamp(1, MAX_IMAGE_DIMENSION)
}

fn fit_dimensions_to_patch_budget(mut width: u32, mut height: u32) -> (u32, u32) {
    while patch_count(width, height) > MAX_IMAGE_PATCHES {
        if width >= height {
            width = width.saturating_sub(PATCH_SIZE).max(1);
        } else {
            height = height.saturating_sub(PATCH_SIZE).max(1);
        }
    }
    (width, height)
}

fn patch_count(width: u32, height: u32) -> u32 {
    let x = width.div_ceil(PATCH_SIZE);
    let y = height.div_ceil(PATCH_SIZE);
    x.saturating_mul(y)
}

#[derive(Debug)]
struct EncodedImage {
    media_type: &'static str,
    data: String,
    byte_len: usize,
}

fn encode_for_model(image: &DynamicImage) -> Result<EncodedImage> {
    let png = encode_png(image)?;
    if png.byte_len <= MAX_MODEL_IMAGE_BYTES {
        return Ok(png);
    }

    for quality in JPEG_QUALITY_STEPS {
        let jpeg = encode_jpeg(image, *quality)?;
        if jpeg.byte_len <= MAX_MODEL_IMAGE_BYTES {
            return Ok(jpeg);
        }
    }

    Err(MimirError::Config(
        "image remains too large after resizing".to_string(),
    ))
}

fn encode_png(image: &DynamicImage) -> Result<EncodedImage> {
    let mut bytes = Cursor::new(Vec::new());
    image
        .write_to(&mut bytes, ImageFormat::Png)
        .map_err(|error| MimirError::Config(format!("failed to encode PNG image: {error}")))?;
    let bytes = bytes.into_inner();
    Ok(EncodedImage {
        media_type: PNG_MEDIA_TYPE,
        data: base64::engine::general_purpose::STANDARD.encode(&bytes),
        byte_len: bytes.len(),
    })
}

fn encode_jpeg(image: &DynamicImage, quality: u8) -> Result<EncodedImage> {
    let rgb = image.to_rgb8();
    let mut bytes = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality);
    encoder
        .encode(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|error| MimirError::Config(format!("failed to encode JPEG image: {error}")))?;
    Ok(EncodedImage {
        media_type: JPEG_MEDIA_TYPE,
        data: base64::engine::general_purpose::STANDARD.encode(&bytes),
        byte_len: bytes.len(),
    })
}

fn media_type_for_format(format: ImageFormat) -> Option<&'static str> {
    match format {
        ImageFormat::Png => Some(PNG_MEDIA_TYPE),
        ImageFormat::Jpeg => Some(JPEG_MEDIA_TYPE),
        ImageFormat::WebP => Some(WEBP_MEDIA_TYPE),
        _ => None,
    }
}

fn media_type_from_path(path: &Path) -> Option<&'static str> {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("png") => Some(PNG_MEDIA_TYPE),
        Some("jpg" | "jpeg") => Some(JPEG_MEDIA_TYPE),
        Some("webp") => Some(WEBP_MEDIA_TYPE),
        _ => None,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};

    fn agent(root: &Path) -> Agent {
        Agent::builder()
            .provider(
                mimir_test_support::NoopProvider::unreachable(
                    "image processor tests never call the provider",
                )
                .with_context_window(128_000)
                .with_vision(true),
            )
            .working_dir(root)
            .tool_output_artifact_dir(root)
            .build()
            .expect("agent should build")
    }

    fn write_png(path: &Path, width: u32, height: u32) {
        let image = DynamicImage::ImageRgba8(ImageBuffer::from_pixel(
            width,
            height,
            Rgba([0, 120, 255, 255]),
        ));
        image
            .save_with_format(path, ImageFormat::Png)
            .expect("test image should be written");
    }

    #[test]
    fn small_png_is_preserved() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("small.png");
        write_png(&path, 8, 8);
        let bytes = std::fs::read(&path).expect("fixture should be readable");

        let prepared = prepare_image(
            &agent(temp.path()),
            &ImageSource::local_path(path.to_string_lossy().into_owned(), None),
        )
        .expect("image should prepare");

        assert_eq!(prepared.metadata.media_type, PNG_MEDIA_TYPE);
        assert_eq!(prepared.metadata.width, 8);
        assert_eq!(prepared.metadata.height, 8);
        assert_eq!(
            prepared.source.data.as_deref(),
            Some(
                base64::engine::general_purpose::STANDARD
                    .encode(bytes)
                    .as_str()
            )
        );
    }

    #[test]
    fn gif_prepares_its_first_frame_as_png() {
        use image::{Delay, Frame, codecs::gif::GifEncoder};

        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("recording.gif");
        let mut encoder = GifEncoder::new(std::fs::File::create(&path).expect("create gif"));
        encoder
            .encode_frames(
                [Rgba([255, 0, 0, 255]), Rgba([0, 0, 255, 255])].map(|pixel| {
                    Frame::from_parts(
                        ImageBuffer::from_pixel(4, 3, pixel),
                        0,
                        0,
                        Delay::from_numer_denom_ms(100, 1),
                    )
                }),
            )
            .expect("write gif");
        drop(encoder);

        let prepared = prepare_image(
            &agent(temp.path()),
            &ImageSource::local_path(path.to_string_lossy().into_owned(), None),
        )
        .expect("gif should prepare");

        assert_eq!(prepared.metadata.media_type, PNG_MEDIA_TYPE);
        let pixels = base64::engine::general_purpose::STANDARD
            .decode(prepared.source.data.expect("prepared image data"))
            .expect("prepared data should be base64");
        let first = image::load_from_memory(&pixels).expect("prepared png should decode");
        assert_eq!(first.dimensions(), (4, 3));
        let Rgba([red, _, blue, _]) = first.get_pixel(0, 0);
        assert!(
            red > 200 && blue < 50,
            "the model sees the first (red) frame"
        );
    }

    #[test]
    fn request_replay_deduplicates_and_honors_image_budget() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("duplicate.png");
        write_png(&path, 8, 8);
        let source = ImageSource::local_path(path.to_string_lossy().into_owned(), None);
        let runtime = agent(temp.path());
        let mut messages = vec![
            Message::user_blocks(vec![ContentBlock::Image {
                source: source.clone(),
            }]),
            Message::user_blocks(vec![ContentBlock::Image { source }]),
        ];

        prepare_message_images(&runtime, &mut messages).expect("images should prepare");

        let Message::User(old) = &messages[0] else {
            panic!("expected user message");
        };
        let Message::User(new) = &messages[1] else {
            panic!("expected user message");
        };
        let (MessageContent::Blocks(old), MessageContent::Blocks(new)) =
            (&old.content, &new.content)
        else {
            panic!("expected blocks");
        };
        // The first copy stays inline so appending a repeat never rewrites it.
        assert!(matches!(old[0], ContentBlock::Image { .. }));
        assert!(matches!(new[0], ContentBlock::ModelContext { .. }));
    }

    fn key(id: u8) -> ImageCacheKey {
        ImageCacheKey {
            sha256: id.to_string(),
            detail: None,
        }
    }

    /// Base64 bytes of a synthetic image: a fifth of the request budget.
    const FIFTH: usize = MAX_REQUEST_IMAGE_BASE64_BYTES / 5;

    #[test]
    fn replay_selection_only_evicts_the_oldest_images_rarely_and_permanently() {
        let images = (0..40).map(|id| (key(id), FIFTH)).collect::<Vec<_>>();
        let mut previous: Vec<bool> = Vec::new();
        let mut evictions = 0;
        for len in 1..=images.len() {
            let selection = replay_selection(&images[..len]);
            // Omitted images are exactly an oldest prefix, within budget.
            let first_replayed = selection.iter().position(|replayed| *replayed).unwrap();
            assert!(selection[first_replayed..].iter().all(|replayed| *replayed));
            assert!((len - first_replayed) * FIFTH <= MAX_REQUEST_IMAGE_BASE64_BYTES);
            if selection[..previous.len()] != previous[..] {
                evictions += 1;
                // Once omitted, an image stays omitted.
                assert!(
                    previous
                        .iter()
                        .zip(&selection)
                        .all(|(before, after)| *before || !*after)
                );
                // Eviction frees half the budget.
                assert!((len - first_replayed) * FIFTH <= REPLAY_LOW_WATER_BASE64_BYTES);
            }
            previous = selection;
        }
        // Newest-first packing would move the cut on each of the 35 requests
        // past the fifth image; evicting to the low-water mark leaves two
        // images, so the cut moves once per four appended images.
        assert_eq!(evictions, 9);
    }

    #[test]
    fn replay_selection_keeps_the_first_windowed_copy_of_a_repeated_image() {
        let small = MAX_REQUEST_IMAGE_BASE64_BYTES / 10;
        assert_eq!(
            replay_selection(&[(key(1), small), (key(2), small), (key(1), small)]),
            [true, true, false]
        );

        // Re-sending an image after its first copy was evicted replays it again.
        let history = [
            (key(1), FIFTH),
            (key(2), FIFTH * 2),
            (key(3), FIFTH * 2),
            (key(4), FIFTH),
            (key(1), FIFTH),
        ];
        assert_eq!(
            replay_selection(&history),
            [false, false, false, true, true]
        );
    }

    fn noisy_image_message(dir: &Path, index: u32) -> Message {
        let path = dir.join(format!("noise-{index}.png"));
        noisy_png(&path, 512, 512, index);
        Message::user_blocks(vec![ContentBlock::Image {
            source: ImageSource::local_path(path.to_string_lossy().into_owned(), None),
        }])
    }

    #[test]
    fn consecutive_requests_keep_an_identical_prefix_as_images_are_appended() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = agent(temp.path());
        let mut history = Vec::new();
        let mut previous: Vec<Message> = Vec::new();
        let mut rewritten_requests = Vec::new();
        for index in 1..=7 {
            history.push(noisy_image_message(temp.path(), index));
            history.push(Message::assistant(format!("Looked at image {index}.")));
            let mut request = history.clone();
            prepare_message_images(&runtime, &mut request).unwrap();
            assert!(replay_image_bytes(&request) <= MAX_REQUEST_IMAGE_BASE64_BYTES);
            assert!(replay_image_bytes(&request[request.len() - 2..]) > 0);
            if request[..previous.len()] != previous[..] {
                rewritten_requests.push(index);
            }
            previous = request;
        }
        // Each ~1.4 MB image fits three to a request. Only the requests that
        // cross the budget rewrite history; every other request extends the
        // previous one byte for byte.
        assert_eq!(rewritten_requests, [4, 7]);
    }

    fn noisy_png(path: &Path, width: u32, height: u32, mut seed: u32) {
        let pixels = ImageBuffer::from_fn(width, height, |_, _| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let [red, green, blue, _] = seed.to_le_bytes();
            Rgba([red, green, blue, 255])
        });
        DynamicImage::ImageRgba8(pixels)
            .save_with_format(path, ImageFormat::Png)
            .expect("noise image should be written");
    }

    fn replay_image_bytes(messages: &[Message]) -> usize {
        messages
            .iter()
            .map(|message| {
                let blocks = match message {
                    Message::User(user) => match &user.content {
                        MessageContent::Blocks(blocks) => Some(blocks.as_slice()),
                        MessageContent::Text(_) => None,
                    },
                    Message::ToolResult(result) => match &result.content {
                        ToolResultContent::Blocks(blocks) => Some(blocks.as_slice()),
                        ToolResultContent::Text(_) => None,
                    },
                    _ => None,
                };
                blocks
                    .into_iter()
                    .flatten()
                    .filter_map(|block| match block {
                        ContentBlock::Image { source } => source.data.as_ref().map(String::len),
                        _ => None,
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    #[test]
    fn repeated_turns_bound_aggregate_images_without_mutating_history() {
        let temp = tempfile::tempdir().unwrap();
        let runtime = agent(temp.path());
        let mut history = Vec::new();
        for index in 1..=7 {
            let path = temp.path().join(format!("noise-{index}.png"));
            noisy_png(&path, 512, 512, index);
            let blocks = vec![ContentBlock::Image {
                source: ImageSource::local_path(path.to_string_lossy().into_owned(), None),
            }];
            if index % 2 == 0 {
                let mut message =
                    Message::tool_result(format!("image-{index}"), "view_image", "", false);
                let Message::ToolResult(result) = &mut message else {
                    unreachable!()
                };
                result.content = ToolResultContent::Blocks(blocks);
                history.push(message);
            } else {
                history.push(Message::user_blocks(blocks));
            }
        }
        let original = history.clone();
        let total_source_bytes: usize = (1..=7)
            .map(|index| {
                usize::try_from(
                    std::fs::metadata(temp.path().join(format!("noise-{index}.png")))
                        .unwrap()
                        .len(),
                )
                .unwrap()
            })
            .sum();
        assert!(total_source_bytes > MAX_REQUEST_IMAGE_BASE64_BYTES);
        for turn in 0..3 {
            // Replay the same history both in-memory and through its persisted representation.
            let mut request = if turn == 0 {
                history.clone()
            } else {
                serde_json::from_slice(&serde_json::to_vec(&history).unwrap()).unwrap()
            };
            prepare_message_images(&runtime, &mut request).unwrap();
            let bytes = replay_image_bytes(&request);
            assert!(bytes > 0 && bytes <= MAX_REQUEST_IMAGE_BASE64_BYTES);
            assert!(
                request
                    .first()
                    .unwrap()
                    .model_text()
                    .contains(OMITTED_IMAGE_CONTEXT)
            );
            assert!(replay_image_bytes(&request[request.len() - 1..]) > 0);
            assert_eq!(
                history, original,
                "request omission must not discard durable images"
            );
        }
    }

    #[test]
    fn source_larger_than_four_mib_is_encoded_within_request_budget() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("over-four-mib.png");
        noisy_png(&path, 1280, 1200, 1);
        let original = std::fs::read(&path).unwrap();
        assert!(original.len() > 4 * 1024 * 1024);
        let prepared = prepare_image(
            &agent(temp.path()),
            &ImageSource::local_path(path.to_string_lossy().into_owned(), None),
        )
        .unwrap();
        assert!(prepared.source.data.as_ref().unwrap().len() <= MAX_REQUEST_IMAGE_BASE64_BYTES);
        assert!(prepared.metadata.bytes <= MAX_MODEL_IMAGE_BYTES);
        assert_eq!(std::fs::read(path).unwrap(), original);
    }

    #[test]
    fn large_image_is_downscaled() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("large.png");
        write_png(&path, 4096, 4096);

        let prepared = prepare_image(
            &agent(temp.path()),
            &ImageSource::local_path(path.to_string_lossy().into_owned(), Some(ImageDetail::High)),
        )
        .expect("image should prepare");

        assert!(prepared.metadata.width <= MAX_IMAGE_DIMENSION);
        assert!(prepared.metadata.height <= MAX_IMAGE_DIMENSION);
        assert!(
            patch_count(prepared.metadata.width, prepared.metadata.height) <= MAX_IMAGE_PATCHES
        );
        assert_eq!(prepared.source.detail, Some(ImageDetail::High));
    }

    #[test]
    fn invalid_image_fails() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let path = temp.path().join("bad.png");
        std::fs::write(&path, b"not an image").expect("fixture should be written");

        let error = prepare_image(
            &agent(temp.path()),
            &ImageSource::local_path(path.to_string_lossy().into_owned(), None),
        )
        .expect_err("invalid image should fail");

        assert!(
            error
                .to_string()
                .contains("supported PNG, JPEG, WebP, or GIF")
        );
    }
}
