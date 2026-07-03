use std::{
    fmt,
    io::{self, Cursor, Write},
    process::{Command, Stdio},
};

use base64::Engine as _;
use image::{DynamicImage, GenericImageView as _, imageops::FilterType};

// Match the original inline image guardrails: large enough for screenshots, below common 5 MB
// provider inline-image limits, and small enough to avoid long JSON/session-save spikes.
const IMAGE_MAX_WIDTH: u32 = 2000;
const IMAGE_MAX_HEIGHT: u32 = 2000;
const IMAGE_MAX_BASE64_BYTES: usize = 4 * 1024 * 1024 + 512 * 1024;
const IMAGE_DOWNSCALE_NUMERATOR: u32 = 3;
const IMAGE_DOWNSCALE_DENOMINATOR: u32 = 4;
const JPEG_QUALITY_STEPS: &[u8] = &[80, 70, 55, 40];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClipboardPaste {
    Text(String),
    Image(ClipboardImage),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardImage {
    media_type: String,
    data: String,
}

impl ClipboardImage {
    fn new(media_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self {
            media_type: media_type.into(),
            data: data.into(),
        }
    }

    pub(crate) fn into_parts(self) -> (String, String) {
        (self.media_type, self.data)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ImageReadError {
    ClipboardUnavailable(String),
    NoImage(String),
    EncodeFailed(String),
}

impl fmt::Display for ImageReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClipboardUnavailable(message) => {
                write!(formatter, "clipboard unavailable: {message}")
            }
            Self::NoImage(message) => write!(formatter, "no image on clipboard: {message}"),
            Self::EncodeFailed(message) => write!(formatter, "could not encode image: {message}"),
        }
    }
}

impl std::error::Error for ImageReadError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ClipboardPasteError {
    Unavailable(String),
    Empty,
    Image(ImageReadError),
}

impl fmt::Display for ClipboardPasteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(message) => write!(formatter, "clipboard unavailable: {message}"),
            Self::Empty => write!(formatter, "clipboard did not contain text or an image"),
            Self::Image(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ClipboardPasteError {}

pub(crate) fn read_paste() -> Result<ClipboardPaste, ClipboardPasteError> {
    match read_arboard_text() {
        Ok(text) if !text.is_empty() => return Ok(ClipboardPaste::Text(text)),
        Ok(_) => {}
        Err(error) => {
            if matches!(error.kind(), io::ErrorKind::NotFound) {
                return Err(ClipboardPasteError::Unavailable(error.to_string()));
            }
        }
    }

    match read_image() {
        Ok(image) => Ok(ClipboardPaste::Image(image)),
        Err(ImageReadError::NoImage(_)) => Err(ClipboardPasteError::Empty),
        Err(error) => Err(ClipboardPasteError::Image(error)),
    }
}

fn read_arboard_text() -> io::Result<String> {
    let mut clipboard = arboard::Clipboard::new().map_err(io::Error::other)?;
    clipboard.get_text().map_err(io::Error::other)
}

pub(crate) fn read_image() -> Result<ClipboardImage, ImageReadError> {
    read_arboard_image()
}

fn read_arboard_image() -> Result<ClipboardImage, ImageReadError> {
    let mut clipboard = arboard::Clipboard::new()
        .map_err(|error| ImageReadError::ClipboardUnavailable(error.to_string()))?;
    let image = clipboard
        .get_image()
        .map_err(|error| ImageReadError::NoImage(error.to_string()))?;
    let width = u32::try_from(image.width)
        .map_err(|_| ImageReadError::EncodeFailed("clipboard image width is too large".into()))?;
    let height = u32::try_from(image.height)
        .map_err(|_| ImageReadError::EncodeFailed("clipboard image height is too large".into()))?;
    let rgba = image::RgbaImage::from_raw(width, height, image.bytes.into_owned())
        .ok_or_else(|| ImageReadError::EncodeFailed("invalid RGBA clipboard buffer".into()))?;
    encode_processed_image(&DynamicImage::ImageRgba8(rgba))
}

#[cfg(target_os = "linux")]
fn is_probably_wsl() -> bool {
    std::fs::read_to_string("/proc/version").is_ok_and(|version| {
        let version = version.to_lowercase();
        version.contains("microsoft") || version.contains("wsl")
    }) || std::env::var_os("WSL_DISTRO_NAME").is_some()
        || std::env::var_os("WSL_INTEROP").is_some()
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EncodedImage {
    data: String,
    media_type: &'static str,
}

fn encode_processed_image(image: &DynamicImage) -> Result<ClipboardImage, ImageReadError> {
    let (mut width, mut height) = bounded_dimensions(image.dimensions());
    loop {
        let resized = if (width, height) == image.dimensions() {
            image.clone()
        } else {
            image.resize_exact(width, height, FilterType::Lanczos3)
        };
        if let Some(encoded) = encoded_candidates(&resized)?
            .into_iter()
            .find(|candidate| candidate.data.len() <= IMAGE_MAX_BASE64_BYTES)
        {
            return Ok(ClipboardImage::new(encoded.media_type, encoded.data));
        }

        if width == 1 && height == 1 {
            return Err(ImageReadError::EncodeFailed(
                "image remains too large after downscaling".to_string(),
            ));
        }
        width = next_downscaled_dimension(width);
        height = next_downscaled_dimension(height);
    }
}

fn bounded_dimensions((width, height): (u32, u32)) -> (u32, u32) {
    let mut target_width = width.max(1);
    let mut target_height = height.max(1);

    if target_width > IMAGE_MAX_WIDTH {
        target_height = scaled_dimension(target_height, IMAGE_MAX_WIDTH, target_width);
        target_width = IMAGE_MAX_WIDTH;
    }
    if target_height > IMAGE_MAX_HEIGHT {
        target_width = scaled_dimension(target_width, IMAGE_MAX_HEIGHT, target_height);
        target_height = IMAGE_MAX_HEIGHT;
    }

    (target_width.max(1), target_height.max(1))
}

fn scaled_dimension(value: u32, numerator: u32, denominator: u32) -> u32 {
    let scaled = u64::from(value)
        .saturating_mul(u64::from(numerator))
        .checked_div(u64::from(denominator).max(1))
        .unwrap_or(1);
    u32::try_from(scaled.max(1)).unwrap_or(u32::MAX)
}

fn next_downscaled_dimension(value: u32) -> u32 {
    if value <= 1 {
        1
    } else {
        scaled_dimension(
            value,
            IMAGE_DOWNSCALE_NUMERATOR,
            IMAGE_DOWNSCALE_DENOMINATOR,
        )
        .min(value.saturating_sub(1))
        .max(1)
    }
}

fn encoded_candidates(image: &DynamicImage) -> Result<Vec<EncodedImage>, ImageReadError> {
    let mut candidates = vec![encode_png(image)?];
    for quality in JPEG_QUALITY_STEPS {
        candidates.push(encode_jpeg(image, *quality)?);
    }
    Ok(candidates)
}

fn encode_png(image: &DynamicImage) -> Result<EncodedImage, ImageReadError> {
    let mut png = Cursor::new(Vec::new());
    image
        .write_to(&mut png, image::ImageFormat::Png)
        .map_err(|error| ImageReadError::EncodeFailed(error.to_string()))?;
    Ok(EncodedImage {
        data: base64::engine::general_purpose::STANDARD.encode(png.into_inner()),
        media_type: "image/png",
    })
}

fn encode_jpeg(image: &DynamicImage, quality: u8) -> Result<EncodedImage, ImageReadError> {
    let mut jpeg = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, quality);
    encoder
        .encode_image(image)
        .map_err(|error| ImageReadError::EncodeFailed(error.to_string()))?;
    Ok(EncodedImage {
        data: base64::engine::general_purpose::STANDARD.encode(jpeg),
        media_type: "image/jpeg",
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CopyMethod {
    NativeCommand,
    TerminalAndNative,
    TerminalSequence,
}

pub(crate) fn copy_text(text: &str) -> io::Result<CopyMethod> {
    let terminal_result = write_osc52(&mut io::stdout(), text);
    let native_result = native_copy(text);
    match (terminal_result, native_result) {
        (Ok(()), Ok(())) => Ok(CopyMethod::TerminalAndNative),
        (Ok(()), Err(_)) => Ok(CopyMethod::TerminalSequence),
        (Err(_), Ok(())) => Ok(CopyMethod::NativeCommand),
        (Err(terminal_error), Err(native_error)) => Err(io::Error::other(format!(
            "terminal clipboard failed: {terminal_error}; native clipboard failed: {native_error}"
        ))),
    }
}

fn native_copy(text: &str) -> io::Result<()> {
    for command in native_copy_commands() {
        if run_copy_command(command, text).is_ok() {
            return Ok(());
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        "no native clipboard command succeeded",
    ))
}

#[cfg(target_os = "macos")]
fn native_copy_commands() -> Vec<CopyCommand> {
    vec![CopyCommand::new("pbcopy", &[])]
}

#[cfg(target_os = "windows")]
fn native_copy_commands() -> Vec<CopyCommand> {
    vec![CopyCommand::new("clip.exe", &[])]
}

#[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
fn native_copy_commands() -> Vec<CopyCommand> {
    vec![
        CopyCommand::new("wl-copy", &[]),
        CopyCommand::new("xclip", &["-selection", "clipboard"]),
        CopyCommand::new("xsel", &["--clipboard", "--input"]),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CopyCommand {
    program: &'static str,
    args: &'static [&'static str],
}

impl CopyCommand {
    const fn new(program: &'static str, args: &'static [&'static str]) -> Self {
        Self { program, args }
    }
}

fn run_copy_command(command: CopyCommand, text: &str) -> io::Result<()> {
    let mut child = Command::new(command.program)
        .args(command.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let stdin = child
        .stdin
        .as_mut()
        .ok_or_else(|| io::Error::other("clipboard command stdin unavailable"))?;
    stdin.write_all(text.as_bytes())?;
    let status = child.wait()?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other("clipboard command failed"))
    }
}

fn write_osc52(writer: &mut impl Write, text: &str) -> io::Result<()> {
    let encoded = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
    write!(writer, "\x1b]52;c;{encoded}\x07")?;
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osc52_encodes_selection_text() {
        let mut output = Vec::new();

        write_osc52(&mut output, "copy me").expect("OSC52 write should succeed");

        assert_eq!(
            String::from_utf8(output).expect("OSC52 should be UTF-8"),
            "\x1b]52;c;Y29weSBtZQ==\x07"
        );
    }

    #[test]
    fn clipboard_image_returns_media_type_and_data() {
        let image = ClipboardImage::new("image/png", "abc123");

        assert_eq!(
            image.into_parts(),
            ("image/png".to_string(), "abc123".to_string())
        );
    }

    #[test]
    fn image_processing_downscales_large_images() {
        let source = image::RgbaImage::from_pixel(2100, 10, image::Rgba([0, 0, 0, 255]));
        let image =
            encode_processed_image(&DynamicImage::ImageRgba8(source)).expect("image should encode");
        let (_, data) = image.into_parts();
        assert!(data.len() <= IMAGE_MAX_BASE64_BYTES);

        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data)
            .expect("image data should be base64");
        let decoded = image::load_from_memory(&bytes).expect("encoded image should decode");

        assert!(decoded.width() <= IMAGE_MAX_WIDTH);
        assert!(decoded.height() <= IMAGE_MAX_HEIGHT);
    }

    #[test]
    fn native_copy_commands_are_declared() {
        assert!(!native_copy_commands().is_empty());
    }
}
