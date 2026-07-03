// Mimir adapted clipboard path conversion under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    fmt,
    io::{self, Cursor, Write},
    path::{Path, PathBuf},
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
    match read_clipboard_image() {
        Ok(image) => return Ok(ClipboardPaste::Image(image)),
        Err(ImageReadError::NoImage(_)) => {}
        Err(error) => return Err(ClipboardPasteError::Image(error)),
    }

    match read_arboard_text() {
        Ok(text) if !text.is_empty() => Ok(ClipboardPaste::Text(text)),
        Ok(_) => Err(ClipboardPasteError::Empty),
        Err(error) => {
            if matches!(error.kind(), io::ErrorKind::NotFound) {
                Err(ClipboardPasteError::Unavailable(error.to_string()))
            } else {
                Err(ClipboardPasteError::Empty)
            }
        }
    }
}

fn read_arboard_text() -> io::Result<String> {
    let mut clipboard = arboard::Clipboard::new().map_err(io::Error::other)?;
    clipboard.get_text().map_err(io::Error::other)
}

fn read_clipboard_image() -> Result<ClipboardImage, ImageReadError> {
    read_native_clipboard_image()
}

fn read_native_clipboard_image() -> Result<ClipboardImage, ImageReadError> {
    let mut clipboard = arboard::Clipboard::new()
        .map_err(|error| ImageReadError::ClipboardUnavailable(error.to_string()))?;
    if let Some(image) = clipboard_file_list_image(&mut clipboard) {
        return Ok(image);
    }
    read_direct_clipboard_image(&mut clipboard)
}

fn clipboard_file_list_image(clipboard: &mut arboard::Clipboard) -> Option<ClipboardImage> {
    let files = clipboard.get().file_list().unwrap_or_default();
    files
        .into_iter()
        .find_map(|path| read_image_path(&path).ok())
}

fn read_direct_clipboard_image(
    clipboard: &mut arboard::Clipboard,
) -> Result<ClipboardImage, ImageReadError> {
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

pub(crate) fn read_image_path(path: &Path) -> Result<ClipboardImage, ImageReadError> {
    let image = image::open(path).map_err(|error| {
        ImageReadError::NoImage(format!(
            "{} is not a readable image: {error}",
            path.display()
        ))
    })?;
    encode_processed_image(&image)
}

pub(crate) fn normalize_pasted_path(pasted: &str) -> Option<PathBuf> {
    let pasted = pasted.trim();
    if pasted.is_empty() {
        return None;
    }

    let unquoted = pasted
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .or_else(|| {
            pasted
                .strip_prefix('\'')
                .and_then(|value| value.strip_suffix('\''))
        })
        .unwrap_or(pasted);

    if let Ok(url) = url::Url::parse(unquoted)
        && url.scheme() == "file"
    {
        return url.to_file_path().ok();
    }

    if let Some(path) = normalize_windows_path(unquoted) {
        return Some(path);
    }

    let parts = shlex::Shlex::new(pasted).collect::<Vec<_>>();
    if parts.len() != 1 {
        return None;
    }
    let part = parts.into_iter().next()?;
    normalize_windows_path(&part).or_else(|| Some(PathBuf::from(part)))
}

#[cfg(target_os = "linux")]
fn convert_windows_path_to_wsl(input: &str) -> Option<PathBuf> {
    if input.starts_with("\\\\") {
        return None;
    }
    let drive_letter = input.chars().next()?.to_ascii_lowercase();
    if !drive_letter.is_ascii_lowercase() || input.get(1..2) != Some(":") {
        return None;
    }

    let mut result = PathBuf::from(format!("/mnt/{drive_letter}"));
    for component in input
        .get(2..)?
        .trim_start_matches(['\\', '/'])
        .split(['\\', '/'])
        .filter(|component| !component.is_empty())
    {
        result.push(component);
    }
    Some(result)
}

fn normalize_windows_path(input: &str) -> Option<PathBuf> {
    let drive = input
        .chars()
        .next()
        .is_some_and(|character| character.is_ascii_alphabetic())
        && input.get(1..2) == Some(":")
        && input
            .get(2..3)
            .is_some_and(|separator| separator == "\\" || separator == "/");
    let unc = input.starts_with("\\\\");
    if !drive && !unc {
        return None;
    }

    #[cfg(target_os = "linux")]
    {
        if is_probably_wsl()
            && let Some(converted) = convert_windows_path_to_wsl(input)
        {
            return Some(converted);
        }
    }

    Some(PathBuf::from(input))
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
        if let Some(encoded) = first_encoded_candidate_within_limit(&resized)? {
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

fn first_encoded_candidate_within_limit(
    image: &DynamicImage,
) -> Result<Option<EncodedImage>, ImageReadError> {
    let png = encode_png(image)?;
    if png.data.len() <= IMAGE_MAX_BASE64_BYTES {
        return Ok(Some(png));
    }

    for quality in JPEG_QUALITY_STEPS {
        let jpeg = encode_jpeg(image, *quality)?;
        if jpeg.data.len() <= IMAGE_MAX_BASE64_BYTES {
            return Ok(Some(jpeg));
        }
    }

    Ok(None)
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
    fn normalize_pasted_path_handles_file_url() {
        let path = normalize_pasted_path("file:///tmp/example.png").expect("path should parse");

        assert_eq!(path, PathBuf::from("/tmp/example.png"));
    }

    #[test]
    fn normalize_pasted_path_handles_quotes_and_shell_escaping() {
        assert_eq!(
            normalize_pasted_path("\"/tmp/My File.png\""),
            Some(PathBuf::from("/tmp/My File.png"))
        );
        assert_eq!(
            normalize_pasted_path("/tmp/My\\ File.png"),
            Some(PathBuf::from("/tmp/My File.png"))
        );
    }

    #[test]
    fn normalize_pasted_path_rejects_multiple_tokens() {
        assert_eq!(normalize_pasted_path("/tmp/a.png /tmp/b.png"), None);
    }

    #[test]
    fn read_image_path_uses_existing_processing() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let path = tempdir.path().join("clipboard.png");
        let source = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            2,
            2,
            image::Rgba([255, 0, 0, 255]),
        ));
        source
            .save_with_format(&path, image::ImageFormat::Png)
            .expect("test image should be written");

        let image = read_image_path(&path).expect("image path should attach");
        let (media_type, data) = image.into_parts();

        assert_eq!(media_type, "image/png");
        assert!(!data.is_empty());
    }

    #[test]
    fn native_copy_commands_are_declared() {
        assert!(!native_copy_commands().is_empty());
    }
}
