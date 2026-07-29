// Mimir adapted clipboard path conversion under Apache-2.0. See crates/mimir-cli/NOTICE.

use std::{
    fmt, fs,
    io::{self, Cursor, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use base64::Engine as _;
use cersei_types::{ImageDetail, ImageSource};
use image::{DynamicImage, ImageFormat};
use sha2::{Digest, Sha256};

const PNG_MEDIA_TYPE: &str = "image/png";
const CLIPBOARD_IMAGE_ARTIFACT_ROOT: &str = "artifacts/images";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClipboardImage {
    LocalPath(PathBuf),
    Bytes {
        media_type: &'static str,
        bytes: Vec<u8>,
    },
}

impl ClipboardImage {
    fn local_path(path: impl Into<PathBuf>) -> Self {
        Self::LocalPath(path.into())
    }

    fn bytes(media_type: &'static str, bytes: Vec<u8>) -> Self {
        Self::Bytes { media_type, bytes }
    }

    pub(crate) fn into_source(self, artifact_root: &Path) -> Result<ImageSource, ImageReadError> {
        match self {
            Self::LocalPath(path) => Ok(ImageSource::local_path(
                path.to_string_lossy(),
                Some(ImageDetail::High),
            )),
            Self::Bytes { media_type, bytes } => {
                write_image_artifact(artifact_root, media_type, &bytes)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ImageReadError {
    ClipboardUnavailable(String),
    NoImage(String),
    EncodeFailed(String),

    StoreFailed(String),
}

impl fmt::Display for ImageReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClipboardUnavailable(message) => {
                write!(formatter, "clipboard unavailable: {message}")
            }
            Self::NoImage(message) => write!(formatter, "no image on clipboard: {message}"),
            Self::EncodeFailed(message) => write!(formatter, "could not encode image: {message}"),

            Self::StoreFailed(message) => write!(formatter, "could not store image: {message}"),
        }
    }
}

impl std::error::Error for ImageReadError {}

pub(crate) fn read_clipboard_image() -> Result<ClipboardImage, ImageReadError> {
    match read_native_clipboard_image() {
        Ok(image) => Ok(image),
        Err(error) => {
            #[cfg(target_os = "linux")]
            {
                try_wsl_clipboard_image(&error).or(Err(error))
            }
            #[cfg(not(target_os = "linux"))]
            {
                Err(error)
            }
        }
    }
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
    files.into_iter().find_map(|path| {
        image::open(path)
            .ok()
            .and_then(|image| encode_png_bytes(&image).ok())
    })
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
    encode_png_bytes(&DynamicImage::ImageRgba8(rgba))
}

pub(crate) fn read_image_path(path: &Path) -> Result<ClipboardImage, ImageReadError> {
    validate_image_path(path)?;
    Ok(ClipboardImage::local_path(path.to_path_buf()))
}

pub(crate) fn validate_image_path(path: &Path) -> Result<(), ImageReadError> {
    image::open(path).map_err(|error| {
        ImageReadError::NoImage(format!(
            "{} is not a readable image: {error}",
            path.display()
        ))
    })?;
    Ok(())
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
fn try_wsl_clipboard_image(error: &ImageReadError) -> Result<ClipboardImage, ImageReadError> {
    if !is_probably_wsl()
        || !matches!(
            error,
            ImageReadError::ClipboardUnavailable(_) | ImageReadError::NoImage(_)
        )
    {
        return Err(error.clone());
    }

    let script = r"[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $img = Get-Clipboard -Format Image; if ($null -eq $img) { exit 1 }; $path = [System.IO.Path]::ChangeExtension([System.IO.Path]::GetTempFileName(), 'png'); $img.Save($path, [System.Drawing.Imaging.ImageFormat]::Png); Write-Output $path";
    for program in ["powershell.exe", "pwsh", "powershell"] {
        let output = Command::new(program)
            .args(["-NoProfile", "-Command", script])
            .output();
        let Ok(output) = output else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let windows_path = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let Some(path) = convert_windows_path_to_wsl(&windows_path) else {
            continue;
        };
        let bytes =
            fs::read(&path).map_err(|error| ImageReadError::EncodeFailed(error.to_string()))?;
        image::load_from_memory(&bytes)
            .map_err(|error| ImageReadError::EncodeFailed(error.to_string()))?;
        let _ = fs::remove_file(path);
        return Ok(ClipboardImage::bytes(PNG_MEDIA_TYPE, bytes));
    }

    Err(ImageReadError::NoImage(
        "Windows clipboard did not contain an image".to_string(),
    ))
}

#[cfg(target_os = "linux")]
fn is_probably_wsl() -> bool {
    std::fs::read_to_string("/proc/version").is_ok_and(|version| {
        let version = version.to_lowercase();
        version.contains("microsoft") || version.contains("wsl")
    }) || std::env::var_os("WSL_DISTRO_NAME").is_some()
        || std::env::var_os("WSL_INTEROP").is_some()
}

fn encode_png_bytes(image: &DynamicImage) -> Result<ClipboardImage, ImageReadError> {
    let mut png = Cursor::new(Vec::new());
    image
        .write_to(&mut png, ImageFormat::Png)
        .map_err(|error| ImageReadError::EncodeFailed(error.to_string()))?;
    Ok(ClipboardImage::bytes(PNG_MEDIA_TYPE, png.into_inner()))
}

fn write_image_artifact(
    artifact_root: &Path,
    media_type: &'static str,
    bytes: &[u8],
) -> Result<ImageSource, ImageReadError> {
    let sha256 = sha256_hex(bytes);
    let extension = image_extension(media_type);
    let relative_path =
        PathBuf::from(CLIPBOARD_IMAGE_ARTIFACT_ROOT).join(format!("{sha256}.{extension}"));
    let full_path = artifact_root.join(&relative_path);
    if let Some(parent) = full_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| ImageReadError::StoreFailed(error.to_string()))?;
    }
    if !full_path.exists() {
        fs::write(&full_path, bytes)
            .map_err(|error| ImageReadError::StoreFailed(error.to_string()))?;
    }
    Ok(ImageSource::session_artifact(
        relative_path.to_string_lossy(),
        Some(ImageDetail::High),
    ))
}

fn image_extension(media_type: &str) -> &'static str {
    match media_type {
        PNG_MEDIA_TYPE => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        _ => "img",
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
    run_copy_commands(&native_copy_commands(), text)
}

fn run_copy_commands(commands: &[CopyCommand], text: &str) -> io::Result<()> {
    for &command in commands {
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

        assert_eq!(image, ClipboardImage::LocalPath(path));
    }

    #[test]
    fn clipboard_bytes_are_stored_relative_to_agent_artifact_root() {
        let tempdir = tempfile::tempdir().expect("tempdir should be created");
        let bytes = vec![1, 2, 3, 4];

        let source = ClipboardImage::bytes(PNG_MEDIA_TYPE, bytes.clone())
            .into_source(tempdir.path())
            .expect("clipboard bytes should be stored");
        let relative_path = source
            .local_source_path()
            .expect("stored source should have a relative path");

        assert_eq!(
            std::fs::read(tempdir.path().join(relative_path))
                .expect("stored artifact should be readable"),
            bytes
        );
    }
    #[test]
    fn native_copy_commands_follow_platform_preference() {
        #[cfg(target_os = "macos")]
        let expected = vec![CopyCommand::new("pbcopy", &[])];
        #[cfg(target_os = "windows")]
        let expected = vec![CopyCommand::new("clip.exe", &[])];
        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        let expected = vec![
            CopyCommand::new("wl-copy", &[]),
            CopyCommand::new("xclip", &["-selection", "clipboard"]),
            CopyCommand::new("xsel", &["--clipboard", "--input"]),
        ];

        assert_eq!(native_copy_commands(), expected);
    }

    #[cfg(unix)]
    #[test]
    fn native_copy_falls_back_in_order_and_passes_the_exact_text() {
        let commands = [
            CopyCommand::new("sh", &["-c", "cat >/dev/null; exit 7"]),
            CopyCommand::new("sh", &["-c", "test \"$(cat)\" = 'copy me'"]),
        ];

        run_copy_commands(&commands, "copy me")
            .expect("the second command should receive the copied text");

        let failure = run_copy_commands(
            &[CopyCommand::new("sh", &["-c", "cat >/dev/null; exit 9"])],
            "copy me",
        )
        .expect_err("an all-failed command list should report failure");
        assert_eq!(failure.kind(), io::ErrorKind::NotFound);
        assert_eq!(failure.to_string(), "no native clipboard command succeeded");
    }
}
