use std::{
    io::{self, Write},
    process::{Command, Stdio},
};

use base64::Engine as _;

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
    fn native_copy_commands_are_declared() {
        assert!(!native_copy_commands().is_empty());
    }
}
