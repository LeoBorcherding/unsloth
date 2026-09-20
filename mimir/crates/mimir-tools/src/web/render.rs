//! Optional installed executables; no browser downloads or persistent profiles.
//! Moli's CLI and JSON contract were checked against lexmount/moli commit
//! dcdca64d3e9439845a0772eff974476f3dc0d81c (`cli.rs` and `fetch_dump/dom.rs`).
//! This documents the required CLI contract, not the installed binary's version.
//! Environment clearing and private-network blocking are not an OS sandbox.

use std::{path::Path, process::Stdio, time::Duration};

use serde::Deserialize;
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::Command,
};

use crate::{
    ToolContext,
    tool_primitives::process_control::{configure_shell_command, terminate_process_tree},
};

const OUTPUT_LIMIT: usize = 8 * 1024 * 1024;
const STDERR_LIMIT: usize = 32 * 1024;
const PDF_LIMIT: usize = 16 * 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Deserialize)]
pub(crate) struct RenderedPage {
    pub html: String,
    pub final_url: String,
    pub title: Option<String>,
    status: u16,
    /// Moli's JSON has no readiness-warning field; warn-level stderr is retained.
    #[serde(skip)]
    pub warnings: Vec<String>,
}

pub(crate) async fn render(url: &str, ctx: &ToolContext) -> Result<RenderedPage, String> {
    let executable = installed("moli")?;
    render_with(&executable, url, ctx).await
}

async fn render_with(
    executable: &Path,
    url: &str,
    ctx: &ToolContext,
) -> Result<RenderedPage, String> {
    http_url(url)?;
    // Images, fonts, media and layout are opt-in in Moli. Do not enable them;
    // keep JS enabled while suppressing stylesheets and nested browsing contexts.
    let output = execute(
        executable,
        &[
            "fetch",
            "--dump",
            "json",
            "--log-level",
            "warn",
            "--timeout",
            "25000",
            "--http-connect-timeout",
            "10000",
            "--http-timeout",
            "25000",
            "--http-max-response-size",
            "8388608",
            "--http-max-concurrent",
            "8",
            "--http-max-total-connections",
            "8",
            "--block-private-networks",
            "--disable-css",
            "--disable-subframes",
            "--",
            url,
        ],
        &[],
        ctx,
    )
    .await?;
    let mut page: RenderedPage = serde_json::from_slice(&output.stdout)
        .map_err(|error| format!("Moli returned malformed page JSON: {error}"))?;
    if !(200..300).contains(&page.status) {
        return Err(format!(
            "Moli fetch returned unsuccessful HTTP status {}",
            page.status
        ));
    }
    http_url(&page.final_url)?;
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    if !diagnostics.trim().is_empty() {
        page.warnings
            .push(format!("Moli diagnostics: {}", diagnostics.trim()));
    }
    Ok(page)
}

fn http_url(url: &str) -> Result<(), String> {
    let parsed = reqwest::Url::parse(url).map_err(|_| "Invalid render URL".to_owned())?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host_str().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return Err("Rendering requires an HTTP(S) URL without credentials".to_owned());
    }
    Ok(())
}

pub(crate) async fn pdf(bytes: &[u8], ctx: &ToolContext) -> Result<String, String> {
    let executable = installed("pdftotext")?;
    pdf_with(&executable, bytes, ctx).await
}

async fn pdf_with(executable: &Path, bytes: &[u8], ctx: &ToolContext) -> Result<String, String> {
    if bytes.len() > PDF_LIMIT {
        return Err("PDF exceeds the 16 MiB extraction limit".to_owned());
    }
    // Poppler's pdftotext supports '-' for both PDF stdin and text stdout.
    let output = execute(
        executable,
        &["-enc", "UTF-8", "-nopgbrk", "-", "-"],
        bytes,
        ctx,
    )
    .await?;
    let text = String::from_utf8(output.stdout)
        .map_err(|_| "pdftotext returned invalid UTF-8".to_owned())?;
    if text.trim().is_empty() {
        return Err(
            "PDF contains no extractable text; it may be scanned/image-only and require OCR"
                .to_owned(),
        );
    }
    Ok(text)
}

fn installed(name: &str) -> Result<std::path::PathBuf, String> {
    which::which(name).map_err(|_| format!("Optional executable '{name}' is not installed; install it explicitly to use this feature"))
}

#[derive(Debug)]
struct ProcessOutput {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

async fn read_pipe(pipe: impl AsyncRead + Unpin, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    pipe.take((limit + 1) as u64)
        .read_to_end(&mut bytes)
        .await
        .map_err(|error| format!("Failed reading subprocess output: {error}"))?;
    if bytes.len() > limit {
        return Err(format!("Subprocess output exceeds {limit} bytes"));
    }
    Ok(bytes)
}

/// The host drops non-shell tool futures on cancellation. A dedicated recovery
/// thread owns its runtime, process and inline pipe futures; this guard cancels
/// and joins it even when our async caller is dropped. No task is detached.
/// Drop may block the caller during termination (normally the 100 ms grace).
struct ProcessOwner {
    cancel: tokio_util::sync::CancellationToken,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for ProcessOwner {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

async fn execute(
    executable: &Path,
    args: &[&str],
    input: &[u8],
    ctx: &ToolContext,
) -> Result<ProcessOutput, String> {
    let deadline = ctx.invocation_deadline.map_or_else(
        || tokio::time::Instant::now() + TIMEOUT,
        |deadline| {
            deadline
                .instant()
                .min(tokio::time::Instant::now() + TIMEOUT)
        },
    );
    if ctx.cancel_token.is_cancelled() {
        return Err("Subprocess cancelled".to_owned());
    }
    if deadline <= tokio::time::Instant::now() {
        return Err("Subprocess deadline exceeded".to_owned());
    }
    let cancel = ctx.cancel_token.child_token();
    let worker_cancel = cancel.clone();
    let executable = executable.to_owned();
    let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    let input = input.to_vec();
    let working_dir = ctx.working_dir.clone();
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let thread = std::thread::Builder::new()
        .name("web-subprocess".to_owned())
        .spawn(move || {
            let result = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| format!("Could not create subprocess runtime: {error}"))
                .and_then(|runtime| {
                    runtime.block_on(run_process(
                        &executable,
                        &args,
                        &input,
                        &working_dir,
                        &worker_cancel,
                        deadline,
                    ))
                });
            let _ = sender.send(result);
        })
        .map_err(|error| format!("Could not start subprocess owner: {error}"))?;
    let owner = ProcessOwner {
        cancel,
        thread: Some(thread),
    };
    let result = receiver
        .await
        .map_err(|_| "Subprocess owner failed".to_owned())?;
    drop(owner);
    result
}

async fn run_process(
    executable: &Path,
    args: &[String],
    input: &[u8],
    working_dir: &Path,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: tokio::time::Instant,
) -> Result<ProcessOutput, String> {
    if cancel.is_cancelled() || deadline <= tokio::time::Instant::now() {
        return Err("Subprocess cancelled or deadline exceeded before launch".to_owned());
    }
    let mut command = Command::new(executable);
    command
        .args(args)
        .env_clear()
        .env("LANG", "C.UTF-8")
        .env("NO_COLOR", "1")
        .current_dir(working_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    // Windows needs its OS directory for DLL discovery, not user profiles or proxies.
    #[cfg(windows)]
    if let Some(root) = std::env::var_os("SystemRoot") {
        command.env("SystemRoot", root);
    }
    configure_shell_command(&mut command);
    let mut child = {
        #[cfg(all(test, unix))]
        let _fixture_launch = tests::FIXTURE_LAUNCH.lock().unwrap();
        command.spawn()
    }
    .map_err(|error| format!("Could not start {}: {error}", executable.display()))?;
    let pid = child.id().expect("newly spawned process has a PID");
    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let mut stdin = child.stdin.take().expect("piped stdin");
    // These pipe futures are polled inline, not spawned. On early failure their
    // handles close before recovery, so escaped descendants cannot keep us stuck
    // draining pipes. The owner joins only after the direct child is reaped.
    let outcome = {
        let work = async {
            tokio::try_join!(
                finish_child(&mut child, pid),
                read_pipe(stdout, OUTPUT_LIMIT),
                read_pipe(stderr, STDERR_LIMIT),
                async move {
                    let result = stdin.write_all(input).await;
                    drop(stdin);
                    result.map_err(|error| format!("Failed writing subprocess input: {error}"))
                },
            )
        };
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err("Subprocess cancelled".to_owned()),
            () = tokio::time::sleep_until(deadline) => Err("Subprocess deadline exceeded".to_owned()),
            result = work => result,
        }
    };
    // finish_child never reaps before signalling the tree. id() becomes None
    // after its wait completes; never signal a numeric PID after that point.
    if child.id().is_some() {
        terminate_and_reap(&mut child, pid).await?;
    }
    let (status, stdout, stderr, ()) = outcome?;
    if !status.success() {
        return Err(format!(
            "{} exited with {status}: {}",
            executable.display(),
            String::from_utf8_lossy(&stderr)
        ));
    }
    Ok(ProcessOutput { stdout, stderr })
}

async fn finish_child(
    child: &mut tokio::process::Child,
    pid: u32,
) -> Result<std::process::ExitStatus, String> {
    loop {
        if exited_without_reaping(child, pid)? {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    terminate_and_reap(child, pid).await
}

async fn terminate_and_reap(
    child: &mut tokio::process::Child,
    pid: u32,
) -> Result<std::process::ExitStatus, String> {
    // Keep the unreaped Unix child (or Windows process handle) alive across
    // signalling AND settlement, reserving its PID/PGID until recovery ends.
    terminate_process_tree(pid).await;
    #[cfg(target_os = "linux")]
    let settlement = async {
        // SIGKILL delivery is not proof of exit. Waiting for the direct child
        // alone can return while an orphaned descendant is still runnable.
        while process_group_running(pid)
            .map_err(|error| format!("Could not observe subprocess group settlement: {error}"))?
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok::<(), String>(())
    }
    .await;
    let status = child
        .wait()
        .await
        .map_err(|error| format!("Could not reap subprocess: {error}"));
    #[cfg(target_os = "linux")]
    settlement?;
    status
}

#[cfg(target_os = "linux")]
fn process_group_running(pgid: u32) -> std::io::Result<bool> {
    use nix::{
        errno::Errno,
        unistd::{Pid, getpgid},
    };
    use std::{fs, io};

    for entry in fs::read_dir("/proc")? {
        let entry = entry?;
        let Ok(process_id) = entry.file_name().to_string_lossy().parse::<i32>() else {
            continue;
        };
        // Filter before reading task state: unrelated processes may have
        // protected proc entries and are not part of our recovery boundary.
        match getpgid(Some(Pid::from_raw(process_id))) {
            Ok(group) if group.as_raw().cast_unsigned() == pgid => {}
            Ok(_) | Err(Errno::ESRCH) => continue,
            Err(error) => return Err(io::Error::from_raw_os_error(error as i32)),
        }
        let tasks = match fs::read_dir(entry.path().join("task")) {
            Ok(tasks) => tasks,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        // A thread-group leader can be a zombie while another thread is still
        // exiting. Check every task, not just the process leader's stat record.
        for task in tasks {
            let stat = match fs::read_to_string(task?.path().join("stat")) {
                Ok(stat) => stat,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error),
            };
            // comm is parenthesized and can itself contain spaces and ')'.
            let (_, fields) = stat.rsplit_once(')').ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Invalid process stat record")
            })?;
            let mut fields = fields.split_ascii_whitespace();
            let state = fields.next();
            let group = fields.nth(1).and_then(|value| value.parse::<u32>().ok());
            if state.is_none() || group.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Incomplete process stat record",
                ));
            }
            // Recheck the group in case an unrelated PID was recycled between
            // getpgid and reading stat. Our own PGID remains reserved by child.
            if group == Some(pgid) && state != Some("Z") {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[cfg(unix)]
fn exited_without_reaping(_child: &tokio::process::Child, pid: u32) -> Result<bool, String> {
    use nix::libc;
    // SAFETY: waitid initializes this valid siginfo buffer. WNOWAIT deliberately
    // retains our child as a waitable zombie, preventing PID/PGID reuse. Tokio's
    // Child is still owned and its wait/try_wait is never polled concurrently.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    let result = unsafe {
        libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            &raw mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        )
    };
    if result != 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() == std::io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(format!("Could not observe subprocess exit: {error}"));
    }
    // SAFETY: the initialized siginfo came from waitid, which sets si_pid for
    // child status; the zeroed value remains zero when WNOHANG finds no change.
    Ok(unsafe { info.si_pid() } != 0)
}

#[cfg(windows)]
fn exited_without_reaping(child: &tokio::process::Child, _pid: u32) -> Result<bool, String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn WaitForSingleObject(handle: std::os::windows::io::RawHandle, milliseconds: u32) -> u32;
    }
    let handle = child
        .raw_handle()
        .ok_or("Subprocess handle is unavailable")?;
    // SAFETY: the owned Child keeps this process handle valid; zero timeout is
    // nonblocking and does not close the handle or release the process identity.
    match unsafe { WaitForSingleObject(handle, 0) } {
        0 => Ok(true),
        258 => Ok(false), // WAIT_TIMEOUT
        _ => Err(format!(
            "Could not observe subprocess exit: {}",
            std::io::Error::last_os_error()
        )),
    }
}

#[cfg(not(any(unix, windows)))]
fn exited_without_reaping(_child: &tokio::process::Child, _pid: u32) -> Result<bool, String> {
    Err("Optional web subprocesses are unsupported on this platform".to_owned())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    // A concurrent fork can inherit another fixture's writable file descriptor
    // before CLOEXEC closes it, causing an unrelated fake-tool exec to fail with
    // ETXTBSY. Synchronize only fixture writes and fork/exec, not running tools.
    pub(super) static FIXTURE_LAUNCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn fixture(script: &str) -> (tempfile::TempDir, std::path::PathBuf, ToolContext) {
        let _fixture_write = FIXTURE_LAUNCH.lock().unwrap();
        let dir = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR")).unwrap();
        let executable = dir.path().join("fake-tool");
        std::fs::write(&executable, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
        let ctx = crate::test_support::tool_context(dir.path());
        (dir, executable, ctx)
    }

    #[tokio::test]
    async fn rejects_http_errors_and_missing_or_invalid_status() {
        for status in ["403", "500", "99", "700", "\"200\"", "null"] {
            let (_dir, executable, ctx) = fixture(&format!(
                "printf '%s' '{{\"html\":\"error page\",\"final_url\":\"https://example.com/\",\"status\":{status}}}'"
            ));
            assert!(
                render_with(&executable, "https://example.com/", &ctx)
                    .await
                    .is_err(),
                "accepted status {status}"
            );
        }
        let (_dir, executable, ctx) =
            fixture("printf '%s' '{\"html\":\"page\",\"final_url\":\"https://example.com/\"}'");
        assert!(
            render_with(&executable, "https://example.com/", &ctx)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn empty_pdf_output_reports_no_extractable_text() {
        let (_dir, executable, ctx) = fixture("/bin/cat >/dev/null; printf ' \\n\\t\\f'");
        assert!(
            pdf_with(&executable, b"PDF fixture input", &ctx)
                .await
                .unwrap_err()
                .contains("no extractable text")
        );
    }

    #[tokio::test]
    async fn render_contract_and_clean_environment() {
        let (_dir, executable, ctx) = fixture(
            r#"
[ "$1 $2 $3" = 'fetch --dump json' ] || exit 1
case " $* " in *' --block-private-networks '*) ;; *) exit 2;; esac
case " $* " in *' --disable-css --disable-subframes -- https://example.com/ '*) ;; *) exit 3;; esac
[ -z "$HOME$HTTP_PROXY$HTTPS_PROXY$ALL_PROXY$MOLI_RESOURCE$MOLI_LAYOUT" ] || exit 4
case " $* " in *' --log-level warn '*) ;; *) exit 5;; esac
printf '%s' '{"html":"<h1>Rendered</h1>","final_url":"https://example.com/final","title":"Title","status":200}'
printf '%s' 'readiness warning: partial DOM' >&2
"#,
        );
        let page = render_with(&executable, "https://example.com/", &ctx)
            .await
            .unwrap();
        assert_eq!(page.html, "<h1>Rendered</h1>");
        assert_eq!(page.final_url, "https://example.com/final");
        assert_eq!(page.title.as_deref(), Some("Title"));
        assert_eq!(
            page.warnings,
            ["Moli diagnostics: readiness warning: partial DOM"]
        );
    }

    #[tokio::test]
    async fn pdf_uses_pipes() {
        let (_dir, executable, ctx) =
            fixture("[ \"$*\" = '-enc UTF-8 -nopgbrk - -' ] || exit 1\n/bin/cat");
        assert_eq!(
            pdf_with(&executable, b"PDF fixture input", &ctx)
                .await
                .unwrap(),
            "PDF fixture input"
        );
    }

    #[tokio::test]
    async fn missing_and_malformed_are_errors() {
        let (dir, executable, ctx) = fixture("printf 'not json'");
        assert!(
            render_with(&dir.path().join("missing"), "https://example.com/", &ctx)
                .await
                .unwrap_err()
                .contains("Could not start")
        );
        assert!(
            render_with(&executable, "https://example.com/", &ctx)
                .await
                .unwrap_err()
                .contains("malformed")
        );
        assert!(
            render_with(&executable, "file:///etc/passwd", &ctx)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn output_and_error_limits_are_enforced() {
        for redirect in ["", " >&2"] {
            let (_dir, executable, ctx) = fixture(&format!(
                "/usr/bin/head -c 9000000 /dev/zero{redirect}\n/bin/sleep 30"
            ));
            let error = execute(&executable, &[], &[], &ctx).await.unwrap_err();
            assert!(error.contains("exceeds"), "{error}");
        }
    }

    async fn announced_pid(dir: &Path, name: &str) -> i32 {
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if let Some(pid) = std::fs::read_to_string(dir.join(name))
                    .ok()
                    .and_then(|text| text.trim().parse::<i32>().ok())
                {
                    return pid;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("fake executable must announce its process")
    }

    fn assert_descendant_stopped(pid: i32) {
        // Orphans can remain zombies until the system reaps them; neither a
        // live process nor open pipe work may remain owned by the operation.
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            assert_eq!(stat.split_whitespace().nth(2), Some("Z"));
        }
        #[cfg(not(target_os = "linux"))]
        assert!(nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), None).is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropped_future_joins_recovery_even_on_single_thread_runtime() {
        let (dir, executable, ctx) =
            fixture("trap '' TERM\necho $$ > parent\n/bin/sleep 30 &\necho $! > descendant\nwait");
        let mut execution = Box::pin(execute(&executable, &[], &[], &ctx));
        let descendant = tokio::select! {
            result = &mut execution => panic!("process exited before cancellation: {result:?}"),
            pid = announced_pid(dir.path(), "descendant") => pid,
        };
        let parent = announced_pid(dir.path(), "parent").await;
        // Match execute_with_cancel dropping a non-shell tool without polling
        // it again. Drop cannot depend on work scheduled on this same runtime.
        drop(execution);
        assert_eq!(
            nix::sys::wait::waitpid(
                nix::unistd::Pid::from_raw(parent),
                Some(nix::sys::wait::WaitPidFlag::WNOHANG)
            ),
            Err(nix::errno::Errno::ECHILD)
        );
        assert_descendant_stopped(descendant);
    }

    #[tokio::test]
    async fn normal_exit_stops_descendants_before_reaping_parent() {
        let (dir, executable, ctx) = fixture(
            "echo $$ > parent\n/bin/sleep 30 &\necho $! > descendant\nprintf 'done'\nexit 0",
        );
        let output = execute(&executable, &[], &[], &ctx).await.unwrap();
        assert_eq!(output.stdout, b"done");
        let parent = announced_pid(dir.path(), "parent").await;
        let descendant = announced_pid(dir.path(), "descendant").await;
        assert_eq!(
            nix::sys::wait::waitpid(
                nix::unistd::Pid::from_raw(parent),
                Some(nix::sys::wait::WaitPidFlag::WNOHANG)
            ),
            Err(nix::errno::Errno::ECHILD)
        );
        assert_descendant_stopped(descendant);
    }

    #[tokio::test]
    async fn unsupported_cli_fails_with_its_diagnostic() {
        let (_dir, executable, ctx) =
            fixture("printf '%s' 'unknown option --block-private-networks' >&2; exit 2");
        let error = render_with(&executable, "https://example.com/", &ctx)
            .await
            .unwrap_err();
        assert!(
            error.contains("unknown option --block-private-networks"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn cancellation_and_deadline_reap_descendants() {
        for cancel in [false, true] {
            let (dir, executable, mut ctx) = fixture("/bin/sleep 30 &\necho $! > descendant\nwait");
            if !cancel {
                ctx.invocation_deadline = Some(crate::InvocationDeadline::new(
                    tokio::time::Instant::now() + Duration::from_millis(300),
                ));
            }
            let cancellation = async {
                announced_pid(dir.path(), "descendant").await;
                if cancel {
                    ctx.cancel_token.cancel();
                }
            };
            let (result, ()) = tokio::join!(execute(&executable, &[], &[], &ctx), cancellation);
            assert!(
                result
                    .unwrap_err()
                    .contains(if cancel { "cancelled" } else { "deadline" })
            );
            assert_descendant_stopped(announced_pid(dir.path(), "descendant").await);
        }
    }
}
