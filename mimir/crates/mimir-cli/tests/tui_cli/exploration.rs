use std::fs;

use serde_json::{Value, json};

use super::{
    process::{CTRL_C, ENTER, ProcessSandbox, PtyProcess},
    provider::ProviderServer,
};

const ROWS: u16 = 40;
const CTRL_T: &[u8] = b"\x14";
const ESC: &[u8] = b"\x1b";

#[test]
fn grouped_skill_reads_keep_semantic_labels_and_native_search_no_matches() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let skill = sandbox.project().join(".mimir/skills/pty-skill");
    fs::create_dir_all(&skill).unwrap();
    fs::write(
        skill.join("SKILL.md"),
        "---\nname: pty-skill\ndescription: Offline exploration fixture\n---\n# PTY_SKILL_BODY\nRead the reference before applying this skill.\n",
    )
    .unwrap();
    fs::write(skill.join("reference.md"), "PTY_SKILL_REFERENCE\n").unwrap();
    fs::write(sandbox.project().join("evidence.txt"), "present\n").unwrap();
    let mut tui = start(&sandbox, "Check the skill and a native search.");
    // One provider tool batch exercises grouping within the actual transcript
    // boundary, not separate assistant turns that intentionally remain separate.
    let request = provider.request_showing(|| tui.screen());
    let calls = [
        ("skill-body", "read_skill", json!({"name": "pty-skill"})),
        (
            "skill-reference",
            "read_skill",
            json!({"name": "pty-skill", "path": "reference.md"}),
        ),
        (
            "native-no-matches",
            "search_contents_by_grep",
            json!({"pattern": "absent", "path": "evidence.txt", "glob": ""}),
        ),
    ];
    let tool_calls = calls
        .iter()
        .enumerate()
        .map(|(index, (id, name, arguments))| {
            assert!(
                request.body["tools"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|tool| { tool["function"]["name"] == *name })
            );
            json!({"index": index, "id": id, "type": "function", "function": {
                "name": name, "arguments": arguments.to_string()
            }})
        })
        .collect::<Vec<_>>();
    request.respond(&format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices": [{"delta": {"tool_calls": tool_calls}, "finish_reason": "tool_calls"}]})
    ));
    let searched = provider.request_showing(|| tui.screen());
    for (id, token) in [
        ("skill-body", "PTY_SKILL_BODY"),
        ("skill-reference", "PTY_SKILL_REFERENCE"),
        ("native-no-matches", "No matches"),
    ] {
        let result = searched.body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|message| message["role"] == "tool" && message["tool_call_id"] == id)
            .and_then(|message| message["content"].as_str())
            .expect("real native tool result for the requested call");
        assert!(result.contains(token), "{result}");
    }
    searched.text("Native exploration checked.");
    tui.wait_for_screen("Native exploration checked.");
    tui.wait_for_screen("Enter: send | Shift+Tab: mode");

    for cols in [100, 60, 40] {
        let frame = compact_frame(&mut tui, cols);
        println!("=== grouped skill/native search compact at {cols}x{ROWS} ===\n{frame}");
        assert_eq!(frame.matches("Explored").count(), 1, "{frame}");
        assert_eq!(frame.matches("Read skill: pty-skill").count(), 2, "{frame}");
        assert!(frame.contains("reference.md"), "{frame}");
        assert!(frame.contains("Search absent in"), "{frame}");
        assert!(frame.contains("evidence.txt"), "{frame}");
        assert!(frame.contains("(no matches)"), "{frame}");
        assert!(!frame.to_lowercase().contains("failed"), "{frame}");
        assert!(!frame.contains("PTY_SKILL_BODY"), "{frame}");
        assert!(!frame.contains("PTY_SKILL_REFERENCE"), "{frame}");
    }
    tui.resize(ROWS, 100);
    tui.send(CTRL_T);
    let expanded = tui.wait_until(
        |frame| frame.contains("PTY_SKILL_BODY") && frame.contains("PTY_SKILL_REFERENCE"),
        "expanded skill body and requested reference resource",
    );
    println!("=== grouped skill/native search expanded at 100x{ROWS} ===\n{expanded}");
    tui.send(ESC);
    tui.wait_for_screen("Ask anything");
    quit(tui);
    provider.assert_no_request();
}

#[cfg(unix)]
#[test]
fn shell_grep_no_match_is_compact_but_expansion_keeps_the_real_exit() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    fs::write(sandbox.project().join("evidence.txt"), "present\n").unwrap();
    let mut tui = start(&sandbox, "Check an empty shell search.");
    provider.request_showing(|| tui.screen()).tool(
        "shell-no-matches",
        "shell",
        &json!({"command": "grep absent evidence.txt"}),
    );
    let completed = provider.request_showing(|| tui.screen());
    assert!(last_tool_content(&completed.body).contains("exit code 1"));
    completed.text("Shell exploration checked.");
    tui.wait_for_screen("Shell exploration checked.");
    tui.wait_for_screen("Enter: send | Shift+Tab: mode");

    for cols in [100, 60, 40] {
        let frame = compact_frame(&mut tui, cols);
        println!("=== shell grep no-match compact at {cols}x{ROWS} ===\n{frame}");
        assert!(frame.contains("Explored"), "{frame}");
        assert!(frame.contains("Search absent in"), "{frame}");
        assert!(frame.contains("evidence.txt"), "{frame}");
        assert!(frame.contains("(no matches)"), "{frame}");
        assert!(!frame.to_lowercase().contains("failed"), "{frame}");
        assert!(!frame.contains("exit 1"), "{frame}");
    }
    for cols in [100, 60, 40] {
        tui.resize(ROWS, cols);
        tui.send(CTRL_T);
        let expanded = tui.wait_until(
            |frame| frame.contains("✗ (1)") && frame.contains("grep absent evidence.txt"),
            "expanded search preserves exit 1 and the actual command",
        );
        println!("=== shell grep no-match expanded at {cols}x{ROWS} ===\n{expanded}");
        tui.send(ESC);
        tui.wait_for_screen("Ask anything");
    }
    quit(tui);
    provider.assert_no_request();
}

#[cfg(unix)]
#[test]
fn real_search_errors_and_non_search_exit_one_remain_visible() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = start(&sandbox, "Check real shell failures.");
    provider.request_showing(|| tui.screen()).tool(
        "search-error",
        "shell",
        &json!({"command": "grep absent missing.txt"}),
    );
    let search = provider.request_showing(|| tui.screen());
    let diagnostic = last_tool_content(&search.body);
    assert!(diagnostic.contains("exit code 2"), "{diagnostic}");
    assert!(diagnostic.contains("missing.txt"), "{diagnostic}");
    assert!(diagnostic.contains("No such file"), "{diagnostic}");
    search.tool("non-search-error", "shell", &json!({"command": "false"}));
    let non_search = provider.request_showing(|| tui.screen());
    assert!(last_tool_content(&non_search.body).contains("exit code 1"));
    non_search.text("Real failures checked.");
    tui.wait_for_screen("Real failures checked.");
    tui.wait_for_screen("Enter: send | Shift+Tab: mode");

    for cols in [100, 60, 40] {
        let frame = compact_frame(&mut tui, cols);
        println!("=== real failures compact at {cols}x{ROWS} ===\n{frame}");
        assert!(frame.contains("Explored · 1 failed"), "{frame}");
        assert!(frame.contains("Search absent in"), "{frame}");
        assert!(frame.contains("missing.txt"), "{frame}");
        let folded = frame.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(folded.contains("exit 2"), "{frame}");
        assert!(frame.contains("Ran false"), "{frame}");
        assert!(frame.contains("exit 1"), "{frame}");
        assert!(!frame.contains("(no matches)"), "{frame}");
    }
    for cols in [100, 60, 40] {
        tui.resize(ROWS, cols);
        tui.send(CTRL_T);
        let expanded = tui.wait_until(
            |frame| {
                let folded = frame.split_whitespace().collect::<Vec<_>>().join(" ");
                frame.contains("✗ (2)")
                    && frame.contains("✗ (1)")
                    && frame.contains("grep:")
                    && folded.contains("No such file")
            },
            "expanded real failures preserve exit codes and grep diagnostic",
        );
        println!("=== real failures expanded at {cols}x{ROWS} ===\n{expanded}");
        tui.send(ESC);
        tui.wait_for_screen("Ask anything");
    }
    quit(tui);
    provider.assert_no_request();
}

#[test]
fn mixed_native_read_failure_stays_compact_and_expands_successful_content() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    fs::write(
        sandbox.project().join("existing.txt"),
        "NATIVE_READ_SUCCESS\n",
    )
    .unwrap();
    let mut tui = start(&sandbox, "Read an existing file and a missing file.");
    provider.request_showing(|| tui.screen()).tool(
        "mixed-read",
        "read_file",
        &json!({"paths": ["existing.txt", "missing.txt"]}),
    );
    let completed = provider.request_showing(|| tui.screen());
    let canonical = last_tool_content(&completed.body);
    for token in ["NATIVE_READ_SUCCESS", "missing.txt", "No such file"] {
        assert!(canonical.contains(token), "{canonical}");
    }
    completed.text("Mixed read checked.");
    tui.wait_for_screen("Mixed read checked.");
    tui.wait_for_screen("Enter: send | Shift+Tab: mode");

    for cols in [100, 60, 40] {
        let frame = compact_frame(&mut tui, cols);
        println!("=== mixed native read compact at {cols}x{ROWS} ===\n{frame}");
        let folded = frame.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(frame.contains("Read files:"), "{frame}");
        assert!(folded.contains("1 read, 1 failed"), "{frame}");
        assert!(frame.contains("missing.txt"), "{frame}");
        assert!(!frame.contains("NATIVE_READ_SUCCESS"), "{frame}");
    }
    for cols in [100, 60, 40] {
        tui.resize(ROWS, cols);
        tui.send(CTRL_T);
        let expanded = tui.wait_until(
            |frame| {
                let folded = frame.split_whitespace().collect::<Vec<_>>().join(" ");
                frame.contains("NATIVE_READ_SUCCESS")
                    && frame.contains("missing.txt")
                    && folded.contains("No such file")
            },
            "expanded mixed read preserves successful content and failure diagnostic",
        );
        println!("=== mixed native read expanded at {cols}x{ROWS} ===\n{expanded}");
        tui.send(ESC);
        tui.wait_for_screen("Ask anything");
    }
    quit(tui);
    provider.assert_no_request();
}

fn start(sandbox: &ProcessSandbox, prompt: &str) -> PtyProcess {
    let mut tui = PtyProcess::spawn(sandbox, &["--approve"], ROWS, 100);
    tui.wait_for_screen("offline");
    tui.type_text(prompt);
    tui.send(ENTER);
    tui
}

fn compact_frame(tui: &mut PtyProcess, cols: u16) -> String {
    tui.resize(ROWS, cols);
    // A draft edit provides a repaint barrier after resize, not just a match
    // against cells left over from the preceding geometry.
    let marker = format!("width-{cols}");
    tui.type_text(&marker);
    let frame = tui.wait_until(
        |frame| frame.contains(&marker),
        "compact exploration repainted at the requested width",
    );
    tui.send(b"\x15");
    tui.wait_until(
        |frame| !frame.contains(&marker),
        "cleared resize barrier draft",
    );
    frame
}

fn last_tool_content(body: &Value) -> &str {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|message| message["role"] == "tool")
        .and_then(|message| message["content"].as_str())
        .expect("canonical model-visible native tool result")
}

fn quit(mut tui: PtyProcess) {
    tui.wait_for_screen("Enter: send | Shift+Tab: mode");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("did not settle"), "{output}");
    assert!(!output.contains("cleanup timed out"), "{output}");
}
