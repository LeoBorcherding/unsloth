use std::fs;

use serde_json::{Value, json};

use super::process::{CTRL_C, ENTER, ProcessSandbox, PtyProcess};
use super::provider::ProviderServer;

const CTRL_K: &[u8] = b"\x0b";
const CTRL_L: &[u8] = b"\x0c";
const CTRL_T: &[u8] = b"\x14";
const ESC: &[u8] = b"\x1b";
const F3: &[u8] = b"\x1bOR";
const F4: &[u8] = b"\x1bOS";
const F6: &[u8] = b"\x1b[17~";

#[test]
fn dialog_family_preserves_palette_query_and_composer_draft_in_the_real_tui() {
    let sandbox = ProcessSandbox::offline("http://127.0.0.1:1/v1");
    let mut tui = start(&sandbox, 30, 100);
    tui.type_text("keep this draft");
    tui.wait_for_screen("keep this draft");
    tui.send(CTRL_K);
    tui.wait_for_screen("Commands");
    tui.type_text("sessions");
    let commands = tui.wait_until(
        |screen| screen.contains("/sessions") && screen.contains("sessions"),
        "command name and searchable description",
    );
    println!("=== commands at 100x30 ===\n{commands}");
    let screen = tui.screen_snapshot();
    let help_row = commands
        .lines()
        .position(|line| line.contains("Enter: send"))
        .map(|row| u16::try_from(row).unwrap())
        .expect("composer help behind commands");
    let key = (0..screen.size().1)
        .find_map(|col| {
            let cell = screen.cell(help_row, col).unwrap();
            (cell.contents() == "E").then_some(cell)
        })
        .unwrap();
    assert_eq!(key.fgcolor(), vt100::Color::Rgb(31, 35, 44));
    assert!(!key.bold());
    let border = screen.cell(help_row - 3, 1).unwrap();
    assert_eq!(border.contents(), "╭");
    assert_eq!(border.fgcolor(), vt100::Color::Rgb(31, 35, 44));
    tui.send(ENTER);
    tui.wait_for_screen("Sessions");
    tui.send(ESC);
    tui.wait_until(
        |screen| screen.contains("Commands") && screen.contains("sessions"),
        "the original palette query after dismissing Sessions",
    );
    tui.send(CTRL_L);
    tui.type_text("model");
    tui.wait_for_screen("/model");
    tui.send(ENTER);
    tui.wait_for_screen("Models");
    tui.send(ESC);
    tui.wait_until(
        |screen| screen.contains("Commands") && screen.contains("model"),
        "the original palette query after dismissing Models",
    );
    tui.send(ESC);
    tui.wait_until(
        |screen| screen.contains("keep this draft") && !screen.contains("Commands"),
        "unchanged composer draft",
    );
    quit(tui);
}

#[test]
fn models_hide_unhide_persist_and_reflow_in_the_real_tui() {
    let provider = ProviderServer::start();
    let sandbox = model_sandbox(provider.base_url());
    let mut tui = start(&sandbox, 32, 120);
    tui.type_text("/model");
    tui.send(ENTER);
    tui.wait_for_screen("Models");
    tui.wait_for_screen("offline");
    for (rows, cols) in [(32, 120), (30, 100), (24, 80), (18, 60), (12, 40)] {
        tui.resize(rows, cols);
        tui.send(CTRL_L);
        tui.type_text("offline");
        let frame = tui.wait_until(
            |screen| dialog_query_is_painted(screen, "offline", cols, 104),
            "model search, identity, and footer at the new size",
        );
        println!("=== models at {cols}x{rows} ===\n{frame}");
    }
    tui.resize(30, 100);
    tui.send(CTRL_L);
    tui.type_text("offline");
    tui.wait_for_screen("offline");
    tui.send(CTRL_T);
    tui.wait_for_screen("Hidden from selection");
    assert_hidden(&sandbox, true);
    let settings = read_settings(&sandbox);
    assert_eq!(settings["defaultModel"], "offline");
    assert_eq!(settings["defaultProvider"], "process-test");
    tui.send(F4);
    tui.wait_until(
        |screen| screen.contains('○') && screen.contains("offline") && screen.contains("hidden"),
        "the revealed hidden model row",
    );
    let selected = tui.screen_snapshot();
    let circle = cell_containing(&selected, "○");
    assert!(!circle.dim(), "selected hidden circle must not be dim");
    println!("=== selected hidden model ===\n{}", selected.contents());
    tui.send(ENTER);
    tui.wait_for_screen("Hidden model");
    assert_hidden(&sandbox, true);
    tui.send(CTRL_T);
    tui.wait_until(
        |screen| screen.contains('●') && screen.contains("Visible in selection again."),
        "the unhidden model row",
    );
    assert_hidden(&sandbox, false);
    tui.send(F3);
    tui.wait_until(
        |screen| screen.contains("process-test/offline") && screen.contains("↑↓ scroll"),
        "full model details, not just the existing ID band",
    );
    println!("=== model details ===\n{}", tui.screen());
    tui.send(ESC);
    tui.wait_for_screen("Ctrl+T");
    tui.send(ESC);
    tui.wait_until(
        |screen| !screen.contains("Models"),
        "model dialog dismissed",
    );
    tui.type_text("/model");
    tui.send(ENTER);
    tui.wait_until(
        |screen| screen.contains("Models") && screen.contains('●') && screen.contains("offline"),
        "persisted visibility on reopening the model dialog",
    );
    tui.resize(7, 30);
    tui.wait_for_screen("Terminal too small");
    tui.send(CTRL_T);
    assert_hidden(&sandbox, false);
    tui.resize(12, 40);
    tui.wait_for_screen("Models");
    tui.send(ESC);
    quit(tui);
}

#[test]
fn sessions_search_details_and_narrow_frames_use_the_existing_projection() {
    let sandbox = ProcessSandbox::offline("http://127.0.0.1:1/v1");
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let session_dir = sandbox
        .agent_dir()
        .join("sessions")
        .join(mimir_memory::sanitize_session_cwd(sandbox.project()));
    let memory = mimir_memory::JsonlSessionStore::with_cwd(session_dir, sandbox.project());
    let id = "saved-dialog-session-with-a-complete-untruncated-identity";
    let mut answer = mimir_types::Message::assistant("Saved dialog answer");
    let mimir_types::Message::Assistant(assistant) = &mut answer else {
        unreachable!()
    };
    assistant.request_token_anchor = Some(Box::new(mimir_types::RequestTokenAnchor {
        provider_id: Some("test".into()),
        model_id: Some("test-model".into()),
        local_accounting: None,
        confirmed_prompt_tokens: 42_000,
        local_prompt_tokens: 0,
        local_messages_tokens: 0,
    }));
    runtime
        .block_on(memory.append_entries(
            id,
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(mimir_types::Message::user(format!(
                    "Polish café provider discovery {}",
                    "with a long title ".repeat(12)
                ))),
                mimir_memory::SessionAppendItem::Message(answer),
            ],
        ))
        .unwrap();
    let mut tui = start(&sandbox, 30, 100);
    tui.type_text("/sessions");
    tui.send(ENTER);
    tui.wait_for_screen("Polish café provider discovery");
    assert!(!tui.screen().contains("tokens at last request"));
    tui.send(F3);
    tui.wait_until(
        |screen| screen.contains(id) && screen.contains("↑↓ scroll"),
        "session details body, not just the existing ID band",
    );
    println!("=== full session metadata ===\n{}", tui.screen());
    let details = tui.wait_until(
        |screen| screen.contains("42k tokens at last request"),
        "last recorded request context in session details",
    );
    let title_row = details
        .lines()
        .position(|row| row.contains("Title"))
        .unwrap();
    let detail_rows = details.lines().collect::<Vec<_>>();
    assert!(detail_rows[title_row].contains("..."), "{details}");
    assert!(
        detail_rows[title_row + 1].contains("Session ID"),
        "{details}"
    );
    for (rows, cols) in [(24, 80), (18, 60), (12, 40)] {
        tui.resize(rows, cols);
        tui.send(b"\x1b[B\x1b[A");
        let frame = tui.wait_until(
            |screen| {
                screen.contains("↑↓ scroll")
                    && screen.contains("Session ID")
                    && screen.contains("Title")
                    && dialog_query_is_painted(screen, "", cols, 88)
            },
            "session detail repaint after resize",
        );
        println!("=== session details at {cols}x{rows} ===\n{frame}");
        let rows = frame.lines().collect::<Vec<_>>();
        let title = rows.iter().position(|row| row.contains("Title")).unwrap();
        assert!(rows[title].contains("..."), "{frame}");
        assert!(rows[title + 1].contains("Session ID"), "{frame}");
    }
    tui.send(b"\x1b[6~");
    let context = tui.wait_until(
        |screen| screen.contains("Context") && screen.contains("42k tokens"),
        "recorded context remains reachable by scrolling narrow details",
    );
    println!("=== narrow session context ===\n{context}");
    tui.send(ESC);
    tui.wait_for_screen("F5 reload");
    for (rows, cols) in [(30, 100), (24, 80), (18, 60), (12, 40)] {
        tui.resize(rows, cols);
        tui.send(CTRL_L);
        tui.type_text("café");
        let frame = tui.wait_until(
            |screen| dialog_query_is_painted(screen, "café", cols, 88),
            "session search and footer at the new size",
        );
        println!("=== sessions at {cols}x{rows} ===\n{frame}");
    }
    tui.send(CTRL_L);
    tui.type_text("not-a-session");
    tui.wait_for_screen("No matches");
    tui.send(ESC);
    quit(tui);
}

#[test]
fn command_palette_remains_usable_while_the_provider_is_waiting() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = start(&sandbox, 30, 100);
    tui.type_text("Hold a response while I inspect commands.");
    tui.send(ENTER);
    let routing = provider.request_showing(|| tui.screen());
    assert!(
        routing.body["messages"]
            .to_string()
            .contains("Mimir's mode router")
    );
    routing.text("MODE: [CODE]");
    let request = provider.request_showing(|| tui.screen());
    assert!(
        !request.body["messages"]
            .to_string()
            .contains("Mimir's mode router")
    );
    tui.send(CTRL_K);
    tui.wait_for_screen("Commands");
    let frame = tui.screen();
    println!("=== command palette during provider work ===\n{frame}");
    assert!(
        !frame.contains("/new"),
        "idle-only commands must be absent:\n{frame}"
    );
    tui.send(ESC);
    tui.wait_until(
        |screen| !screen.contains("Commands"),
        "palette dismissed without interruption",
    );
    request.text("PROVIDER_CONTINUED_AFTER_PALETTE");
    tui.wait_for_screen("PROVIDER_CONTINUED_AFTER_PALETTE");
    quit(tui);
}
#[test]
fn custom_provider_edit_and_useful_model_details_stay_inline() {
    let provider = ProviderServer::start();
    let sandbox = model_sandbox(provider.base_url());
    let models_path = sandbox.agent_dir().join("models.json");
    let mut models: Value = serde_json::from_slice(&fs::read(&models_path).unwrap()).unwrap();
    let mut custom = models["providers"]["process-test"].clone();
    custom["name"] = json!("Local café");
    models["providers"]["custom-local"] = custom;
    fs::write(&models_path, models.to_string()).unwrap();
    let original = fs::read(&models_path).unwrap();
    let mut tui = start(&sandbox, 24, 80);
    tui.type_text("/model");
    tui.send(ENTER);
    tui.wait_for_screen("Models");
    tui.type_text("Local café");
    tui.send(b"\t");
    tui.wait_for_screen("F6 edit");
    for (rows, cols) in [(24, 80), (12, 40)] {
        tui.resize(rows, cols);
        tui.send(F6);
        let frame = tui.wait_until(
            |screen| {
                screen.contains("Models › Edit")
                    && screen.contains("save")
                    && screen.contains("Local café")
            },
            "inline prefilled edit form",
        );
        println!("=== custom edit at {cols}x{rows} ===\n{frame}");
        assert!(frame.contains("Local café"));
        assert!(
            !frame.contains("F4 hidden"),
            "setup must not advertise hidden-model actions"
        );
        assert!(
            !frame.contains("F3 detail"),
            "setup must not advertise browsing actions"
        );
        tui.type_text(" changed");
        tui.send(ESC);
        tui.wait_until(
            |screen| screen.contains("> Local café") && !screen.contains("Models › Edit"),
            "edit Back restores provider search",
        );
        assert_eq!(fs::read(&models_path).unwrap(), original);
        assert!(!sandbox.agent_dir().join("auth.json").exists());
    }
    tui.resize(24, 80);
    tui.send(CTRL_L);
    tui.type_text("Another");
    tui.send(b"\t");
    tui.wait_until(
        |screen| screen.contains("→ ● Another") && screen.contains("F3 detail"),
        "model limits have a details action",
    );
    tui.send(F3);
    let frame = tui.wait_until(
        |screen| screen.contains("128k tokens") && screen.contains("↑↓ scroll"),
        "useful model context limit",
    );
    println!("=== useful model details ===\n{frame}");
    assert!(!frame.contains("Visibility"));
    assert!(!frame.contains("F4 hidden"));
    assert!(!frame.contains("Current"));
    assert!(!frame.contains("Default"));
    tui.send(ESC);
    tui.send(ESC);
    quit(tui);
}

#[test]
fn model_selection_and_setup_back_stay_in_one_real_dialog() {
    let provider = ProviderServer::start();
    let sandbox = model_sandbox(provider.base_url());
    let mut tui = start(&sandbox, 30, 100);
    tui.type_text("/model");
    tui.send(ENTER);
    tui.wait_until(
        |screen| {
            screen.contains("Another café model") && dialog_query_is_painted(screen, "", 100, 104)
        },
        "complete model inventory frame",
    );
    println!("=== model inventory before search ===\n{}", tui.screen());
    tui.type_text("Another");
    tui.wait_until(
        |screen| dialog_query_is_painted(screen, "Another", 100, 104),
        "the alternate model query",
    );
    tui.send(ENTER);
    tui.wait_until(
        |screen| !screen.contains("Models") && screen.contains("another"),
        "successful explicit alternate-model selection",
    );
    assert_eq!(read_settings(&sandbox)["defaultModel"], "another");
    tui.type_text("/model");
    tui.send(ENTER);
    tui.wait_for_screen("Another café model");
    assert!(tui.screen().lines().any(|row| row.contains("Another café")
        && row.contains("current")
        && row.contains("default")));
    tui.type_text("Anthropic");
    tui.wait_until(
        |screen| dialog_query_is_painted(screen, "Anthropic", 100, 104),
        "cross-provider search",
    );
    tui.send(b"\t");
    tui.wait_for_screen("→ Anthropic");
    tui.send(ENTER);
    tui.wait_for_screen("Anthropic API key");
    tui.resize(12, 40);
    tui.wait_until(
        |screen| {
            screen.contains("Anthropic API key")
                && screen
                    .lines()
                    .any(|row| row.starts_with('╭') && row.ends_with('╮'))
        },
        "narrow inline API-key form",
    );
    println!("=== inline setup at 40x12 ===\n{}", tui.screen());
    tui.type_text("synthetic-unsaved-key");
    tui.wait_for_screen("synthetic-unsaved-key");
    assert!(!sandbox.agent_dir().join("auth.json").exists());
    tui.send(ESC);
    tui.wait_until(
        |screen| screen.contains("> Anthropic") && !screen.contains("API key"),
        "Back restores the browsing query, not another window",
    );
    tui.send(CTRL_L);
    tui.wait_for_screen("→ Anthropic");
    assert!(!sandbox.agent_dir().join("auth.json").exists());
    tui.send(ESC);
    quit(tui);
}

fn start(sandbox: &ProcessSandbox, rows: u16, cols: u16) -> PtyProcess {
    let tui = PtyProcess::spawn(sandbox, &["--no-approve"], rows, cols);
    tui.wait_for_screen("offline");
    tui
}

#[test]
fn dialog_frame_and_chat_borders_emit_dim_colors_at_normal_and_narrow_sizes() {
    let provider = ProviderServer::start();
    let sandbox = model_sandbox(provider.base_url());
    let mut tui = start(&sandbox, 30, 100);
    for (command, title, normal_width, narrow_width) in [
        ("", "Commands", 76, 40),
        ("/model", "Models", 96, 40),
        ("/sessions", "Sessions", 88, 40),
        ("/extensions", "Hooks", 94, 38),
        ("/stats", "Usage statistics", 96, 38),
    ] {
        tui.resize(30, 100);
        if command.is_empty() {
            tui.send(CTRL_K);
        } else {
            tui.type_text(command);
            tui.send(ENTER);
        }
        tui.wait_for_screen(title);
        for (rows, cols, width) in [(30, 100, normal_width), (12, 40, narrow_width)] {
            tui.resize(rows, cols);
            tui.send(CTRL_L);
            let frame = tui.wait_until(
                |screen| screen.contains(title) && dialog_border_is_painted(screen, width),
                "complete dialog border after resize",
            );
            println!("=== dim borders {title} at {cols}x{rows} ===\n{frame}");
            let screen = tui.screen_snapshot();
            let mut rules = 0;
            for row in 0..rows {
                for col in 0..cols {
                    let cell = screen.cell(row, col).unwrap();
                    if matches!(
                        cell.contents(),
                        "╭" | "╮" | "╰" | "╯" | "─" | "│" | "├" | "┤" | "┬" | "┴" | "┼"
                    ) {
                        rules += 1;
                        assert!(
                            matches!(
                                cell.fgcolor(),
                                vt100::Color::Rgb(76, 86, 106) | vt100::Color::Rgb(31, 35, 44)
                            ),
                            "{title} at {cols}x{rows}: bright rule at {row},{col}, {:?}, color {:?}\n{frame}",
                            cell.contents(),
                            cell.fgcolor()
                        );
                    }
                }
            }
            assert!(rules > 20, "must inspect actual frame rules");
        }
        tui.send(ESC);
        tui.wait_until(|screen| !screen.contains(title), "dialog closed");
    }
    quit(tui);
}

fn model_sandbox(base_url: &str) -> ProcessSandbox {
    let sandbox = ProcessSandbox::offline(base_url);
    let path = sandbox.agent_dir().join("models.json");
    let mut models: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    models["providers"]["process-test"]["models"]["another"] = json!({
        "name": "Another café model", "limit": {"context": 128_000}, "input": ["text"]
    });
    fs::write(path, models.to_string()).unwrap();
    sandbox
}

fn dialog_border_is_painted(screen: &str, expected_width: u16) -> bool {
    [('╭', '╮'), ('╰', '╯')].into_iter().all(|(left, right)| {
        screen.lines().any(|line| {
            line.match_indices(left).any(|(start, _)| {
                line.match_indices(right).any(|(end, _)| {
                    end > start
                        && ratatui::text::Span::raw(&line[start..end + right.len_utf8()]).width()
                            == usize::from(expected_width)
                        && line[start + left.len_utf8()..end]
                            .chars()
                            .all(|ch| ch == '─')
                })
            })
        })
    })
}

fn dialog_query_is_painted(screen: &str, query: &str, cols: u16, desired_width: u16) -> bool {
    let expected_width = desired_width.min(cols - if cols > 60 { 4 } else { 0 });
    dialog_border_is_painted(screen, expected_width)
        && screen
            .lines()
            .any(|line| line.contains(&format!("> {query}")))
        && screen.contains("Esc")
}

fn read_settings(sandbox: &ProcessSandbox) -> Value {
    serde_json::from_slice(&fs::read(sandbox.agent_dir().join("settings.json")).unwrap()).unwrap()
}

fn assert_hidden(sandbox: &ProcessSandbox, expected: bool) {
    let settings = read_settings(sandbox);
    let hidden = settings["hiddenModels"]["process-test"]
        .as_array()
        .is_some_and(|models| models.iter().any(|model| model == "offline"));
    assert_eq!(hidden, expected, "actual persisted settings: {settings}");
}

fn cell_containing<'a>(screen: &'a vt100::Screen, token: &str) -> &'a vt100::Cell {
    let (rows, cols) = screen.size();
    for row in 0..rows {
        for col in 0..cols {
            let cell = screen.cell(row, col).unwrap();
            if cell.contents() == token {
                return cell;
            }
        }
    }
    panic!("missing {token:?}:\n{}", screen.contents());
}

fn quit(mut tui: PtyProcess) {
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert!(!output.contains("did not settle"), "{output}");
}
