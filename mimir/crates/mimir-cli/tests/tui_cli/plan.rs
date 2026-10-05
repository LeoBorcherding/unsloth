use std::{fs, path::Path};

use super::{
    process::{
        CTRL_C, ENTER, ProcessSandbox, PtyProcess, assert_durable_session_invariants,
        canonical_session_files,
    },
    provider::ProviderServer,
};

const CTRL_P: &[u8] = b"\x10";

#[test]
fn plan_review_returns_from_expanded_transcript_without_losing_actions() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = start_plan_mode(&sandbox);
    tui.type_text("Prepare a reviewable plan.");
    tui.send(ENTER);
    provider
        .request_showing(|| tui.screen())
        .text(&answer(&plan_markdown("REQUIREMENTS_FULL_BODY")));
    let proposed = wait_for_inline_review(&tui);

    tui.send(b"\x14"); // Ctrl+T expands the transcript, not the plan document.
    let expanded = tui.wait_until(
        |screen| {
            screen.contains("Transcript for the latest response")
                && !screen.contains("Choose next action")
                && plan_card_is_painted(screen)
        },
        "expanded transcript with complete plan card",
    );
    assert_eq!(card(&expanded), card(&proposed));
    tui.send(b"\x1b");
    let restored = wait_for_inline_review(&tui);
    assert_card(&restored, "REQUIREMENTS_FULL_BODY");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn plan_review_full_tabs_revision_and_save_remain_operable() {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let mut tui = start_plan_mode(&sandbox);
    tui.type_text("Prepare a reviewable plan.");
    tui.send(CTRL_P);
    tui.send(ENTER);
    provider
        .request_showing(|| tui.screen())
        .text(&answer(&plan_markdown("REQUIREMENTS_FULL_BODY")));
    let proposed = wait_for_inline_review(&tui);
    let after_full_view = inspect_full_plan_tabs_and_resize(&mut tui);
    assert_eq!(card(&after_full_view), card(&proposed));

    // The user edits the saved plan; the revision request tells the model.
    let artifacts = fs::read_dir(sandbox.project().join(".mimir/plans"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "md"))
        .collect::<Vec<_>>();
    assert_eq!(artifacts.len(), 1);
    let artifact = &artifacts[0];
    let original = fs::read_to_string(artifact).unwrap();
    assert!(original.contains("REQUIREMENTS_FULL_BODY"));
    fs::write(
        artifact,
        original.replace("REQUIREMENTS_FULL_BODY", "REQUIREMENTS_EDITED_BODY"),
    )
    .unwrap();

    // Four tabs move through the four choices and into the revision prompt.
    tui.send(b"\t\t\t\t");
    tui.type_text("Keep my edit and tighten the plan.");
    tui.send(ENTER);
    let revision = provider.request_showing(|| tui.screen());
    let context = revision.body["messages"].to_string();
    assert!(context.contains("Keep my edit and tighten the plan"));
    assert!(
        context.contains("the user changed this file after it was last recorded"),
        "{context}"
    );
    revision.text(&answer(&plan_markdown("REQUIREMENTS_REVISED_BODY")));
    let revised = tui.wait_until(
        |screen| {
            screen.contains("Choose next action")
                && screen.matches(CARD_HEADER).count() == 2
                && plan_card_is_painted(screen)
        },
        "revised plan review",
    );
    // A revision under review replaces the same artifact.
    assert_eq!(
        fs::read_dir(sandbox.project().join(".mimir/plans"))
            .unwrap()
            .count(),
        1
    );
    assert!(
        fs::read_to_string(artifact)
            .unwrap()
            .contains("REQUIREMENTS_REVISED_BODY")
    );
    assert_card(&revised, "");

    // Save-and-stop is the third action, not an implementation request.
    tui.send(b"\t\t");
    tui.send(ENTER);
    let saved = wait_for_saved_plan(&tui);
    println!("=== saved plan composer ===\n{saved}");
    assert!(
        !saved.contains("Working"),
        "saved plan is still working:\n{saved}"
    );
    tui.send(CTRL_P);
    // The full view keeps the previously selected Delivery tab across save.
    tui.wait_for_screen("DELIVERY_BODY_1");
    tui.send(b"\t");
    tui.wait_for_screen("REQUIREMENTS_REVISED_BODY");
    tui.send(CTRL_P);
    wait_for_saved_plan(&tui);
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert_saved_without_implementation(&sandbox, artifact);
}

fn start_plan_mode(sandbox: &ProcessSandbox) -> PtyProcess {
    let mut tui = PtyProcess::spawn(sandbox, &["--approve"], 60, 100);
    tui.wait_for_screen("offline");
    // Shift+Tab paints the mode before its background transition settles and
    // rejects Enter meanwhile. /plan awaits configuration before painting Plan.
    tui.type_text("/plan ");
    tui.send(ENTER);
    tui.wait_until(
        |screen| {
            screen
                .lines()
                .any(|line| line.trim_end().ends_with(" Plan ╯"))
                && !screen.contains("/plan")
        },
        "settled plan mode after /plan",
    );
    tui
}

fn inspect_full_plan_tabs_and_resize(tui: &mut PtyProcess) -> String {
    tui.send(CTRL_P);
    tui.wait_for_screen("REQUIREMENTS_FULL_BODY");
    tui.send(b"\t");
    tui.wait_for_screen("TESTING_FULL_BODY");
    tui.send(b"\t");
    tui.wait_for_screen("DELIVERY_BODY_1");
    tui.wait_for_screen("Back to the chat Ctrl+P · Tab/←/→ tabs");
    resize_full_plan(tui, 35, 70);
    resize_full_plan(tui, 60, 100);
    tui.send(CTRL_P);
    wait_for_inline_review(tui)
}

fn resize_full_plan(tui: &mut PtyProcess, rows: u16, cols: u16) {
    let before = tui.screen();
    let footer = "Back to the chat Ctrl+P · Tab/←/→ tabs";
    let rows_below_footer = before
        .lines()
        .rev()
        .position(|line| line.contains(footer))
        .expect("full plan footer before resize");
    tui.resize(rows, cols);
    // The parser changes size immediately. The moved footer proves that the
    // application has actually repainted at the new terminal geometry.
    tui.wait_until(
        |screen| {
            screen.lines().count() == usize::from(rows)
                && screen.contains("DELIVERY_BODY_1")
                && screen
                    .lines()
                    .rev()
                    .nth(rows_below_footer)
                    .is_some_and(|line| line.contains(footer))
        },
        "full plan footer repainted at resized geometry",
    );
}

const CARD_HEADER: &str = "Plan  pty-review";
const CARD_FOOTER: &str = "Ctrl+P full plan";

/// The latest card is painted from its header through its first stage to its
/// footer, so a frame caught mid-repaint is not asserted on.
fn plan_card_is_painted(screen: &str) -> bool {
    let lines = screen.lines().collect::<Vec<_>>();
    lines
        .iter()
        .rposition(|line| line.contains(CARD_HEADER))
        .is_some_and(|start| {
            let mut rest = lines[start..].iter();
            rest.any(|line| line.contains("1. Stage 1"))
                && rest.any(|line| line.contains(CARD_FOOTER))
        })
}

fn wait_for_inline_review(tui: &PtyProcess) -> String {
    tui.wait_until(
        |screen| {
            plan_card_is_painted(screen)
                && screen.contains("Choose next action")
                && screen.contains("Confirm and implement")
                && screen.contains("2. Implement in a fresh context")
                && screen.contains("4. View entire plan Ctrl+P")
                && !screen.contains("Back to the chat Ctrl+P")
                && !screen.contains("Transcript for the latest response")
        },
        "complete inline review",
    )
}

fn wait_for_saved_plan(tui: &PtyProcess) -> String {
    tui.wait_until(
        |screen| {
            plan_card_is_painted(screen)
                && screen.contains("Ask anything")
                && screen.contains("Enter: send | Shift+Tab: mode")
                && !screen.contains("Choose next action")
                && !screen.contains("Back to the chat Ctrl+P")
        },
        "saved plan transcript and idle chat composer",
    )
}

fn assert_saved_without_implementation(sandbox: &ProcessSandbox, artifact: &Path) {
    assert_durable_session_invariants(sandbox);
    let sessions = canonical_session_files(sandbox);
    assert_eq!(sessions.len(), 1);
    let durable = fs::read_to_string(&sessions[0]).unwrap();
    let lifecycle = durable
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|entry| entry["type"] == "plan_lifecycle")
        .collect::<Vec<_>>();
    assert_eq!(
        lifecycle.last().unwrap()["payload"]["status"],
        "saved_stopped"
    );
    assert!(
        lifecycle
            .iter()
            .all(|entry| entry["payload"]["status"] != "implementing")
    );
    assert!(
        fs::read_to_string(artifact)
            .unwrap()
            .contains("REQUIREMENTS_REVISED_BODY")
    );
}

fn plan_markdown(requirements: &str) -> String {
    let stages = (1..=3)
        .map(|step| {
            format!(
                "### {step}. Stage {step}\nOutcome {step}: preserve observable behavior.\n\nDELIVERY_BODY_{step}"
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    format!(
        "# pty-review\n\n## Requirements\nMake plan approval easier to review.\n\n{requirements}\n\n## Testing\nRun lifecycle and terminal checks.\n\nTESTING_FULL_BODY describes the complete verification approach.\n\n## Delivery Plan\n\n{stages}"
    )
}

fn answer(markdown: &str) -> String {
    format!("Here is the plan.\n\n<proposed_plan>\n{markdown}\n</proposed_plan>")
}

/// The latest card's rows, from its header to its footer, without the rail.
fn card(screen: &str) -> Vec<String> {
    let lines = screen.lines().collect::<Vec<_>>();
    let start = lines
        .iter()
        .rposition(|line| line.contains(CARD_HEADER))
        .unwrap_or_else(|| panic!("missing plan card header:\n{screen}"));
    let end = lines[start..]
        .iter()
        .position(|line| line.contains(CARD_FOOTER))
        .unwrap_or_else(|| panic!("missing plan card footer:\n{screen}"));
    lines[start..=start + end]
        .iter()
        .map(|line| line.trim().trim_start_matches('▌').trim().to_string())
        .collect()
}

/// The card shows every Delivery stage in full, lists the other sections in
/// its footer, and keeps their bodies for the full view.
fn assert_card(screen: &str, hidden: &str) {
    let rows = card(screen);
    assert!(rows[0].ends_with("3 stages"), "{rows:#?}");
    let body = rows.join("\n");
    for step in 1..=3 {
        assert!(body.contains(&format!("{step}. Stage {step}")), "{rows:#?}");
        assert!(body.contains(&format!("Outcome {step}: preserve observable behavior.")));
        assert!(body.contains(&format!("DELIVERY_BODY_{step}")));
    }
    assert!(
        rows.last()
            .unwrap()
            .contains("Ctrl+P full plan  ·  Requirements · Testing"),
        "{rows:#?}"
    );
    for detail in ["TESTING_FULL_BODY", "Make plan approval easier to review."] {
        assert!(!body.contains(detail), "{rows:#?}");
    }
    if !hidden.is_empty() {
        assert!(!body.contains(hidden));
    }
    assert!(!screen.contains("proposed_plan"), "{screen}");
    assert!(screen.contains("Here is the plan."), "{screen}");
}
