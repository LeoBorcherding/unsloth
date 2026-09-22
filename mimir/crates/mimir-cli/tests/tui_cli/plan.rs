use std::{fs, path::Path};

use serde_json::json;

use super::{
    process::{
        CTRL_C, ENTER, ProcessSandbox, PtyProcess, assert_durable_session_invariants,
        canonical_session_files,
    },
    provider::Provider,
};

const CTRL_P: &[u8] = b"\x10";

#[test]
fn plan_review_returns_from_expanded_transcript_without_losing_actions() {
    let provider = Provider::start();
    let sandbox = ProcessSandbox::offline(&provider.base_url());
    let mut tui = start_plan_mode(&sandbox);
    tui.type_text("Prepare a reviewable plan.");
    tui.send(ENTER);
    provider
        .request(&tui)
        .tool("submitted", "submit", &proposal("pty-review"));
    let submitted = wait_for_inline_review(&tui, "Plan ready: pty-review");

    tui.send(b"\x14"); // Ctrl+T expands the transcript, not the plan document.
    let expanded = tui.wait_until(
        |screen| {
            screen.contains("Transcript for the latest response")
                && screen.contains("Ctrl+N to show more")
                && !screen.contains("Choose next action")
                && plan_card_is_painted(screen, "Plan ready: pty-review")
        },
        "expanded transcript with complete plan card",
    );
    assert_eq!(
        card(&expanded, "Plan ready:"),
        card(&submitted, "Plan ready:")
    );
    assert!(!expanded.contains("REQUIREMENTS_FULL_BODY"));
    tui.send(b"\x1b");
    let restored = wait_for_inline_review(&tui, "Plan ready: pty-review");
    assert_card(&restored, "Plan ready: pty-review");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert_durable_session_invariants(&sandbox);
}

#[test]
fn plan_review_is_bounded_and_full_tabs_refinement_and_save_remain_operable() {
    let provider = Provider::start();
    let sandbox = ProcessSandbox::offline(&provider.base_url());
    let mut tui = start_plan_mode(&sandbox);
    tui.type_text("Prepare a reviewable plan.");
    tui.send(CTRL_P);
    tui.send(ENTER);
    provider
        .request(&tui)
        .tool("submitted", "submit", &proposal("pty-review"));
    let submitted = wait_for_inline_review(&tui, "Plan ready: pty-review");
    eprintln!("\n--- submitted plan review, 100x60 ---\n{submitted}");

    let after_full_view = inspect_full_plan_tabs_and_resize(&mut tui);

    // Three tabs move through the three choices and into the refinement prompt.
    tui.send(b"\t\t\t");
    tui.type_text("Refine the existing artifact without starting implementation.");
    tui.send(ENTER);
    let refinement = provider.request(&tui);
    assert!(
        refinement.body["messages"]
            .to_string()
            .contains("Refine the existing artifact")
    );
    // Related refinement edits/resubmits the referenced artifact, not a new
    // structured proposal (which intentionally creates another plan).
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
        original.replace("REQUIREMENTS_FULL_BODY", "REQUIREMENTS_UPDATED_BODY"),
    )
    .unwrap();
    refinement.tool(
        "updated",
        "submit",
        &json!({"name":"", "proposal":[], "delivery_plan":[]}),
    );
    let updated = wait_for_inline_review(&tui, "Plan updated: pty-review");
    eprintln!("\n--- updated plan review, 100x60 ---\n{updated}");

    // Save-and-stop remains the second action, not an implementation request.
    tui.send(b"\t");
    tui.send(ENTER);
    wait_for_saved_plan(&tui);
    tui.send(CTRL_P);
    // Full view retains the previously selected delivery tab across save.
    tui.wait_for_screen("DELIVERY_BODY_1");
    tui.send(b"\t");
    tui.wait_for_screen("REQUIREMENTS_UPDATED_BODY");
    tui.send(CTRL_P);
    let saved = wait_for_saved_plan(&tui);
    eprintln!("\n--- saved plan after full-view roundtrip, 100x60 ---\n{saved}");
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    assert_saved_without_implementation(&sandbox, artifact);
    assert!(
        !saved.contains("Submit plan"),
        "settled saved plan:\n{saved}"
    );

    assert_eq!(
        card(&after_full_view, "Plan ready:"),
        card(&submitted, "Plan ready:")
    );
    assert_card(&submitted, "Plan ready: pty-review");
    assert_card(&updated, "Plan updated: pty-review");
    assert_eq!(
        updated.matches("Plan ready: pty-review").count(),
        1,
        "{updated}"
    );
    assert_eq!(
        updated.matches("Plan updated: pty-review").count(),
        1,
        "{updated}"
    );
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
    let narrow = resize_full_plan(tui, 35, 70);
    eprintln!("\n--- full plan delivery tab, 70x35 ---\n{narrow}");
    let wide = resize_full_plan(tui, 60, 100);
    eprintln!("\n--- full plan delivery tab, 100x60 ---\n{wide}");
    tui.send(CTRL_P);
    let inline = wait_for_inline_review(tui, "Plan ready: pty-review");
    eprintln!("\n--- inline plan after full-view roundtrip, 100x60 ---\n{inline}");
    inline
}

fn resize_full_plan(tui: &mut PtyProcess, rows: u16, cols: u16) -> String {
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
    )
}

fn plan_card_is_painted(screen: &str, heading: &str) -> bool {
    screen
        .lines()
        .skip_while(|line| !line.contains(heading))
        .take(17)
        .any(|line| line.contains("Ctrl+P to view full plan"))
}

fn wait_for_inline_review(tui: &PtyProcess, heading: &str) -> String {
    tui.wait_until(
        |screen| {
            plan_card_is_painted(screen, heading)
                && screen.contains("Choose next action")
                && screen.contains("Confirm and implement")
                && screen.contains("3. View entire plan Ctrl+P")
                && !screen.contains("DELIVERY_BODY_1")
                && !screen.contains("Back to the chat Ctrl+P")
                && !screen.contains("Transcript for the latest response")
        },
        &format!("complete inline review for {heading}"),
    )
}

fn wait_for_saved_plan(tui: &PtyProcess) -> String {
    tui.wait_until(
        |screen| {
            plan_card_is_painted(screen, "Plan ready: pty-review")
                && plan_card_is_painted(screen, "Plan updated: pty-review")
                && screen.contains("Ask anything")
                && screen.contains("Enter: send | Shift+Tab: mode")
                && !screen.contains("Choose next action")
                && !screen.contains("Back to the chat Ctrl+P")
                && !screen.contains("REQUIREMENTS_UPDATED_BODY")
        },
        "complete saved-plan transcript and idle chat composer",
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
            .contains("REQUIREMENTS_UPDATED_BODY")
    );
}

fn proposal(name: &str) -> serde_json::Value {
    json!({
        "name":name,
        "proposal":[
            {"name":"Requirements", "content":"Make plan approval easier to review.\n\nREQUIREMENTS_FULL_BODY remains accessible only in the full plan."},
            {"name":"Testing", "content":"Run lifecycle and terminal checks.\n\nTESTING_FULL_BODY describes the complete verification approach."}
        ],
        "delivery_plan":(1..=7).map(|step| json!({
            "name":format!("Stage {step} {}", "a deliberately long delivery title ".repeat(5)),
            "description":format!("Outcome {step}: preserve observable behavior.\n\nDELIVERY_BODY_{step} {}", "Detailed instructions must never leak into the bounded review card. ".repeat(5))
        })).collect::<Vec<_>>()
    })
}

fn card(screen: &str, heading: &str) -> Vec<String> {
    let lines = screen.lines().collect::<Vec<_>>();
    let start = lines
        .iter()
        .position(|line| line.contains(heading))
        .unwrap_or_else(|| panic!("missing {heading:?}:\n{screen}"));
    let end = lines[start..]
        .iter()
        .position(|line| line.contains("Ctrl+P to view full plan"))
        .unwrap_or_else(|| panic!("missing full-view hint after {heading:?}:\n{screen}"));
    lines[start..=start + end]
        .iter()
        .map(|line| line.trim().to_string())
        .collect()
}

fn assert_card(screen: &str, heading: &str) {
    let rows = card(screen, heading);
    assert_eq!(rows.len(), 17, "bounded seven-step review: {rows:#?}");
    assert_eq!(rows[1], "Make plan approval easier to review.");
    assert_eq!(rows[2], "");
    assert_eq!(rows[3], "Delivery Plan");
    for step in 1..=5 {
        assert!(
            rows[2 * step + 2].starts_with(&format!("{step}. Stage {step} ")),
            "{rows:#?}"
        );
        assert_eq!(
            rows[2 * step + 3],
            format!("Outcome {step}: preserve observable behavior.")
        );
    }
    assert_eq!(rows[14], "… +2 steps");
    assert_eq!(rows[15], "Verification: Run lifecycle and terminal checks.");
    assert_eq!(rows[16], "Ctrl+P to view full plan");
    for detail in [
        "DELIVERY_BODY",
        "REQUIREMENTS_FULL_BODY",
        "TESTING_FULL_BODY",
    ] {
        assert!(!rows.join("\n").contains(detail));
    }
    assert!(screen.contains("Choose next action"), "{screen}");
    assert!(!screen.contains("Plan is ready"), "{screen}");
    // Review controls only appear after streaming settles; a receipt here is
    // committed duplicate chrome, not the transient running submit row.
    assert!(!screen.contains("Submit plan"), "{screen}");
}
