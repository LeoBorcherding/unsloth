//! Genuine provider recording/replay scenarios driven through public frontends.
//!
//! This target intentionally fails when its required cassette/environment is
//! absent. Capture is explicit; ordinary execution is strict offline replay.

#[path = "support/process.rs"]
mod process;

use std::{
    any::Any,
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use mimir_test_support::{NormalizationRule, RecordingServer, ReplayServer, TransportOptions};
use process::{
    AcpProcess, CTRL_C, DOWN, ENTER, ProcessSandbox, PtyAction, PtyProcess, SHIFT_TAB,
    jsonl_records,
};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Family {
    Coding,
    PlanRevision,
    Delegation,
    Navigation,
    Compaction,
    GenerationCancellation,
    ToolCancellation,
    InteractiveExtensions,
}

#[derive(Clone, Copy, Debug)]
struct Profile {
    name: &'static str,
    provider: &'static str,
    model_fragment: &'static str,
    effort: &'static str,
}

#[derive(Clone, Copy, Debug)]
struct Scenario {
    family: Family,
    profile: Profile,
}

const PROFILES: [Profile; 3] = [
    Profile {
        name: "luna-high",
        provider: "chatgpt",
        model_fragment: "gpt-5.6-luna",
        effort: "high",
    },
    Profile {
        name: "glm-low",
        provider: "ollama-cloud",
        model_fragment: "glm-5.3-flash",
        effort: "low",
    },
    Profile {
        name: "glm-high",
        provider: "ollama-cloud",
        model_fragment: "glm-5.3-flash",
        effort: "high",
    },
];
const FAMILIES: [Family; 8] = [
    Family::Coding,
    Family::PlanRevision,
    Family::Delegation,
    Family::Navigation,
    Family::Compaction,
    Family::GenerationCancellation,
    Family::ToolCancellation,
    Family::InteractiveExtensions,
];

impl Scenario {
    fn id(self) -> String {
        format!("{}--{}", family_name(self.family), self.profile.name)
    }

    fn cassette(self) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/recordings")
            .join(self.profile.name)
            .join(format!("{}.json", family_name(self.family)))
    }
}

fn family_name(family: Family) -> &'static str {
    match family {
        Family::Coding => "coding",
        Family::PlanRevision => "plan-revision",
        Family::Delegation => "delegation",
        Family::Navigation => "navigation",
        Family::Compaction => "compaction",
        Family::GenerationCancellation => "generation-cancellation",
        Family::ToolCancellation => "tool-cancellation",
        Family::InteractiveExtensions => "interactive-extensions",
    }
}

fn scenarios() -> Vec<Scenario> {
    PROFILES
        .into_iter()
        .flat_map(|profile| {
            FAMILIES
                .into_iter()
                .map(move |family| Scenario { family, profile })
        })
        .collect()
}

#[test]
fn corpus_contract_is_eight_real_families_across_three_model_efforts() {
    let scenarios = scenarios();

    let manifest: Value = serde_json::from_str(include_str!("recordings/scenarios.json"))
        .expect("recording scenario manifest");
    assert_eq!(manifest["version"], 1);
    assert_eq!(
        manifest["baselineRevision"],
        "4b04d50b9609b4f1a7939643bc2c39722052e057"
    );
    assert_eq!(manifest["requiredScenarioCount"], 24);
    assert_eq!(manifest["profiles"].as_array().unwrap().len(), 3);
    assert_eq!(manifest["families"].as_array().unwrap().len(), 8);
    assert_eq!(scenarios.len(), 24);
    assert_eq!(
        scenarios
            .iter()
            .map(|scenario| scenario.id())
            .collect::<HashSet<_>>()
            .len(),
        24
    );
    for profile in PROFILES {
        assert_eq!(
            scenarios
                .iter()
                .filter(|scenario| scenario.profile.name == profile.name)
                .count(),
            8
        );
    }
}

#[test]
fn replay_sandbox_provisions_pinned_source_and_placeholder_auth_without_environment() {
    let sandbox = ProcessSandbox::replay_scenario(
        "http://127.0.0.1:43210",
        "chatgpt",
        "gpt-5.6-luna",
        "high",
    );
    let revision = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(sandbox.project())
        .output()
        .expect("read replay revision");
    assert!(revision.status.success());
    assert_eq!(
        String::from_utf8_lossy(&revision.stdout).trim(),
        "4b04d50b9609b4f1a7939643bc2c39722052e057"
    );
    let models: Value = serde_json::from_slice(
        &fs::read(sandbox.agent_dir().join("models.json")).expect("read replay catalog"),
    )
    .expect("parse replay catalog");
    assert_eq!(
        models["providers"]["chatgpt"]["baseUrl"],
        "http://127.0.0.1:43210"
    );
    let auth = fs::read_to_string(sandbox.agent_dir().join("auth.json"))
        .expect("read placeholder replay auth");
    assert!(auth.contains("replay-access-token"));
}

#[test]
fn recorded_frontend_scenarios() {
    let selected = std::env::var("MIMIR_SCENARIO").ok();
    let all = scenarios();
    let selected = match selected {
        Some(id) => vec![
            *all.iter()
                .find(|scenario| scenario.id() == id)
                .unwrap_or_else(|| {
                    panic!(
                        "unknown MIMIR_SCENARIO={id}; expected one of: {}",
                        all.iter()
                            .map(|scenario| scenario.id())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }),
        ],
        None => all,
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("build scenario runtime");
    for scenario in selected {
        runtime.block_on(run_recorded_scenario(scenario));
    }
}

async fn run_recorded_scenario(scenario: Scenario) {
    let mode = std::env::var("MIMIR_RECORD_MODE").unwrap_or_else(|_| "replay".to_string());
    let mut options = TransportOptions::default();
    options.normalization_rules.extend([
        NormalizationRule::new(
            "uuid",
            r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b",
        ),
        NormalizationRule::new("sandbox-root", r"/tmp/\.tmp[A-Za-z0-9]+"),
        // Wall clocks are not identities. Preserve bounded versus unbounded
        // execution and every progress/token count, not incidental elapsed time.
        NormalizationRule::replace(
            "execution-clock",
            r"- Time: [0-9hms ]+ elapsed; [0-9hms ]+ remaining",
            "- Time: <elapsed> elapsed; <remaining> remaining",
        ),
        NormalizationRule::replace(
            "observation-duration",
            r"(?P<prefix>#[0-9]+ r[0-9]+ [a-z_]+:[a-z_]+ )[0-9]+ms",
            "$prefix<duration>ms",
        ),
    ]);
    match mode.as_str() {
        "record" => {
            let upstream = std::env::var("MIMIR_RECORD_UPSTREAM")
                .expect("MIMIR_RECORD_UPSTREAM is required in record mode");
            let output = std::env::var_os("MIMIR_RECORD_CANDIDATE")
                .map(PathBuf::from)
                .unwrap_or_else(|| scenario.cassette().with_extension("candidate.json"));
            let recorder = RecordingServer::start(upstream, &output, options)
                .await
                .expect("start live transport recorder");
            let sandbox = ProcessSandbox::recording_scenario(
                &recorder.endpoint(),
                scenario.profile.provider,
                scenario.profile.model_fragment,
                scenario.profile.effort,
            );
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                exercise(scenario, &sandbox);
            }));
            let transport = recorder.finish().await;
            if let Err(payload) = result {
                preserve_capture_failure(scenario, &sandbox, &output, &payload);
                if let Err(error) = &transport {
                    eprintln!("failed capture also failed transport finalization: {error}");
                }
                std::panic::resume_unwind(payload);
            }
            transport.expect("finalize scrubbed recording");

            assert_cassette_contract(scenario, &output);
            assert!(output.exists(), "candidate cassette was not written");
        }
        "replay" => {
            let cassette = std::env::var_os("MIMIR_REPLAY_CASSETTE")
                .map_or_else(|| scenario.cassette(), PathBuf::from);
            assert!(
                cassette.is_file(),
                "required replay cassette is absent: {}\nCapture it explicitly with MIMIR_RECORD_MODE=record MIMIR_RECORD_AUTH_FILE=<read-only-auth-file> MIMIR_SCENARIO={} MIMIR_RECORD_UPSTREAM=<provider-base-url> cargo test -p mimir-cli --test recorded_sessions recorded_frontend_scenarios -- --exact --nocapture",
                cassette.display(),
                scenario.id()
            );

            assert_cassette_contract(scenario, &cassette);
            let replay = ReplayServer::start(&cassette, options)
                .await
                .expect("start strict offline replay");
            let sandbox = ProcessSandbox::replay_scenario(
                &replay.endpoint(),
                scenario.profile.provider,
                scenario.profile.model_fragment,
                scenario.profile.effort,
            );
            exercise(scenario, &sandbox);
            replay.finish().await.expect("consume complete cassette");
        }
        other => panic!("MIMIR_RECORD_MODE must be record or replay, got {other}"),
    }
}

fn exercise(scenario: Scenario, sandbox: &ProcessSandbox) {
    match scenario.family {
        Family::Coding => coding(scenario, sandbox),
        Family::PlanRevision => plan_revision(scenario, sandbox),
        Family::Delegation => delegation(scenario, sandbox),
        Family::Navigation => navigation(scenario, sandbox),
        Family::Compaction => compaction(scenario, sandbox),
        Family::GenerationCancellation => generation_cancellation(scenario, sandbox),
        Family::ToolCancellation => tool_cancellation(scenario, sandbox),
        Family::InteractiveExtensions => interactive_extensions(scenario, sandbox),
    }
    assert_durable_session_invariants(sandbox);
}

fn coding(scenario: Scenario, sandbox: &ProcessSandbox) {
    let output = sandbox.run(&[
        "run", "--approve", "--output", "jsonl", "--run-timeout-seconds", "900",
        "Investigate split UTF-8 handling in crates/mimir-provider/src/sse.rs. Read the implementation and tests, make the smallest warranted fix with a focused regression test, run the narrow provider test, and report exact evidence. Do not touch unrelated files.",
    ], None);
    assert!(
        output.status.success(),
        "headless coding failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let records = jsonl_records(&output.stdout);
    assert_model_identity(&records, scenario);
    assert!(
        records
            .iter()
            .any(|record| record["event"] == "tool_start" && record["name"] == "read_file")
    );
    assert!(records.iter().any(|record| record["event"] == "tool_end"
        && record["name"] == "shell"
        && record["is_error"] == false));
    let finished = records
        .iter()
        .filter(|record| record["event"] == "run_finished")
        .collect::<Vec<_>>();
    assert_eq!(
        finished.len(),
        1,
        "one terminal record required: {records:#?}"
    );
    assert_eq!(finished[0]["outcome"], "completed");
    assert!(
        finished[0]["usage"]["total_tokens"]
            .as_u64()
            .is_some_and(|tokens| tokens > 0)
    );
    assert!(
        sandbox
            .project()
            .join("crates/mimir-provider/src/sse.rs")
            .is_file()
    );
}

fn plan_revision(scenario: Scenario, sandbox: &ProcessSandbox) {
    let mut tui = PtyProcess::spawn(sandbox, &[], 36, 120);
    tui.execute(&[
        PtyAction::WaitFor(scenario.profile.model_fragment),
        PtyAction::WaitFor("Enter: send"),
        PtyAction::Type("/plan Investigate split UTF-8 SSE handling. Launch exactly two children: one implementation investigator and one test investigator. Submit a bounded implementation plan only."),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Esc: interrupt"),
        PtyAction::WaitFor("Implement"),
        PtyAction::AssertScreen("plan"),
        PtyAction::Resize { rows: 24, cols: 80 },
        PtyAction::WaitFor("Implement"),
        PtyAction::Resize { rows: 12, cols: 40 },
        PtyAction::WaitFor("Implement"),
        PtyAction::Resize { rows: 24, cols: 80 },
        PtyAction::WaitFor("Implement"),
        PtyAction::Type("Revise the plan: require a regression at every split point and preserve malformed-stream behavior."),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Esc: interrupt"),
        PtyAction::WaitFor("Implement"),
        PtyAction::Resize { rows: 40, cols: 140 },
        PtyAction::WaitFor("Implement"),
        // Plan review maps digit 1 to the first action (Implement), then Enter activates it.
        PtyAction::Key(SHIFT_TAB),
        PtyAction::Key(b"1"),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Esc: interrupt"),
        PtyAction::WaitFor("Enter: send"),
    ]);
    let screen = tui.screen();
    assert!(
        screen.contains("Enter: send"),
        "implementation did not settle:\n{screen}"
    );
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();
    let plans = collect_files(&sandbox.project().join(".mimir/plans"), "md");
    assert_eq!(
        plans.len(),
        1,
        "exactly one revised plan artifact: {plans:?}"
    );
    let plan = fs::read_to_string(&plans[0]).expect("read revised plan");
    assert!(
        plan.contains("split point") || plan.contains("split-point"),
        "revision absent: {plan}"
    );

    assert_plan_implementation_lifecycle(sandbox);
}

fn delegation(scenario: Scenario, sandbox: &ProcessSandbox) {
    let (mut acp, session) = acp_session(sandbox, false);
    acp.prompt(3, &session,
        "Launch exactly two children in parallel: one inspect crates/mimir-provider/src/sse.rs and one inspect its tests. Give non-overlapping read-only ownership, integrate both results, then continue the implementation child once with one related follow-up. Report worker and verification evidence.");
    let (response, updates) = acp.collect_response(3, &session);
    assert_eq!(response["result"]["stopReason"], "end_turn", "{response}");
    assert_model_cards(&updates, 3);
    assert_profile_visible(&serde_json::to_string(&updates).unwrap(), scenario);
    acp.finish();
    assert_delegation_lifecycle(sandbox);
}

fn navigation(_scenario: Scenario, sandbox: &ProcessSandbox) {
    let mut tui = PtyProcess::spawn(sandbox, &[], 36, 120);
    tui.execute(&[
        PtyAction::WaitFor("Enter: send"),
        PtyAction::Type("Read crates/mimir-provider/src/sse.rs and summarize the parser boundary in one sentence."),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Esc: interrupt"),
        PtyAction::WaitFor("Enter: send"),
        PtyAction::Type("Now identify the most relevant existing test."),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Esc: interrupt"),
        PtyAction::WaitFor("Enter: send"),
    ]);
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    tui.finish();

    let mut resumed = PtyProcess::spawn(sandbox, &[], 32, 100);
    resumed.execute(&[
        PtyAction::WaitFor("Enter: send"),
        PtyAction::Type("/resume"),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Sessions"),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Enter: send"),
        PtyAction::Type("/tree"),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Session Tree"),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Continue here"),
        PtyAction::WaitFor("Fork session"),
        PtyAction::Key(DOWN),
        PtyAction::Key(DOWN),
        PtyAction::Key(DOWN),
        PtyAction::AssertScreen("Fork session"),
        PtyAction::Key(ENTER),
        PtyAction::WaitFor("Enter: send"),
    ]);
    resumed.send(CTRL_C);
    resumed.send(CTRL_C);
    resumed.finish();
    let session_files = session_files(sandbox);
    assert!(
        session_files.len() >= 2,
        "fork did not create a distinct durable session: {session_files:?}"
    );
    let sessions = durable_jsonl(sandbox);
    assert!(
        sessions.contains("\"origin\":{"),
        "fork origin was not durable"
    );
}

fn compaction(_scenario: Scenario, sandbox: &ProcessSandbox) {
    let (mut acp, session) = acp_session(sandbox, false);
    acp.prompt(3, &session, "Inspect sse.rs and all focused SSE tests with real read_file calls. Explain complete tool-call/result relationships in detail so this turn contains substantial purposeful context.");
    let (first, first_updates) = acp.collect_response(3, &session);
    assert_eq!(first["result"]["stopReason"], "end_turn");
    assert_model_cards(&first_updates, 1);
    acp.prompt(4, &session, "/compress");
    let (compressed, updates) = acp.collect_response(4, &session);
    assert_eq!(compressed["result"]["stopReason"], "end_turn");
    let wire = serde_json::to_string(&updates).unwrap();
    assert!(
        wire.contains("Context compressed"),
        "compression was skipped: {wire}"
    );
    acp.prompt(5, &session, "Using the compressed findings, name the exact focused test command and why it preserves malformed-stream behavior.");
    let (continued, continuation) = acp.collect_response(5, &session);
    assert_eq!(continued["result"]["stopReason"], "end_turn");
    assert!(
        continuation
            .iter()
            .any(|update| update["sessionUpdate"] == "agent_message_chunk")
    );
    acp.finish();

    assert!(
        durable_entries(sandbox)
            .iter()
            .any(|entry| entry["type"] == "compaction" && entry["payload"]["trigger"] == "manual"),
        "manual compaction was not durably applied"
    );
}

fn generation_cancellation(_scenario: Scenario, sandbox: &ProcessSandbox) {
    let (mut acp, session) = acp_session(sandbox, false);
    acp.prompt(3, &session, "Investigate sse.rs thoroughly, but do not finish until you have read the implementation and tests.");
    let observed = acp.matching(|message| {
        message["method"] == "session/update"
            && message["params"]["sessionId"] == session
            && message["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
    });
    assert_eq!(
        observed["params"]["update"]["sessionUpdate"],
        "agent_message_chunk"
    );
    acp.notify("session/cancel", json!({"sessionId":session}));
    let cancelled = acp.response(3);
    assert_eq!(
        cancelled["result"]["stopReason"], "cancelled",
        "{cancelled}"
    );
    acp.prompt(
        4,
        &session,
        "Recovery check: respond with exactly RECOVERED_AFTER_CANCEL.",
    );
    let (recovered, updates) = acp.collect_response(4, &session);
    assert_eq!(recovered["result"]["stopReason"], "end_turn");
    let wire = serde_json::to_string(&updates).unwrap();
    assert!(wire.contains("RECOVERED_AFTER_CANCEL"));
    acp.finish();

    assert_cancelled_run(sandbox);
}

fn tool_cancellation(_scenario: Scenario, sandbox: &ProcessSandbox) {
    let (mut acp, session) = acp_session(sandbox, false);
    acp.prompt(3, &session, "Launch one child to run a focused cargo test for SSE and wait for its actual result before answering.");
    let started = acp.matching(|message| {
        message["method"] == "session/update"
            && message["params"]["update"]["sessionUpdate"] == "tool_call"
            && message["params"]["update"]["rawInput"]["operation"]["kind"] == "launch"
    });
    let tool_id = started["params"]["update"]["toolCallId"]
        .as_str()
        .expect("child launch tool identity")
        .to_string();
    let running = acp.matching(|message| {
        message["method"] == "session/update"
            && message["params"]["update"]["sessionUpdate"] == "tool_call_update"
            && message["params"]["update"]["toolCallId"] == tool_id
            && message["params"]["update"]["status"] == "in_progress"
    });
    assert_eq!(running["params"]["update"]["toolCallId"], tool_id);
    acp.notify("session/cancel", json!({"sessionId":session}));
    let cancelled = acp.response(3);
    assert_eq!(
        cancelled["result"]["stopReason"], "cancelled",
        "{cancelled}"
    );
    acp.prompt(4, &session, "After cancellation, inspect git status and report exactly whether the workspace remains usable.");
    let (recovered, updates) = acp.collect_response(4, &session);
    assert_eq!(recovered["result"]["stopReason"], "end_turn");
    assert_model_cards(&updates, 1);
    acp.finish();

    assert_cancelled_run(sandbox);
}

fn interactive_extensions(_scenario: Scenario, sandbox: &ProcessSandbox) {
    let skill = sandbox.agent_dir().join("skills/recorded-sse/SKILL.md");
    fs::create_dir_all(skill.parent().unwrap()).unwrap();
    fs::write(&skill, "---\nname: recorded-sse\ndescription: Inspect SSE parser tests\n---\nRead sse.rs before proposing a check.\n").unwrap();
    let (mut acp, session) = acp_session(sandbox, true);
    acp.prompt(3, &session, "Use the recorded-sse skill, then ask which regression scope to use before continuing. Offer 'Every UTF-8 split point' and 'One split point'.");
    let form = acp.matching(|message| message["method"] == "elicitation/create");
    assert_eq!(form["params"]["sessionId"], session);
    let schema = &form["params"]["requestedSchema"];
    assert!(
        schema["properties"].is_object(),
        "real form schema missing: {form}"
    );
    let first = schema["required"][0]
        .as_str()
        .expect("first required form field");
    acp.send_value(json!({"jsonrpc":"2.0","id":form["id"],"result":{"action":"accept","content":{first:"Every UTF-8 split point"}}}));
    let (response, updates) = acp.collect_response(3, &session);
    assert_eq!(response["result"]["stopReason"], "end_turn");
    let wire = serde_json::to_string(&updates).unwrap();
    assert!(
        wire.contains("Every UTF-8 split point")
            || durable_jsonl(sandbox).contains("Every UTF-8 split point")
    );
    acp.finish();
}

fn acp_session(sandbox: &ProcessSandbox, forms: bool) -> (AcpProcess, String) {
    let mut acp = AcpProcess::spawn(sandbox);
    acp.initialize(forms);
    let session = acp.new_session(sandbox.project());
    // Consume the command catalog, which intentionally follows session/new.
    acp.matching(|message| {
        message["method"] == "session/update"
            && message["params"]["update"]["sessionUpdate"] == "available_commands_update"
    });
    (acp, session)
}

fn assert_model_identity(records: &[Value], scenario: Scenario) {
    let requests = records
        .iter()
        .filter(|record| record["event"] == "model_request_start")
        .collect::<Vec<_>>();
    assert!(
        !requests.is_empty(),
        "no actual model request: {records:#?}"
    );
    assert!(
        requests.iter().all(|record| record["model"]
            .as_str()
            .is_some_and(|model| model.contains(scenario.profile.model_fragment))),
        "wrong model: {requests:#?}"
    );
    assert!(
        requests
            .iter()
            .all(|record| record["reasoning_effort"] == scenario.profile.effort),
        "wrong effort: {requests:#?}"
    );
}

fn assert_model_cards(updates: &[Value], minimum: usize) {
    let starts = updates
        .iter()
        .filter(|update| update["sessionUpdate"] == "tool_call")
        .count();
    let terminals = updates
        .iter()
        .filter(|update| {
            update["sessionUpdate"] == "tool_call_update"
                && matches!(update["status"].as_str(), Some("completed" | "failed"))
        })
        .count();
    assert!(
        starts >= minimum,
        "expected {minimum} actual tool starts: {updates:#?}"
    );
    assert_eq!(
        starts, terminals,
        "every tool card must settle exactly once: {updates:#?}"
    );
}

fn assert_profile_visible(wire: &str, scenario: Scenario) {
    assert!(
        !wire.contains("mock") && !wire.contains("fixture response"),
        "synthetic response leaked into live scenario"
    );
    assert!(!scenario.profile.model_fragment.is_empty());
}

fn assert_cancelled_run(sandbox: &ProcessSandbox) {
    assert!(
        durable_entries(sandbox).iter().any(|entry| {
            entry["type"] == "run_lifecycle" && entry["payload"]["status"] == "cancelled"
        }),
        "cancelled run was not durably recorded"
    );
}

fn assert_plan_implementation_lifecycle(sandbox: &ProcessSandbox) {
    let entries = durable_entries(sandbox);
    let statuses = entries
        .iter()
        .filter(|entry| entry["type"] == "plan_lifecycle")
        .filter_map(|entry| entry["payload"]["status"].as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        statuses
            .iter()
            .filter(|status| **status == "accepted")
            .count(),
        1,
        "plan must be accepted exactly once: {statuses:?}"
    );
    assert_eq!(
        statuses
            .iter()
            .filter(|status| **status == "implementing")
            .count(),
        1,
        "plan must enter Build exactly once: {statuses:?}"
    );
}

fn assert_delegation_lifecycle(sandbox: &ProcessSandbox) {
    let mut latest = HashMap::<(String, u64), Value>::new();
    for path in session_files(sandbox).into_iter().filter(|path| {
        path.components()
            .any(|part| part.as_os_str() == "delegations")
    }) {
        for line in fs::read_to_string(path)
            .expect("read delegation journal")
            .lines()
        {
            let record: Value = serde_json::from_str(line).expect("delegation journal JSONL");
            let assignment = record["assignmentId"]
                .as_str()
                .expect("delegation assignment identity")
                .to_string();
            let attempt = record["attempt"].as_u64().expect("delegation attempt");
            latest.insert((assignment, attempt), record);
        }
    }
    let terminal = latest.values().collect::<Vec<_>>();
    assert_eq!(
        terminal
            .iter()
            .filter(|record| record["operation"] == "launch")
            .count(),
        2,
        "expected exactly two durable launches: {terminal:#?}"
    );
    assert_eq!(
        terminal
            .iter()
            .filter(|record| record["operation"] == "continue")
            .count(),
        1,
        "expected exactly one durable continuation: {terminal:#?}"
    );
    assert!(
        terminal
            .iter()
            .all(|record| record["status"] == "completed"),
        "every delegated attempt must settle successfully: {terminal:#?}"
    );
    let launched_workers = terminal
        .iter()
        .filter(|record| record["operation"] == "launch")
        .filter_map(|record| record["workerId"].as_str())
        .collect::<HashSet<_>>();
    let predecessor = terminal
        .iter()
        .find(|record| record["operation"] == "continue")
        .and_then(|record| record["predecessor"]["workerId"].as_str())
        .expect("continuation predecessor identity");
    assert!(
        launched_workers.contains(predecessor),
        "continuation must descend from one launched worker"
    );
}

fn preserve_capture_failure(
    scenario: Scenario,
    sandbox: &ProcessSandbox,
    candidate: &Path,
    payload: &Box<dyn Any + Send>,
) {
    let directory = candidate.with_extension("failure");
    fs::create_dir_all(&directory).expect("create capture failure evidence directory");
    let panic = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("non-string panic");
    fs::write(
        directory.join("failure.txt"),
        format!("scenario={}\npanic={panic}\n", scenario.id()),
    )
    .expect("write capture failure summary");
    for (name, args) in [
        ("git-status.txt", vec!["status", "--short"]),
        ("git-diff.patch", vec!["diff", "--binary"]),
    ] {
        let output = Command::new("git")
            .args(args)
            .current_dir(sandbox.project())
            .output()
            .expect("collect capture failure Git evidence");
        fs::write(directory.join(name), output.stdout).expect("write capture failure Git evidence");
    }
    fs::write(directory.join("sessions.jsonl"), durable_jsonl(sandbox))
        .expect("write capture failure session evidence");
}

fn durable_entries(sandbox: &ProcessSandbox) -> Vec<Value> {
    durable_jsonl(sandbox)
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

fn assert_durable_session_invariants(sandbox: &ProcessSandbox) {
    let durable = durable_jsonl(sandbox);
    assert!(
        !durable.is_empty(),
        "scenario produced no durable session history"
    );
    assert!(
        durable.len() <= 32 * 1024 * 1024,
        "durable scenario output exceeded the 32 MiB budget"
    );
    let mut tool_ids = HashSet::new();
    for line in durable
        .lines()
        .filter(|line| line.contains("\"type\":\"message\""))
    {
        let value: Value = serde_json::from_str(line).expect("durable JSONL");
        if let Some(id) = value.pointer("/payload/content/id").and_then(Value::as_str) {
            assert!(
                tool_ids.insert(id.to_string()),
                "duplicate durable tool identity {id}"
            );
        }
    }
}

fn session_files(sandbox: &ProcessSandbox) -> Vec<PathBuf> {
    let mut files = collect_files(&sandbox.root().join(".mimir/agent/sessions"), "jsonl");
    files.extend(collect_files(
        &sandbox.agent_dir().join("sessions"),
        "jsonl",
    ));
    files.sort();
    files.dedup();
    files
}

fn durable_jsonl(sandbox: &ProcessSandbox) -> String {
    collect_files(&sandbox.project().join(".mimir/agent/sessions"), "jsonl")
        .into_iter()
        .chain(collect_files(
            &sandbox.root().join(".mimir/agent/sessions"),
            "jsonl",
        ))
        .chain(collect_files(
            &sandbox.agent_dir().join("sessions"),
            "jsonl",
        ))
        .map(|path| fs::read_to_string(path).expect("read durable session"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn assert_cassette_contract(scenario: Scenario, path: &Path) {
    let bytes = fs::read(path).expect("read recorded cassette");
    assert!(
        bytes.len() <= 64 * 1024 * 1024,
        "cassette exceeded the 64 MiB review budget: {}",
        path.display()
    );
    let cassette: Value = serde_json::from_slice(&bytes).expect("parse recorded cassette");
    assert_eq!(cassette["version"], 1);
    let interactions = cassette["interactions"]
        .as_array()
        .expect("cassette interactions");
    let maximum = match scenario.family {
        Family::Coding => 24,
        Family::PlanRevision => 40,
        Family::Delegation => 24,
        Family::Navigation => 16,
        Family::Compaction => 20,
        Family::GenerationCancellation => 10,
        Family::ToolCancellation => 16,
        Family::InteractiveExtensions => 12,
    };
    assert!(
        !interactions.is_empty() && interactions.len() <= maximum,
        "{} transport interactions outside 1..={maximum} for {}",
        interactions.len(),
        scenario.id()
    );
    let requests = interactions
        .iter()
        .flat_map(|interaction| {
            let http = interaction["request"]["body"]["chunks"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|chunk| chunk.get("data").and_then(Value::as_str));
            let websocket = interaction["response"]["websocket"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|event| event["direction"] == "client")
                .filter_map(|event| event["message"].get("data").and_then(Value::as_str));
            http.chain(websocket)
        })
        .collect::<Vec<_>>();
    assert!(
        requests.iter().any(|request| {
            request.contains(scenario.profile.model_fragment)
                && request.contains(scenario.profile.effort)
        }),
        "cassette never sent the approved model/effort for {}",
        scenario.id()
    );
}

fn collect_files(root: &Path, extension: &str) -> Vec<PathBuf> {
    fn visit(path: &Path, extension: &str, files: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(path) else {
            return;
        };
        for entry in entries {
            let path = entry.expect("directory entry").path();
            if path.is_dir() {
                visit(&path, extension, files);
            } else if path.extension().and_then(|value| value.to_str()) == Some(extension) {
                files.push(path);
            }
        }
    }
    let mut files = Vec::new();
    visit(root, extension, &mut files);
    files.sort();
    files
}
