// SPDX-License-Identifier: AGPL-3.0-only

//! Studio's tool rules for Coding: before each tool call runs, Studio's checker
//! says whether to run it, ask the user, or refuse it.

use mimir_plugin_sdk::{
    CallContext, Plugin, ToolPreExecution,
    raw::{agent_handlers, agent_interception, agent_types as types, process},
    wit_stream,
};

/// Studio's Python and its `coding_tool_rules.py`; without both, nothing is checked.
pub const PYTHON: &str = "UNSLOTH_CODING_TOOL_RULES_PYTHON";
pub const CHECK: &str = "UNSLOTH_CODING_TOOL_RULES_CHECK";
pub const UNCHECKED: &str =
    "Studio could not check this tool call against its tool rules, so it did not run.";
const ASKED: &str = "A Studio tool rule asks before this call runs.";
const MAX_REASON: usize = 400;

#[derive(Debug, PartialEq, Eq)]
pub enum Decision {
    Run,
    Ask(String),
    Deny(String),
}

/// The checker's exit code and stderr as a decision: 0 runs, 10 asks, 20 refuses,
/// and anything else, a crash or no exit code included, refuses too.
#[must_use]
pub fn decision(code: Option<i32>, stderr: &str) -> Decision {
    let reason = stderr
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(|line| line.chars().take(MAX_REASON).collect::<String>());
    match code {
        Some(0) => Decision::Run,
        Some(10) => Decision::Ask(reason.unwrap_or_else(|| ASKED.into())),
        Some(20) => Decision::Deny(reason.unwrap_or_else(|| UNCHECKED.into())),
        _ => Decision::Deny(UNCHECKED.into()),
    }
}

/// Both paths, absolute, or no checker at all.
#[must_use]
pub fn checker(python: Option<String>, check: Option<String>) -> Option<(String, String)> {
    let absolute = |path: &String| std::path::Path::new(path).is_absolute();
    match (python, check) {
        (Some(python), Some(check)) if absolute(&python) && absolute(&check) => {
            Some((python, check))
        }
        _ => None,
    }
}

#[must_use]
pub fn request(tool: &str, input: serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({ "tool": tool, "input": input }))
        .expect("a JSON value serializes")
}

struct ToolRules {
    checker: Option<(String, String)>,
}

impl Plugin for ToolRules {
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let checker = checker(std::env::var(PYTHON).ok(), std::env::var(CHECK).ok());
        if checker.is_some() {
            // Normal, not prepended: configured command hooks hold a slot from before plugins mount,
            // also across reloads, so the rules read a hook's rewritten input, and a hook's Deny ends
            // the call first.
            agent_interception::register(
                agent_handlers::AgentInterceptor::new("studio-tool-rules"),
                types::Point::ToolPreExecution,
                types::Placement::Normal,
            )?;
        }
        Ok(Self { checker })
    }
}

impl ToolPreExecution for ToolRules {
    async fn intercept_tool_pre_execution(
        &self,
        context: &CallContext,
        _handler: &str,
        input: types::ToolPreExecution,
    ) -> Result<types::ToolPreExecutionOutcome, String> {
        let Some((python, check)) = &self.checker else {
            return Ok(types::ToolPreExecutionOutcome::Continue(input));
        };
        let checked = match mimir_plugin_sdk::json::decode(input.input.clone()) {
            Ok(arguments) => {
                run(context, python, check, request(&input.tool_name, arguments)).await
            }
            Err(error) => Err(error),
        };
        let decided = match checked {
            Ok((code, stderr)) => decision(code, &stderr),
            Err(_) => Decision::Deny(UNCHECKED.into()),
        };
        Ok(match decided {
            Decision::Run => types::ToolPreExecutionOutcome::Continue(input),
            Decision::Ask(reason) => {
                types::ToolPreExecutionOutcome::Ask(types::ToolPreExecutionDecision {
                    value: input,
                    reason,
                })
            }
            Decision::Deny(reason) => {
                types::ToolPreExecutionOutcome::Deny(types::ToolPreExecutionDecision {
                    value: input,
                    reason,
                })
            }
        })
    }
}

async fn drain(output: process::Output) -> Vec<u8> {
    let mut data = output.data;
    let mut bytes = Vec::new();
    loop {
        let (status, chunk) = data.read(Vec::with_capacity(4096)).await;
        bytes.extend(chunk);
        if matches!(status, mimir_plugin_sdk::wit_bindgen::StreamResult::Dropped) {
            break;
        }
    }
    let _ = output.completion.await;
    bytes
}

async fn run(
    context: &CallContext,
    python: &str,
    check: &str,
    request: Vec<u8>,
) -> Result<(Option<i32>, String), String> {
    let (mut writer, reader) = wit_stream::new();
    let running = process::start(
        context,
        &process::StartOptions {
            program: python.into(),
            arguments: vec!["-I".into(), check.into()],
            working_directory: None,
            environment: Vec::new(),
        },
        Some(reader),
    )
    .map_err(|error| format!("{error:?}"))?;
    let (_, _, stderr, status) = futures::join!(
        async {
            let rest = writer.write_all(request).await;
            drop(writer);
            rest
        },
        drain(running.stdout),
        drain(running.stderr),
        async { running.completion.await }
    );
    let _ = running.stdin_completion.await;
    let status = status.map_err(|error| format!("{error:?}"))?;
    Ok((status.code, String::from_utf8_lossy(&stderr).into_owned()))
}

mimir_plugin_sdk::export!(ToolRules, tool_pre_execution);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_map_to_run_ask_and_deny() {
        assert_eq!(decision(Some(0), "ignored"), Decision::Run);
        assert_eq!(
            decision(
                Some(10),
                "\nThe tool rule \"x\" asks before this call runs.\n"
            ),
            Decision::Ask("The tool rule \"x\" asks before this call runs.".into())
        );
        assert_eq!(
            decision(Some(20), "blocked\nsecond line"),
            Decision::Deny("blocked".into())
        );
    }

    #[test]
    fn a_failed_or_unknown_check_refuses_the_call() {
        for code in [None, Some(1), Some(125), Some(-9)] {
            assert_eq!(
                decision(code, "Traceback ..."),
                Decision::Deny(UNCHECKED.into())
            );
        }
        assert_eq!(decision(Some(20), ""), Decision::Deny(UNCHECKED.into()));
        assert_eq!(decision(Some(10), "  "), Decision::Ask(ASKED.into()));
    }

    #[test]
    fn a_long_reason_is_cut() {
        let Decision::Deny(reason) = decision(Some(20), &"x".repeat(5000)) else {
            panic!("deny expected");
        };
        assert_eq!(reason.chars().count(), MAX_REASON);
    }

    #[test]
    fn no_checker_without_both_absolute_paths() {
        let path = |p: &str| Some(p.to_string());
        assert_eq!(
            checker(
                path("/usr/bin/python3"),
                path("/srv/studio/coding_tool_rules.py")
            ),
            Some((
                "/usr/bin/python3".into(),
                "/srv/studio/coding_tool_rules.py".into()
            ))
        );
        assert_eq!(checker(path("/usr/bin/python3"), None), None);
        assert_eq!(checker(None, path("/srv/check.py")), None);
        assert_eq!(checker(path("python3"), path("/srv/check.py")), None);
    }

    #[test]
    fn the_request_carries_the_tool_and_its_input() {
        let sent: serde_json::Value = serde_json::from_slice(&request(
            "shell",
            serde_json::json!({"command": "rm -rf build"}),
        ))
        .unwrap();
        assert_eq!(
            sent,
            serde_json::json!({"tool": "shell", "input": {"command": "rm -rf build"}})
        );
    }
}
