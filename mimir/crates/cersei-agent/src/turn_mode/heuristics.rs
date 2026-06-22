use crate::SessionMode;

use super::types::{BuildSubmode, ClassificationSource, ModeClassification, TurnMode};

/// Whether a heuristic result should bypass the LLM classifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeuristicConfidence {
    Deterministic,
    Fallback,
}

/// Deterministic request classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeuristicResult {
    pub classification: ModeClassification,
    pub confidence: HeuristicConfidence,
}

/// Classifies a request using local deterministic rules.
#[must_use]
pub fn classify(session_mode: SessionMode, request: &str) -> HeuristicResult {
    if session_mode == SessionMode::Plan {
        return deterministic(TurnMode::Plan, ClassificationSource::Session);
    }

    let normalized = normalize(request);
    if normalized.is_empty() || is_simple_chat(&normalized) {
        return deterministic(
            TurnMode::Build(BuildSubmode::Chat),
            ClassificationSource::Heuristic,
        );
    }

    if request.contains('?') && is_exact_approval(&normalized) {
        return fallback_code();
    }

    if is_exact_approval(&normalized) || is_accepted_plan_request(&normalized) {
        return deterministic(
            TurnMode::Build(BuildSubmode::Code),
            ClassificationSource::Heuristic,
        );
    }

    if is_niche_request(&normalized) {
        return deterministic(
            TurnMode::Build(BuildSubmode::Niche),
            ClassificationSource::Heuristic,
        );
    }

    if is_explicit_plan_request(&normalized) {
        return deterministic(TurnMode::Plan, ClassificationSource::Heuristic);
    }

    if is_setup_request(&normalized) {
        return deterministic(
            TurnMode::Build(BuildSubmode::Setup),
            ClassificationSource::Heuristic,
        );
    }

    if is_run_only_request(&normalized) {
        return deterministic(
            TurnMode::Build(BuildSubmode::RunVerify),
            ClassificationSource::Heuristic,
        );
    }

    if is_analysis_request(&normalized) {
        return deterministic(
            TurnMode::Build(BuildSubmode::Analyze),
            ClassificationSource::Heuristic,
        );
    }

    if is_trivial_edit_request(&normalized) {
        return deterministic(
            TurnMode::Build(BuildSubmode::FastCode),
            ClassificationSource::Heuristic,
        );
    }

    if is_explicit_implementation_request(&normalized) {
        return deterministic(
            TurnMode::Build(BuildSubmode::Code),
            ClassificationSource::Heuristic,
        );
    }

    fallback_code()
}

fn deterministic(mode: TurnMode, source: ClassificationSource) -> HeuristicResult {
    HeuristicResult {
        classification: ModeClassification::new(mode, source),
        confidence: HeuristicConfidence::Deterministic,
    }
}

fn fallback_code() -> HeuristicResult {
    HeuristicResult {
        classification: ModeClassification::new(
            TurnMode::Build(BuildSubmode::Code),
            ClassificationSource::Fallback,
        ),
        confidence: HeuristicConfidence::Fallback,
    }
}

fn normalize(request: &str) -> String {
    request
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch.is_ascii_whitespace() || ch == '/' {
                ch
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| text.contains(needle))
}

fn starts_with_any(text: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|prefix| text.starts_with(prefix))
}

fn is_simple_chat(text: &str) -> bool {
    matches!(
        text,
        "hi" | "hello"
            | "hey"
            | "yo"
            | "thanks"
            | "thank you"
            | "ok"
            | "okay"
            | "who are you"
            | "what can you do"
    ) || starts_with_any(text, &["what time is it", "what is ", "what s "])
        && !contains_any(text, &["repo", "project", "code", "file"])
}

fn is_exact_approval(text: &str) -> bool {
    matches!(
        text,
        "approve"
            | "approved"
            | "yes"
            | "yes please"
            | "ok"
            | "okay"
            | "sure"
            | "sure go ahead"
            | "go ahead"
            | "go for it"
            | "do it"
            | "do that"
            | "implement"
            | "implement it"
            | "proceed"
            | "looks good"
            | "looks good proceed"
            | "sounds good"
            | "lgtm"
            | "ship it"
    )
}

fn is_accepted_plan_request(text: &str) -> bool {
    contains_any(
        text,
        &[
            "accepted plan",
            "implement the plan",
            "implement this plan",
            "execute the plan",
            "carry out the plan",
        ],
    )
}

fn is_explicit_plan_request(text: &str) -> bool {
    if text.contains("do not plan") || text.contains("no plan") {
        return false;
    }
    starts_with_any(text, &["/plan", "plan "])
        || contains_any(
            text,
            &[
                "make a plan",
                "create a plan",
                "write a plan",
                "draft a plan",
                "produce a plan",
                "update the plan",
                "revise the plan",
                "implementation plan",
                "technical plan",
                "write a spec",
                "create a spec",
                "draft a spec",
                "specification",
                "design document",
            ],
        )
}

fn is_run_only_request(text: &str) -> bool {
    let has_edit_intent = !has_no_edit_intent(text)
        && (is_explicit_implementation_request(text)
            || contains_any(text, &["fix ", "change ", "modify ", "update source"]));
    !has_edit_intent
        && (starts_with_any(
            text,
            &[
                "run ",
                "test ",
                "check ",
                "verify ",
                "lint ",
                "benchmark ",
                "execute ",
            ],
        ) || contains_any(
            text,
            &[
                "run the tests",
                "run tests",
                "cargo test",
                "cargo check",
                "cargo clippy",
                "npm test",
                "npm run",
                "just test",
                "verify this",
            ],
        ))
}

fn has_no_edit_intent(text: &str) -> bool {
    contains_any(
        text,
        &[
            "do not edit",
            "don t edit",
            "dont edit",
            "do not modify",
            "don t modify",
            "dont modify",
            "do not change",
            "don t change",
            "dont change",
            "without editing",
            "without modifying",
            "without changing",
            "no edits",
            "no code changes",
            "no file changes",
        ],
    )
}

fn is_setup_request(text: &str) -> bool {
    contains_any(
        text,
        &[
            "set up",
            "setup",
            "install dependencies",
            "install deps",
            "configure environment",
            "fix the environment",
            "environment issue",
            "dependency install",
            "docker compose",
            "start the service",
            "start the server",
        ],
    )
}

fn is_analysis_request(text: &str) -> bool {
    !is_explicit_implementation_request(text)
        && (starts_with_any(
            text,
            &[
                "explain ",
                "analyze ",
                "analyse ",
                "review ",
                "inspect ",
                "investigate ",
                "diagnose ",
                "find ",
                "where ",
                "why ",
                "how does ",
                "tell me ",
            ],
        ) || contains_any(
            text,
            &[
                "what does this code do",
                "root cause",
                "code review",
                "no code changes",
                "without changing",
            ],
        ))
}

fn is_trivial_edit_request(text: &str) -> bool {
    text.len() <= 160
        && contains_any(
            text,
            &[
                "fix typo",
                "typo",
                "rename ",
                "small change",
                "quick fix",
                "one line",
                "single line",
            ],
        )
        && !contains_any(text, &["multiple files", "everywhere", "whole repo"])
}

fn is_explicit_implementation_request(text: &str) -> bool {
    contains_any(
        text,
        &[
            "implement",
            "fix",
            "add ",
            "change ",
            "modify ",
            "update ",
            "create ",
            "delete ",
            "remove ",
            "refactor",
            "rewrite",
            "edit ",
            "write code",
            "make the change",
        ],
    )
}

fn is_niche_request(text: &str) -> bool {
    contains_any(
        text,
        &[
            "forensic",
            "reverse engineer",
            "recover data",
            "data recovery",
            "cryptanalysis",
            "exploit",
            "vulnerability research",
            "binary analysis",
            "protocol analysis",
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_approval_is_code() {
        let result = classify(SessionMode::Build, "looks good");

        assert_eq!(
            result.classification.mode,
            TurnMode::Build(BuildSubmode::Code)
        );
        assert_eq!(result.confidence, HeuristicConfidence::Deterministic);
    }

    #[test]
    fn side_question_is_not_approval() {
        let result = classify(SessionMode::Build, "go ahead?");

        assert_eq!(result.confidence, HeuristicConfidence::Fallback);
    }

    #[test]
    fn explicit_plan_request_maps_to_plan_mode() {
        let result = classify(SessionMode::Build, "Create an implementation plan for auth");

        assert_eq!(result.classification.mode, TurnMode::Plan);
    }

    #[test]
    fn accepted_plan_maps_to_code() {
        let result = classify(SessionMode::Build, "Implement the accepted plan");

        assert_eq!(
            result.classification.mode,
            TurnMode::Build(BuildSubmode::Code)
        );
    }

    #[test]
    fn run_request_with_negative_edit_language_maps_to_run_verify() {
        let result = classify(
            SessionMode::Build,
            "Run pwd and report the output. Do not edit files.",
        );

        assert_eq!(
            result.classification.mode,
            TurnMode::Build(BuildSubmode::RunVerify)
        );
        assert_eq!(result.confidence, HeuristicConfidence::Deterministic);
    }
}
