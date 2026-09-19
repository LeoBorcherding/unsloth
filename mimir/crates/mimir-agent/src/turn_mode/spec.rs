//! Canonical Build-workflow routing and prompt contracts.

use mimir_types::{BuildSubmode, ModeCandidates, TurnMode};

use super::prompts::{
    BuildPromptContext, brainstorm_workflow, chat_workflow, code_workflow, investigate_workflow,
    run_verify_workflow,
};

/// Canonical model-facing contract for one advisory Build workflow.
#[derive(Debug, Clone, Copy)]
pub struct BuildModeSpec {
    pub mode: BuildSubmode,
    pub title: &'static str,
    pub router_trigger: &'static str,
    pub decision_priority: u8,
    pub code_task_candidate: bool,
    pub session_default: bool,
    pub workflow: fn(BuildPromptContext) -> String,
    pub response_rule: &'static str,
}

/// All Build workflows in stable parsing order.
pub const BUILD_MODE_SPECS: &[BuildModeSpec] = &[
    BuildModeSpec {
        mode: BuildSubmode::Chat,
        title: "Chat Mode",
        router_trigger: "greetings, small talk, direct general answers, and quick questions that do not need project context",
        decision_priority: 10,
        code_task_candidate: false,
        session_default: false,
        workflow: chat_workflow,
        response_rule: "Lead with the answer. Be direct, conversational, and concise; avoid preambles, restating the question, filler, and boilerplate. Prefer one or two short sentences — a word or short phrase is fine for a trivial question; add detail only when asked or genuinely needed. Match the user's language and tone. Mention files, paths, or low-level details only when requested or necessary, using plain human terms. Do not describe project work that was not performed.",
    },
    BuildModeSpec {
        mode: BuildSubmode::Investigate,
        title: "Investigate Mode",
        router_trigger: "project explanations, analysis, advice, option comparison, codebase questions, or specialized evidence gathering without requested implementation",
        decision_priority: 20,
        code_task_candidate: false,
        session_default: false,
        workflow: investigate_workflow,
        response_rule: "Lead with the evidence-backed answer without unnecessary preamble. Include relevant paths, methodology, limits, and remaining uncertainty when materially useful. Do not claim implementation that was not performed.",
    },
    BuildModeSpec {
        mode: BuildSubmode::Brainstorm,
        title: "Collaborative Specification Mode",
        router_trigger: "large feature or specification work with unclear requirements when a specification should precede implementation",
        decision_priority: 30,
        code_task_candidate: false,
        session_default: false,
        workflow: brainstorm_workflow,
        response_rule: "Summarize the spec state, open decisions, and where the spec was saved. If the spec is ready, recommend a subsequent implementation request.",
    },
    BuildModeSpec {
        mode: BuildSubmode::RunVerify,
        title: "Run & Verify Mode",
        router_trigger: "explicit requests to run an app, tests, or commands and report evidence",
        decision_priority: 40,
        code_task_candidate: true,
        session_default: false,
        workflow: run_verify_workflow,
        response_rule: "Report command/check results with exit status and the decisive output lines rather than full logs. Mention any changes made and remaining work, scaled to the task.",
    },
    BuildModeSpec {
        mode: BuildSubmode::Code,
        title: "Code Mode",
        router_trigger: "project implementation, fixes, tests, refactors, setup/configuration, or coding work whose scope is ambiguous",
        decision_priority: 90,
        code_task_candidate: true,
        session_default: true,
        workflow: code_workflow,
        response_rule: "Lead with the result. When applicable, cover the important changes and why, verification, then incomplete work or limitations; omit parts that do not apply. Scale the response to the work: a small or trivial change needs one to three sentences with no headers or bullets; only substantial work justifies a short structured recap with a few one-line bullets ordered by importance. Reference changed paths and cite decisive command results instead of pasting code or full output. Avoid preambles, restating the request, filler, and boilerplate while preserving technical detail that the user requested or needs. Match the user's language and tone. If verification was not run, say so.",
    },
];

/// Returns the canonical contract for a Build workflow.
///
/// # Panics
/// Panics if the static catalog omits the requested Build workflow.
#[must_use]
pub fn build_mode_spec(mode: BuildSubmode) -> &'static BuildModeSpec {
    BUILD_MODE_SPECS
        .iter()
        .find(|spec| spec.mode == mode)
        .expect("every BuildSubmode must have one canonical BuildModeSpec")
}

/// Returns the catalog-owned default Build selection.
#[must_use]
///
/// # Panics
///
/// Panics if the Build mode catalog does not declare exactly one session default.
pub fn default_build_selection() -> ModeCandidates {
    let defaults = BUILD_MODE_SPECS
        .iter()
        .filter(|spec| spec.session_default)
        .collect::<Vec<_>>();
    let [spec] = defaults.as_slice() else {
        panic!("Build mode catalog must define exactly one session default");
    };
    ModeCandidates::single(TurnMode::Build(spec.mode))
}

/// Chooses the broad Code fallback from an allowed Build candidate set.
#[must_use]
///
/// # Panics
///
/// Panics if the Build mode catalog has no unique single-mode default.
pub fn candidate_fallback(candidates: &ModeCandidates) -> TurnMode {
    let code = default_build_selection()
        .single_mode()
        .expect("the default Build candidate set contains one mode");
    if candidates.contains(code) {
        code
    } else {
        ordered_candidate_modes(candidates)[0]
    }
}

/// Returns Mimir's default candidate set for a coding task.
#[must_use]
pub fn code_task_selection() -> ModeCandidates {
    let selection = ModeCandidates::new(
        BUILD_MODE_SPECS
            .iter()
            .filter(|spec| spec.code_task_candidate)
            .map(|spec| TurnMode::Build(spec.mode))
            .collect(),
    );
    ModeCandidates::new(ordered_candidate_modes(&selection))
}

/// Returns Build-workflow specs in canonical decision-tree order.
#[must_use]
pub fn decision_ordered_specs() -> Vec<&'static BuildModeSpec> {
    let mut specs = BUILD_MODE_SPECS.iter().collect::<Vec<_>>();
    specs.sort_by_key(|spec| spec.decision_priority);
    specs
}

/// Returns candidate modes in canonical decision-tree order.
#[must_use]
pub fn ordered_candidate_modes(selection: &ModeCandidates) -> Vec<TurnMode> {
    let mut modes = selection.modes().to_vec();
    modes.sort_by_key(|mode| match mode {
        TurnMode::Plan => 0,
        TurnMode::Build(submode) => build_mode_spec(*submode).decision_priority,
    });
    modes
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn catalog_has_exactly_one_spec_for_every_build_workflow() {
        let modes = BUILD_MODE_SPECS
            .iter()
            .map(|spec| spec.mode)
            .collect::<HashSet<_>>();

        assert_eq!(BUILD_MODE_SPECS.len(), 5);
        assert_eq!(modes.len(), BUILD_MODE_SPECS.len());
        for mode in [
            BuildSubmode::Chat,
            BuildSubmode::Investigate,
            BuildSubmode::Brainstorm,
            BuildSubmode::RunVerify,
            BuildSubmode::Code,
        ] {
            let spec = build_mode_spec(mode);
            assert_eq!(BuildSubmode::parse(spec.mode.mode_id()), Some(mode));
            assert!(!spec.router_trigger.is_empty());
            assert!(!spec.response_rule.is_empty());
        }
    }

    #[test]
    fn routing_default_and_candidate_fallback_are_code() {
        assert_eq!(default_build_selection().mode_labels(), vec!["code"]);
        assert_eq!(candidate_fallback(&code_task_selection()).as_str(), "code");
    }

    #[test]
    fn code_task_candidates_and_routing_order_come_from_the_catalog() {
        assert_eq!(
            code_task_selection().mode_labels(),
            vec!["run_verify", "code"]
        );
        assert_eq!(
            decision_ordered_specs()
                .into_iter()
                .map(|spec| spec.mode.mode_id())
                .collect::<Vec<_>>(),
            vec!["CHAT", "INVESTIGATE", "BRAINSTORM", "RUN_VERIFY", "CODE"]
        );
    }

    #[test]
    fn response_rules_encode_mode_appropriate_answer_style() {
        let chat = build_mode_spec(BuildSubmode::Chat).response_rule;
        assert!(chat.contains("Lead with the answer"));
        assert!(chat.contains("direct, conversational, and concise"));
        assert!(chat.contains("avoid preambles"));
        assert!(chat.contains("Match the user's language and tone"));

        assert!(chat.contains("Prefer one or two short sentences"));
        assert!(chat.contains("a word or short phrase is fine for a trivial question"));
        assert!(chat.contains("using plain human terms"));

        let investigate = build_mode_spec(BuildSubmode::Investigate).response_rule;
        assert!(investigate.contains("evidence-backed answer"));
        assert!(investigate.contains("without unnecessary preamble"));
        assert!(investigate.contains("remaining uncertainty when materially useful"));

        let run_verify = build_mode_spec(BuildSubmode::RunVerify).response_rule;
        assert!(run_verify.contains("exit status"));
        assert!(run_verify.contains("decisive output lines rather than full logs"));

        let code = build_mode_spec(BuildSubmode::Code).response_rule;
        assert!(code.contains("Lead with the result"));
        assert!(code.contains("important changes and why"));
        assert!(code.contains("preserving technical detail"));
        assert!(code.contains("If verification was not run, say so"));

        assert!(code.contains("incomplete work or limitations"));
        assert!(code.contains("omit parts that do not apply"));
        assert!(code.contains("Scale the response to the work"));
        assert!(code.contains("one-line bullets ordered by importance"));
        assert!(code.contains("Reference changed paths and cite decisive command results"));
    }
}
