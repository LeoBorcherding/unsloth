//! Canonical Build-mode routing, prompt, and capability contracts.

use cersei_tools::PermissionLevel;
use cersei_types::{BuildSubmode, ModeCandidates, PromptIntent, TurnMode};

use super::prompts::{
    BuildPromptContext, advanced_chat_workflow, brainstorm_workflow, chat_workflow, code_workflow,
    fast_code_workflow, niche_workflow, run_verify_workflow, setup_workflow,
};

/// Tool access granted by a Build mode before runtime path guards are applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolAccess {
    None,
    ReadOnly,
    ReadOnlyPlus(&'static [&'static str]),
    AllExcept(&'static [&'static str]),
    All,
}

impl ToolAccess {
    /// Returns whether this policy exposes a tool with the given name and permission.
    #[must_use]
    pub fn allows(self, name: &str, permission: PermissionLevel) -> bool {
        let read_only = permission == PermissionLevel::ReadOnly;
        match self {
            Self::None => false,
            Self::ReadOnly => read_only,
            Self::ReadOnlyPlus(names) => read_only || names.contains(&name),
            Self::AllExcept(names) => !names.contains(&name),
            Self::All => true,
        }
    }
}

/// Workspace write boundary enforced for a Build mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteBoundary {
    None,
    BrainstormSpec,
    Workspace,
}
/// Enforced capabilities for one Build mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModeCapabilities {
    pub tools: ToolAccess,

    pub writes: WriteBoundary,
}

/// Context needed to render a selected Build workflow.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildWorkflowContext<'a> {
    pub brainstorm_spec_path: Option<&'a str>,
    pub prompt: BuildPromptContext,
}

/// Catalog-owned fallback policy for one Build mode.
#[derive(Debug, Clone, Copy)]
pub struct BuildRoutingPolicy {
    pub session_default: bool,
    pub fallback_for: &'static [PromptIntent],
}

/// Canonical model-facing and runtime contract for one Build mode.
#[derive(Debug, Clone, Copy)]
pub struct BuildModeSpec {
    pub mode: BuildSubmode,
    pub title: &'static str,
    pub router_trigger: &'static str,
    pub decision_priority: u8,
    pub code_task_candidate: bool,

    pub routing: BuildRoutingPolicy,
    pub workflow: fn(BuildWorkflowContext<'_>) -> String,
    pub capabilities: ModeCapabilities,
    pub response_rule: &'static str,
    pub handoff_modes: &'static [BuildSubmode],
}

const CODE_HANDOFF: &[BuildSubmode] = &[BuildSubmode::Code];
const NO_HANDOFFS: &[BuildSubmode] = &[];
const BRAINSTORM_TOOLS: &[&str] = &[
    cersei_tools::tool_names::ASK_USER,
    cersei_tools::tool_names::UPDATE_STATUS,
    cersei_tools::tool_names::CREATE,
    cersei_tools::tool_names::EDIT_FILE,
];
// Mimir owns this gateway, but mode policy must expose it for live context and checks.
const MCP_GATEWAY_TOOL: &str = "mcp";
const ADVANCED_CHAT_TOOLS: &[&str] = &[cersei_tools::tool_names::SHELL, MCP_GATEWAY_TOOL];

const RUN_VERIFY_TOOLS: &[&str] = &[cersei_tools::tool_names::SHELL, MCP_GATEWAY_TOOL];
const FAST_CODE_EXCLUSIONS: &[&str] = &[cersei_tools::tool_names::UPDATE_STATUS];

const NO_FALLBACK_INTENTS: &[PromptIntent] = &[];
const ADVANCED_CHAT_FALLBACK_INTENTS: &[PromptIntent] = &[PromptIntent::Ask];
const CODE_FALLBACK_INTENTS: &[PromptIntent] = &[
    PromptIntent::Fresh,
    PromptIntent::Continue,
    PromptIntent::RealtimeFollowUp,
];

/// All Build modes in stable parsing order.
pub const BUILD_MODE_SPECS: &[BuildModeSpec] = &[
    BuildModeSpec {
        mode: BuildSubmode::Chat,
        title: "Chat Mode",
        router_trigger: "greetings, small talk, direct general answers, and quick questions that do not need project context",
        decision_priority: 10,
        code_task_candidate: false,

        routing: BuildRoutingPolicy {
            session_default: false,
            fallback_for: NO_FALLBACK_INTENTS,
        },
        workflow: chat_workflow,
        capabilities: ModeCapabilities {
            tools: ToolAccess::None,
            writes: WriteBoundary::None,
        },
        response_rule: "Answer directly and concisely. Do not describe project work that was not performed.",
        handoff_modes: NO_HANDOFFS,
    },
    BuildModeSpec {
        mode: BuildSubmode::AdvancedChat,
        title: "Advanced Chat",
        router_trigger: "read-only project explanations, analysis, advice, option comparison, or codebase questions that may need non-mutating shell evidence but no tests or application execution",
        decision_priority: 20,
        code_task_candidate: false,

        routing: BuildRoutingPolicy {
            session_default: false,
            fallback_for: ADVANCED_CHAT_FALLBACK_INTENTS,
        },
        workflow: advanced_chat_workflow,
        capabilities: ModeCapabilities {
            tools: ToolAccess::ReadOnlyPlus(ADVANCED_CHAT_TOOLS),
            writes: WriteBoundary::None,
        },
        response_rule: "Answer with the findings and cite relevant paths when useful. Do not claim implementation or verification.",
        handoff_modes: NO_HANDOFFS,
    },
    BuildModeSpec {
        mode: BuildSubmode::Brainstorm,
        title: "Collaborative Spec Creating Mode",
        router_trigger: "large feature or specification work with unclear requirements when a specification should precede implementation",
        decision_priority: 30,
        code_task_candidate: false,

        routing: BuildRoutingPolicy {
            session_default: false,
            fallback_for: NO_FALLBACK_INTENTS,
        },
        workflow: brainstorm_workflow,
        capabilities: ModeCapabilities {
            tools: ToolAccess::ReadOnlyPlus(BRAINSTORM_TOOLS),
            writes: WriteBoundary::BrainstormSpec,
        },
        response_rule: "Summarize the spec state, open decisions, and where the spec was saved. If the spec is ready, recommend a subsequent implementation request.",
        handoff_modes: CODE_HANDOFF,
    },
    BuildModeSpec {
        mode: BuildSubmode::FastCode,
        title: "Fast Code Mode",
        router_trigger: "an obviously trivial project edit that can finish in 1-3 steps without investigation",
        decision_priority: 50,
        code_task_candidate: true,

        routing: BuildRoutingPolicy {
            session_default: false,
            fallback_for: NO_FALLBACK_INTENTS,
        },
        workflow: fast_code_workflow,
        capabilities: ModeCapabilities {
            tools: ToolAccess::AllExcept(FAST_CODE_EXCLUSIONS),
            writes: WriteBoundary::Workspace,
        },
        response_rule: "Final responses should briefly state the tiny change and any quick check run. If no check ran, say so.",
        handoff_modes: CODE_HANDOFF,
    },
    BuildModeSpec {
        mode: BuildSubmode::Code,
        title: "Code Mode",
        router_trigger: "project implementation, fixes, tests, refactors, or coding work whose scope is ambiguous",
        decision_priority: 90,
        code_task_candidate: true,

        routing: BuildRoutingPolicy {
            session_default: true,
            fallback_for: CODE_FALLBACK_INTENTS,
        },
        workflow: code_workflow,
        capabilities: ModeCapabilities {
            tools: ToolAccess::All,
            writes: WriteBoundary::Workspace,
        },
        response_rule: "Final responses should be concise. Include what changed and what verification ran. If verification was not run, say so.",
        handoff_modes: NO_HANDOFFS,
    },
    BuildModeSpec {
        mode: BuildSubmode::RunVerify,
        title: "Run & Verify Mode",
        router_trigger: "explicit requests to run an app, tests, or commands to collect evidence without requested source changes",
        decision_priority: 40,
        code_task_candidate: true,

        routing: BuildRoutingPolicy {
            session_default: false,
            fallback_for: NO_FALLBACK_INTENTS,
        },
        workflow: run_verify_workflow,
        capabilities: ModeCapabilities {
            tools: ToolAccess::ReadOnlyPlus(RUN_VERIFY_TOOLS),
            writes: WriteBoundary::None,
        },
        response_rule: "Report command/check results with exit status and key output. If changes are needed, hand them off to a subsequent [CODE] request.",
        handoff_modes: CODE_HANDOFF,
    },
    BuildModeSpec {
        mode: BuildSubmode::Setup,
        title: "Setup & Configuration Mode",
        router_trigger: "installation, configuration, infrastructure, or build-environment work",
        decision_priority: 60,
        code_task_candidate: true,

        routing: BuildRoutingPolicy {
            session_default: false,
            fallback_for: NO_FALLBACK_INTENTS,
        },
        workflow: setup_workflow,
        capabilities: ModeCapabilities {
            tools: ToolAccess::All,
            writes: WriteBoundary::Workspace,
        },
        response_rule: "Report the setup/configuration outcome and verification evidence such as versions, successful checks, or reachable services.",
        handoff_modes: CODE_HANDOFF,
    },
    BuildModeSpec {
        mode: BuildSubmode::Niche,
        title: "Niche Tasks Mode",
        router_trigger: "clearly specialized forensic, reverse-engineering, recovery, cryptanalysis, or security work",
        decision_priority: 95,
        code_task_candidate: true,

        routing: BuildRoutingPolicy {
            session_default: false,
            fallback_for: NO_FALLBACK_INTENTS,
        },
        workflow: niche_workflow,
        capabilities: ModeCapabilities {
            tools: ToolAccess::All,
            writes: WriteBoundary::Workspace,
        },
        response_rule: "Report evidence-backed findings, artifacts produced, methodology, and verification. Include limits or unresolved uncertainty.",
        handoff_modes: CODE_HANDOFF,
    },
];

/// Returns the canonical contract for a Build mode.
///
/// # Panics
/// Panics if the static catalog omits the requested Build mode.
#[must_use]
pub fn build_mode_spec(mode: BuildSubmode) -> &'static BuildModeSpec {
    BUILD_MODE_SPECS
        .iter()
        .find(|spec| spec.mode == mode)
        .expect("every BuildSubmode must have one canonical BuildModeSpec")
}

/// Returns the catalog-owned default Build selection.
///
/// # Panics
/// Panics unless the static catalog defines exactly one session default.
#[must_use]
pub fn default_build_selection() -> ModeCandidates {
    let defaults = BUILD_MODE_SPECS
        .iter()
        .filter(|spec| spec.routing.session_default)
        .collect::<Vec<_>>();
    let [spec] = defaults.as_slice() else {
        panic!("Build mode catalog must define exactly one session default");
    };
    ModeCandidates::single(TurnMode::Build(spec.mode))
}

/// Returns the catalog-owned fallback selection for a prompt intent.
#[must_use]
pub fn prompt_fallback_selection(prompt_intent: PromptIntent) -> ModeCandidates {
    ModeCandidates::single(preferred_build_mode(prompt_intent))
}

/// Chooses the catalog-preferred fallback from an allowed Build candidate set.
#[must_use]
pub fn candidate_fallback(candidates: &ModeCandidates, prompt_intent: PromptIntent) -> TurnMode {
    let preferred = preferred_build_mode(prompt_intent);
    if candidates.contains(preferred) {
        return preferred;
    }
    ordered_candidate_modes(candidates)[0]
}

fn preferred_build_mode(prompt_intent: PromptIntent) -> TurnMode {
    let matches = BUILD_MODE_SPECS
        .iter()
        .filter(|spec| spec.routing.fallback_for.contains(&prompt_intent))
        .collect::<Vec<_>>();
    let [spec] = matches.as_slice() else {
        panic!("Build mode catalog must define exactly one fallback per prompt intent");
    };
    TurnMode::Build(spec.mode)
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

/// Returns Build-mode specs in canonical decision-tree order.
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
    fn catalog_has_exactly_one_spec_for_every_stable_mode_id() {
        let modes = BUILD_MODE_SPECS
            .iter()
            .map(|spec| spec.mode)
            .collect::<HashSet<_>>();

        assert_eq!(BUILD_MODE_SPECS.len(), 8);
        assert_eq!(modes.len(), BUILD_MODE_SPECS.len());
        for mode in [
            BuildSubmode::Chat,
            BuildSubmode::AdvancedChat,
            BuildSubmode::Brainstorm,
            BuildSubmode::FastCode,
            BuildSubmode::Code,
            BuildSubmode::RunVerify,
            BuildSubmode::Setup,
            BuildSubmode::Niche,
        ] {
            let spec = build_mode_spec(mode);
            assert_eq!(spec.mode, mode);
            assert_eq!(BuildSubmode::parse(spec.mode.mode_id()), Some(mode));
            assert!(!spec.router_trigger.is_empty());
            assert!(!spec.response_rule.is_empty());
        }
    }
    #[test]
    fn routing_defaults_and_prompt_preferences_come_from_the_catalog() {
        assert_eq!(default_build_selection().mode_labels(), vec!["code"]);
        for (intent, expected) in [
            (PromptIntent::Fresh, "code"),
            (PromptIntent::Ask, "advanced_chat"),
            (PromptIntent::Continue, "code"),
            (PromptIntent::RealtimeFollowUp, "code"),
        ] {
            assert_eq!(
                prompt_fallback_selection(intent).mode_labels(),
                vec![expected]
            );
            assert_eq!(
                BUILD_MODE_SPECS
                    .iter()
                    .filter(|spec| spec.routing.fallback_for.contains(&intent))
                    .count(),
                1,
            );
        }
        assert_eq!(
            BUILD_MODE_SPECS
                .iter()
                .filter(|spec| spec.routing.session_default)
                .count(),
            1,
        );
    }

    #[test]
    fn code_task_candidates_and_routing_order_come_from_the_catalog() {
        assert_eq!(
            code_task_selection().mode_labels(),
            vec!["run_verify", "fast_code", "setup", "code", "niche"]
        );
        assert_eq!(
            decision_ordered_specs()
                .into_iter()
                .map(|spec| spec.mode.mode_id())
                .collect::<Vec<_>>(),
            vec![
                "CHAT",
                "ADVANCED_CHAT",
                "BRAINSTORM",
                "RUN_VERIFY",
                "FAST_CODE",
                "SETUP",
                "CODE",
                "NICHE",
            ]
        );
    }
}
