//! Bundled skills: compile-time skill definitions shipped with Cersei.

use super::{LoadedSkill, SkillMeta};

/// A bundled skill definition.
pub struct BundledSkill {
    pub name: &'static str,
    pub description: &'static str,
    pub body: &'static str,
    pub user_invocable: bool,
}

/// All bundled skills.
pub const BUNDLED_SKILLS: &[BundledSkill] = &[
    BundledSkill {
        name: "simplify",
        description: "Review changed code for reuse, quality, and efficiency, then fix any issues found.",
        body: "Review recently changed code for reuse, quality, and efficiency.\n\n\
            Focus on:\n\
            - Reusing existing functions and utilities instead of duplicating behavior.\n\
            - Naming, structure, and error handling issues that affect maintainability.\n\
            - Practical performance improvements.\n\
            - Unnecessary complexity that can be simplified without broad refactors.\n\n\
            Fix issues you find when the task calls for implementation. Do not add unrelated features.",
        user_invocable: true,
    },
    BundledSkill {
        name: "remember",
        description: "Save information to persistent memory for future sessions.",
        body: "When the user asks to remember information, store the durable fact in memory.\n\n\
            Keep the memory concise, factual, and scoped to future usefulness. Do not store secrets unless the user explicitly asks and the runtime permits it.",
        user_invocable: true,
    },
    BundledSkill {
        name: "debug",
        description: "Investigate and diagnose a bug or issue.",
        body: "Investigate the reported issue from observable evidence.\n\n\
            Search relevant code, logs, and error messages. Identify the root cause before editing. When making a fix, keep it scoped to the bug and explain why the original behavior failed.",
        user_invocable: true,
    },
    BundledSkill {
        name: "stuck",
        description: "Get unstuck when you are blocked on a problem.",
        body: "When progress stalls, step back and reassess.\n\n\
            Summarize what has been tried, identify assumptions that may be wrong, look for a simpler path, and ask for clarification only when local evidence cannot resolve the ambiguity.",
        user_invocable: true,
    },
    BundledSkill {
        name: "verify",
        description: "Verify that recent changes work correctly end-to-end.",
        body: "Verify recent changes with the most relevant checks available.\n\n\
            Identify what changed, run focused tests or checks, inspect failures directly, and report any verification that could not be run.",
        user_invocable: true,
    },
    BundledSkill {
        name: "commit",
        description: "Create a git commit with a well-crafted message.",
        body: "Create a git commit for the current task when the user asks.\n\n\
            Inspect status and diffs first. Stage only relevant files. Write a concise message that explains the reason for the change, then commit.",
        user_invocable: true,
    },
    BundledSkill {
        name: "loop",
        description: "Run a prompt or slash command on a recurring interval.",
        body: "Set up recurring work when the user asks to poll or repeat a task.\n\n\
            Determine the intended interval and action, use the available scheduling tool, and keep the scheduled task narrowly scoped.",
        user_invocable: true,
    },
];

/// Get all user-invocable bundled skills.
#[must_use]
pub fn user_invocable_skills() -> Vec<&'static BundledSkill> {
    BUNDLED_SKILLS.iter().filter(|s| s.user_invocable).collect()
}

/// Convert a bundled skill to a `LoadedSkill`.
#[must_use]
pub fn load_bundled(skill: &BundledSkill) -> LoadedSkill {
    LoadedSkill {
        meta: SkillMeta {
            name: skill.name.to_string(),
            description: skill.description.to_string(),
            path: None,
            bundled: true,
        },
        content: skill.body.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_user_invocable() {
        let invocable = user_invocable_skills();
        assert!(invocable.len() >= 7);
        assert!(invocable.iter().all(|s| s.user_invocable));
    }

    #[test]
    fn test_load_bundled_body() {
        let skill = user_invocable_skills()
            .into_iter()
            .find(|skill| skill.name == "debug")
            .unwrap();
        let loaded = load_bundled(skill);
        assert!(loaded.content.contains("Investigate"));
        assert!(!loaded.content.contains("$ARGUMENTS"));
    }
}
