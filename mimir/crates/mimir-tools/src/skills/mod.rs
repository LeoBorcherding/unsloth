//! Agent Skills discovery and loading for Mimir.
//!
//! Supported disk format:
//! - `<skills-root>/<name>/SKILL.md` with YAML frontmatter containing `name`
//!   and `description`.

pub mod bundled;
pub mod discovery;

use serde::{Deserialize, Serialize};

/// Metadata about a discovered skill.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkillMeta {
    /// Kebab-case skill name.
    pub name: String,
    /// One-line description from frontmatter.
    pub description: String,
    /// Absolute or repo-relative path to `SKILL.md` when loaded from disk.
    pub path: Option<String>,
    /// Whether this is a built-in bundled skill.
    pub bundled: bool,
}

/// A loaded skill ready for expansion.
#[derive(Debug, Clone)]
pub struct LoadedSkill {
    pub meta: SkillMeta,
    /// Markdown body (frontmatter stripped).
    pub content: String,
}
