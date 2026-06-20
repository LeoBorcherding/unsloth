//! Skill tool: list and read skill documentation.

use super::*;
use crate::skills::discovery;
use serde::Deserialize;
use std::path::{Component, Path, PathBuf};

pub struct SkillTool {
    /// Project root for skill discovery.
    project_root: Option<std::path::PathBuf>,
    /// Extra directories to search for skills.
    extra_paths: Vec<std::path::PathBuf>,
}

impl SkillTool {
    pub fn new() -> Self {
        Self {
            project_root: None,
            extra_paths: Vec::new(),
        }
    }

    pub fn with_project_root(mut self, root: impl Into<std::path::PathBuf>) -> Self {
        self.project_root = Some(root.into());
        self
    }

    pub fn with_extra_path(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.extra_paths.push(path.into());
        self
    }

    pub fn with_extra_paths(mut self, paths: Vec<std::path::PathBuf>) -> Self {
        self.extra_paths.extend(paths);
        self
    }
}

impl Default for SkillTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SkillTool {
    fn name(&self) -> &str {
        crate::tool_names::SKILL
    }

    fn display_kind(&self) -> ToolDisplayKind {
        ToolDisplayKind::Generic
    }

    fn description(&self) -> &str {
        "Read a specific skill document before applying that skill. This does not execute or expand skill templates."
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Custom
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Skill name to read."
                },
                "path": {
                    "type": "string",
                    "description": "Optional path relative to the named skill directory."
                }
            },
            "required": ["name"],
            "additionalProperties": false
        })
    }

    fn contract(&self) -> ToolContract {
        crate::explicit_contract(
            self,
            "Read the documentation for a named skill.",
            "Call this before applying a requested or relevant skill. name is required. Optional path must be relative to the named skill directory and cannot be absolute or contain parent traversal.",
            &[
                r#"{"name":"debug"}"#,
                r#"{"name":"aws-deploy","path":"docs/guide.md"}"#,
            ],
            "If the skill is missing, use an exact skill name from the active skill instructions. If path is rejected, keep it relative to that skill directory.",
        )
    }

    async fn execute(&self, input: Value, ctx: &ToolContext) -> ToolResult {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input {
            name: Option<String>,
            path: Option<String>,
        }

        let input: Input = match serde_json::from_value(input) {
            Ok(i) => i,
            Err(e) => return ToolResult::error(format!("Invalid input: {}", e)),
        };

        let project_root = self
            .project_root
            .as_deref()
            .or_else(|| Some(ctx.working_dir.as_path()));
        let Some(name) = input.name.as_deref().filter(|name| !name.trim().is_empty()) else {
            return ToolResult::error("agent_skill_read_doc requires a non-empty name.");
        };

        let loaded = discovery::load_skill(name, project_root, &self.extra_paths);

        match loaded {
            Some(skill) => {
                if let Some(path) = input.path.as_deref().filter(|path| !path.trim().is_empty()) {
                    return read_skill_path(&skill, path, &ctx.working_dir);
                }

                let meta = serde_json::json!({
                    "skill_name": skill.meta.name,
                    "format": format!("{:?}", skill.meta.format),
                    "bundled": skill.meta.bundled,
                    "path": skill.meta.path,
                    "allowed_tools": skill.meta.allowed_tools,
                });

                ToolResult::success(skill.content).with_metadata(meta)
            }
            None => {
                // Suggest similar skills
                let all = discovery::discover_all(project_root, &self.extra_paths);
                let suggestions: Vec<&str> = all
                    .iter()
                    .filter(|s| s.name.contains(name) || name.contains(&s.name))
                    .map(|s| s.name.as_str())
                    .take(5)
                    .collect();

                let mut msg = format!("Skill '{name}' not found.");
                if !suggestions.is_empty() {
                    msg.push_str(&format!("\n\nDid you mean: {}?", suggestions.join(", ")));
                }
                msg.push_str("\n\nUse the exact skill name from the active skill instructions.");
                ToolResult::error(msg)
            }
        }
    }
}

fn read_skill_path(
    skill: &crate::skills::LoadedSkill,
    relative_path: &str,
    working_dir: &Path,
) -> ToolResult {
    let Some(root) = skill_root(skill) else {
        return ToolResult::error(
            "agent_skill_read_doc path is only available for directory-backed skills.",
        );
    };
    if let Err(error) = validate_relative_skill_path(relative_path) {
        return ToolResult::error(error);
    }

    let resolved = root.join(relative_path);
    let canonical_root = match root.canonicalize() {
        Ok(path) => path,
        Err(error) => {
            return ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to read skill doc",
                &error,
                "path",
                relative_path,
                &root,
                working_dir,
            ));
        }
    };
    let canonical_target = match resolved.canonicalize() {
        Ok(path) => path,
        Err(error) => {
            return ToolResult::error(crate::path_guidance::path_io_error(
                "Failed to read skill doc",
                &error,
                "path",
                relative_path,
                &resolved,
                working_dir,
            ));
        }
    };
    if !canonical_target.starts_with(&canonical_root) {
        return ToolResult::error(
            "agent_skill_read_doc path must stay inside the named skill directory.",
        );
    }

    match std::fs::read_to_string(&canonical_target) {
        Ok(content) => ToolResult::success(content).with_metadata(serde_json::json!({
            "skill_name": skill.meta.name,
            "path": canonical_target.display().to_string(),
        })),
        Err(error) => ToolResult::error(crate::path_guidance::path_io_error(
            "Failed to read skill doc",
            &error,
            "path",
            relative_path,
            &canonical_target,
            working_dir,
        )),
    }
}

fn skill_root(skill: &crate::skills::LoadedSkill) -> Option<PathBuf> {
    if skill.meta.format != crate::skills::SkillFormat::Skills {
        return None;
    }
    let skill_file = skill.meta.path.as_deref()?;
    Path::new(skill_file).parent().map(Path::to_path_buf)
}

fn validate_relative_skill_path(path: &str) -> std::result::Result<(), String> {
    let path = Path::new(path);
    if path.is_absolute() {
        return Err(
            "agent_skill_read_doc path must be relative to the named skill directory.".to_string(),
        );
    }
    if path.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return Err(
            "agent_skill_read_doc path cannot contain '..' or root components.".to_string(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx() -> ToolContext {
        crate::test_support::tool_context_with_session(std::env::temp_dir(), "skill-test")
    }

    #[tokio::test]
    async fn test_skill_requires_name() {
        let tool = SkillTool::new();
        let r = tool.execute(serde_json::json!({}), &test_ctx()).await;
        assert!(r.is_error);
        assert!(r.content.contains("requires a non-empty name"));
    }

    #[test]
    fn skill_tool_description_matches_required_name_schema() {
        let tool = SkillTool::new();

        assert!(!tool.description().contains("List available skills"));
        assert!(
            tool.description()
                .contains("Read a specific skill document")
        );
        assert_eq!(
            tool.input_schema()["required"]
                .as_array()
                .expect("required fields should be an array")[0],
            "name"
        );
    }

    #[tokio::test]
    async fn test_skill_load_bundled() {
        let tool = SkillTool::new();
        let r = tool
            .execute(
                serde_json::json!({
                    "name": "debug"
                }),
                &test_ctx(),
            )
            .await;
        assert!(!r.is_error);
        assert!(r.content.contains("$ARGUMENTS"));
        assert!(r.metadata.is_some());
        assert_eq!(r.metadata.as_ref().unwrap()["bundled"], true);
    }

    #[tokio::test]
    async fn test_skill_load_by_alias() {
        let tool = SkillTool::new();
        let r = tool
            .execute(serde_json::json!({"name": "diagnose"}), &test_ctx())
            .await;
        assert!(!r.is_error);
        assert!(r.content.contains("$ARGUMENTS"));
    }

    #[tokio::test]
    async fn test_skill_not_found() {
        let tool = SkillTool::new();
        let r = tool
            .execute(serde_json::json!({"name": "nonexistent"}), &test_ctx())
            .await;
        assert!(r.is_error);
        assert!(r.content.contains("not found"));
    }

    #[tokio::test]
    async fn test_skill_load_from_disk() {
        let tmp = tempfile::tempdir().unwrap();
        let cmd_dir = tmp.path().join(".mimir/commands");
        std::fs::create_dir_all(&cmd_dir).unwrap();
        std::fs::write(
            cmd_dir.join("my-deploy.md"),
            "---\ndescription: Deploy the app\n---\n\nDeploy $ARGUMENTS to production.",
        )
        .unwrap();

        let tool = SkillTool::new().with_project_root(tmp.path());
        let ctx = ToolContext {
            working_dir: tmp.path().to_path_buf(),
            ..test_ctx()
        };

        let r = tool
            .execute(serde_json::json!({"name": "my-deploy"}), &ctx)
            .await;
        assert!(!r.is_error);
        assert!(r.content.contains("Deploy $ARGUMENTS to production"));
        assert_eq!(r.metadata.as_ref().unwrap()["format"], "Commands");
    }

    #[tokio::test]
    async fn test_skill_skills_format() {
        let tmp = tempfile::tempdir().unwrap();
        let skill_dir = tmp.path().join(".mimir/skills/aws-deploy");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: aws-deploy\ndescription: Deploy to AWS\n---\n\n# AWS Deploy\n\nUse CDK to deploy.",
        )
        .unwrap();

        let tool = SkillTool::new().with_project_root(tmp.path());
        let ctx = ToolContext {
            working_dir: tmp.path().to_path_buf(),
            ..test_ctx()
        };

        let r = tool
            .execute(serde_json::json!({"name": "aws-deploy"}), &ctx)
            .await;
        assert!(!r.is_error);
        assert!(r.content.contains("CDK"));
        assert_eq!(r.metadata.as_ref().unwrap()["format"], "Skills");
    }

    #[tokio::test]
    async fn skill_path_reads_relative_file_inside_named_skill() {
        let tmp = tempfile::tempdir().unwrap();
        let skill_dir = tmp.path().join(".mimir/skills/aws-deploy");
        std::fs::create_dir_all(skill_dir.join("docs")).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: aws-deploy\ndescription: Deploy to AWS\n---\n\n# AWS Deploy",
        )
        .unwrap();
        std::fs::write(skill_dir.join("docs/guide.md"), "Use CDK.").unwrap();

        let tool = SkillTool::new().with_project_root(tmp.path());
        let ctx = ToolContext {
            working_dir: tmp.path().to_path_buf(),
            ..test_ctx()
        };

        let r = tool
            .execute(
                serde_json::json!({
                    "name": "aws-deploy",
                    "path": "docs/guide.md"
                }),
                &ctx,
            )
            .await;

        assert!(!r.is_error);
        assert!(r.content.contains("Use CDK"));
        assert_eq!(r.metadata.as_ref().unwrap()["skill_name"], "aws-deploy");
    }

    #[tokio::test]
    async fn skill_path_rejects_absolute_and_parent_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let skill_dir = tmp.path().join(".mimir/skills/aws-deploy");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: aws-deploy\ndescription: Deploy to AWS\n---\n\n# AWS Deploy",
        )
        .unwrap();

        let tool = SkillTool::new().with_project_root(tmp.path());
        let ctx = ToolContext {
            working_dir: tmp.path().to_path_buf(),
            ..test_ctx()
        };

        let absolute = tool
            .execute(
                serde_json::json!({
                    "name": "aws-deploy",
                    "path": "/etc/passwd"
                }),
                &ctx,
            )
            .await;
        assert!(absolute.is_error);
        assert!(absolute.content.contains("must be relative"));

        let parent = tool
            .execute(
                serde_json::json!({
                    "name": "aws-deploy",
                    "path": "../outside.md"
                }),
                &ctx,
            )
            .await;
        assert!(parent.is_error);
        assert!(parent.content.contains("cannot contain '..'"));
    }

    #[tokio::test]
    async fn skill_path_rejects_symlink_escape() {
        let tmp = tempfile::tempdir().unwrap();
        let skill_dir = tmp.path().join(".mimir/skills/aws-deploy");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: aws-deploy\ndescription: Deploy to AWS\n---\n\n# AWS Deploy",
        )
        .unwrap();
        std::fs::write(tmp.path().join("outside.md"), "secret").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(tmp.path().join("outside.md"), skill_dir.join("link.md"))
            .unwrap();

        #[cfg(unix)]
        {
            let tool = SkillTool::new().with_project_root(tmp.path());
            let ctx = ToolContext {
                working_dir: tmp.path().to_path_buf(),
                ..test_ctx()
            };

            let r = tool
                .execute(
                    serde_json::json!({
                        "name": "aws-deploy",
                        "path": "link.md"
                    }),
                    &ctx,
                )
                .await;
            assert!(r.is_error);
            assert!(r.content.contains("inside the named skill directory"));
        }
    }

    #[tokio::test]
    async fn test_real_user_skills() {
        // Try loading "design" if it exists in the user's Mimir commands.
        let tool = SkillTool::new();
        let r = tool
            .execute(serde_json::json!({"name": "design"}), &test_ctx())
            .await;
        if !r.is_error {
            println!("Loaded real user skill 'design': {} chars", r.content.len());
            assert!(r.content.len() > 100); // design.md is substantial
        }
    }
}
