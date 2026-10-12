use async_trait::async_trait;
use serde::Deserialize;
use serde_json::Value;
use std::path::{Component, Path};

use crate::{
    PermissionLevel, Tool, ToolContext, ToolContract, ToolDisplayKind, ToolPresentation,
    ToolPreviewPolicy, ToolResult,
};
pub struct SkillTool;

impl SkillTool {
    pub const fn new() -> Self {
        Self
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

    fn presentation(&self, input: &Value) -> ToolPresentation {
        let mut presentation = crate::tool_presentation::subject(
            ToolDisplayKind::FileRead,
            "Read skill",
            input,
            "name",
        )
        .with_running_title("Reading skill")
        .with_preview(ToolPreviewPolicy::Compact);
        if let Some(path) = input
            .get("path")
            .and_then(Value::as_str)
            .filter(|path| !path.trim().is_empty())
        {
            presentation.title.push_str(" / ");
            presentation.title.push_str(path);
        }
        presentation
    }

    fn permission_level(&self) -> PermissionLevel {
        PermissionLevel::ReadOnly
    }

    fn input_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Exact skill name from Available skills or explicitly referenced by the user or active instructions. Referenced unlisted skills are also readable."
                },
                "path": {
                    "type": "string",
                    "description": "Optional file path relative to the named skill directory."
                }
            },
            "required": ["name"],
            "additionalProperties": false
        })
    }

    fn contract(&self) -> ToolContract {
        crate::compact_contract(
            self,
            "Read instructions for an active named skill before applying it unless already provided in <skill> context. Paths must remain inside that skill.",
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

        let Some(name) = input.name.as_deref().filter(|name| !name.trim().is_empty()) else {
            return ToolResult::error("read_skill requires a non-empty name.");
        };
        let Some(catalog) = ctx
            .extensions
            .get::<crate::prompt_context::PromptContextSnapshot>()
        else {
            return ToolResult::error("The active skill catalog is unavailable.");
        };
        let Some(skill) = catalog.find_short_name(name) else {
            let suggestions = catalog
                .skills()
                .map(|skill| skill.short_name().to_string())
                .filter(|short| short.contains(name) || name.contains(short.as_str()))
                .take(5)
                .collect::<Vec<_>>();
            let mut message = format!("Skill '{name}' not found.");
            if !suggestions.is_empty() {
                message.push_str(&format!("\n\nDid you mean: {}?", suggestions.join(", ")));
            }
            message.push_str("\n\nUse the exact skill name from the active skill instructions.");
            return ToolResult::error(message);
        };

        let load_context = crate::prompt_context::SkillLoadContext::new(
            ctx.cancel_token.clone(),
            ctx.invocation_deadline
                .map(crate::InvocationDeadline::instant),
        );

        if let Some(path) = input.path.as_deref().filter(|path| !path.trim().is_empty()) {
            if let Err(error) = validate_relative_skill_path(path) {
                return ToolResult::error(error);
            }
            return match skill.load_document(path, load_context).await {
                Ok(content) => ToolResult::success(content).with_metadata(serde_json::json!({
                    "skill_name": skill.name(),
                    "path": path,
                })),
                Err(error) => ToolResult::error(error),
            };
        }

        match skill.load_body(load_context).await {
            Ok(content) => ToolResult::success(content).with_metadata(serde_json::json!({
                "skill_name": skill.name(),
                "bundled": skill.bundled(),
                "path": skill.source_path(),
            })),
            Err(error) => ToolResult::error(error),
        }
    }
}

fn validate_relative_skill_path(path: &str) -> std::result::Result<(), String> {
    let path = Path::new(path);
    if path.is_absolute() {
        return Err("read_skill path must be relative to the named skill directory.".to_string());
    }
    if path.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return Err("read_skill path cannot contain '..' or root components.".to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ctx() -> ToolContext {
        let ctx =
            crate::test_support::tool_context_with_session(std::env::temp_dir(), "skill-test");
        ctx.extensions
            .insert(crate::prompt_context::PromptContextSnapshot::default());
        ctx
    }

    fn project_skill_ctx(root: &Path, name: &str) -> ToolContext {
        let skill = crate::skills::discovery::discover_catalog(Some(root))
            .find(name)
            .cloned()
            .expect("project skill should be discovered");
        let source_path = skill.meta.path.clone();
        let loader_path = source_path.clone();
        let body = skill.content;
        let registry = crate::prompt_context::PromptContextRegistry::new();
        registry
            .add_skill(
                crate::prompt_context::PromptOwner::native("mimir.test"),
                crate::prompt_context::SkillDescriptor {
                    local_name: skill.meta.name,
                    description: skill.meta.description,
                    source_path,
                    bundled: skill.meta.bundled,
                    listing: crate::prompt_context::SkillListing::Listed,
                    layer: crate::prompt_context::PromptLayer::Project,
                    order: 0,
                },
                std::sync::Arc::new(move |relative_path, _context| {
                    let body = body.clone();
                    let loader_path = loader_path.clone();
                    Box::pin(async move {
                        match relative_path {
                            None => Ok(body.clone()),
                            Some(relative_path) => {
                                let root = loader_path
                            .as_deref()
                            .and_then(|path| Path::new(path).parent())
                            .ok_or_else(|| {
                                "read_skill path is only available for directory-backed skills."
                                    .to_string()
                            })?;
                                let canonical_root = root.canonicalize().map_err(|error| {
                                    format!("Failed to read skill doc: {error}")
                                })?;
                                let target =
                                    root.join(relative_path).canonicalize().map_err(|error| {
                                        format!("Failed to read skill doc: {error}")
                                    })?;
                                if !target.starts_with(canonical_root) {
                                    return Err(
                                "read_skill path must stay inside the named skill directory."
                                    .to_string(),
                            );
                                }
                                std::fs::read_to_string(target)
                                    .map_err(|error| format!("Failed to read skill doc: {error}"))
                            }
                        }
                    })
                }),
            )
            .expect("project skill contribution should succeed");
        let ctx = crate::test_support::tool_context_with_session(root, "skill-test");
        ctx.extensions.insert(registry.snapshot());
        ctx
    }
    #[tokio::test]
    async fn skill_required_name_execution_and_contract_matrix() {
        let cases = [
            "test_skill_requires_name",
            "skill_tool_contract_matches_required_name_schema",
        ];

        for label in cases {
            let tool = SkillTool::new();
            match label {
                "test_skill_requires_name" => {
                    let result = tool.execute(serde_json::json!({}), &test_ctx()).await;
                    assert!(result.is_error, "{label}");
                    assert_eq!(
                        result.content, "read_skill requires a non-empty name.",
                        "{label}"
                    );
                }
                "skill_tool_contract_matches_required_name_schema" => {
                    let contract = tool.contract();
                    assert_eq!(
                        contract.summary,
                        "Read instructions for an active named skill before applying it unless already provided in <skill> context. Paths must remain inside that skill.",
                        "{label}: summary"
                    );

                    assert_eq!(contract.usage, "", "{label}: usage");
                    assert!(contract.examples.is_empty(), "{label}: examples");
                    assert_eq!(contract.recovery, "", "{label}: recovery");
                    assert_eq!(
                        tool.input_schema()["required"],
                        serde_json::json!(["name"]),
                        "{label}"
                    );
                    assert_eq!(tool.name(), crate::tool_names::SKILL, "{label}");
                    let presentation = tool.presentation(&Value::Null);
                    assert_eq!(presentation.preview, ToolPreviewPolicy::Compact, "{label}");
                    assert_eq!(presentation.title, "Read skill", "{label}");
                }
                _ => unreachable!(),
            }
        }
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
    async fn plugin_skills_read_by_short_name_even_when_unlisted() {
        let registry = crate::prompt_context::PromptContextRegistry::new();
        registry
            .add_skill(
                crate::prompt_context::PromptOwner::guest("dev.example.kit", "activation"),
                crate::prompt_context::SkillDescriptor {
                    local_name: "review".into(),
                    description: "Review".into(),
                    source_path: None,
                    bundled: false,
                    listing: crate::prompt_context::SkillListing::Unlisted,
                    layer: crate::prompt_context::PromptLayer::Plugin,
                    order: 0,
                },
                std::sync::Arc::new(|path, _| {
                    Box::pin(async move { Ok(path.unwrap_or_else(|| "body".into())) })
                }),
            )
            .unwrap();
        let ctx = test_ctx();
        ctx.extensions.insert(registry.snapshot());
        let tool = SkillTool::new();
        let schema = tool.input_schema();
        let name_description = schema["properties"]["name"]["description"]
            .as_str()
            .unwrap();
        assert!(name_description.contains("explicitly referenced"));
        assert!(name_description.contains("unlisted skills"));
        assert_eq!(registry.snapshot().listed_skills().count(), 0);

        let body = tool
            .execute(serde_json::json!({"name": "review"}), &ctx)
            .await;
        assert!(!body.is_error, "{}", body.content);
        assert_eq!(body.content, "body");
        assert_eq!(
            body.metadata.as_ref().unwrap()["skill_name"],
            "dev.example.kit:review"
        );
        let document = tool
            .execute(
                serde_json::json!({"name": "review", "path": "references/rubric.md"}),
                &ctx,
            )
            .await;
        assert_eq!(document.content, "references/rubric.md");

        let qualified = tool
            .execute(serde_json::json!({"name": "dev.example.kit:review"}), &ctx)
            .await;
        assert!(qualified.is_error);
        assert!(
            qualified.content.contains("Did you mean: review?"),
            "{}",
            qualified.content
        );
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

        let tool = SkillTool::new();
        let ctx = project_skill_ctx(tmp.path(), "aws-deploy");

        let r = tool
            .execute(serde_json::json!({"name": "aws-deploy"}), &ctx)
            .await;
        assert!(!r.is_error);
        assert!(r.content.contains("CDK"));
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

        let tool = SkillTool::new();
        let ctx = project_skill_ctx(tmp.path(), "aws-deploy");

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

        let tool = SkillTool::new();
        let ctx = project_skill_ctx(tmp.path(), "aws-deploy");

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

    #[cfg(unix)]
    #[tokio::test]
    async fn skill_path_propagates_loader_symlink_escape_error() {
        let tmp = tempfile::tempdir().unwrap();
        let skill_dir = tmp.path().join(".mimir/skills/aws-deploy");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: aws-deploy\ndescription: Deploy to AWS\n---\n\n# AWS Deploy",
        )
        .unwrap();
        std::fs::write(tmp.path().join("outside.md"), "secret").unwrap();
        std::os::unix::fs::symlink(tmp.path().join("outside.md"), skill_dir.join("link.md"))
            .unwrap();
        let tool = SkillTool::new();
        let ctx = project_skill_ctx(tmp.path(), "aws-deploy");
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
        assert_eq!(
            r.content,
            "read_skill path must stay inside the named skill directory."
        );
    }
}
