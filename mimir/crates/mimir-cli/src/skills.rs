use std::{
    collections::BTreeMap,
    path::{Component, Path},
    sync::Arc,
};

use mimir_tools::prompt_context::{
    PromptContextRegistry, PromptContribution, PromptLayer, PromptOwner, PromptSectionSpec,
    PromptStability, SkillDescriptor,
};

use crate::session::SessionConfig;

const INSTRUCTIONS_OWNER: &str = "mimir.instructions";
const SKILLS_OWNER: &str = "mimir.skills";

#[derive(Clone)]
pub(crate) struct NativePromptContext {
    registry: PromptContextRegistry,
    guideline: Option<NativeGuideline>,
    skills: BTreeMap<String, NativeSkill>,
}

#[derive(Clone)]
struct NativeGuideline {
    content: String,
    contribution: PromptContribution,
}

#[derive(Clone)]
struct NativeSkill {
    descriptor: SkillDescriptor,
    body: String,
    source_path: Option<String>,
    contribution: PromptContribution,
}

struct DiscoveredNativeSkill {
    descriptor: SkillDescriptor,
    body: String,
    source_path: Option<String>,
}

impl NativePromptContext {
    pub(crate) fn for_session(session: &SessionConfig) -> Self {
        Self::for_project(&session.cwd, session.project_trusted)
    }

    fn for_project(cwd: &Path, project_trusted: bool) -> Self {
        let mut context = Self {
            registry: PromptContextRegistry::new(),
            guideline: None,
            skills: BTreeMap::new(),
        };
        context.refresh_project(cwd, project_trusted);
        context
    }

    pub(crate) fn registry(&self) -> PromptContextRegistry {
        self.registry.clone()
    }

    pub(crate) fn refresh(&mut self, session: &SessionConfig) {
        self.refresh_project(&session.cwd, session.project_trusted);
    }

    fn refresh_project(&mut self, cwd: &Path, project_trusted: bool) {
        self.refresh_guideline(crate::agent::guideline_context(cwd));
        self.refresh_skills(cwd, project_trusted);
    }

    fn refresh_guideline(&mut self, content: String) {
        if content.trim().is_empty() {
            if let Some(previous) = self.guideline.take() {
                self.registry
                    .withdraw(&previous.contribution)
                    .expect("tracked native guideline generation is current");
            }
            return;
        }

        if self
            .guideline
            .as_ref()
            .is_some_and(|previous| previous.content == content)
        {
            return;
        }

        let spec = PromptSectionSpec {
            local_name: "guidelines".to_string(),
            content: content.clone(),
            stability: PromptStability::Stable,
            layer: PromptLayer::Project,
            order: 0,
        };
        let owner = PromptOwner::native(INSTRUCTIONS_OWNER);
        let contribution = match self.guideline.take() {
            Some(previous) => self
                .registry
                .replace_section(owner, previous.contribution.generation(), spec)
                .expect("tracked native guideline generation is current"),
            None => self
                .registry
                .add_section(owner, spec)
                .expect("native guideline identity is valid"),
        };
        self.guideline = Some(NativeGuideline {
            content,
            contribution,
        });
    }

    fn refresh_skills(&mut self, cwd: &Path, project_trusted: bool) {
        let project_root = project_trusted.then_some(cwd);
        let discovered = mimir_tools::skills::discovery::discover_catalog(project_root)
            .skills()
            .iter()
            .cloned()
            .enumerate()
            .map(|(order, skill)| {
                let layer = if skill.meta.bundled {
                    PromptLayer::Base
                } else if skill
                    .meta
                    .path
                    .as_deref()
                    .is_some_and(|path| Path::new(path).starts_with(cwd))
                {
                    PromptLayer::Project
                } else {
                    PromptLayer::User
                };
                let descriptor = SkillDescriptor {
                    local_name: skill.meta.name.clone(),
                    description: skill.meta.description,
                    source_path: skill.meta.path.clone(),
                    bundled: skill.meta.bundled,
                    layer,
                    order: i32::try_from(order).unwrap_or(i32::MAX),
                };
                (
                    skill.meta.name.to_ascii_lowercase(),
                    DiscoveredNativeSkill {
                        descriptor,
                        body: skill.content,
                        source_path: skill.meta.path,
                    },
                )
            })
            .collect::<BTreeMap<_, _>>();

        let mut previous = std::mem::take(&mut self.skills);
        let mut current = BTreeMap::new();
        for (name, skill) in discovered {
            let native = match previous.remove(&name) {
                Some(previous)
                    if previous.descriptor == skill.descriptor
                        && previous.body == skill.body
                        && previous.source_path == skill.source_path =>
                {
                    previous
                }
                Some(previous) => {
                    let contribution = self
                        .registry
                        .replace_skill(
                            PromptOwner::native(SKILLS_OWNER),
                            previous.contribution.generation(),
                            skill.descriptor.clone(),
                            skill_loader(skill.body.clone(), skill.source_path.clone()),
                        )
                        .expect("tracked native skill generation is current");
                    NativeSkill {
                        descriptor: skill.descriptor,
                        body: skill.body,
                        source_path: skill.source_path,
                        contribution,
                    }
                }
                None => {
                    let contribution = self
                        .registry
                        .add_skill(
                            PromptOwner::native(SKILLS_OWNER),
                            skill.descriptor.clone(),
                            skill_loader(skill.body.clone(), skill.source_path.clone()),
                        )
                        .expect("discovery emits valid unique skill identities");
                    NativeSkill {
                        descriptor: skill.descriptor,
                        body: skill.body,
                        source_path: skill.source_path,
                        contribution,
                    }
                }
            };
            current.insert(name, native);
        }
        for removed in previous.into_values() {
            self.registry
                .withdraw(&removed.contribution)
                .expect("tracked native skill generation is current");
        }
        self.skills = current;
    }
}

fn skill_loader(
    body: String,
    source_path: Option<String>,
) -> mimir_tools::prompt_context::SkillBodyLoader {
    Arc::new(move |relative_path, _context| {
        let body = body.clone();
        let source_path = source_path.clone();
        Box::pin(async move {
            match relative_path {
                None => Ok(body),
                Some(relative_path) => {
                    read_skill_document(source_path.as_deref(), &relative_path).await
                }
            }
        })
    })
}

#[cfg(test)]
pub(crate) fn prompt_context_registry_for_session(
    session: &SessionConfig,
) -> PromptContextRegistry {
    NativePromptContext::for_session(session).registry()
}

async fn read_skill_document(
    source_path: Option<&str>,
    relative_path: &str,
) -> Result<String, String> {
    let relative = Path::new(relative_path);
    if relative.is_absolute()
        || relative.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err("read_skill path must stay inside the named skill directory.".to_string());
    }
    let root = source_path
        .and_then(|path| Path::new(path).parent())
        .ok_or_else(|| {
            "read_skill path is only available for directory-backed skills.".to_string()
        })?;
    let canonical_root = tokio::fs::canonicalize(root)
        .await
        .map_err(|error| format!("Failed to read skill doc: {error}"))?;
    let target = tokio::fs::canonicalize(root.join(relative))
        .await
        .map_err(|error| format!("Failed to read skill doc: {error}"))?;
    if !target.starts_with(canonical_root) {
        return Err("read_skill path must stay inside the named skill directory.".to_string());
    }
    tokio::fs::read_to_string(target)
        .await
        .map_err(|error| format!("Failed to read skill doc: {error}"))
}

pub(crate) fn skill_metas(
    snapshot: &mimir_tools::prompt_context::PromptContextSnapshot,
) -> Vec<mimir_tools::skills::SkillMeta> {
    snapshot
        .skills()
        .map(|skill| mimir_tools::skills::SkillMeta {
            name: skill.name().to_string(),
            description: skill.description().to_string(),
            path: skill.source_path().map(str::to_string),
            bundled: skill.bundled(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_skill(root: &Path, directory: &str, name: &str, body: &str) {
        let directory = root.join(".mimir/skills").join(directory);
        std::fs::create_dir_all(&directory).expect("skill directory should be created");
        std::fs::write(
            directory.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: test skill\n---\n{body}"),
        )
        .expect("skill should be written");
    }

    fn guideline(
        snapshot: &mimir_tools::prompt_context::PromptContextSnapshot,
    ) -> mimir_tools::prompt_context::PinnedPromptSection<'_> {
        snapshot
            .sections(PromptStability::Stable)
            .find(|section| section.owner().id() == INSTRUCTIONS_OWNER)
            .expect("native guideline should be present")
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "the refresh regression keeps edits, pinned readers, and withdrawal in one lifecycle"
    )]
    async fn native_refresh_replaces_edits_and_withdraws_deleted_files_without_retargeting_pins() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("AGENTS.md"), "guideline generation one")
            .expect("guideline should be written");
        write_skill(
            temp.path(),
            "issue-26-alpha",
            "issue-26-alpha",
            "alpha generation one",
        );

        let mut native = NativePromptContext::for_project(temp.path(), true);
        let first = native.registry().snapshot();
        let first_guideline = guideline(&first);
        let first_alpha = first
            .find_skill_named("issue-26-alpha")
            .expect("first skill should be present");
        assert!(
            first_guideline
                .content()
                .contains("guideline generation one")
        );
        assert_eq!(
            first_alpha
                .load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
                .await
                .unwrap(),
            "alpha generation one"
        );

        std::fs::write(temp.path().join("AGENTS.md"), "guideline generation two")
            .expect("guideline should be replaced");
        write_skill(
            temp.path(),
            "issue-26-alpha",
            "issue-26-alpha",
            "alpha generation two",
        );
        write_skill(
            temp.path(),
            "issue-26-beta",
            "issue-26-beta",
            "beta generation one",
        );
        native.refresh_project(temp.path(), true);

        let second = native.registry().snapshot();
        let second_guideline = guideline(&second);
        let second_alpha = second
            .find_skill_named("issue-26-alpha")
            .expect("replacement skill should be present");
        assert_ne!(first_guideline.generation(), second_guideline.generation());
        assert_ne!(first_alpha.generation(), second_alpha.generation());
        assert!(
            second_guideline
                .content()
                .contains("guideline generation two")
        );
        assert_eq!(
            second_alpha
                .load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
                .await
                .unwrap(),
            "alpha generation two"
        );
        assert_eq!(
            second
                .find_skill_named("issue-26-beta")
                .expect("added skill should be present")
                .load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
                .await
                .unwrap(),
            "beta generation one"
        );
        assert!(
            first_guideline
                .content()
                .contains("guideline generation one")
        );
        assert_eq!(
            first_alpha
                .load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
                .await
                .unwrap(),
            "alpha generation one"
        );

        std::fs::remove_dir_all(temp.path().join(".mimir/skills/issue-26-alpha"))
            .expect("first skill should be removed");
        native.refresh_project(temp.path(), true);
        assert!(
            native
                .registry()
                .snapshot()
                .find_skill_named("issue-26-alpha")
                .is_none()
        );
        assert_eq!(
            first_alpha
                .load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
                .await
                .unwrap(),
            "alpha generation one"
        );
        assert_eq!(
            second_alpha
                .load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
                .await
                .unwrap(),
            "alpha generation two"
        );
    }
}
