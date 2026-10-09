pub(crate) mod file;

use std::{
    collections::BTreeMap,
    path::{Component, Path},
    sync::Arc,
};

use mimir_tools::prompt_context::{
    PromptContextRegistry, PromptContribution, PromptLayer, PromptOwner, PromptSectionSpec,
    PromptStability, SkillDescriptor,
};

use crate::{config::ConfigStore, session::SessionConfig};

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
    /// Compare disk candidates with the bodies actually retained by this owner.
    pub(crate) fn pending_skill_names(
        &self,
        cwd: &Path,
        trusted: bool,
    ) -> std::collections::HashSet<String> {
        mimir_tools::skills::discovery::discover_catalog(trusted.then_some(cwd))
            .skills()
            .iter()
            .filter_map(|skill| {
                let name = skill.meta.name.to_ascii_lowercase();
                let unchanged = self.skills.get(&name).is_some_and(|applied| {
                    applied.body == skill.content
                        && applied.source_path == skill.meta.path
                        && applied.descriptor.description == skill.meta.description
                        && applied.descriptor.listing == skill.listing
                });
                (!unchanged).then_some(name)
            })
            .collect()
    }

    pub(crate) fn for_session(session: &SessionConfig) -> Self {
        let mut context = Self {
            registry: PromptContextRegistry::new(),
            guideline: None,
            skills: BTreeMap::new(),
        };
        let store = ConfigStore::from_agent_dir(&session.agent_dir);
        for warning in context.refresh(&store, session) {
            tracing::warn!(%warning, "skill policy diagnostic");
        }
        context
    }

    pub(crate) fn registry(&self) -> PromptContextRegistry {
        self.registry.clone()
    }

    pub(crate) fn refresh(&mut self, store: &ConfigStore, session: &SessionConfig) -> Vec<String> {
        self.refresh_guideline(crate::agent::guideline_context(&session.cwd));
        self.refresh_skills(&session.cwd, session.project_trusted);
        self.refresh_policy(store, &session.cwd, session.project_trusted)
    }

    /// Apply only selection policy at the caller's quiescent configuration boundary.
    /// Existing snapshots retain their skills and exact generations.
    fn refresh_policy(
        &self,
        store: &ConfigStore,
        cwd: &Path,
        project_trusted: bool,
    ) -> Vec<String> {
        let catalog = store.load_skill_policy(cwd, project_trusted);
        self.registry.set_skill_policy(catalog.policy);
        catalog.warnings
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
                    listing: skill.listing,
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

/// A skill people can pick. `meta` keeps the canonical identity a selection
/// submits; `label` is the catalog's short name, the one the model sees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SkillChoice {
    pub(crate) meta: mimir_tools::skills::SkillMeta,
    pub(crate) label: String,
}

pub(crate) fn skill_choices(
    snapshot: &mimir_tools::prompt_context::PromptContextSnapshot,
) -> Vec<SkillChoice> {
    snapshot
        .skills()
        .map(|skill| SkillChoice {
            meta: mimir_tools::skills::SkillMeta {
                name: skill.name().to_string(),
                description: skill.description().to_string(),
                path: skill.source_path().map(str::to_string),
                bundled: skill.bundled(),
            },
            label: skill.short_name().to_string(),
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

    #[tokio::test]
    async fn read_skill_document_reads_a_sibling_resource_under_any_root_shape() {
        let extra = tempfile::tempdir().unwrap();
        let skill_dir = extra.path().join("extra-skill");
        std::fs::create_dir_all(&skill_dir).unwrap();
        let skill_file = skill_dir.join("SKILL.md");
        std::fs::write(
            &skill_file,
            "---\nname: extra-skill\ndescription: test\n---\nBody",
        )
        .unwrap();
        std::fs::write(skill_dir.join("reference.md"), "resource body").unwrap();

        let source_path = skill_file.display().to_string();
        assert_eq!(
            read_skill_document(Some(&source_path), "reference.md")
                .await
                .unwrap(),
            "resource body"
        );
        assert!(
            read_skill_document(Some(&source_path), "../outside.md")
                .await
                .is_err()
        );
    }

    fn guideline(
        snapshot: &mimir_tools::prompt_context::PromptContextSnapshot,
    ) -> mimir_tools::prompt_context::PinnedPromptSection<'_> {
        snapshot
            .sections(PromptStability::Stable)
            .find(|section| section.owner().id() == INSTRUCTIONS_OWNER)
            .expect("native guideline should be present")
    }

    #[test]
    fn initial_context_uses_custom_session_agent_dir_skill_policy() {
        let temp = tempfile::tempdir().unwrap();
        write_skill(
            temp.path(),
            "custom-store-skill",
            "custom-store-skill",
            "body",
        );
        let mut session = SessionConfig::with_id(temp.path(), "custom-skill-policy");
        session.agent_dir = temp.path().join("custom-agent");
        session.project_trusted = true;
        std::fs::create_dir_all(&session.agent_dir).unwrap();
        std::fs::write(
            session.agent_dir.join("settings.json"),
            r#"{"skills":{"custom-store-skill":{"enabled":false}}}"#,
        )
        .unwrap();

        let native = NativePromptContext::for_session(&session);
        assert!(
            native
                .registry()
                .inventory_snapshot()
                .find_skill_named("custom-store-skill")
                .is_some()
        );
        assert!(
            native
                .registry()
                .snapshot()
                .find_skill_named("custom-store-skill")
                .is_none()
        );
    }

    #[tokio::test]
    async fn policy_refresh_preserves_duplicate_winner_inventory_and_old_pin() {
        let temp = tempfile::tempdir().unwrap();
        let store = crate::config::ConfigStore::from_agent_dir(temp.path().join("settings"));
        write_skill(
            temp.path(),
            "policy-duplicate",
            "policy-duplicate",
            "winner",
        );
        let lower = temp.path().join(".agents/skills/policy-duplicate");
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::write(
            lower.join("SKILL.md"),
            "---\nname: policy-duplicate\ndescription: lower\n---\nshadowed",
        )
        .unwrap();
        let mut session = SessionConfig::with_id(temp.path(), "policy-duplicate");
        session.agent_dir = store.agent_dir().to_path_buf();
        session.project_trusted = true;
        let native = NativePromptContext::for_session(&session);
        let old = native
            .registry()
            .snapshot()
            .find_skill_named("policy-duplicate")
            .unwrap();
        let policy_path = temp.path().join(".mimir/settings.json");
        let policy = crate::config::SkillPolicyDocument::read(&policy_path).unwrap();
        policy.set_enabled("POLICY-DUPLICATE", false).unwrap();
        assert!(native.refresh_policy(&store, temp.path(), true).is_empty());
        assert!(
            native
                .registry()
                .snapshot()
                .find_skill_named("policy-duplicate")
                .is_none()
        );
        assert_eq!(
            native
                .registry()
                .inventory_snapshot()
                .find_skill_named("policy-duplicate")
                .unwrap()
                .generation(),
            old.generation()
        );
        let catalog = mimir_tools::skills::discovery::discover_catalog(Some(temp.path()));
        assert_eq!(
            catalog
                .definitions()
                .filter(|(skill, _)| skill.meta.name == "policy-duplicate")
                .count(),
            2
        );
        assert_eq!(
            old.load_body(mimir_tools::prompt_context::SkillLoadContext::unbounded())
                .await
                .unwrap(),
            "winner"
        );
        // Startup also applies workspace policy; disabling never exposes the duplicate.
        let startup = NativePromptContext::for_session(&session);
        assert!(
            startup
                .registry()
                .snapshot()
                .find_skill_named("policy-duplicate")
                .is_none()
        );
        // Untrusted workspace policy is ignored, without withdrawing the winner.
        native.refresh_policy(&store, temp.path(), false);
        assert_eq!(
            native
                .registry()
                .snapshot()
                .find_skill_named("policy-duplicate")
                .unwrap()
                .generation(),
            old.generation()
        );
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

        let mut session = SessionConfig::with_id(temp.path(), "native-refresh");
        session.agent_dir = temp.path().join("settings");
        session.project_trusted = true;
        let store = ConfigStore::from_agent_dir(&session.agent_dir);
        let mut native = NativePromptContext::for_session(&session);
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
        assert!(native.refresh(&store, &session).is_empty());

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
        assert!(native.refresh(&store, &session).is_empty());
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
