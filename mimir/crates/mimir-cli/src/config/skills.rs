//! Scoped skill selection policy; disk discovery remains an unfiltered inventory.
use std::{io, path::Path};

use mimir_tools::prompt_context::SkillPolicy;
use serde_json::{Map, Value};

use super::{ConfigStore, DocumentSnapshot};
use crate::trust::ProjectResource;

#[derive(Clone, Debug)]
pub(crate) struct SkillPolicyEntry {
    pub name: String,
    pub enabled: Option<bool>,
    pub diagnostic: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct SkillPolicyDocument {
    pub document: DocumentSnapshot,
    pub entries: Vec<SkillPolicyEntry>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SkillPolicyCatalog {
    pub policy: SkillPolicy,
    /// Global followed by trusted workspace, including invalid entry diagnostics.
    pub documents: Vec<SkillPolicyDocument>,
    pub warnings: Vec<String>,
}

impl ConfigStore {
    pub(crate) fn load_skill_policy(
        &self,
        cwd: &Path,
        include_project: bool,
    ) -> SkillPolicyCatalog {
        let mut catalog = SkillPolicyCatalog::default();
        let mut paths = vec![self.settings_path()];
        if include_project {
            paths.push(ProjectResource::Settings.path(cwd));
        }
        for path in paths {
            match SkillPolicyDocument::read(&path) {
                Ok(document) => {
                    catalog
                        .warnings
                        .extend(document.entries.iter().filter_map(|entry| {
                            entry.diagnostic.as_ref().map(|message| {
                                format!("{}: skills.{}: {message}", path.display(), entry.name)
                            })
                        }));
                    catalog.documents.push(document);
                }
                Err(error) => catalog
                    .warnings
                    .push(format!("{}: {error}", path.display())),
            }
        }
        // Restrictive combination: a false in either scope wins, including when
        // casing differs. Workspace true never re-enables a global denial.
        catalog.policy = SkillPolicy::from_disabled_names(
            catalog
                .documents
                .iter()
                .flat_map(|document| &document.entries)
                .filter(|entry| entry.enabled == Some(false))
                .map(|entry| entry.name.as_str()),
        );
        catalog
    }
}

impl SkillPolicyDocument {
    pub(crate) fn read(path: &Path) -> io::Result<Self> {
        let document = DocumentSnapshot::read(path)?;
        let mut entries = Vec::new();
        if let Some(value) = document.value().get("skills") {
            let skills = value
                .as_object()
                .ok_or_else(|| invalid("skills must be an object"))?;
            for (name, value) in skills {
                let parsed = parse_enabled(name, value);
                entries.push(SkillPolicyEntry {
                    name: name.clone(),
                    enabled: parsed.as_ref().ok().copied(),
                    diagnostic: parsed.err(),
                });
            }
        }
        Ok(Self { document, entries })
    }

    /// Set a source-local override, or remove only its enabled field. Unknown
    /// fields survive; ambiguous case aliases and malformed entries are rejected.
    pub(crate) fn set_enabled(
        &self,
        name: &str,
        enabled: Option<bool>,
    ) -> io::Result<DocumentSnapshot> {
        validate_name(name).map_err(invalid)?;
        self.document.update(|root| {
            let skills = root
                .entry("skills")
                .or_insert_with(|| Value::Object(Map::new()))
                .as_object_mut()
                .ok_or_else(|| invalid("skills must be an object"))?;
            let aliases = skills
                .keys()
                .filter(|key| key.eq_ignore_ascii_case(name))
                .cloned()
                .collect::<Vec<_>>();
            if aliases.len() > 1 {
                return Err(invalid(
                    "multiple skill policy keys have the same effective identity",
                ));
            }
            let key = aliases.first().cloned().unwrap_or_else(|| name.to_owned());
            if enabled.is_none() && !skills.contains_key(&key) {
                return Ok(());
            }
            let entry = skills
                .entry(key.clone())
                .or_insert_with(|| Value::Object(Map::new()))
                .as_object_mut()
                .ok_or_else(|| invalid("skill policy must be an object"))?;
            if let Some(enabled) = enabled {
                entry.insert("enabled".into(), Value::Bool(enabled));
            } else {
                entry.remove("enabled");
                if entry.is_empty() {
                    skills.remove(&key);
                }
            }
            Ok(())
        })
    }
}

fn parse_enabled(name: &str, value: &Value) -> Result<bool, String> {
    validate_name(name)?;
    let entry = value.as_object().ok_or("skill policy must be an object")?;
    entry.get("enabled").map_or(Ok(true), |value| {
        value
            .as_bool()
            .ok_or_else(|| "enabled must be a boolean".into())
    })
}

fn validate_name(name: &str) -> Result<(), String> {
    let valid_part = |part: &str| {
        !part.is_empty()
            && part.len() <= 128
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    };
    let mut parts = name.split(':');
    if !parts.next().is_some_and(valid_part)
        || !parts.next().is_none_or(valid_part)
        || parts.next().is_some()
    {
        return Err("invalid effective skill name".into());
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn restrictive_policy_keeps_scopes_and_invalid_entries() {
        let temp = tempfile::tempdir().unwrap();
        let store = ConfigStore::from_agent_dir(temp.path().join("global"));
        let project = temp.path().join("project");
        DocumentSnapshot::read(&store.settings_path()).unwrap().update(|root| {
            root.insert("skills".into(), json!({"DEPLOY":{"enabled":false},"acme:lint":{"enabled":false},"bad":{"enabled":"yes"}}));
            Ok(())
        }).unwrap();
        DocumentSnapshot::read(&ProjectResource::Settings.path(&project))
            .unwrap()
            .update(|root| {
                root.insert(
                    "skills".into(),
                    json!({"deploy":{"enabled":true},"other":{"enabled":false}}),
                );
                Ok(())
            })
            .unwrap();
        let catalog = store.load_skill_policy(&project, true);
        assert!(!catalog.policy.is_enabled("deploy"));
        assert!(!catalog.policy.is_enabled("acme:lint"));
        assert!(catalog.policy.is_enabled("lint"));
        assert!(!catalog.policy.is_enabled("other"));
        assert!(catalog.policy.is_enabled("missing"));
        assert_eq!(catalog.documents.len(), 2);
        assert_eq!(catalog.warnings.len(), 1);
        assert!(
            store
                .load_skill_policy(&project, false)
                .policy
                .is_enabled("other")
        );
    }

    #[test]
    fn malformed_documents_and_ambiguous_case_aliases_are_not_overwritten() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("settings.json");
        for content in ["broken json", "[]", r#"{"skills":false}"#] {
            std::fs::write(&path, content).unwrap();
            assert!(SkillPolicyDocument::read(&path).is_err());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), content);
        }
        let content = r#"{"skills":{"deploy":{"enabled":false},"DEPLOY":{"enabled":true}}}"#;
        std::fs::write(&path, content).unwrap();
        let document = SkillPolicyDocument::read(&path).unwrap();
        assert!(document.set_enabled("deploy", Some(true)).is_err());
        assert!(document.set_enabled("../escape", Some(true)).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), content);
    }

    #[test]
    fn edits_preserve_unknown_fields_and_refuse_stale_revision() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("settings.json");
        std::fs::write(
            &path,
            r#"{"keep":42,"skills":{"Deploy":{"enabled":true,"future":"keep"}}}"#,
        )
        .unwrap();
        let document = SkillPolicyDocument::read(&path).unwrap();
        let saved = document.set_enabled("deploy", Some(false)).unwrap();
        assert_eq!(saved.value()["skills"]["Deploy"]["future"], "keep");
        assert_eq!(saved.value()["keep"], 42);
        assert_eq!(
            document
                .set_enabled("deploy", Some(true))
                .unwrap_err()
                .kind(),
            io::ErrorKind::WouldBlock
        );
        let fresh = SkillPolicyDocument::read(&path).unwrap();
        let saved = fresh.set_enabled("DEPLOY", None).unwrap();
        assert!(saved.value()["skills"]["Deploy"].get("enabled").is_none());
        assert_eq!(saved.value()["skills"]["Deploy"]["future"], "keep");
    }
}
