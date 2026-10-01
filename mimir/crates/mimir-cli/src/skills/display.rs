//! Human-facing skill labels. Registry identities remain canonical everywhere else.
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SkillLabel {
    pub name: String,
    pub source: Option<String>,
}

pub(crate) fn plugin_skill_parts(name: &str) -> Option<(&str, &str)> {
    let (plugin, local) = name.split_once(':')?;
    (mimir_plugin::valid_plugin_id(plugin) && !local.is_empty()).then_some((plugin, local))
}

pub(crate) fn source_label(name: &str) -> Option<&str> {
    plugin_skill_parts(name).map(|(plugin, _)| plugin.rsplit('.').next().unwrap_or(plugin))
}

/// Resolve labels against the entire catalogue, before filtering, so search and
/// scope changes cannot silently relabel a colliding skill. Duplicate native
/// source definitions do not create a new canonical skill identity.
pub(crate) fn labels<'a>(names: impl IntoIterator<Item = &'a str>) -> HashMap<String, SkillLabel> {
    let names = names.into_iter().collect::<Vec<_>>();
    let mut local_ids: HashMap<String, HashSet<String>> = HashMap::new();
    let mut compact_ids: HashMap<String, HashSet<String>> = HashMap::new();
    for name in &names {
        let local = plugin_skill_parts(name).map_or(*name, |(_, local)| local);
        let canonical = name.to_ascii_lowercase();
        local_ids
            .entry(local.to_ascii_lowercase())
            .or_default()
            .insert(canonical.clone());
        if let Some(source) = source_label(name) {
            compact_ids
                .entry(format!("{source}:{local}").to_ascii_lowercase())
                .or_default()
                .insert(canonical);
        }
    }
    names
        .into_iter()
        .map(|canonical| {
            let source = source_label(canonical);
            let name = plugin_skill_parts(canonical).map_or_else(
                || canonical.to_owned(),
                |(_, local)| {
                    if local_ids[&local.to_ascii_lowercase()].len() == 1 {
                        local.to_owned()
                    } else {
                        let compact = format!("{}:{local}", source.expect("plugin source"));
                        if compact_ids[&compact.to_ascii_lowercase()].len() == 1 {
                            compact
                        } else {
                            canonical.to_owned()
                        }
                    }
                },
            );
            (
                canonical.to_owned(),
                SkillLabel {
                    name,
                    source: source.map(str::to_owned),
                },
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_plugin_skills_use_local_names_and_short_source_labels() {
        let labels = labels(["org.example.research:review", "deploy"]);
        assert_eq!(
            labels["org.example.research:review"],
            SkillLabel {
                name: "review".into(),
                source: Some("research".into()),
            }
        );
        assert_eq!(
            labels["deploy"],
            SkillLabel {
                name: "deploy".into(),
                source: None
            }
        );
    }

    #[test]
    fn local_collisions_use_compact_qualifiers_without_renaming_native_skills() {
        let labels = labels([
            "review",
            "org.example.alpha:review",
            "net.example.beta:Review",
        ]);
        assert_eq!(labels["review"].name, "review");
        assert_eq!(labels["org.example.alpha:review"].name, "alpha:review");
        assert_eq!(labels["net.example.beta:Review"].name, "beta:Review");
    }

    #[test]
    fn same_compact_qualifiers_keep_full_identity() {
        let labels = labels(["org.example.tools:review", "net.example.tools:review"]);
        assert_eq!(
            labels["org.example.tools:review"].name,
            "org.example.tools:review"
        );
        assert_eq!(
            labels["net.example.tools:review"].name,
            "net.example.tools:review"
        );
    }

    #[test]
    fn duplicate_native_definitions_do_not_force_qualification() {
        let labels = labels(["review", "review", "org.example.research:inspect"]);
        assert_eq!(labels["org.example.research:inspect"].name, "inspect");
        assert_eq!(labels["review"].name, "review");
    }

    #[test]
    fn non_plugin_qualified_names_are_not_reinterpreted() {
        let labels = labels([
            "https://example.test",
            "other:name",
            "org.example.research:",
        ]);
        for canonical in [
            "https://example.test",
            "other:name",
            "org.example.research:",
        ] {
            assert_eq!(labels[canonical].name, canonical);
            assert_eq!(labels[canonical].source, None);
        }
    }
}
