use crate::session::SessionConfig;

pub(crate) fn skill_catalog_for_session(
    session: &SessionConfig,
) -> cersei_tools::skills::discovery::SkillCatalog {
    let project_root = session.project_trusted.then_some(session.cwd.as_path());
    cersei_tools::skills::discovery::discover_catalog(project_root)
}

pub(crate) fn skill_summaries_for_session(
    session: &SessionConfig,
) -> Vec<cersei_agent::contract::SkillSummary> {
    skill_catalog_for_session(session)
        .metas()
        .into_iter()
        .map(|skill| cersei_agent::contract::SkillSummary {
            name: skill.name,
            description: skill.description,
            path: skill.path,
        })
        .collect()
}

pub(crate) fn skill_names_for_session(session: &SessionConfig) -> Vec<String> {
    let mut names = skill_catalog_for_session(session)
        .metas()
        .into_iter()
        .map(|skill| skill.name)
        .collect::<Vec<_>>();
    names.sort_unstable();
    names.dedup();
    names
}
