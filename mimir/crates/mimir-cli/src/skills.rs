use crate::session::SessionConfig;

pub(crate) fn skill_catalog_for_session(
    session: &SessionConfig,
) -> cersei::tools::skills::discovery::SkillCatalog {
    let project_root = session.project_trusted.then_some(session.cwd.as_path());
    cersei::tools::skills::discovery::discover_catalog(project_root)
}

pub(crate) fn skill_summaries_for_session(
    session: &SessionConfig,
) -> Vec<cersei::contract::SkillSummary> {
    skill_catalog_for_session(session)
        .metas()
        .into_iter()
        .map(|skill| cersei::contract::SkillSummary {
            name: skill.name,
            description: skill.description,
            path: skill.path,
        })
        .collect()
}
