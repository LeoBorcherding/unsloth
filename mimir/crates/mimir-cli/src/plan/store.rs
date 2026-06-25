use std::path::{Path, PathBuf};
use std::time::SystemTime;

use cersei_types::PlanProposal;

use super::artifact::PlanArtifactSnapshot;
use super::document::{PlanDocument, PlanStatus};
use super::frontmatter::{
    frontmatter_session_id, frontmatter_status, normalize_markdown, slug_for_prompt,
    submitted_plan_slug,
};
use super::markdown::submitted_plan_markdown;

#[derive(Debug, Clone)]
pub struct PlanStore {
    root: PathBuf,
}

impl PlanStore {
    pub fn for_cwd(cwd: impl AsRef<Path>) -> Self {
        Self {
            root: cwd.as_ref().join(".mimir").join("plans"),
        }
    }

    pub fn path_for_slug(&self, slug: &str) -> PathBuf {
        self.root.join(format!("{slug}.md"))
    }

    pub fn save(
        &self,
        session_id: &str,
        slug: &str,
        markdown: &str,
    ) -> color_eyre::Result<PlanDocument> {
        self.save_with_status(session_id, slug, markdown, PlanStatus::Pending)
    }

    pub fn accept(&self, document: &PlanDocument) -> color_eyre::Result<PlanDocument> {
        self.save_with_status(
            &document.session_id,
            &document.slug,
            &document.markdown,
            PlanStatus::Accepted,
        )
    }

    fn save_with_status(
        &self,
        session_id: &str,
        slug: &str,
        markdown: &str,
        status: PlanStatus,
    ) -> color_eyre::Result<PlanDocument> {
        std::fs::create_dir_all(&self.root)?;
        let markdown = normalize_markdown(session_id, status, markdown);
        let path = self.path_for_slug(slug);
        std::fs::write(&path, &markdown)?;
        let modified_at = file_modified_at(&path);
        Ok(PlanDocument::with_status(
            session_id.to_string(),
            status,
            slug.to_string(),
            path,
            modified_at,
            markdown,
        ))
    }

    pub fn save_submitted(
        &self,
        session_id: &str,
        plan: &PlanProposal,
    ) -> color_eyre::Result<PlanDocument> {
        let plan_slug = slug_for_prompt(&plan.name);
        let scoped_slug = self.unique_slug(&submitted_plan_slug(session_id, &plan_slug));
        let path = self.path_for_slug(&scoped_slug);
        self.save_submitted_at(session_id, scoped_slug, path, plan)
    }

    pub fn save_submitted_document(
        &self,
        document: &PlanDocument,
        plan: &PlanProposal,
    ) -> color_eyre::Result<PlanDocument> {
        self.save_submitted_at(
            &document.session_id,
            document.slug.clone(),
            document.path.clone(),
            plan,
        )
    }

    fn save_submitted_at(
        &self,
        session_id: &str,
        slug: String,
        path: PathBuf,
        plan: &PlanProposal,
    ) -> color_eyre::Result<PlanDocument> {
        std::fs::create_dir_all(&self.root)?;
        let status = PlanStatus::Pending;
        let markdown = normalize_markdown(session_id, status, &submitted_plan_markdown(plan));
        std::fs::write(&path, &markdown)?;
        let modified_at = file_modified_at(&path);
        Ok(PlanDocument::from_proposal_with_status(
            session_id.to_string(),
            status,
            slug,
            path,
            modified_at,
            markdown,
            plan.clone(),
        ))
    }

    fn unique_slug(&self, base_slug: &str) -> String {
        if !self.path_for_slug(base_slug).exists() {
            return base_slug.to_string();
        }

        for index in 2.. {
            let slug = format!("{base_slug}-{index}");
            if !self.path_for_slug(&slug).exists() {
                return slug;
            }
        }
        unreachable!("usize range is unbounded");
    }

    #[cfg(test)]
    pub fn load(&self, session_id: &str, slug: &str) -> color_eyre::Result<Option<PlanDocument>> {
        let path = self.path_for_slug(slug);
        load_document(session_id, slug, path)
    }

    pub fn load_artifact(
        artifact: &PlanArtifactSnapshot,
    ) -> color_eyre::Result<Option<PlanDocument>> {
        load_document(
            artifact.session_id(),
            artifact.slug(),
            artifact.path().to_path_buf(),
        )
    }

    pub fn latest_for_session(&self, session_id: &str) -> color_eyre::Result<Option<PlanDocument>> {
        self.latest_for_session_with_status(session_id, PlanStatus::Pending)
    }

    pub fn latest_accepted_for_session(
        &self,
        session_id: &str,
    ) -> color_eyre::Result<Option<PlanDocument>> {
        self.latest_for_session_with_status(session_id, PlanStatus::Accepted)
    }

    fn latest_for_session_with_status(
        &self,
        session_id: &str,
        status: PlanStatus,
    ) -> color_eyre::Result<Option<PlanDocument>> {
        let session_slug = slug_for_prompt(session_id);
        let prefix = format!("{session_slug}-");
        let mut latest: Option<(SystemTime, PathBuf, String, String)> = None;

        if !self.root.exists() {
            return Ok(None);
        }

        for entry in std::fs::read_dir(&self.root)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("md") {
                continue;
            }

            let Some(slug) = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .map(ToString::to_string)
            else {
                continue;
            };
            if !slug.starts_with(&prefix) {
                continue;
            }

            let markdown = std::fs::read_to_string(&path)?;
            if frontmatter_session_id(&markdown).as_deref() != Some(session_id) {
                continue;
            }
            if frontmatter_status(&markdown) != Some(status) {
                continue;
            }

            let modified = entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            let replace = latest
                .as_ref()
                .is_none_or(|(latest_modified, latest_path, _, _)| {
                    modified > *latest_modified
                        || (modified == *latest_modified && path > *latest_path)
                });
            if replace {
                latest = Some((modified, path, slug, markdown));
            }
        }

        Ok(latest.map(|(modified_at, path, slug, markdown)| {
            PlanDocument::with_status(
                session_id.to_string(),
                status,
                slug,
                path,
                Some(modified_at),
                markdown,
            )
        }))
    }
}

fn load_document(
    session_id: &str,
    slug: &str,
    path: PathBuf,
) -> color_eyre::Result<Option<PlanDocument>> {
    if !path.exists() {
        return Ok(None);
    }

    let markdown = std::fs::read_to_string(&path)?;
    if frontmatter_session_id(&markdown).as_deref() != Some(session_id) {
        return Ok(None);
    }
    let Some(status @ PlanStatus::Pending) = frontmatter_status(&markdown) else {
        return Ok(None);
    };

    let modified_at = file_modified_at(&path);
    Ok(Some(PlanDocument::with_status(
        session_id.to_string(),
        status,
        slug.to_string(),
        path,
        modified_at,
        markdown,
    )))
}

fn file_modified_at(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}
