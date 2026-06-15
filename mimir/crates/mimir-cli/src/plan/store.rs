use std::path::{Path, PathBuf};
use std::time::SystemTime;

use cersei::types::PlanProposal;

use super::artifact::{PlanArtifactSnapshot, PlanArtifactStamp};
use super::document::PlanDocument;
use super::frontmatter::{
    frontmatter_session_id, normalize_markdown, slug_for_prompt, submitted_plan_slug,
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
        std::fs::create_dir_all(&self.root)?;
        let markdown = normalize_markdown(session_id, markdown);
        let path = self.path_for_slug(slug);
        std::fs::write(&path, &markdown)?;
        let modified_at = file_modified_at(&path);
        Ok(PlanDocument::new(
            session_id.to_string(),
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
        let scoped_slug = submitted_plan_slug(session_id, &plan_slug);
        std::fs::create_dir_all(&self.root)?;
        let markdown = normalize_markdown(session_id, &submitted_plan_markdown(plan));
        let path = self.path_for_slug(&scoped_slug);
        std::fs::write(&path, &markdown)?;
        let modified_at = file_modified_at(&path);
        Ok(PlanDocument::from_proposal(
            session_id.to_string(),
            scoped_slug,
            path,
            modified_at,
            markdown,
            plan.clone(),
        ))
    }

    pub fn load(&self, session_id: &str, slug: &str) -> color_eyre::Result<Option<PlanDocument>> {
        let path = self.path_for_slug(slug);
        load_document(session_id, slug, path)
    }

    pub fn load_artifact(
        &self,
        artifact: &PlanArtifactSnapshot,
    ) -> color_eyre::Result<Option<PlanDocument>> {
        load_document(
            artifact.session_id(),
            artifact.slug(),
            artifact.path().to_path_buf(),
        )
    }

    pub fn artifact_has_changed(
        &self,
        artifact: &PlanArtifactSnapshot,
    ) -> color_eyre::Result<bool> {
        Ok(artifact.needs_reload(self.artifact_stamp(artifact)?))
    }

    pub fn artifact_stamp(
        &self,
        artifact: &PlanArtifactSnapshot,
    ) -> color_eyre::Result<PlanArtifactStamp> {
        match std::fs::metadata(artifact.path()) {
            Ok(metadata) => Ok(PlanArtifactStamp::present(metadata.modified().ok())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(PlanArtifactStamp::Missing)
            }
            Err(error) => Err(error.into()),
        }
    }

    pub fn latest_for_session(&self, session_id: &str) -> color_eyre::Result<Option<PlanDocument>> {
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
            PlanDocument::new(
                session_id.to_string(),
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

    let modified_at = file_modified_at(&path);
    Ok(Some(PlanDocument::new(
        session_id.to_string(),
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
