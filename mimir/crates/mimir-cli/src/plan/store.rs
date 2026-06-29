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

    pub fn save_stopped(
        &self,
        session_id: &str,
        slug: &str,
        markdown: &str,
    ) -> color_eyre::Result<PlanDocument> {
        self.save_with_status(session_id, slug, markdown, PlanStatus::SavedStopped)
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
        let scoped_slug =
            self.available_submitted_slug(&submitted_plan_slug(session_id, &plan_slug));
        let path = self.path_for_slug(&scoped_slug);
        self.save_submitted_at(session_id, scoped_slug, path, plan)
    }

    fn available_submitted_slug(&self, base_slug: &str) -> String {
        if !self.path_for_slug(base_slug).exists() {
            return base_slug.to_string();
        }
        for suffix in 2.. {
            let candidate = format!("{base_slug}-{suffix}");
            if !self.path_for_slug(&candidate).exists() {
                return candidate;
            }
        }
        unreachable!("unbounded suffix search should return before usize overflow");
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
        let status = PlanStatus::ReviewPending;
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
    let Some(status) = frontmatter_status(&markdown) else {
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
