use std::path::{Path, PathBuf};
use std::time::SystemTime;

use cersei_types::{PlanArtifactIdentity, PlanProposal};

use super::artifact::PlanArtifactSnapshot;
use super::document::PlanDocument;
use super::frontmatter::{
    frontmatter_session_id, normalize_markdown, slug_for_prompt, timestamped_plan_slug,
};
use super::markdown::submitted_plan_markdown;

#[derive(Debug, Clone)]
pub struct PlanStore {
    root: PathBuf,
    timestamp: String,
}

impl PlanStore {
    pub fn for_cwd(cwd: impl AsRef<Path>) -> Self {
        Self {
            root: cwd.as_ref().join(".mimir").join("plans"),
            timestamp: chrono::Utc::now().format("%Y-%m-%dt%H-%M-%S").to_string(),
        }
    }

    pub fn path_for_slug(&self, slug: &str) -> PathBuf {
        self.root.join(format!("{slug}.md"))
    }

    pub fn artifact_snapshot(
        &self,
        session_id: &str,
        identity: &PlanArtifactIdentity,
    ) -> PlanArtifactSnapshot {
        PlanArtifactSnapshot::from_identity(session_id, &self.root, identity)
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
        let scoped_slug =
            self.available_submitted_slug(&timestamped_plan_slug(&self.timestamp, &plan_slug));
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

    pub fn copy_for_session(
        &self,
        target_session_id: &str,
        source: &PlanDocument,
        display_name: &str,
    ) -> color_eyre::Result<PlanDocument> {
        let plan_slug = slug_for_prompt(display_name);
        let scoped_slug =
            self.available_submitted_slug(&timestamped_plan_slug(&self.timestamp, &plan_slug));
        self.save(target_session_id, &scoped_slug, &source.markdown)
    }

    fn save_submitted_at(
        &self,
        session_id: &str,
        slug: String,
        path: PathBuf,
        plan: &PlanProposal,
    ) -> color_eyre::Result<PlanDocument> {
        std::fs::create_dir_all(&self.root)?;
        let markdown = normalize_markdown(session_id, &submitted_plan_markdown(plan));
        std::fs::write(&path, &markdown)?;
        let modified_at = file_modified_at(&path);
        Ok(PlanDocument::from_proposal(
            session_id.to_string(),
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

    /// Removes only plan files whose frontmatter belongs to `session_id`.
    pub fn delete_for_session(&self, session_id: &str) -> color_eyre::Result<usize> {
        cersei_memory::validate_session_id(session_id)?;
        let Some(root) = cersei_memory::contained_fs::ContainedDir::open(&self.root, false)? else {
            return Ok(0);
        };
        let mut removed = 0;
        for name in root.entry_names(Path::new(""))? {
            let path = Path::new(&name);
            if path.extension().and_then(|extension| extension.to_str()) != Some("md") {
                continue;
            }
            let markdown = match root.read(path) {
                Ok(bytes) => match String::from_utf8(bytes) {
                    Ok(markdown) => markdown,
                    Err(_) => continue,
                },
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            if frontmatter_session_id(&markdown).as_deref() == Some(session_id) {
                root.remove_file(path)?;
                removed += 1;
            }
        }
        Ok(removed)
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
        return Err(color_eyre::eyre::eyre!(
            "plan artifact '{}' has invalid session identity metadata",
            path.display()
        ));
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
