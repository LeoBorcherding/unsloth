use std::path::{Path, PathBuf};
use std::time::SystemTime;

use mimir_types::{PlanArtifactIdentity, PlanProposal};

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

    pub fn save_submitted(
        &self,
        session_id: &str,
        plan: &PlanProposal,
    ) -> color_eyre::Result<PlanDocument> {
        let plan_slug = slug_for_prompt(&plan.name);
        let scoped_slug =
            self.available_submitted_slug(&timestamped_plan_slug(&self.timestamp, &plan_slug));
        let path = self.path_for_slug(&scoped_slug);
        let identity = PlanArtifactIdentity::new(&scoped_slug, &scoped_slug, &plan.name);
        self.save_submitted_at(session_id, identity, path, plan)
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
            PlanArtifactIdentity {
                display_name: plan.name.clone(),
                ..document.identity()
            },
            document.path.clone(),
            plan,
        )
    }

    pub fn copy_for_session(
        &self,
        target_session_id: &str,
        source: &PlanDocument,
    ) -> color_eyre::Result<PlanDocument> {
        let snapshot = PlanArtifactSnapshot::from_document(source);
        let source = Self::load_artifact(&snapshot)?.ok_or_else(|| {
            color_eyre::eyre::eyre!("plan artifact '{}' is missing", source.path.display())
        })?;
        let plan_slug = slug_for_prompt(&source.display_name());
        let slug =
            self.available_submitted_slug(&timestamped_plan_slug(&self.timestamp, &plan_slug));
        let identity = PlanArtifactIdentity::new(&slug, &slug, source.display_name());
        let document = PlanDocument::from_proposal(
            target_session_id.to_string(),
            identity,
            self.path_for_slug(&slug),
            None,
            normalize_markdown(target_session_id, &source.markdown),
            source.proposal,
        )?;
        self.persist(document)
    }

    fn save_submitted_at(
        &self,
        session_id: &str,
        identity: PlanArtifactIdentity,
        path: PathBuf,
        plan: &PlanProposal,
    ) -> color_eyre::Result<PlanDocument> {
        let document = PlanDocument::from_proposal(
            session_id.to_string(),
            identity,
            path,
            None,
            normalize_markdown(session_id, &submitted_plan_markdown(plan)),
            plan.clone(),
        )?;
        self.persist(document)
    }

    fn persist(&self, mut document: PlanDocument) -> color_eyre::Result<PlanDocument> {
        std::fs::create_dir_all(&self.root)?;
        std::fs::write(&document.path, &document.markdown)?;
        document.modified_at = file_modified_at(&document.path);
        Ok(document)
    }

    /// Removes only plan files whose frontmatter belongs to `session_id`.
    pub fn delete_for_session(&self, session_id: &str) -> color_eyre::Result<usize> {
        mimir_memory::validate_session_id(session_id)?;
        let Some(root) = mimir_memory::contained_fs::ContainedDir::open(&self.root, false)? else {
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
    ) -> Result<Option<PlanDocument>, PlanLoadError> {
        let path = artifact.path();
        let fail = |reason: String, invalid_body| PlanLoadError {
            path: path.to_path_buf(),
            reason,
            invalid_body,
        };
        let markdown = match std::fs::read_to_string(path) {
            Ok(markdown) => markdown,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(fail(format!("could not read file: {error}"), false)),
        };
        if frontmatter_session_id(&markdown).as_deref() != Some(artifact.session_id()) {
            return Err(fail("invalid session identity metadata".into(), false));
        }
        let mut proposal = mimir_tools::submit::proposal_from_markdown(
            &markdown, &artifact.identity().display_name,
        ).ok_or_else(|| fail("invalid body: requires non-empty proposal sections and delivery stages with titles and bodies".into(), true))?;
        // Parser naming policy is model-facing; lifecycle names are authoritative here.
        proposal.name.clone_from(&artifact.identity().display_name);
        PlanDocument::from_proposal(
            artifact.session_id().to_string(),
            artifact.identity().clone(),
            path.to_path_buf(),
            file_modified_at(path),
            markdown,
            proposal,
        )
        .map(Some)
        .map_err(|error| fail(format!("invalid body: {error}"), true))
    }
}

/// Distinguishes an owned file with invalid content from an unusable artifact.
#[derive(Debug)]
pub struct PlanLoadError {
    path: PathBuf,
    reason: String,
    invalid_body: bool,
}

impl PlanLoadError {
    pub fn is_invalid_body(&self) -> bool {
        self.invalid_body
    }
}

impl std::fmt::Display for PlanLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "plan artifact '{}': {}",
            self.path.display(),
            self.reason
        )
    }
}

impl std::error::Error for PlanLoadError {}

fn file_modified_at(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}
