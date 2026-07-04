//! Markdown-backed durable memory files.
//!
//! Markdown files are the source of truth. Runtime state and indexes are
//! derived from these files and can be rebuilt without changing memory content.

use std::{
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use cersei_types::{CerseiError, Result};
use serde::{Deserialize, Serialize};

use super::{
    MAX_MEMORY_VALUE_BYTES, retrieval,
    types::{
        MemoryOrigin, MemoryRetrievalHit, MemoryScope, MemoryStats, MemoryWriteRequest,
        ProjectIdentity,
    },
    util::{content_hash, stable_hash, timestamp},
    validation::{normalize_memory_request, privacy_rejection, project_id_for_write},
};

const MEMORY_DIR_NAME: &str = "memory";
const MEMORY_FILE_NAME: &str = "MEMORY.md";
const SCRATCHPAD_FILE_NAME: &str = "SCRATCHPAD.md";
const TOMBSTONES_FILE_NAME: &str = "TOMBSTONES.md";
const DAILY_DIR_NAME: &str = "daily";

#[derive(Debug, Clone)]
pub(super) struct MarkdownMemory {
    root: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct BlockMeta {
    pub id: String,
    pub kind: String,
    pub scope: MemoryScope,
    #[serde(default)]
    pub project_id: String,
    #[serde(default)]
    pub project_label: Option<String>,
    pub origin: MemoryOrigin,
    #[serde(default)]
    pub source_session_id: Option<String>,
    pub created_at: String,
    #[serde(default)]
    pub key: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) struct MarkdownBlock {
    pub meta: BlockMeta,
    pub content: String,
    pub path: PathBuf,
    pub date: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct TombstoneMeta {
    pub target: String,
    pub content_hash: String,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub authoring_session_id: Option<String>,
    pub created_at: String,
}

impl MarkdownMemory {
    pub(super) fn new(agent_dir: &Path) -> Self {
        Self {
            root: agent_dir.join(MEMORY_DIR_NAME),
        }
    }

    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    pub(super) fn ensure_dirs(&self) -> Result<()> {
        fs::create_dir_all(self.daily_dir())?;
        Ok(())
    }

    pub(super) fn write_memory(
        &self,
        request: MemoryWriteRequest,
    ) -> Result<super::types::MemoryWriteOutcome> {
        let request = normalize_memory_request(request)?;
        if let Some(reason) = privacy_rejection(&request.value) {
            return Ok(super::types::MemoryWriteOutcome::Rejected { reason });
        }
        let project_id = project_id_for_write(request.scope, request.project.as_ref())?;
        let tombstones = self.tombstones()?;
        if request.origin == MemoryOrigin::Summary
            && tombstones.blocks(&request.key, &request.value)
        {
            return Ok(super::types::MemoryWriteOutcome::Rejected {
                reason: "memory was forgotten by the user".to_string(),
            });
        }
        if request.origin == MemoryOrigin::Summary
            && self.user_block_exists(&request.key, request.scope, &project_id)?
        {
            return Ok(super::types::MemoryWriteOutcome::Rejected {
                reason: "user-authored memory has higher precedence".to_string(),
            });
        }
        let id = markdown_id(&format!(
            "{}\n{}\n{}",
            request.key,
            request.value,
            timestamp()
        ));
        let meta = BlockMeta {
            id: id.clone(),
            kind: "memory".to_string(),
            scope: request.scope,
            project_id,
            project_label: request
                .project
                .as_ref()
                .map(|project| project.label.clone()),
            origin: request.origin,
            source_session_id: request.source_session_id,
            created_at: timestamp(),
            key: Some(request.key.clone()),
        };
        let mut text = String::new();
        append_serialized_block(
            &mut text,
            &meta,
            &tagged_memory(&request.key, request.scope, &request.value),
        )?;
        append_text(&self.memory_file(), &text)?;
        Ok(super::types::MemoryWriteOutcome::Created { id })
    }

    pub(super) fn append_daily_summary(
        &self,
        session_id: &str,
        content: &str,
        project: Option<&ProjectIdentity>,
    ) -> Result<usize> {
        let content = content.trim();
        if content.is_empty() {
            return Err(CerseiError::Config(
                "memory summary cannot be empty".to_string(),
            ));
        }
        if content.len() > MAX_MEMORY_VALUE_BYTES * 80 {
            return Err(CerseiError::Config(
                "memory summary is too large".to_string(),
            ));
        }
        self.ensure_dirs()?;
        let id = markdown_id(&format!("daily\n{session_id}\n{}", timestamp()));
        let meta = BlockMeta {
            id,
            kind: "daily_summary".to_string(),
            scope: project.map_or(MemoryScope::Global, |_| MemoryScope::Project),
            project_id: project.map_or_else(String::new, |project| project.project_id.clone()),
            project_label: project.map(|project| project.label.clone()),
            origin: MemoryOrigin::Summary,
            source_session_id: Some(session_id.to_string()),
            created_at: timestamp(),
            key: Some("session-summary".to_string()),
        };
        let mut text = String::new();
        append_serialized_block(&mut text, &meta, content)?;
        append_text(&self.daily_file(&today()), &text)?;
        Ok(1)
    }

    pub(super) fn forget(
        &self,
        target: &str,
        reason: Option<&str>,
        authoring_session_id: Option<&str>,
    ) -> Result<usize> {
        let target = target.trim();
        if target.is_empty() {
            return Err(CerseiError::Config(
                "memory forget target cannot be empty".to_string(),
            ));
        }
        let matches = self
            .all_blocks()?
            .into_iter()
            .filter(|block| block.matches_target(target))
            .collect::<Vec<_>>();
        let mut tombstone_text = String::new();
        if matches.is_empty() {
            append_tombstone(
                &mut tombstone_text,
                &TombstoneMeta {
                    target: target.to_string(),
                    content_hash: content_hash(target),
                    reason: reason.map(ToOwned::to_owned),
                    authoring_session_id: authoring_session_id.map(ToOwned::to_owned),
                    created_at: timestamp(),
                },
            )?;
        } else {
            for block in &matches {
                append_tombstone(
                    &mut tombstone_text,
                    &TombstoneMeta {
                        target: block.meta.id.clone(),
                        content_hash: content_hash(&block.content),
                        reason: reason.map(ToOwned::to_owned),
                        authoring_session_id: authoring_session_id.map(ToOwned::to_owned),
                        created_at: timestamp(),
                    },
                )?;
                if let Some(key) = &block.meta.key {
                    append_tombstone(
                        &mut tombstone_text,
                        &TombstoneMeta {
                            target: key.clone(),
                            content_hash: content_hash(&block.content),
                            reason: reason.map(ToOwned::to_owned),
                            authoring_session_id: authoring_session_id.map(ToOwned::to_owned),
                            created_at: timestamp(),
                        },
                    )?;
                }
            }
        }
        append_text(&self.tombstones_file(), &tombstone_text)?;
        Ok(matches.len())
    }

    pub(super) fn context_for_prompt(
        &self,
        prompt: &str,
        project: Option<&ProjectIdentity>,
        include_project: bool,
        limit: usize,
    ) -> Result<Option<String>> {
        Ok(retrieval::context_for_prompt(
            prompt,
            self.visible_blocks(project, include_project)?,
            limit,
        ))
    }

    pub(super) fn summary_context(
        &self,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<String> {
        if !include_project {
            return Ok(String::new());
        }
        let blocks = self.visible_blocks(project, include_project)?;
        if blocks.is_empty() {
            return Ok(String::new());
        }
        let mut text = String::from(
            "\n## Current Memory State\nExisting Markdown memories to avoid duplicating or contradicting:\n",
        );
        for block in blocks.into_iter().take(24) {
            let _ = writeln!(text, "- {}", block.one_line());
            if text.len() >= 2 * 1024 {
                text.push_str("- ... (truncated)\n");
                break;
            }
        }
        Ok(text)
    }

    pub(super) fn search(
        &self,
        query: &str,
        limit: usize,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<Vec<MemoryRetrievalHit>> {
        Ok(retrieval::search(
            query,
            self.visible_blocks(project, include_project)?,
            limit,
        ))
    }

    pub(super) fn stats(&self, pending_jobs: usize) -> Result<MemoryStats> {
        let blocks = self.visible_blocks_unscoped()?;
        Ok(MemoryStats {
            long_term_blocks: blocks
                .iter()
                .filter(|block| block.path.ends_with(MEMORY_FILE_NAME))
                .count(),
            daily_blocks: blocks
                .iter()
                .filter(|block| {
                    block
                        .path
                        .parent()
                        .is_some_and(|parent| parent.ends_with(DAILY_DIR_NAME))
                })
                .count(),
            scratchpad_items: self.scratchpad_open_items()?.len(),
            tombstones: self.tombstones()?.entries.len(),
            pending_jobs,
        })
    }

    fn memory_file(&self) -> PathBuf {
        self.root.join(MEMORY_FILE_NAME)
    }

    fn scratchpad_file(&self) -> PathBuf {
        self.root.join(SCRATCHPAD_FILE_NAME)
    }

    fn tombstones_file(&self) -> PathBuf {
        self.root.join(TOMBSTONES_FILE_NAME)
    }

    fn daily_dir(&self) -> PathBuf {
        self.root.join(DAILY_DIR_NAME)
    }

    fn daily_file(&self, date: &str) -> PathBuf {
        self.daily_dir().join(format!("{date}.md"))
    }

    fn user_block_exists(&self, key: &str, scope: MemoryScope, project_id: &str) -> Result<bool> {
        Ok(self.visible_blocks_unscoped()?.into_iter().any(|block| {
            block.meta.origin == MemoryOrigin::User
                && block.meta.scope == scope
                && block.meta.project_id == project_id
                && block.meta.key.as_deref() == Some(key)
        }))
    }

    fn all_blocks(&self) -> Result<Vec<MarkdownBlock>> {
        let mut blocks = parse_blocks(&self.memory_file(), None)?;
        blocks.extend(self.daily_blocks()?);
        blocks.extend(self.scratchpad_blocks()?);
        Ok(blocks)
    }

    fn visible_blocks_unscoped(&self) -> Result<Vec<MarkdownBlock>> {
        let tombstones = self.tombstones()?;
        let mut blocks = self.all_blocks()?;
        blocks.retain(|block| !tombstones.hides(block));
        Ok(blocks)
    }

    fn visible_blocks(
        &self,
        project: Option<&ProjectIdentity>,
        include_project: bool,
    ) -> Result<Vec<MarkdownBlock>> {
        let tombstones = self.tombstones()?;
        let mut blocks = self.all_blocks()?;
        blocks.retain(|block| {
            if tombstones.hides(block) {
                return false;
            }
            match block.meta.scope {
                MemoryScope::Global => true,
                MemoryScope::Project => {
                    include_project
                        && project
                            .is_some_and(|project| project.project_id == block.meta.project_id)
                }
            }
        });
        Ok(blocks)
    }

    fn daily_blocks(&self) -> Result<Vec<MarkdownBlock>> {
        let dir = self.daily_dir();
        let mut blocks = Vec::new();
        let Ok(entries) = fs::read_dir(dir) else {
            return Ok(blocks);
        };
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) == Some("md") {
                let date = path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .map(ToOwned::to_owned);
                blocks.extend(parse_blocks(&path, date)?);
            }
        }
        Ok(blocks)
    }

    fn tombstones(&self) -> Result<Tombstones> {
        Ok(Tombstones {
            entries: parse_tombstones(&self.tombstones_file())?,
        })
    }

    fn scratchpad_open_items(&self) -> Result<Vec<String>> {
        let content = read_to_string(&self.scratchpad_file())?;
        Ok(content
            .lines()
            .filter(|line| line.trim_start().starts_with("- [ ]"))
            .map(ToOwned::to_owned)
            .collect())
    }

    fn scratchpad_blocks(&self) -> Result<Vec<MarkdownBlock>> {
        self.scratchpad_open_items()?
            .into_iter()
            .enumerate()
            .map(|(index, item)| {
                let content = item.trim().to_string();
                let id = markdown_id(&format!("scratchpad\n{index}\n{content}"));
                Ok(MarkdownBlock {
                    meta: BlockMeta {
                        id,
                        kind: "scratchpad_item".to_string(),
                        scope: MemoryScope::Global,
                        project_id: String::new(),
                        project_label: None,
                        origin: MemoryOrigin::User,
                        source_session_id: None,
                        created_at: "scratchpad".to_string(),
                        key: Some(format!("scratchpad.{}", &content_hash(&content)[..12])),
                    },
                    content,
                    path: self.scratchpad_file(),
                    date: Some(today()),
                })
            })
            .collect()
    }
}

impl MarkdownBlock {
    fn matches_target(&self, target: &str) -> bool {
        self.meta.id == target
            || self.meta.key.as_deref() == Some(target)
            || content_hash(&self.content) == content_hash(target)
            || self.content.contains(target)
    }

    pub(super) fn one_line(&self) -> String {
        self.content
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("")
            .trim()
            .chars()
            .take(220)
            .collect()
    }

    pub(super) fn title(&self) -> String {
        let file = self
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("memory");
        self.meta.key.as_ref().map_or_else(
            || format!("{file}:{}", self.meta.id),
            |key| format!("{file}:{key}"),
        )
    }
}

#[derive(Debug)]
pub(super) struct Tombstones {
    entries: Vec<TombstoneMeta>,
}

impl Tombstones {
    fn hides(&self, block: &MarkdownBlock) -> bool {
        self.entries.iter().any(|entry| {
            entry.target == block.meta.id
                || block.meta.key.as_deref() == Some(entry.target.as_str())
                || entry.content_hash == content_hash(&block.content)
        })
    }

    fn blocks(&self, key: &str, value: &str) -> bool {
        let hash = content_hash(value);
        self.entries
            .iter()
            .any(|entry| entry.target == key || entry.content_hash == hash)
    }
}

fn append_serialized_block(target: &mut String, meta: &BlockMeta, content: &str) -> Result<()> {
    let metadata = serde_json::to_string(meta)?;
    if !target.ends_with('\n') && !target.is_empty() {
        target.push('\n');
    }
    let _ = writeln!(target, "<!-- mimir-memory {metadata} -->");
    target.push_str(content.trim());
    target.push_str("\n\n");
    Ok(())
}

fn append_tombstone(target: &mut String, meta: &TombstoneMeta) -> Result<()> {
    let metadata = serde_json::to_string(meta)?;
    let _ = writeln!(target, "<!-- mimir-memory-forget {metadata} -->");
    Ok(())
}

fn parse_blocks(path: &Path, date: Option<String>) -> Result<Vec<MarkdownBlock>> {
    let content = read_to_string(path)?;
    let mut blocks = Vec::new();
    let mut current: Option<(BlockMeta, String)> = None;
    let mut plain = String::new();
    for line in content.lines() {
        if let Some(meta) = parse_meta(line, "<!-- mimir-memory ", " -->") {
            push_plain_block(&mut blocks, path, date.clone(), &mut plain);
            if let Some((meta, body)) = current.take() {
                blocks.push(MarkdownBlock {
                    meta,
                    content: body.trim().to_string(),
                    path: path.to_path_buf(),
                    date: date.clone(),
                });
            }
            current = Some((meta, String::new()));
        } else if let Some((_, body)) = current.as_mut() {
            body.push_str(line);
            body.push('\n');
        } else {
            plain.push_str(line);
            plain.push('\n');
        }
    }
    if let Some((meta, body)) = current {
        blocks.push(MarkdownBlock {
            meta,
            content: body.trim().to_string(),
            path: path.to_path_buf(),
            date,
        });
    } else {
        push_plain_block(&mut blocks, path, date, &mut plain);
    }
    Ok(blocks)
}

fn push_plain_block(
    blocks: &mut Vec<MarkdownBlock>,
    path: &Path,
    date: Option<String>,
    content: &mut String,
) {
    let body = content.trim();
    if body.is_empty() {
        return;
    }
    let source = path.display().to_string();
    let id = markdown_id(&format!(
        "plain\n{source}\n{}\n{body}",
        date.as_deref().unwrap_or("")
    ));
    blocks.push(MarkdownBlock {
        meta: BlockMeta {
            id,
            kind: "plain_markdown".to_string(),
            scope: MemoryScope::Global,
            project_id: String::new(),
            project_label: None,
            origin: MemoryOrigin::User,
            source_session_id: None,
            created_at: date.clone().unwrap_or_else(|| "unknown".to_string()),
            key: None,
        },
        content: body.to_string(),
        path: path.to_path_buf(),
        date,
    });
    content.clear();
}

fn parse_tombstones(path: &Path) -> Result<Vec<TombstoneMeta>> {
    let content = read_to_string(path)?;
    let mut tombstones = Vec::new();
    for line in content.lines() {
        if let Some(meta) = parse_meta(line, "<!-- mimir-memory-forget ", " -->") {
            tombstones.push(meta);
        }
    }
    Ok(tombstones)
}

fn parse_meta<T>(line: &str, prefix: &str, suffix: &str) -> Option<T>
where
    T: for<'de> Deserialize<'de>,
{
    let body = line.trim().strip_prefix(prefix)?.strip_suffix(suffix)?;
    serde_json::from_str(body).ok()
}

fn tagged_memory(key: &str, scope: MemoryScope, value: &str) -> String {
    let tag = if key.contains("preference") {
        "#preference"
    } else if key.contains("tool") {
        "#tool"
    } else if key.contains("correction") || key.contains("dont") || key.contains("don't") {
        "#correction"
    } else if scope == MemoryScope::Project {
        "#project"
    } else {
        "#memory"
    };
    format!("{tag} [[{key}]] {value}")
}

fn markdown_id(seed: &str) -> String {
    format!("mem_{}", &stable_hash(seed.as_bytes())[..16])
}

fn append_text(path: &Path, text: &str) -> Result<()> {
    if text.trim().is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let existing = read_to_string(path)?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    if !existing.trim().is_empty() && !existing.ends_with("\n\n") {
        file.write_all(b"\n")?;
    }
    file.write_all(text.as_bytes())?;
    Ok(())
}

fn read_to_string(path: &Path) -> Result<String> {
    match fs::read_to_string(path) {
        Ok(content) => Ok(content),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(error) => Err(error.into()),
    }
}

fn today() -> String {
    chrono::Utc::now().date_naive().to_string()
}
