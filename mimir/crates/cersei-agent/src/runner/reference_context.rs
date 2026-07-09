use std::{
    collections::HashSet,
    fmt::Write as _,
    fs::{self, File},
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
};

use cersei_types::{CerseiError, ContentBlock, Message, Result};

use crate::{LineRange, RunInput, RunReference, RunReferenceKind, RunSkill};

// Keep prompt references smaller than an unconstrained `read_file`.
const MAX_REFERENCE_LINES: usize = 100;
// Match the runner's pre-context single-result cap to avoid bypassing
// tool-output compaction with prompt references.
const MAX_REFERENCE_CHARS: usize = 20_000;
// Keep several selected references useful without letting them dominate the
// first request.
const MAX_TOTAL_REFERENCE_CHARS: usize = 50_000;
// Folder references are navigational hints, not recursive project dumps.
const MAX_DIRECTORY_ENTRIES: usize = 200;
// Deep enough to show common docs/source nesting while keeping folder refs small.
const MAX_DIRECTORY_DEPTH: usize = 3;

pub(super) fn user_message_for_input(agent: &crate::Agent, input: &RunInput) -> Result<Message> {
    if !input.images().is_empty() {
        crate::images::require_image_input(agent)?;
    }
    let model_context = if input.references().is_empty() && input.skills().is_empty() {
        String::new()
    } else {
        resolve_model_context(agent, input)?
    };
    user_message_with_model_context(agent, input, &model_context)
}

fn user_message_with_model_context(
    agent: &crate::Agent,
    input: &RunInput,
    model_context: &str,
) -> Result<Message> {
    let mut text = input.model_text();
    if !model_context.is_empty() {
        text.push('\n');
        text.push_str(model_context);
    }
    let mut blocks = vec![
        ContentBlock::DisplayText {
            text: input.visible_text().to_string(),
        },
        ContentBlock::ModelContext { text },
    ];
    for image in input.images() {
        blocks.push(crate::images::prepare_image_block(agent, image.source())?);
    }
    Ok(Message::user_blocks(blocks))
}

fn resolve_model_context(agent: &crate::Agent, input: &RunInput) -> Result<String> {
    let mut blocks = Vec::new();
    if !input.references().is_empty() {
        let references = resolve_references_for_agent(agent, input.references())?;
        if !references.is_empty() {
            blocks.push(references);
        }
    }
    if !input.skills().is_empty() {
        let skills = resolve_skills(agent, input.skills());
        if !skills.is_empty() {
            blocks.push(skills);
        }
    }
    Ok(blocks.join("\n"))
}

#[cfg(test)]
fn resolve_references(root: &Path, references: &[RunReference]) -> Result<String> {
    resolve_references_with_observer(root, references, |_| {})
}

fn resolve_references_for_agent(
    agent: &crate::Agent,
    references: &[RunReference],
) -> Result<String> {
    resolve_references_with_observer(&agent.runtime.working_dir, references, |path| {
        record_file_reference_context(agent, path);
    })
}

fn resolve_references_with_observer(
    root: &Path,
    references: &[RunReference],
    mut observe_file: impl FnMut(&Path),
) -> Result<String> {
    let canonical_root = fs::canonicalize(root).map_err(|error| {
        CerseiError::Io(io_error(
            error.kind(),
            format!(
                "failed to resolve working directory {}: {error}",
                root.display()
            ),
        ))
    })?;
    let mut rendered = String::new();
    let mut seen = HashSet::new();

    for reference in references {
        let dedupe_key = reference_key(reference);
        if !seen.insert(dedupe_key) {
            continue;
        }

        if rendered.len() >= MAX_TOTAL_REFERENCE_CHARS {
            rendered
                .push_str("\n[reference context omitted: total @ reference budget was reached]\n");
            break;
        }

        let remaining = MAX_TOTAL_REFERENCE_CHARS.saturating_sub(rendered.len());
        let resolved = resolve_reference(&canonical_root, reference, remaining, &mut observe_file)?;
        if resolved.is_empty() {
            continue;
        }
        if !rendered.is_empty() {
            rendered.push('\n');
        }
        rendered.push_str(&resolved);
    }

    Ok(rendered)
}

fn resolve_skills(agent: &crate::Agent, skills: &[RunSkill]) -> String {
    resolve_skills_from_catalog(
        &agent.runtime.working_dir,
        skills,
        &agent.runtime.available_skills,
    )
}

fn resolve_skills_from_catalog(
    root: &Path,
    skills: &[RunSkill],
    allowed_skills: &[crate::contract::SkillSummary],
) -> String {
    let mut rendered = String::new();
    let mut seen = HashSet::new();

    for skill in skills {
        let key = (
            skill.name().to_string(),
            skill.path().map(std::path::Path::to_path_buf),
        );
        if !seen.insert(key) {
            continue;
        }

        if !skill_is_allowed(skill, allowed_skills) {
            if !rendered.is_empty() {
                rendered.push('\n');
            }
            rendered.push_str(&skill_error(
                skill,
                "selected skill is not available in the active catalog",
            ));
            continue;
        }

        let loaded = cersei_tools::skills::discovery::load_selected_skill(
            skill.name(),
            skill.path(),
            Some(root),
        );
        let Some(loaded) = loaded else {
            if !rendered.is_empty() {
                rendered.push('\n');
            }
            rendered.push_str(&skill_error(skill, "selected skill could not be loaded"));
            continue;
        };

        if !rendered.is_empty() {
            rendered.push('\n');
        }
        rendered.push_str("<skill>\n");
        let path = loaded.meta.path.as_deref().map_or_else(
            || format!("bundled://{}", loaded.meta.name),
            ToString::to_string,
        );
        let _ = writeln!(rendered, "<name>{}</name>", loaded.meta.name);
        let _ = writeln!(rendered, "<path>{path}</path>");
        rendered.push_str(&loaded.content);
        if !loaded.content.ends_with('\n') {
            rendered.push('\n');
        }
        rendered.push_str("</skill>\n");
    }

    rendered
}

fn skill_is_allowed(skill: &RunSkill, allowed_skills: &[crate::contract::SkillSummary]) -> bool {
    allowed_skills.iter().any(|allowed| {
        if !allowed.name.eq_ignore_ascii_case(skill.name()) {
            return false;
        }
        match (skill.path(), allowed.path.as_deref()) {
            (Some(selected), Some(allowed)) => Path::new(allowed) == selected,
            (None, None) => true,
            _ => false,
        }
    })
}

fn skill_error(skill: &RunSkill, message: &str) -> String {
    let path = skill.path().map_or_else(
        || format!("bundled://{}", skill.name()),
        |path| path.display().to_string(),
    );
    format!(
        "<skill>\n<name>{}</name>\n<path>{path}</path>\n{message}\n</skill>\n",
        skill.name()
    )
}

fn reference_key(reference: &RunReference) -> (PathBuf, RunReferenceKind, Option<LineRange>) {
    (
        reference.path().to_path_buf(),
        reference.kind(),
        reference.line_range(),
    )
}

fn resolve_reference(
    root: &Path,
    reference: &RunReference,
    char_budget: usize,
    observe_file: &mut impl FnMut(&Path),
) -> Result<String> {
    let path = root.join(reference.path());
    let Ok(canonical_path) = fs::canonicalize(&path) else {
        return Ok(reference_error(reference, "path does not exist"));
    };
    if !canonical_path.starts_with(root) {
        return Ok(reference_error(
            reference,
            "path is outside the working directory",
        ));
    }

    match reference.kind() {
        RunReferenceKind::File => {
            let rendered = render_file_reference(reference, &canonical_path, char_budget)?;
            observe_file(&canonical_path);
            Ok(rendered)
        }
        RunReferenceKind::Directory => render_directory_reference(reference, &canonical_path),
    }
}

fn record_file_reference_context(agent: &crate::Agent, path: &Path) {
    let Ok(content) = fs::read(path) else {
        return;
    };
    agent.runtime.tool_runtime.record_file_context_fingerprint(
        agent.session_id(),
        path,
        cersei_tools::file_context::sha256_hex(&content),
        cersei_tools::FileContextSource::FileMentioned,
    );
}

fn reference_error(reference: &RunReference, message: &str) -> String {
    format!(
        "<user_reference path=\"{}\">\n{message}\n</user_reference>\n",
        reference.path().display()
    )
}

fn render_file_reference(
    reference: &RunReference,
    path: &Path,
    char_budget: usize,
) -> Result<String> {
    let file = File::open(path).map_err(|error| {
        CerseiError::Io(io_error(
            error.kind(),
            format!("failed to open reference {}: {error}", path.display()),
        ))
    })?;
    let mut reader = BufReader::new(file);
    let line_range = reference.line_range();
    let start_line = line_range.map_or(1, LineRange::start);
    let end_line = line_range.map_or(usize::MAX, LineRange::end);
    let mut current_line = 0usize;
    let mut rendered_body = String::new();
    let mut lines_rendered = 0usize;
    let mut truncated = false;
    let mut line = String::new();
    let body_budget = char_budget
        .saturating_sub(512)
        .min(MAX_REFERENCE_CHARS.saturating_sub(512));

    loop {
        line.clear();
        let read = reader.read_line(&mut line).map_err(|error| {
            CerseiError::Io(io_error(
                error.kind(),
                format!("failed to read reference {}: {error}", path.display()),
            ))
        })?;
        if read == 0 {
            break;
        }
        current_line = current_line.saturating_add(1);
        if current_line < start_line {
            continue;
        }
        if current_line > end_line {
            break;
        }
        if lines_rendered >= MAX_REFERENCE_LINES {
            truncated = true;
            break;
        }

        let trimmed = line.trim_end_matches(['\r', '\n']);
        let next = format!("{current_line:>4} │ {trimmed}\n");
        if rendered_body.len().saturating_add(next.len()) > body_budget {
            truncated = true;
            break;
        }
        rendered_body.push_str(&next);
        lines_rendered = lines_rendered.saturating_add(1);
    }

    let mut output = format!(
        "<user_reference path=\"{}\" type=\"file\"",
        reference.path().display()
    );
    if let Some(range) = line_range {
        let _ = write!(output, " lines=\"{}-{}\"", range.start(), range.end());
    }
    output.push_str(">\n");
    output.push_str(&rendered_body);
    if truncated {
        let _ = writeln!(
            output,
            "[truncated: request a narrower line range for \"{}\" if more content is needed]",
            reference.path().display()
        );
    }
    output.push_str("</user_reference>\n");
    Ok(output)
}

fn render_directory_reference(reference: &RunReference, path: &Path) -> Result<String> {
    let mut entries = Vec::new();
    let mut truncated = false;
    collect_directory_entries(
        path,
        reference.path(),
        0,
        &mut entries,
        &mut truncated,
        true,
    )?;

    let mut output = format!(
        "<user_reference path=\"{}\" type=\"directory\" format=\"repo-relative-tree\" max_depth=\"{}\" entries_shown=\"{}\" truncated=\"{}\">\n",
        reference.path().display(),
        MAX_DIRECTORY_DEPTH,
        entries.len(),
        truncated
    );
    output.push_str(
        "contract: compact directory map for orientation. Omitted paths are expected; do not inspect more only because this map is truncated.\n",
    );
    output.push_str("tree:\n");
    for entry in entries {
        output.push_str(&entry);
        output.push('\n');
    }
    if truncated {
        output.push_str(
            "[truncated: omitted additional paths to keep context small; do not inspect more just because of this line]\n",
        );
    }
    output.push_str("</user_reference>\n");
    Ok(output)
}

struct DirectoryEntry {
    name: String,
    path: PathBuf,
    is_dir: bool,
}

fn collect_directory_entries(
    path: &Path,
    display_prefix: &Path,
    depth: usize,
    entries: &mut Vec<String>,
    truncated: &mut bool,
    require_read: bool,
) -> Result<()> {
    let children = match read_directory_entries(path) {
        Ok(children) => children,
        Err(error) if require_read => return Err(error),
        Err(_) => return Ok(()),
    };

    for child in children {
        if entries.len() >= MAX_DIRECTORY_ENTRIES {
            *truncated = true;
            break;
        }

        let child_display_path = join_display_path(display_prefix, &child.name);
        entries.push(format_directory_entry(&child_display_path, child.is_dir));

        if child.is_dir && depth + 1 < MAX_DIRECTORY_DEPTH {
            collect_directory_entries(
                &child.path,
                &child_display_path,
                depth + 1,
                entries,
                truncated,
                false,
            )?;
        }
        if *truncated {
            break;
        }
    }

    Ok(())
}

fn read_directory_entries(path: &Path) -> Result<Vec<DirectoryEntry>> {
    let mut entries = fs::read_dir(path)
        .map_err(|error| {
            CerseiError::Io(io_error(
                error.kind(),
                format!(
                    "failed to list reference directory {}: {error}",
                    path.display()
                ),
            ))
        })?
        .filter_map(std::result::Result::ok)
        .map(|entry| {
            let is_dir = match entry.file_type() {
                Ok(file_type) => file_type.is_dir(),
                Err(_) => false,
            };
            DirectoryEntry {
                name: entry.file_name().to_string_lossy().into_owned(),
                path: entry.path(),
                is_dir,
            }
        })
        .collect::<Vec<_>>();
    entries.sort_by(|left, right| match (left.is_dir, right.is_dir) {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        _ => left.name.cmp(&right.name),
    });
    Ok(entries)
}

fn format_directory_entry(path: &Path, is_dir: bool) -> String {
    let mut rendered = path.to_string_lossy().replace('\\', "/");
    if is_dir {
        rendered.push('/');
    }
    rendered
}

fn join_display_path(prefix: &Path, name: &str) -> PathBuf {
    if prefix.as_os_str().is_empty() || prefix == Path::new(".") {
        PathBuf::from(name)
    } else {
        prefix.join(name)
    }
}

fn io_error(kind: io::ErrorKind, message: String) -> io::Error {
    io::Error::new(kind, message)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::tempdir;

    use super::*;

    use async_trait::async_trait;
    use cersei_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
    use cersei_types::{IMAGE_SOURCE_TYPE_BASE64, ImageSource, MessageContent};
    use image::{ImageBuffer, Rgba};

    struct NoopProvider;

    #[async_trait]
    impl Provider for NoopProvider {
        fn name(&self) -> &'static str {
            "noop"
        }

        fn context_window(&self, _: &str) -> u64 {
            128_000
        }

        fn capabilities(&self, _: &str) -> ProviderCapabilities {
            ProviderCapabilities {
                vision: true,
                ..ProviderCapabilities::default()
            }
        }

        async fn complete(&self, _: CompletionRequest) -> cersei_types::Result<CompletionStream> {
            unreachable!("reference context tests never call the provider")
        }
    }

    fn agent(root: &Path) -> crate::Agent {
        crate::Agent::builder()
            .provider(NoopProvider)
            .working_dir(root)
            .tool_output_artifact_dir(root)
            .build_sync()
            .expect("agent should build")
    }

    fn write_png(path: &Path) {
        ImageBuffer::<Rgba<u8>, _>::from_pixel(2, 2, Rgba([255, 0, 0, 255]))
            .save(path)
            .expect("test image should be written");
    }

    #[test]
    fn reference_context_is_hidden_from_display_text() {
        let temp = tempdir().expect("temp dir");
        let path = temp.path().join("sample.txt");
        fs::write(&path, "hello\nworld\n").expect("write sample");
        let input = RunInput::new("@sample.txt whats in this file?").with_reference(
            RunReference::new("@sample.txt", "sample.txt", RunReferenceKind::File),
        );

        let context = resolve_references(temp.path(), input.references()).expect("context");
        let message = Message::user_blocks(vec![
            ContentBlock::Text {
                text: input.visible_text().to_string(),
            },
            ContentBlock::ModelContext { text: context },
        ]);

        assert_eq!(message.display_text(), "@sample.txt whats in this file?");
        assert!(message.model_text().contains("hello"));
    }

    #[test]
    fn realtime_follow_up_tags_are_hidden_from_display_text() {
        let input = RunInput::new("about sun actually").realtime_follow_up();

        let temp = tempdir().expect("temp dir");
        let agent = agent(temp.path());
        let message = user_message_with_model_context(&agent, &input, "").expect("message");

        assert_eq!(message.display_text(), "about sun actually");
        assert_eq!(
            message.model_text(),
            "<issue_update>\n<real_time_follow_up>\nabout sun actually\n</real_time_follow_up>\n</issue_update>"
        );
    }

    #[test]
    fn user_message_preserves_image_blocks_for_model_requests() {
        let temp = tempdir().expect("temp dir");
        let path = temp.path().join("image.png");
        write_png(&path);
        let agent = agent(temp.path());
        let input = RunInput::new("look [Image #1]").with_image(crate::RunImage::new(
            "[Image #1]",
            ImageSource::local_path(path.to_string_lossy().into_owned(), None),
        ));

        let message = user_message_with_model_context(&agent, &input, "").expect("message");
        let Some(MessageContent::Blocks(blocks)) = message.content() else {
            panic!("user message should use content blocks");
        };

        assert_eq!(message.display_text(), "look [Image #1]");
        assert_eq!(
            message.model_text(),
            "<issue_description>\nlook [Image #1]\n</issue_description>"
        );
        assert!(matches!(
            &blocks[2],
            ContentBlock::Image { source }
                if source.source_type == IMAGE_SOURCE_TYPE_BASE64
                    && source.media_type.as_deref() == Some("image/png")
                    && source.data.as_deref().is_some()
        ));
    }

    #[test]
    fn file_reference_respects_line_range() {
        let temp = tempdir().expect("temp dir");
        fs::write(temp.path().join("sample.txt"), "one\ntwo\nthree\n").expect("write sample");
        let reference = RunReference::new("@sample.txt#2-3", "sample.txt", RunReferenceKind::File)
            .with_line_range(LineRange::new(2, 3));

        let context = resolve_references(temp.path(), &[reference]).expect("context");

        assert!(!context.contains("one"));
        assert!(context.contains("two"));
        assert!(context.contains("three"));
    }

    #[test]
    fn file_reference_is_capped() {
        let temp = tempdir().expect("temp dir");
        let mut file = File::create(temp.path().join("large.txt")).expect("create file");
        for _ in 0..10_000 {
            writeln!(file, "{}", "x".repeat(120)).expect("write line");
        }
        let reference = RunReference::new("@large.txt", "large.txt", RunReferenceKind::File);

        let context = resolve_references(temp.path(), &[reference]).expect("context");

        assert!(context.len() <= MAX_REFERENCE_CHARS);
        assert!(context.contains("[truncated:"));
    }

    #[test]
    fn file_reference_defaults_to_first_viewport() {
        let temp = tempdir().expect("temp dir");
        let file_body = (1..=150)
            .map(|line| format!("line {line}"))
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(temp.path().join("sample.txt"), file_body).expect("write sample");
        let reference = RunReference::new("@sample.txt", "sample.txt", RunReferenceKind::File);

        let context = resolve_references(temp.path(), &[reference]).expect("context");

        assert!(context.contains(" 100 │ line 100"));
        assert!(!context.contains(" 101 │ line 101"));
        assert!(context.contains("[truncated:"));
    }

    #[test]
    fn file_reference_observer_records_mentions() {
        let temp = tempdir().expect("temp dir");
        let path = temp.path().join("sample.txt");
        fs::write(&path, "hello\n").expect("write sample");
        let reference = RunReference::new("@sample.txt", "sample.txt", RunReferenceKind::File);
        let mut observed = Vec::new();

        let context = resolve_references_with_observer(temp.path(), &[reference], |path| {
            observed.push(path.to_path_buf());
        })
        .expect("context");

        assert!(context.contains("hello"));
        assert_eq!(
            observed,
            vec![fs::canonicalize(path).expect("path should canonicalize")]
        );
    }

    #[test]
    fn directory_reference_is_recursive_repo_relative_map() {
        let temp = tempdir().expect("temp dir");
        fs::create_dir_all(temp.path().join("docs/content/docs/nested")).expect("create dirs");
        fs::write(temp.path().join("docs/README.md"), "readme").expect("write readme");
        fs::write(
            temp.path().join("docs/content/docs/api-types.mdx"),
            "api types",
        )
        .expect("write api types");
        fs::write(
            temp.path().join("docs/content/docs/nested/deeper.md"),
            "deep",
        )
        .expect("write deep file");
        let reference = RunReference::new("@docs/", "docs", RunReferenceKind::Directory);

        let context = resolve_references(temp.path(), &[reference]).expect("context");

        assert!(context.contains("format=\"repo-relative-tree\""));
        assert!(context.contains("contract: compact directory map"));
        assert!(context.contains("docs/content/"));
        assert!(context.contains("docs/content/docs/"));
        assert!(context.contains("docs/content/docs/api-types.mdx"));
        assert!(context.contains("docs/README.md"));
        assert!(!context.contains("deeper.md"));
        assert!(!context.contains("use Glob/Search"));
    }

    #[test]
    fn directory_reference_truncation_is_not_exploration_instruction() {
        let temp = tempdir().expect("temp dir");
        let dir = temp.path().join("many");
        fs::create_dir(&dir).expect("create dir");
        for index in 0..=MAX_DIRECTORY_ENTRIES {
            fs::write(dir.join(format!("file-{index:03}.txt")), "").expect("write file");
        }
        let reference = RunReference::new("@many/", "many", RunReferenceKind::Directory);

        let context = resolve_references(temp.path(), &[reference]).expect("context");

        assert!(context.contains("truncated=\"true\""));
        assert!(context.contains("do not inspect more just because of this line"));
        assert!(!context.contains("use Glob/Search"));
    }

    #[test]
    fn selected_skill_renders_skill_context() {
        let temp = tempdir().expect("temp dir");
        let skill_dir = temp.path().join(".mimir/skills/test-skill");
        fs::create_dir_all(&skill_dir).expect("create skill dir");
        let skill_path = skill_dir.join("SKILL.md");
        fs::write(
            &skill_path,
            "---\nname: test-skill\ndescription: Test skill\n---\n\n# Test Skill\n\nFollow this.",
        )
        .expect("write skill");
        let skill = RunSkill::new("@test-skill", "test-skill", Some(skill_path.clone()));

        let allowed = vec![crate::contract::SkillSummary {
            name: "test-skill".to_string(),
            description: "Test skill".to_string(),
            path: Some(skill_path.display().to_string()),
        }];

        let context = resolve_skills_from_catalog(temp.path(), &[skill], &allowed);

        assert!(context.contains("<skill>"));
        assert!(context.contains("<name>test-skill</name>"));
        assert!(context.contains("<path>"));
        assert!(context.contains("Follow this."));
    }

    #[test]
    fn selected_skills_are_deduped() {
        let temp = tempdir().expect("temp dir");
        let skill_dir = temp.path().join(".mimir/skills/test-skill");
        fs::create_dir_all(&skill_dir).expect("create skill dir");
        let skill_path = skill_dir.join("SKILL.md");
        fs::write(
            &skill_path,
            "---\nname: test-skill\ndescription: Test skill\n---\n\n# Test Skill",
        )
        .expect("write skill");
        let skill = RunSkill::new("@test-skill", "test-skill", Some(skill_path.clone()));

        let allowed = vec![crate::contract::SkillSummary {
            name: "test-skill".to_string(),
            description: "Test skill".to_string(),
            path: Some(skill_path.display().to_string()),
        }];

        let context = resolve_skills_from_catalog(temp.path(), &[skill.clone(), skill], &allowed);

        assert_eq!(context.matches("<skill>").count(), 1);
    }

    #[test]
    fn selected_skill_not_in_catalog_is_not_loaded() {
        let temp = tempdir().expect("temp dir");
        let skill_dir = temp.path().join(".mimir/skills/test-skill");
        fs::create_dir_all(&skill_dir).expect("create skill dir");
        let skill_path = skill_dir.join("SKILL.md");
        fs::write(
            &skill_path,
            "---\nname: test-skill\ndescription: Test skill\n---\n\n# Test Skill",
        )
        .expect("write skill");
        let skill = RunSkill::new("@test-skill", "test-skill", Some(skill_path));

        let context = resolve_skills_from_catalog(temp.path(), &[skill], &[]);

        assert!(context.contains("not available in the active catalog"));
        assert!(!context.contains("# Test Skill"));
    }
}
