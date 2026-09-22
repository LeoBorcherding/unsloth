use super::*;

fn document(name: &str, body: &str) -> String {
    format!("---\nname: {name}\ndescription: Test skill\n---\n{body}\n")
}

#[test]
fn create_edit_remove_check_revisions_and_preserve_references() {
    let temp = tempfile::tempdir().unwrap();
    let files = SkillFiles::project(temp.path(), SkillRoot::Mimir).unwrap();
    let first = files
        .create("deploy", &document("deploy", "first"))
        .unwrap();
    assert_eq!(first.content(), document("deploy", "first"));
    let reference = first.path().parent().unwrap().join("reference.txt");
    fs::write(&reference, "keep").unwrap();
    assert_eq!(
        first
            .edit(&document("deploy", "second"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    assert_eq!(
        first.remove().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    let fresh = files.read(first.path()).unwrap();
    let second = fresh.edit(&document("deploy", "second")).unwrap();
    assert_eq!(fs::read_to_string(&reference).unwrap(), "keep");
    assert_eq!(
        fresh.remove().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    second.remove().unwrap();
    assert!(!reference.exists());
    assert!(!first.path().exists());
}

#[test]
fn importing_preserves_reference_tree_and_refuses_overwrites() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source/deploy");
    fs::create_dir_all(source.join("references/empty")).unwrap();
    fs::write(
        source.join("SKILL.md"),
        document("deploy", "read references/data.bin"),
    )
    .unwrap();
    fs::write(source.join("references/data.bin"), [0, 255, 1]).unwrap();
    let files = SkillFiles::project(&temp.path().join("project"), SkillRoot::Agents).unwrap();
    let imported = files.import(&source).unwrap();
    let destination = imported.path().parent().unwrap();
    assert_eq!(
        fs::read(destination.join("references/data.bin")).unwrap(),
        [0, 255, 1]
    );
    assert!(destination.join("references/empty").is_dir());
    assert_eq!(
        files.import(&source).unwrap_err().kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(
        files
            .create("deploy", &document("deploy", "overwrite"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    fs::create_dir(files.root().join("unrelated")).unwrap();
    assert_eq!(
        files
            .create("unrelated", &document("unrelated", "no"))
            .unwrap_err()
            .kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(
        fs::read_to_string(source.join("SKILL.md")).unwrap(),
        imported.content()
    );
}

#[test]
fn traversal_foreign_paths_and_invalid_frontmatter_are_rejected_without_writing() {
    let temp = tempfile::tempdir().unwrap();
    let files = SkillFiles::project(temp.path(), SkillRoot::Mimir).unwrap();
    for name in [
        "../escape",
        "/absolute",
        "nested/name",
        "nested\\name",
        ".",
        "",
    ] {
        assert!(files.create(name, &document("deploy", "body")).is_err());
    }
    for content in [
        "no frontmatter",
        "---\nname: deploy",
        "---\nname: [oops]\n---",
        "---\nname: deploy\ndescription: ''\n---",
        "---\nname: mismatch\ndescription: Test\n---",
    ] {
        assert!(files.create("deploy", content).is_err());
    }
    assert!(!files.root().exists());
    let created = files.create("deploy", &document("deploy", "keep")).unwrap();
    assert!(created.edit("invalid").is_err());
    assert_eq!(
        fs::read_to_string(created.path()).unwrap(),
        created.content()
    );
    assert!(
        files
            .read(&temp.path().join("plugin/deploy/SKILL.md"))
            .is_err()
    );
    assert!(
        files
            .read(&files.root().join("deploy/../deploy/SKILL.md"))
            .is_err()
    );
    let source = temp.path().join("invalid");
    fs::create_dir(&source).unwrap();
    fs::write(source.join("SKILL.md"), "bad").unwrap();
    assert!(files.import(&source).is_err());
    assert!(!files.root().join("invalid").exists());
}

#[cfg(unix)]
#[test]
fn symlink_roots_documents_references_and_post_draft_replacements_are_read_only() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let outside = temp.path().join("outside");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("secret"), "untouched").unwrap();
    let project = temp.path().join("project");
    fs::create_dir(&project).unwrap();
    symlink(&outside, project.join(".mimir")).unwrap();
    assert!(SkillFiles::project(&project, SkillRoot::Mimir).is_err());

    let files = SkillFiles::project(temp.path(), SkillRoot::Mimir).unwrap();
    let skill = files
        .create("deploy", &document("deploy", "original"))
        .unwrap();
    let directory = skill.path().parent().unwrap();
    symlink(outside.join("secret"), directory.join("reference")).unwrap();
    assert!(files.read(skill.path()).is_err());
    assert!(skill.remove().is_err());
    assert!(skill.edit(&document("deploy", "no")).is_err());
    let other = SkillFiles::project(&temp.path().join("other"), SkillRoot::Mimir).unwrap();
    assert!(other.import(directory).is_err());
    assert!(!other.root().exists());
    fs::remove_file(directory.join("reference")).unwrap();
    fs::remove_file(skill.path()).unwrap();
    symlink(outside.join("secret"), skill.path()).unwrap();
    assert!(files.read(skill.path()).is_err());
    assert!(skill.remove().is_err());
    assert_eq!(
        fs::read_to_string(outside.join("secret")).unwrap(),
        "untouched"
    );
}

#[cfg(unix)]
#[test]
fn edit_and_import_preserve_file_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let files = SkillFiles::project(temp.path(), SkillRoot::Mimir).unwrap();
    let first = files
        .create("deploy", &document("deploy", "first"))
        .unwrap();
    fs::set_permissions(first.path(), fs::Permissions::from_mode(0o640)).unwrap();
    first.edit(&document("deploy", "second")).unwrap();
    assert_eq!(
        fs::metadata(first.path()).unwrap().permissions().mode() & 0o777,
        0o640
    );
    let script = first.path().parent().unwrap().join("run.sh");
    fs::write(&script, "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o750)).unwrap();
    let target = SkillFiles::project(&temp.path().join("target"), SkillRoot::Mimir).unwrap();
    let imported = target.import(first.path().parent().unwrap()).unwrap();
    assert_eq!(
        fs::metadata(imported.path().parent().unwrap().join("run.sh"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o750
    );
}
