use super::*;
use crate::protocol::{self, Command, Request};

fn picture(format: image::ImageFormat, width: u32) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(width, 1)
        .write_to(&mut bytes, format)
        .unwrap();
    bytes.into_inner()
}

fn attachment(mime_type: &str, bytes: &[u8]) -> Image {
    Image {
        mime_type: mime_type.into(),
        data: STANDARD.encode(bytes),
        name: None,
    }
}

fn mention(name: &str, path: Option<&str>, start: u64, end: u64) -> SkillMention {
    SkillMention {
        name: name.into(),
        path: path.map(str::to_string),
        start,
        end,
    }
}

#[test]
fn discovery_preserves_qualified_collisions_and_disk_identity() {
    let value = skills(vec![
        api::SkillDescription {
            name: "org.first:review".into(),
            description: "first".into(),
            path: None,
            bundled: false,
        },
        api::SkillDescription {
            name: "org.second:review".into(),
            description: "second".into(),
            path: None,
            bundled: false,
        },
        api::SkillDescription {
            name: "review".into(),
            description: "project".into(),
            path: Some("/project/.agents/skills/review/SKILL.md".into()),
            bundled: false,
        },
    ]);
    assert_eq!(value["skills"][0]["qualified_name"], "org.first:review");
    assert_eq!(value["skills"][1]["qualified_name"], "org.second:review");
    for skill in value["skills"].as_array().unwrap() {
        assert_eq!(skill["name"], skill["qualified_name"]);
        assert!(skill.get("body").is_none());
    }
    assert_eq!(
        value["skills"][2]["path"],
        "/project/.agents/skills/review/SKILL.md"
    );
}

#[test]
fn ranges_are_utf8_bytes_and_keep_each_selected_occurrence() {
    let text = "🦀 é @org.first:review @org.second:review @review @review";
    let names = ["org.first:review", "org.second:review", "review", "review"];
    let mut from = 0;
    let mut mentions = Vec::new();
    for name in names {
        let token = format!("@{name}");
        let start = from + text[from..].find(&token).unwrap();
        let end = start + token.len();
        mentions.push(mention(
            name,
            (name == "review").then_some("/project/review/SKILL.md"),
            start as u64,
            end as u64,
        ));
        from = end;
    }
    let input = native_input(text.into(), mentions, vec![]).unwrap();
    assert_eq!(input.text, text);
    assert_eq!(input.skills.len(), 4);
    assert_eq!(input.skills[0].text_range.as_ref().unwrap().start, 8);
    assert_eq!(input.skills[0].visible_text, "@org.first:review");
    assert_eq!(input.skills[1].name, "org.second:review");
    assert_eq!(
        input.skills[2].path.as_deref(),
        Some("/project/review/SKILL.md")
    );
    assert_ne!(
        input.skills[2].text_range.as_ref().unwrap().start,
        input.skills[3].text_range.as_ref().unwrap().start
    );
    let literal = native_input("@org.first:review".into(), vec![], vec![]).unwrap();
    assert!(
        literal.skills.is_empty(),
        "plain text is not a selected skill"
    );
}

#[test]
fn invalid_edited_overlapping_or_non_byte_ranges_are_rejected() {
    let text = "é @review";
    for mentions in [
        vec![mention("review", None, 2, 9)],  // JS character indices
        vec![mention("review", None, 1, 10)], // mid-codepoint
        vec![mention("review", None, 3, 9)],  // edited token
        vec![mention("review", None, 3, 11)], // out of bounds
        vec![mention("other", None, 3, 10)],
        vec![mention("review", Some(""), 3, 10)],
        vec![
            mention("review", None, 3, 10),
            mention("review", None, 3, 10),
        ],
        vec![mention("review", None, u64::MAX, u64::MAX)],
    ] {
        assert_eq!(
            native_input(text.into(), mentions, vec![])
                .unwrap_err()
                .code,
            "invalid_skill"
        );
    }
    let too_many = (0..65).map(|_| mention("review", None, 3, 10)).collect();
    assert_eq!(
        native_input(text.into(), too_many, vec![])
            .unwrap_err()
            .code,
        "invalid_skill"
    );
}

#[test]
fn all_supported_formats_are_decoded_without_rewriting_original_bytes() {
    for (mime, format) in [
        ("image/png", image::ImageFormat::Png),
        ("image/jpeg", image::ImageFormat::Jpeg),
        ("image/gif", image::ImageFormat::Gif),
        ("image/webp", image::ImageFormat::WebP),
    ] {
        let bytes = picture(format, 1);
        let input = native_input("inspect".into(), vec![], vec![attachment(mime, &bytes)]).unwrap();
        assert_eq!(input.images.len(), 1);
        assert_eq!(input.images[0].media_type, mime);
        assert_eq!(input.images[0].data, bytes);
    }
}

#[test]
fn spoofed_corrupt_empty_unsupported_or_oversized_images_fail_explicitly() {
    let png = picture(image::ImageFormat::Png, 1);
    for image in [
        attachment("image/jpeg", &png),
        attachment("image/svg+xml", b"<svg/>"),
        attachment("image/png", b""),
        attachment("image/png", b"not an image"),
        attachment("image/png", &png[..png.len() / 2]),
        Image {
            mime_type: "image/png".into(),
            data: "not base64!".into(),
            name: None,
        },
        Image {
            mime_type: "image/png".into(),
            data: format!("data:image/png;base64,{}", STANDARD.encode(&png)),
            name: None,
        },
        attachment(
            "image/png",
            &picture(image::ImageFormat::Png, MAX_IMAGE_DIMENSION + 1),
        ),
    ] {
        assert_eq!(
            native_input("inspect".into(), vec![], vec![image])
                .unwrap_err()
                .code,
            "invalid_image"
        );
    }
    let images = (0..5).map(|_| attachment("image/png", &png)).collect();
    assert_eq!(
        native_input("inspect".into(), vec![], images)
            .unwrap_err()
            .code,
        "image_limit"
    );
    let mut padded = png.clone();
    padded.resize(MAX_IMAGE_BYTES / 2 + 1, 0);
    assert_eq!(
        native_input(
            "inspect".into(),
            vec![],
            vec![
                attachment("image/png", &padded),
                attachment("image/png", &padded)
            ]
        )
        .unwrap_err()
        .code,
        "image_limit"
    );
    padded.resize(MAX_IMAGE_BYTES, 0);
    assert!(
        native_input(
            "inspect".into(),
            vec![],
            vec![attachment("image/png", &padded)]
        )
        .is_ok()
    );
    padded.push(0);
    assert_eq!(
        native_input(
            "inspect".into(),
            vec![],
            vec![attachment("image/png", &padded)]
        )
        .unwrap_err()
        .code,
        "image_limit"
    );
}

#[test]
fn rich_input_stays_with_exact_conversation_key_and_fits_frame() {
    let bytes = picture(image::ImageFormat::Png, 1);
    let mut padded = bytes.clone();
    padded.resize(MAX_IMAGE_BYTES, 0);
    let params = json!({"conversation_id":"conversation-one","submission_key":"key-one","text":"é @review","skill_mentions":[{"name":"review","path":"/p/review/SKILL.md","start":3,"end":10}],"images":[{"mime_type":"image/png","data":STANDARD.encode(&padded),"name":"preview.png"}]});
    let wire = json!({"id":7,"method":"prompt","params":params});
    let frame = protocol::encode(&wire).unwrap();
    assert!(frame.len() <= protocol::MAX_FRAME + 4);
    let mut decoder = protocol::Decoder::default();
    decoder.push(&frame[..8192]).unwrap();
    assert!(decoder.take().unwrap().is_none());
    for chunk in frame[8192..].chunks(8192) {
        decoder.push(chunk).unwrap();
    }
    let request: Request = serde_json::from_slice(&decoder.take().unwrap().unwrap()).unwrap();
    let (
        id,
        Command::Prompt {
            conversation_id,
            submission_key,
            input,
            overlap_confirmed,
        },
    ) = request.command().unwrap()
    else {
        panic!("expected rich prompt");
    };
    assert_eq!(id, 7);
    assert!(!overlap_confirmed);
    let mut confirmed = wire.clone();
    confirmed["params"]["overlap_confirmed"] = json!(true);
    let request: Request = serde_json::from_value(confirmed).unwrap();
    assert!(
        matches!(request.command().unwrap().1, Command::Prompt { overlap_confirmed: true, input, .. } if input.images[0].data == padded && input.skills[0].name == "review")
    );
    assert_eq!(conversation_id, "conversation-one");
    assert_eq!(submission_key, "key-one");
    assert_eq!(input.text, "é @review");
    assert_eq!(input.skills[0].path.as_deref(), Some("/p/review/SKILL.md"));
    assert_eq!(input.skills[0].text_range.as_ref().unwrap().start, 3);
    assert_eq!(input.images[0].data, padded);
    assert!(decoder.take().unwrap().is_none());
    for field in ["url", "source_path", "detail"] {
        let mut wire = wire.clone();
        wire["params"]["images"][0][field] = json!("unsupported");
        let request: Request = serde_json::from_value(wire).unwrap();
        assert_eq!(request.command().unwrap_err().1.code, "invalid");
    }
}
