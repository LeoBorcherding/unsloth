use ratatui::style::Modifier;
use ratatui::text::Line;

use crate::ui::theme;

use super::{
    MarkdownCacheKey, cached_markdown,
    mermaid::{
        COMPACT_FLOWCHART_GAPS, MAX_MERMAID_RENDER_WIDTH, TIGHT_MERMAID_RENDER_WIDTH,
        render_width_for_terminal, tight_render_width,
    },
    render_markdown,
};

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn max_rendered_line_width(rendered: &str) -> usize {
    rendered
        .lines()
        .map(|line| line.chars().count())
        .max()
        .unwrap_or_default()
}

#[test]
fn renders_heading_as_styled_line() {
    let lines = render_markdown("# Hello", 80);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].spans[0].content.as_ref(), "Hello");
    assert_eq!(lines[0].spans[0].style.fg, Some(theme::PINK));
    assert!(
        lines[0].spans[0]
            .style
            .add_modifier
            .contains(Modifier::BOLD)
    );
}

#[test]
fn renders_no_blank_line_after_heading_before_body() {
    let lines = render_markdown("## Section\nBody text", 80);

    assert_eq!(lines[0].spans[0].content.as_ref(), "Section");
    assert_eq!(lines[1].spans[0].content.as_ref(), "Body text");
}

#[test]
fn paragraph_before_explicit_heading_has_one_section_gap() {
    let lines = render_markdown("Prior paragraph.\n### Summary table\nMore detail.", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        ["Prior paragraph.", "", "Summary table", "More detail."]
    );
}

#[test]
fn list_before_explicit_heading_has_one_section_gap() {
    let lines = render_markdown("- Prior item\n## Next Heading\nMore detail.", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        ["• Prior item", "", "Next Heading", "More detail."]
    );
}

#[test]
fn table_before_explicit_heading_has_one_section_gap() {
    let lines = render_markdown(
        "| Component | Technology |\n| --- | --- |\n| Language | Rust |\n## Next Heading",
        80,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let heading_index = rendered
        .iter()
        .position(|line| line == "Next Heading")
        .expect("heading should render");

    assert_eq!(rendered[heading_index.saturating_sub(1)], "");
    assert!(rendered[heading_index.saturating_sub(2)].starts_with('╰'));
}

#[test]
fn plain_title_lines_no_longer_trigger_section_spacing() {
    let lines = render_markdown(
        "Provide mechanisms for memory and lifecycle hooks.\nSummary of Capabilities\nMore detail.",
        80,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        [
            "Provide mechanisms for memory and lifecycle hooks.",
            "Summary of Capabilities",
            "More detail."
        ]
    );
}

#[test]
fn sentence_case_plain_title_no_longer_triggers_section_spacing() {
    let lines = render_markdown(
        "The process is complete.\nSummary table\n| Gate | Purpose |",
        80,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        [
            "The process is complete.",
            "Summary table",
            "| Gate | Purpose |"
        ]
    );
}

#[test]
fn numbered_plain_title_no_longer_triggers_section_spacing() {
    let lines = render_markdown(
        "The first section is complete.\n2. State Management\nThe system stores state.",
        80,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        [
            "The first section is complete.",
            "2. State Management",
            "The system stores state."
        ]
    );
}

#[test]
fn adjacent_paragraph_lines_do_not_get_extra_spacing() {
    let lines = render_markdown("This is a sentence\nthat continues naturally.", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        ["This is a sentence", "that continues naturally."]
    );
}

#[test]
fn ordered_list_markers_are_preserved() {
    let lines = render_markdown("1. Edit\n2. ApplyPatch", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["1. Edit", "2. ApplyPatch"]);
}

#[test]
fn ordered_list_items_remain_tight() {
    let lines = render_markdown("1. Edit Tool\n2. ApplyPatch Tool", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert!(
        !rendered
            .windows(2)
            .any(|pair| pair == ["", "2. ApplyPatch Tool"])
    );
    assert_eq!(rendered, ["1. Edit Tool", "2. ApplyPatch Tool"]);
}

#[test]
fn tight_numbered_sections_do_not_get_extra_spacing() {
    let lines = render_markdown("1. State Setup\n2. State Management", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["1. State Setup", "2. State Management"]);
}

#[test]
fn renders_gfm_table_with_rounded_borders() {
    let lines = render_markdown(
        "| Component | Technology |\n| --- | --- |\n| Language | Rust |",
        80,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert!(rendered[0].starts_with('╭'));
    assert!(rendered[0].contains('┬'));
    assert!(rendered[0].ends_with('╮'));
    assert!(rendered[1].contains("Component"));
    assert!(rendered[2].starts_with('├'));
    assert!(rendered[2].contains('┼'));
    assert!(rendered.last().unwrap().starts_with('╰'));
    assert!(rendered.last().unwrap().contains('┴'));
}

#[test]
fn table_alignment_is_honored() {
    let lines = render_markdown(
        "| Left | Center | Right |\n| :--- | :----: | ----: |\n| a | b | c |",
        80,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[3], "│ a    │   b    │     c │");
}

#[test]
fn narrow_table_wraps_cell_content_inside_border() {
    let lines = render_markdown("| Value |\n| --- |\n| alpha/beta.gamma-delta epsilon |", 18);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert!(rendered.len() > 5);
    assert!(lines.iter().all(|line| line.width() <= 18));
    assert!(rendered.iter().any(|line| line.contains("alpha")));
    assert!(rendered.iter().any(|line| line.contains("epsilon")));
}

#[test]
fn table_uses_header_and_border_styles() {
    let lines = render_markdown("| Col |\n| --- |\n| Cell |", 80);
    let header = lines[1]
        .spans
        .iter()
        .find(|span| span.content.contains("Col"))
        .expect("header cell should render");

    assert_eq!(lines[0].spans[0].style.fg, Some(theme::BRIGHT_BLACK));
    assert_eq!(header.style.fg, Some(theme::FOREGROUND));
    assert!(header.style.add_modifier.contains(Modifier::BOLD));
}

#[test]
fn inline_code_inside_table_keeps_inline_code_color() {
    let lines = render_markdown("| Command |\n| --- |\n| `cargo test` |", 80);
    let code = lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .find(|span| span.content.contains("cargo test"))
        .expect("inline code span should render inside table");

    assert_eq!(code.style.fg, Some(theme::ORANGE));
}

#[test]
fn renders_fenced_code_block_without_wrapping_code() {
    let lines = render_markdown("```rust\nfn main() {}\n```", 8);
    let rendered: String = lines
        .iter()
        .flat_map(|line| line.spans.iter())
        .map(|span| span.content.as_ref())
        .collect();
    assert!(rendered.contains("rust"));
    assert!(rendered.contains("fn main"));
}

#[test]
fn renders_code_block_body_without_gutter_prefix() {
    let lines = render_markdown("```rust\nfn main() {}\n```", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "┌─ rust");
    assert!(rendered.iter().any(|line| line.starts_with("  fn main")));
    assert!(!rendered.iter().any(|line| line.starts_with("  │ ")));
}

#[test]
fn renders_mermaid_fences_as_diagrams() {
    let lines = render_markdown("```mermaid\ngraph LR; A[Build] --> B[Test]\n```", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let text = rendered.join("\n");

    assert_eq!(rendered[0], "┌─ Mermaid");
    assert!(text.contains("Build"));
    assert!(text.contains("Test"));
    assert!(!text.contains("graph LR"));
}

#[test]
fn mermaid_fences_use_compact_flowchart_spacing() {
    let source = "graph TD\nA[Start] --> B[Middle]\nB --> C[End]";
    let lines = render_markdown(
        "```mermaid\ngraph TD\nA[Start] --> B[Middle]\nB --> C[End]\n```",
        120,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert!(rendered.len() > 2);

    let body = rendered[1..rendered.len() - 1].join("\n");
    let compact = mermaid_text::render_with_options(
        source,
        &mermaid_text::RenderOptions {
            max_width: Some(120),
            gaps_override: Some(COMPACT_FLOWCHART_GAPS),
            ..mermaid_text::RenderOptions::default()
        },
    )
    .expect("compact mermaid should render");
    let default =
        mermaid_text::render_with_width(source, Some(120)).expect("default mermaid should render");

    assert_eq!(body, compact.trim_end_matches('\n'));
    assert_ne!(body, default.trim_end_matches('\n'));
}

#[test]
fn wide_mermaid_fences_use_tight_native_fallback_when_narrower() {
    let source = r#"flowchart LR
    User([End User]) --> CDN[CDN / Edge Cache]
    CDN --> LB[Load Balancer]

    subgraph Core["Core Services"]
        LB --> Auth[Auth Service]
        LB --> API[API Gateway]
        Auth --> API
    end

    API --> Orders[Orders Service]
    API --> Catalog[Catalog Service]
    API --> Cart[Cart Service]

    Orders --> DB1[(Orders DB)]
    Catalog --> DB2[(Catalog DB)]
    Catalog --> Cache[(Redis Cache)]
    Cart --> Cache

    Orders -->|publish| MQ{{Event Bus}}
    MQ --> Notify[Notification Service]
    MQ --> Analytics[Analytics Service]
    MQ --> Search[Search Indexer]

    Notify --> Email[Email Provider]
    Notify --> Push[Push Provider]

    Search --> SearchDB[(Search Index)]

    Analytics --> Warehouse[(Data Warehouse)]

    User -.->|track events| Analytics
    User -->|view results| Search"#;
    let lines = render_markdown(&format!("```mermaid\n{source}\n```"), 240);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let body = rendered[1..rendered.len() - 1].join("\n");
    let default = mermaid_text::render_with_options(
        source,
        &mermaid_text::RenderOptions {
            max_width: Some(MAX_MERMAID_RENDER_WIDTH),
            ..mermaid_text::RenderOptions::default()
        },
    )
    .expect("default mermaid should render");
    let tight_native = mermaid_text::render_with_options(
        source,
        &mermaid_text::RenderOptions {
            max_width: Some(TIGHT_MERMAID_RENDER_WIDTH),
            backend: mermaid_text::layout::LayoutBackend::Native,
            ..mermaid_text::RenderOptions::default()
        },
    )
    .expect("native mermaid should render");

    assert_eq!(body, tight_native.trim_end_matches('\n'));
    assert!(max_rendered_line_width(&body) < max_rendered_line_width(&default));
}

#[test]
fn mermaid_render_width_is_capped_for_large_terminals() {
    assert_eq!(render_width_for_terminal(80), 80);
    assert_eq!(render_width_for_terminal(240), MAX_MERMAID_RENDER_WIDTH);
}

#[test]
fn tight_mermaid_render_width_does_not_exceed_terminal_width() {
    assert_eq!(tight_render_width(240), TIGHT_MERMAID_RENDER_WIDTH);
    assert_eq!(tight_render_width(40), 40);
}

#[test]
fn falls_back_to_source_for_invalid_mermaid() {
    let lines = render_markdown("```mermaid\nnotADiagramType\n  foo\n```", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let text = rendered.join("\n");

    assert_eq!(rendered[0], "┌─ Mermaid");
    assert!(text.contains("Mermaid diagram unavailable"));
    assert!(text.contains("notADiagramType"));
}

#[test]
fn renders_markdown_links_with_visible_target() {
    let lines = render_markdown("Read [the docs](https://example.com/docs).", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["Read the docs (https://example.com/docs)."]);
    let link = lines[0]
        .spans
        .iter()
        .find(|span| span.content.contains("the docs"))
        .expect("link label should render");
    assert_eq!(link.style.fg, Some(theme::CYAN));
    assert!(link.style.add_modifier.contains(Modifier::UNDERLINED));
}

#[test]
fn wraps_wide_text_without_byte_boundary_panics() {
    let lines = render_markdown("ééééé", 3);
    assert!(lines.len() > 1);
}

#[test]
fn reuses_cached_markdown_lines() {
    let text = "```typescript\nconst value: number = 1;\n```";
    let key = MarkdownCacheKey::new(text, 80).expect("small markdown should be cached");

    let _ = render_markdown(text, 80);

    assert!(cached_markdown(&key).is_some());
}

#[test]
fn styles_inline_code_with_dracula_tokens() {
    let lines = render_markdown("Use `cargo test`.", 80);
    let code = lines[0]
        .spans
        .iter()
        .find(|span| span.content.contains("cargo test"))
        .expect("inline code span should render");

    assert_eq!(code.style.fg, Some(theme::ORANGE));
    assert_eq!(code.style.bg, None);
}

#[test]
fn styles_list_markers_and_blockquotes() {
    let list = render_markdown("- item", 80);
    let marker = list[0]
        .spans
        .iter()
        .find(|span| span.content.as_ref() == "• ")
        .expect("list marker should render");
    assert_eq!(marker.style.fg, Some(theme::CYAN));

    let quote = render_markdown("> note", 80);
    assert_eq!(quote[0].spans[0].content.as_ref(), "│ ");
    assert_eq!(quote[0].spans[0].style.fg, Some(theme::COMMENT));
}

#[test]
fn styles_code_block_borders_with_dracula_comment() {
    let lines = render_markdown("```rust\nfn main() {}\n```", 80);

    assert_eq!(lines[0].spans[0].style.fg, Some(theme::COMMENT));
    assert_eq!(
        lines.last().unwrap().spans[0].style.fg,
        Some(theme::COMMENT)
    );
}
