use ratatui::buffer::CellWidth;
use ratatui::style::Modifier;
use ratatui::text::Line;

use crate::ui::theme;

use super::{
    MarkdownCacheKey, StreamingMarkdownCache, cached_markdown,
    mermaid::{
        COMPACT_FLOWCHART_GAPS, MAX_MERMAID_RENDER_HEIGHT, MAX_MERMAID_RENDER_WIDTH,
        NATIVE_FALLBACK_MAX_OVERFLOW_PERCENT, TIGHT_MERMAID_RENDER_WIDTH, left_to_right_source,
        render_width_for_terminal, should_try_native_fallback, tight_render_width,
    },
    render_markdown,
};

fn line_text(line: &Line<'_>) -> String {
    line.spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

#[test]
fn renders_heading_as_styled_line() {
    let lines = render_markdown("# Hello", 80);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].spans[0].content.as_ref(), "Hello");
    assert_eq!(lines[0].spans[0].style.fg, theme::heading_style(1).fg);
    assert!(
        lines[0].spans[0]
            .style
            .add_modifier
            .contains(Modifier::BOLD)
    );
}

#[test]
fn renders_blank_line_after_heading_before_body() {
    let lines = render_markdown("## Section\nBody text", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["Section", "", "Body text"]);
}

#[test]
fn paragraph_and_body_around_explicit_heading_get_readable_gaps() {
    let lines = render_markdown("Prior paragraph.\n### Summary table\nMore detail.", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        ["Prior paragraph.", "", "Summary table", "", "More detail."]
    );
}

#[test]
fn list_and_body_around_explicit_heading_get_readable_gaps() {
    let lines = render_markdown("- Prior item\n## Next Heading\nMore detail.", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        ["• Prior item", "", "Next Heading", "", "More detail."]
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
    assert_eq!(rendered.get(heading_index.saturating_add(1)), None);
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
fn html_like_placeholders_render_as_text() {
    let lines = render_markdown(
        "Usage: /memory search <query> | memory_read {\"action\":\"status\"}",
        80,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        ["Usage: /memory search <query> | memory_read {\"action\":\"status\"}"]
    );
}

#[test]
fn ordered_list_markers_are_preserved() {
    let lines = render_markdown("1. EditFile\n2. ReplaceSymbol", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["1. EditFile", "2. ReplaceSymbol"]);
}

#[test]
fn ordered_list_items_remain_tight() {
    let lines = render_markdown("1. Edit File\n2. Replace Symbol", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert!(
        !rendered
            .windows(2)
            .any(|pair| pair == ["", "2. Replace Symbol"])
    );
    assert_eq!(rendered, ["1. Edit File", "2. Replace Symbol"]);
}

#[test]
fn unordered_list_items_remain_tight() {
    let lines = render_markdown("- Edit File\n- Replace Symbol", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["• Edit File", "• Replace Symbol"]);
}

#[test]
fn tight_numbered_sections_do_not_get_extra_spacing() {
    let lines = render_markdown("1. State Setup\n2. State Management", 80);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["1. State Setup", "2. State Management"]);
}

#[test]
fn wrapped_unordered_list_continuation_aligns_under_item_text() {
    let lines = render_markdown("- alpha beta gamma delta epsilon", 16);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["• alpha beta", "  gamma delta", "  epsilon"]);
}

#[test]
fn wrapped_ordered_list_item_is_separated_from_next_sibling() {
    let lines = render_markdown(
        "1. This item wraps onto another visible rendered line\n2. Next item",
        24,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        [
            "1. This item wraps",
            "   onto another visible",
            "   rendered line",
            "",
            "2. Next item"
        ]
    );
}

#[test]
fn nested_wrapped_list_does_not_add_outer_sibling_gap() {
    let lines = render_markdown(
        "- Parent\n  - Nested item wraps across a few words\n- Next",
        22,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        [
            "• Parent",
            "  • Nested item wraps",
            "    across a few words",
            "• Next"
        ]
    );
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

    assert_eq!(lines[0].spans[0].style.fg, theme::table_border_style().fg);
    assert_eq!(header.style.fg, theme::table_header_style().fg);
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

    assert_eq!(code.style.fg, theme::inline_code_style().fg);
}

#[test]
fn wraps_long_fenced_code_block_lines_to_available_width() {
    let lines = render_markdown(
        "```bash\n/usr/bin/mimir --version --very-long-argument-that-wraps\n```",
        24,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered[0], "┌─ bash");
    assert_eq!(rendered.last().map(String::as_str), Some("└─"));
    assert!(rendered.iter().all(|line| line.as_str().cell_width() <= 24));
    assert!(
        rendered
            .iter()
            .filter(|line| line.starts_with("  "))
            .count()
            > 1
    );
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
fn wide_mermaid_fences_fall_back_to_source_when_render_overflows() {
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
    let lines = render_markdown(&format!("```mermaid\n{source}\n```"), 85);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let text = rendered.join("\n");

    assert_eq!(rendered[0], "┌─ Mermaid");
    assert!(text.contains("Mermaid diagram unavailable"));
    assert!(text.contains("rendered diagram exceeds available width (85 columns)"));
    assert!(text.contains("flowchart LR"));
    assert!(!text.contains("╭─\"Core Services\""));
}

#[test]
fn native_mermaid_fallback_is_only_used_for_near_misses() {
    let near_miss = "x".repeat(MAX_MERMAID_RENDER_WIDTH + 1);
    let max_native_width = MAX_MERMAID_RENDER_WIDTH * NATIVE_FALLBACK_MAX_OVERFLOW_PERCENT / 100;
    let too_wide = "x".repeat(max_native_width.saturating_add(1));

    assert!(should_try_native_fallback(
        &near_miss,
        MAX_MERMAID_RENDER_WIDTH
    ));
    assert!(!should_try_native_fallback(
        &too_wide,
        MAX_MERMAID_RENDER_WIDTH
    ));
}

#[test]
fn wide_mermaid_fallback_skips_native_for_far_too_wide_diagram() {
    let source = r#"flowchart LR
    subgraph Parent["Parent Agent"]
        P1[User Prompt]
        P2[Mimir Model]
        P3[Tool: agent]
    end

    subgraph Factories["Factories"]
        F1["Mimir child builder<br/>(resolved Connection)"]
        F2["Tool policy<br/>(filtered Mimir tools)"]
    end

    subgraph ChildA["Child Agent A"]
        CA1[Fresh Provider]
        CA2[Filtered Tools]
        CA3["Own Agentic Loop<br/>(max_turns, depth-capped)"]
    end

    subgraph ChildB["Child Agent B"]
        CB1[Fresh Provider]
        CB2[Filtered Tools]
        CB3["Own Agentic Loop<br/>(max_turns, depth-capped)"]
    end

    subgraph Inherited["Inherited Runtime"]
        IR1[PermissionPolicy]
        IR2[Session boundary]
        IR3[SubagentRuns]
    end

    P1 --> P2
    P2 --> P3
    P3 --> F1
    P3 --> F2
    F1 --> CA1
    F1 --> CB1
    F2 --> CA2
    F2 --> CB2
    CA1 --> CA3
    CB1 --> CB3
    CA3 -->|summary| P2
    CB3 -->|summary| P2
    P2 -->|continue| P1

    IR1 -.->|inherited| CA3
    IR1 -.->|inherited| CB3
    IR2 -.->|inherited| CA3
    IR2 -.->|inherited| CB3"#;
    let lines = render_markdown(&format!("```mermaid\n{source}\n```"), 85);
    let text = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");

    assert!(text.contains("Mermaid diagram unavailable"));
    assert!(text.contains("rendered diagram exceeds available width (85 columns)"));
    assert!(text.contains("Mimir child builder"));
    assert!(!text.contains("╭─\"Parent Agent\""));
}

#[test]
fn tall_vertical_mermaid_sources_can_be_rewritten_left_to_right() {
    assert_eq!(
        left_to_right_source("flowchart TD\nA --> B").as_deref(),
        Some("flowchart LR\nA --> B")
    );
    assert_eq!(
        left_to_right_source("  graph TB; A --> B").as_deref(),
        Some("  graph LR; A --> B")
    );
    assert!(left_to_right_source("flowchart LR\nA --> B").is_none());
    assert!(left_to_right_source("sequenceDiagram\nA->>B: hi").is_none());
}

#[test]
fn mermaid_falls_back_to_source_when_rendered_height_exceeds_limit() {
    let source = (0..=MAX_MERMAID_RENDER_HEIGHT)
        .map(|index| format!("    A->>B: Step {index}"))
        .collect::<Vec<_>>()
        .join("\n");
    let lines = render_markdown(&format!("```mermaid\nsequenceDiagram\n{source}\n```"), 120);
    let text = lines.iter().map(line_text).collect::<Vec<_>>().join("\n");

    assert!(text.contains("Mermaid diagram unavailable"));
    assert!(text.contains("rendered diagram exceeds available height"));
    assert!(text.contains("sequenceDiagram"));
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
    assert_eq!(link.style.fg, theme::link_style().fg);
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
fn streaming_markdown_reuses_stable_lines_while_suffix_changes() {
    let mut cache = StreamingMarkdownCache::default();

    let first = cache.render_segments("First paragraph.\n\nSecond", 80);
    let stable = first.stable_lines.clone();
    let first_stable = first.stable_lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(first_stable, ["First paragraph."]);
    assert_eq!(
        first
            .unstable_lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>(),
        ["Second"]
    );

    let second = cache.render_segments("First paragraph.\n\nSecond grows", 80);

    assert!(std::sync::Arc::ptr_eq(&stable, &second.stable_lines));
    assert_eq!(
        second
            .unstable_lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>(),
        ["Second grows"]
    );
}

#[test]
fn styles_inline_code_with_theme_roles() {
    let lines = render_markdown("Use `cargo test`.", 80);
    let code = lines[0]
        .spans
        .iter()
        .find(|span| span.content.contains("cargo test"))
        .expect("inline code span should render");

    assert_eq!(code.style.fg, theme::inline_code_style().fg);
    assert_eq!(code.style.bg, theme::inline_code_style().bg);
}

#[test]
fn styles_list_markers_and_blockquotes() {
    let list = render_markdown("- item", 80);
    let marker = list[0]
        .spans
        .iter()
        .find(|span| span.content.as_ref() == "• ")
        .expect("list marker should render");
    assert_eq!(marker.style.fg, theme::list_marker_style().fg);

    let quote = render_markdown("> note", 80);
    assert_eq!(quote[0].spans[0].content.as_ref(), "│ ");
    assert_eq!(quote[0].spans[0].style.fg, theme::blockquote_style().fg);
}

#[test]
fn styles_code_block_borders_with_theme_role() {
    let lines = render_markdown("```rust\nfn main() {}\n```", 80);

    assert_eq!(
        lines[0].spans[0].style.fg,
        theme::code_block_border_style().fg
    );
    assert_eq!(
        lines.last().unwrap().spans[0].style.fg,
        theme::code_block_border_style().fg
    );
}
