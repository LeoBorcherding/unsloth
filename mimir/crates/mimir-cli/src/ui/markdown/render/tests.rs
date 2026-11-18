use crate::ui::hyperlink::LinkedLine;
use ratatui::buffer::CellWidth;
use ratatui::style::Modifier;

use crate::ui::theme;

use super::{
    StreamingMarkdownCache, StreamingMarkdownSegments,
    mermaid::{
        COMPACT_FLOWCHART_GAPS, MAX_MERMAID_RENDER_HEIGHT, MAX_MERMAID_RENDER_WIDTH,
        TIGHT_MERMAID_RENDER_WIDTH, left_to_right_source, render_width_for_terminal,
        tight_render_width,
    },
    render_markdown,
};

fn line_text(line: &LinkedLine) -> String {
    line.line
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

#[test]
fn renders_heading_as_styled_line() {
    let lines = render_markdown("# Hello", 80);
    assert_eq!(lines.len(), 1);
    assert_eq!(lines[0].line.spans[0].content.as_ref(), "Hello");
    assert_eq!(lines[0].line.spans[0].style.fg, theme::heading_style(1).fg);
    assert!(
        lines[0].line.spans[0]
            .style
            .add_modifier
            .contains(Modifier::BOLD)
    );
}

#[test]
fn explicit_headings_get_readable_section_gaps() {
    for (markdown, expected) in [
        ("## Section\nBody text", vec!["Section", "", "Body text"]),
        (
            "Prior paragraph.\n### Summary table\nMore detail.",
            vec!["Prior paragraph.", "", "Summary table", "", "More detail."],
        ),
        (
            "- Prior item\n## Next Heading\nMore detail.",
            vec!["• Prior item", "", "Next Heading", "", "More detail."],
        ),
    ] {
        let rendered = render_markdown(markdown, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();
        assert_eq!(rendered, expected, "markdown: {markdown}");
    }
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
fn plain_lines_do_not_trigger_section_spacing() {
    for (markdown, expected) in [
        (
            "Provide mechanisms for memory and lifecycle hooks.\nSummary of Capabilities\nMore detail.",
            vec![
                "Provide mechanisms for memory and lifecycle hooks.",
                "Summary of Capabilities",
                "More detail.",
            ],
        ),
        (
            "The process is complete.\nSummary table\n| Gate | Purpose |",
            vec![
                "The process is complete.",
                "Summary table",
                "| Gate | Purpose |",
            ],
        ),
        (
            "The first section is complete.\n2. State Management\nThe system stores state.",
            vec![
                "The first section is complete.",
                "2. State Management",
                "The system stores state.",
            ],
        ),
        (
            "This is a sentence\nthat continues naturally.",
            vec!["This is a sentence", "that continues naturally."],
        ),
    ] {
        let rendered = render_markdown(markdown, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();
        assert_eq!(rendered, expected, "markdown: {markdown}");
    }
}

#[test]
fn html_like_placeholders_render_as_text() {
    let lines = render_markdown(
        "Usage: /mcp reconnect <server> | mcp {\"action\":\"status\"}",
        80,
    );
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered,
        ["Usage: /mcp reconnect <server> | mcp {\"action\":\"status\"}"]
    );
}

#[test]
fn list_markers_and_tight_spacing_are_preserved() {
    for (markdown, expected) in [
        (
            "1. EditFile\n2. ReplaceSymbol",
            vec!["1. EditFile", "2. ReplaceSymbol"],
        ),
        (
            "1. Edit File\n2. Replace Symbol",
            vec!["1. Edit File", "2. Replace Symbol"],
        ),
        (
            "- Edit File\n- Replace Symbol",
            vec!["• Edit File", "• Replace Symbol"],
        ),
        (
            "1. State Setup\n2. State Management",
            vec!["1. State Setup", "2. State Management"],
        ),
    ] {
        let rendered = render_markdown(markdown, 80)
            .iter()
            .map(line_text)
            .collect::<Vec<_>>();
        assert_eq!(rendered, expected, "markdown: {markdown}");
    }
}

#[test]
fn wrapped_unordered_list_continuation_aligns_under_item_text() {
    let lines = render_markdown("- alpha beta gamma delta epsilon", 16);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["• alpha beta", "  gamma delta", "  epsilon"]);
}

#[test]
fn soft_broken_list_and_quote_lines_keep_their_indent() {
    let lines = render_markdown("- alpha\n  beta\n  - nested\n    more\n\n> one\n> two", 40);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(
        rendered[..4],
        ["• alpha", "  beta", "  • nested", "    more"],
        "{rendered:#?}"
    );
    assert!(
        rendered.ends_with(&["│ one".to_string(), "│ two".to_string()]),
        "{rendered:#?}"
    );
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
fn wrapped_table_rows_are_ruled_apart_and_single_line_rows_are_not() {
    let wrapped = render_markdown(
        "| Rank | Finding |\n| --- | --- |\n| 1 | first finding that wraps onto more lines |\n| 2 | second |",
        30,
    );
    let wrapped = wrapped.iter().map(line_text).collect::<Vec<_>>();
    let rules = wrapped.iter().filter(|line| line.starts_with('├')).count();
    assert_eq!(
        rules, 2,
        "header rule plus one rule between the two rows: {wrapped:#?}"
    );
    let second = wrapped
        .iter()
        .position(|line| line.contains(" 2 "))
        .unwrap();
    assert!(wrapped[second - 1].starts_with('├'));

    let compact = render_markdown("| A | B |\n| --- | --- |\n| 1 | x |\n| 2 | y |", 30);
    let compact = compact.iter().map(line_text).collect::<Vec<_>>();
    assert_eq!(
        compact.iter().filter(|line| line.starts_with('├')).count(),
        1
    );
    assert_eq!(compact.len(), 6);
}

#[test]
fn narrow_table_wraps_cell_content_inside_border() {
    let lines = render_markdown("| Value |\n| --- |\n| alpha/beta.gamma-delta epsilon |", 18);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert!(rendered.len() > 5);
    assert!(lines.iter().all(|line| line.line.width() <= 18));
    assert!(rendered.iter().any(|line| line.contains("alpha")));
    assert!(rendered.iter().any(|line| line.contains("epsilon")));
}

#[test]
fn table_uses_header_and_border_styles() {
    let lines = render_markdown("| Col |\n| --- |\n| Cell |", 80);
    let header = lines[1]
        .line
        .spans
        .iter()
        .find(|span| span.content.contains("Col"))
        .expect("header cell should render");

    assert_eq!(
        lines[0].line.spans[0].style.fg,
        theme::table_border_style().fg
    );
    assert_eq!(header.style.fg, theme::table_header_style().fg);
    assert!(header.style.add_modifier.contains(Modifier::BOLD));
}

#[test]
fn inline_code_inside_table_keeps_inline_code_color() {
    let lines = render_markdown("| Command |\n| --- |\n| `cargo test` |", 80);
    let code = lines
        .iter()
        .flat_map(|line| line.line.spans.iter())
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
fn near_miss_mermaid_uses_native_fallback_before_exposing_source() {
    use std::fmt::Write as _;
    let mut source = String::from("flowchart LR\n");
    for index in 0..4 {
        writeln!(source, "N{index}[{}]", "long label ".repeat(4))
            .expect("writing a Mermaid fixture to String should succeed");
        if index > 0 {
            writeln!(source, "N{} --> N{index}", index - 1)
                .expect("writing a Mermaid fixture to String should succeed");
        }
    }
    let default = mermaid_text::render_with_options(
        &source,
        &mermaid_text::RenderOptions {
            max_width: Some(TIGHT_MERMAID_RENDER_WIDTH),
            ..mermaid_text::RenderOptions::default()
        },
    )
    .expect("default-layout fixture should render");
    let native = mermaid_text::render_with_options(
        &source,
        &mermaid_text::RenderOptions {
            max_width: Some(TIGHT_MERMAID_RENDER_WIDTH),
            backend: mermaid_text::layout::LayoutBackend::Native,
            ..mermaid_text::RenderOptions::default()
        },
    )
    .expect("native-layout fixture should render");
    let rendered_width = |rendered: &str| {
        rendered
            .lines()
            .map(CellWidth::cell_width)
            .max()
            .unwrap_or(0)
    };
    assert!(
        usize::from(rendered_width(&default)) > TIGHT_MERMAID_RENDER_WIDTH,
        "fixture must overflow before the native fallback"
    );
    assert!(
        usize::from(rendered_width(&native)) <= TIGHT_MERMAID_RENDER_WIDTH,
        "fixture must fit when the native fallback is used"
    );

    let lines = render_markdown(&format!("```mermaid\n{source}```"), 85);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();
    let text = rendered.join("\n");

    assert_eq!(rendered.first().map(String::as_str), Some("┌─ Mermaid"));
    assert!(lines.iter().all(|line| line.line.width() <= 85));
    assert!(text.contains("long label"));
    assert!(!text.contains("Mermaid diagram unavailable"));
    assert!(!text.contains("flowchart LR"));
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
        CA3["Own Agentic Loop<br/>(absolute timeout)"]
    end

    subgraph ChildB["Child Agent B"]
        CB1[Fresh Provider]
        CB2[Filtered Tools]
        CB3["Own Agentic Loop<br/>(absolute timeout)"]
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
    let lines =
        super::render_markdown_with_links("Read [the docs](https://example.com/docs).", 80, false);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["Read the docs (https://example.com/docs)."]);
    let link = lines[0]
        .line
        .spans
        .iter()
        .find(|span| span.content.contains("the docs"))
        .expect("link label should render");
    assert_eq!(link.style.fg, theme::link_style().fg);
    assert!(link.style.add_modifier.contains(Modifier::UNDERLINED));
}

#[test]
fn wide_text_wraps_at_cell_boundaries_without_losing_unicode() {
    let lines = render_markdown("ééééé", 3);
    let rendered = lines.iter().map(line_text).collect::<Vec<_>>();

    assert_eq!(rendered, ["ééé", "éé"]);
    assert_eq!(rendered.concat(), "ééééé");
    assert!(lines.iter().all(|line| line.line.width() <= 3));
}
#[test]
fn streaming_markdown_preserves_stable_prefix_and_updates_visible_suffix() {
    let mut cache = StreamingMarkdownCache::default();

    let first = cache.render_segments("First paragraph.\n\nSecond", 80);

    assert!(first.stable_changed);
    assert_eq!(
        first.stable_lines.iter().map(line_text).collect::<Vec<_>>(),
        ["First paragraph."]
    );
    assert_eq!(
        first
            .unstable_lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>(),
        ["", "Second"]
    );

    let second = cache.render_segments("First paragraph.\n\nSecond grows", 80);

    assert!(!second.stable_changed);
    let visible = second
        .stable_lines
        .iter()
        .chain(second.unstable_lines.iter())
        .map(line_text)
        .collect::<Vec<_>>();
    let complete = render_markdown("First paragraph.\n\nSecond grows", 80)
        .iter()
        .map(line_text)
        .collect::<Vec<_>>();

    assert_eq!(
        second
            .stable_lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>(),
        ["First paragraph."]
    );
    assert_eq!(
        second
            .unstable_lines
            .iter()
            .map(line_text)
            .collect::<Vec<_>>(),
        ["", "Second grows"]
    );
    assert_eq!(visible, complete);
}

fn streaming_segment_lines(segments: &StreamingMarkdownSegments) -> Vec<LinkedLine> {
    segments
        .stable_lines
        .iter()
        .cloned()
        .chain(segments.unstable_lines.iter().cloned())
        .collect()
}

fn assert_incremental_markdown_matches_canonical(chunks: &[&str], width: u16) {
    let mut cache = StreamingMarkdownCache::default();
    let mut streamed = String::new();
    for chunk in chunks {
        streamed.push_str(chunk);
        let segments = cache.render_segments(&streamed, width);
        assert_eq!(
            streaming_segment_lines(&segments),
            render_markdown(&streamed, width),
            "streamed render diverged after chunk {chunk:?}"
        );
    }
}

#[test]
fn streaming_markdown_preserves_heading_list_and_fence_boundaries() {
    assert_incremental_markdown_matches_canonical(
        &["# Heading\n\n- one", "\n- two\n\nAfter", "\n\nFinal"],
        32,
    );
    assert_incremental_markdown_matches_canonical(
        &[
            "# Heading\n\n```rust\nlet x = 1;",
            "\n```\n\nAfter",
            "\n\nFinal",
        ],
        24,
    );
}

#[test]
fn streaming_markdown_rebuilds_frozen_prefix_for_a_later_reference_definition() {
    let chunks = [
        "Intro paragraph.\n\nRead",
        " [docs][ref].",
        "\n\n[ref]: https://example.com/docs",
    ];
    let mut cache = StreamingMarkdownCache::default();
    let mut streamed = String::new();

    for (index, chunk) in chunks.iter().enumerate() {
        streamed.push_str(chunk);
        let segments = cache.render_segments(&streamed, 80);

        assert_eq!(segments.stable_changed, index < 2);
        assert_eq!(
            streaming_segment_lines(&segments),
            render_markdown(&streamed, 80),
            "streamed render diverged after chunk {chunk:?}"
        );
        if index == 0 {
            assert!(!segments.stable_lines.is_empty());
        } else {
            assert!(segments.stable_lines.is_empty());
        }
    }
}

#[test]
fn streaming_markdown_keeps_an_earlier_reference_definition_visible_to_the_suffix() {
    let chunks = [
        "[ref]: https://example.com/docs\n\nIntro paragraph.\n\nPending",
        "\n\nRead [docs][ref].",
    ];
    let mut cache = StreamingMarkdownCache::default();
    let mut streamed = String::new();

    for chunk in chunks {
        streamed.push_str(chunk);
        let segments = cache.render_segments(&streamed, 80);

        assert_eq!(segments.stable_changed, streamed == chunks[0]);
        assert_eq!(
            streaming_segment_lines(&segments),
            render_markdown(&streamed, 80),
            "streamed render diverged after chunk {chunk:?}"
        );
        assert!(segments.stable_lines.is_empty());
    }
}

#[test]
fn streaming_markdown_keeps_direct_inline_links_partitionable() {
    let mut cache = StreamingMarkdownCache::default();
    let mut streamed =
        String::from("Intro paragraph.\n\nSee [the docs](https://example.com/docs).");

    let first = cache.render_segments(&streamed, 80);

    assert!(first.stable_changed);
    assert_eq!(
        streaming_segment_lines(&first),
        render_markdown(&streamed, 80)
    );
    assert!(!first.stable_lines.is_empty());

    streamed.push_str("\n\nTail paragraph.");
    let second = cache.render_segments(&streamed, 80);

    assert!(second.stable_changed);
    assert_eq!(
        streaming_segment_lines(&second),
        render_markdown(&streamed, 80)
    );
    assert!(second.stable_lines.len() > first.stable_lines.len());
}

#[test]
fn streaming_markdown_keeps_list_container_content_unstable() {
    assert_incremental_markdown_matches_canonical(
        &[
            "- Parent item with a long first paragraph",
            "\n\n  Continuation paragraph that belongs to the parent item.",
            "\n\n  - Nested item with enough text to wrap at narrow width.",
            "\n\nAfter the list.",
        ],
        18,
    );
}

#[test]
fn streaming_markdown_requires_a_matching_full_length_fence_closer() {
    for chunks in [
        [
            "````rust\nlet outer = true;",
            "\n\n```\nshorter backticks stay inside",
            "\n\n~~~\nmismatched tildes stay inside",
            "\n````\n\nAfter the fence.",
        ],
        [
            "~~~~text\ntilde fence",
            "\n\n~~~\nshorter tildes stay inside",
            "\n\n```\nmismatched backticks stay inside",
            "\n~~~~\n\nAfter the fence.",
        ],
    ] {
        let mut cache = StreamingMarkdownCache::default();
        let mut streamed = String::new();
        for (index, chunk) in chunks.iter().enumerate() {
            streamed.push_str(chunk);
            let segments = cache.render_segments(&streamed, 24);

            assert_eq!(
                segments.stable_changed,
                index == 0 || index == chunks.len() - 1
            );
            assert_eq!(
                streaming_segment_lines(&segments),
                render_markdown(&streamed, 24),
                "streamed fence render diverged after chunk {chunk:?}"
            );
            if index < chunks.len() - 1 {
                assert!(
                    segments.stable_lines.is_empty(),
                    "an unmatched fence must remain entirely unstable after {chunk:?}"
                );
            }
        }
    }
}

#[test]
fn streaming_markdown_resets_for_width_replacement_and_partition_boundaries() {
    let original = "First paragraph.\n\nSecond paragraph.";
    let mut cache = StreamingMarkdownCache::default();
    let _ = cache.render_segments(original, 80);

    let narrowed = cache.render_segments(original, 12);

    assert!(narrowed.stable_changed);
    assert_eq!(
        streaming_segment_lines(&narrowed),
        render_markdown(original, 12),
        "a width change must invalidate wrapped stable lines"
    );

    let replacement = "Replacement paragraph.\n\nDifferent suffix.";
    let replaced = cache.render_segments(replacement, 12);

    assert!(replaced.stable_changed);
    assert_eq!(
        streaming_segment_lines(&replaced),
        render_markdown(replacement, 12),
        "non-prefix content must not retain the previous stable segment"
    );

    let mut stable_only_cache = StreamingMarkdownCache::default();
    let _ = stable_only_cache.render_segments("Stable paragraph.\n\nSuffix", 80);
    let stable_only = stable_only_cache.render_segments("Stable paragraph.\n\n", 80);

    assert!(!stable_only.stable_changed);
    assert_eq!(
        streaming_segment_lines(&stable_only),
        render_markdown("Stable paragraph.\n\n", 80),
        "an empty suffix must not acquire a synthetic separator"
    );

    let unclosed_fence = "```rust\nlet first = 1;\n\nlet second = 2;";
    let mut fence_cache = StreamingMarkdownCache::default();
    let fenced = fence_cache.render_segments(unclosed_fence, 80);
    assert!(fenced.stable_lines.is_empty());
    assert_eq!(
        streaming_segment_lines(&fenced),
        render_markdown(unclosed_fence, 80),
        "blank lines inside an unclosed fence must remain in the unstable render"
    );

    let trailing_separator = "Trailing paragraph.\n\n";
    let mut trailing_cache = StreamingMarkdownCache::default();
    let trailing = trailing_cache.render_segments(trailing_separator, 80);
    assert!(trailing.stable_lines.is_empty());
    assert_eq!(
        streaming_segment_lines(&trailing),
        render_markdown(trailing_separator, 80),
        "a terminal separator is not a completed following block"
    );
}

#[test]
fn streaming_markdown_invalidates_styled_segments_after_theme_change() {
    let original_theme = theme::active_theme_name();
    theme::set_active_theme(theme::DEFAULT_THEME_NAME).expect("default theme should load");
    let text = "Use `cargo test`.\n\nThen inspect the result.";
    let mut cache = StreamingMarkdownCache::default();
    let _ = cache.render_segments(text, 80);

    theme::set_active_theme("github-light").expect("alternate theme should load");
    let themed = cache.render_segments(text, 80);

    assert!(themed.stable_changed);
    assert_eq!(
        streaming_segment_lines(&themed),
        render_markdown(text, 80),
        "cached stable spans must use the active theme"
    );

    theme::set_active_theme(&original_theme).expect("original theme should restore");
}

#[test]
fn styles_inline_code_with_theme_roles() {
    let lines = render_markdown("Use `cargo test`.", 80);
    let code = lines[0]
        .line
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
        .line
        .spans
        .iter()
        .find(|span| span.content.as_ref() == "• ")
        .expect("list marker should render");
    assert_eq!(marker.style.fg, theme::list_marker_style().fg);

    let quote = render_markdown("> note", 80);
    assert_eq!(quote[0].line.spans[0].content.as_ref(), "│ ");
    assert_eq!(
        quote[0].line.spans[0].style.fg,
        theme::blockquote_style().fg
    );
}

#[test]
fn styles_code_block_borders_with_theme_role() {
    let lines = render_markdown("```rust\nfn main() {}\n```", 80);

    assert_eq!(
        lines[0].line.spans[0].style.fg,
        theme::code_block_border_style().fg
    );
    assert_eq!(
        lines.last().unwrap().line.spans[0].style.fg,
        theme::code_block_border_style().fg
    );
}

#[test]
fn semantic_links_follow_labels_tables_and_fallback_without_linking_code() {
    let input = "[same](https://one.example) [**same**](https://two.example) [`模型 e\u{301}`](https://three.example) https://example.com/a_(balanced)/path `https://code.example`";
    for source in [
        input.to_string(),
        format!("# {input}"),
        format!("| Links |\n| --- |\n| {input} |"),
        format!("- {input}"),
    ] {
        for width in [24, 100] {
            let lines = super::render_markdown_with_links(&source, width, true);
            let text = lines
                .iter()
                .map(LinkedLine::text)
                .collect::<Vec<_>>()
                .join("\n");
            assert!(!text.contains("https://one.example"));
            let destinations = lines
                .iter()
                .flat_map(|line| {
                    line.annotations
                        .iter()
                        .map(|link| link.destination.as_str())
                })
                .collect::<Vec<_>>();
            for target in [
                "https://one.example",
                "https://two.example",
                "https://three.example",
                "https://example.com/a_(balanced)/path",
            ] {
                assert!(
                    destinations.contains(&target),
                    "missing {target} in {source}"
                );
            }
            assert!(!destinations.contains(&"https://code.example"));
            for line in lines {
                let text = line.text();
                for link in line.annotations {
                    assert!(text.get(link.range).is_some());
                }
            }
        }
    }
    let plain = super::render_markdown_with_links(
        "[docs](https://example.com) [](https://empty.example)",
        100,
        false,
    );
    assert_eq!(
        plain[0].text(),
        "docs (https://example.com) https://empty.example"
    );
    let enabled = super::render_markdown_with_links(
        "[](https://empty.example) [mail](mailto:help@example.com)",
        100,
        true,
    );
    assert_eq!(
        enabled[0].text(),
        "https://empty.example mail (mailto:help@example.com)"
    );
}
