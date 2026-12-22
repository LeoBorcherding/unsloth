use crate::ui::hyperlink::LinkedLine;

use super::{StreamingMarkdownCache, StreamingMarkdownSegments, render_markdown};

fn line_text(line: &LinkedLine) -> String {
    line.line
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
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

fn streaming_segment_lines(segments: &StreamingMarkdownSegments) -> Vec<LinkedLine> {
    segments
        .stable_lines
        .iter()
        .cloned()
        .chain(segments.unstable_lines.iter().cloned())
        .collect()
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
