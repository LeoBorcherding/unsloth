//! One content extraction policy for fetched HTML pages.

use scraper::{ElementRef, Html, Node, Selector};

use crate::ToolContext;

#[derive(Clone, Debug)]
pub(crate) struct Document {
    pub final_url: String,
    pub title: Option<String>,
    pub text: String,
    pub warnings: Vec<String>,
}

/// Why a page yielded no document.
pub(crate) enum Unextracted {
    /// Only a browser or a person gets past it: an access challenge or a
    /// script-rendered shell. A remote reader may still extract it.
    Unreadable(String),
    Failed(String),
}

const MAX_DOCUMENT_CHARS: usize = 500_000;

impl Document {
    pub(crate) fn bound(&mut self) {
        if self.text.chars().count() > MAX_DOCUMENT_CHARS {
            self.text = self.text.chars().take(MAX_DOCUMENT_CHARS).collect();
            self.warnings.push(format!(
                "Extracted document limited to {MAX_DOCUMENT_CHARS} characters"
            ));
        }
    }
}

fn selector(css: &str) -> Selector {
    Selector::parse(css).expect("static HTML selector")
}

fn validate_complexity(dom: &Html, ctx: &ToolContext) -> Result<(), String> {
    // Bound depth before selectors/serialization/conversion.
    let mut stack = vec![(dom.tree.root(), 0_usize)];
    let mut visited = 0_usize;
    while let Some((node, depth)) = stack.pop() {
        visited += 1;
        if depth > 128 || visited > 100_000 {
            return Err("HTML complexity exceeds the document extraction limit".into());
        }
        if visited.is_multiple_of(256) {
            super::check(ctx, "Document extraction")?;
        }
        stack.extend(node.children().map(|child| (child, depth + 1)));
    }
    super::check(ctx, "Document extraction")
}

/// Remove page chrome without applying prose-density heuristics to code/API docs.
pub(crate) fn html_document(
    html: &str,
    url: &str,
    ctx: &ToolContext,
) -> Result<Document, Unextracted> {
    super::check(ctx, "Document extraction").map_err(Unextracted::Failed)?;
    let mut dom = Html::parse_document(html);
    validate_complexity(&dom, ctx).map_err(Unextracted::Failed)?;
    let title = dom
        .select(&selector("title"))
        .next()
        .map(|element| element.text().collect::<String>().trim().to_string())
        .filter(|title| !title.is_empty());
    let had_scripts = dom.select(&selector("script")).next().is_some();
    let chrome = selector(
        "script, style, noscript, template, nav, [role=navigation], [role=banner], [role=contentinfo], body > header, body > footer, [hidden], [aria-hidden=true]",
    );
    let removed: Vec<_> = dom.select(&chrome).map(|element| element.id()).collect();
    for id in removed {
        if let Some(mut node) = dom.tree.get_mut(id) {
            node.detach();
        }
    }
    let base =
        reqwest::Url::parse(url).map_err(|_| Unextracted::Failed("Invalid source URL".into()))?;
    let links: Vec<_> = dom
        .select(&selector("a[href]"))
        .map(|element| element.id())
        .collect();
    for id in links {
        if let Some(mut node) = dom.tree.get_mut(id)
            && let Node::Element(element) = node.value()
        {
            for (name, value) in &mut element.attrs {
                if name.local.as_ref() == "href" {
                    *value = base
                        .join(value.as_ref())
                        .ok()
                        .filter(|url| matches!(url.scheme(), "http" | "https"))
                        .map(|url| url.to_string())
                        .unwrap_or_default()
                        .into();
                }
            }
        }
    }
    let semantic = selector("main, [role=main], article");
    let roots: Vec<_> = dom
        .select(&semantic)
        .filter(|element| {
            !element
                .ancestors()
                .filter_map(ElementRef::wrap)
                .any(|ancestor| semantic.matches(&ancestor))
        })
        .filter(|element| element.text().map(str::len).sum::<usize>() >= 80)
        .collect();
    // Multiple independent articles are all useful content. Never discard all
    // but the largest: a continuation cannot recover silently removed sections.
    let selected = if roots.len() == 1 {
        roots[0].html()
    } else {
        dom.select(&selector("body"))
            .next()
            .map_or_else(|| dom.html(), |body| body.html())
    };
    super::check(ctx, "Document extraction").map_err(Unextracted::Failed)?;
    // Markdown conversion preserves preformatted source without terminal-width
    // reflow (which can corrupt URLs and string literals inside examples).
    let text = htmd::convert(&selected)
        .map_err(|_| Unextracted::Failed("Could not extract HTML document".into()))?;
    super::check(ctx, "Document extraction").map_err(Unextracted::Failed)?;
    let text = text.trim().to_string();
    let lower = text.to_ascii_lowercase();
    let heading = title.as_deref().unwrap_or("").to_ascii_lowercase();
    if (text.len() < 8000
        && [
            "verify you are human",
            "checking your browser",
            "enable javascript and cookies to continue",
        ]
        .iter()
        .any(|needle| lower.contains(needle)))
        || matches!(
            heading.as_str(),
            "just a moment..." | "access denied" | "robot challenge"
        )
    {
        return Err(Unextracted::Unreadable(
            "the page is behind an access challenge".into(),
        ));
    }
    if text.is_empty() || (had_scripts && text.chars().count() < 100) {
        return Err(Unextracted::Unreadable(
            "the page has no readable content without JavaScript".into(),
        ));
    }
    Ok(Document {
        final_url: url.into(),
        title,
        text,
        warnings: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn html_document(html: &str, url: &str) -> Result<Document, String> {
        super::html_document(
            html,
            url,
            &crate::test_support::tool_context(std::env::temp_dir()),
        )
        .map_err(|error| match error {
            Unextracted::Unreadable(reason) => format!("unreadable: {reason}"),
            Unextracted::Failed(reason) => reason,
        })
    }

    #[test]
    fn extraction_observes_cancelled_context() {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        ctx.cancel_token.cancel();
        assert!(matches!(
            super::html_document("<main>reference</main>", "https://example.org", &ctx),
            Err(Unextracted::Failed(reason)) if reason.contains("cancelled")
        ));
    }

    #[test]
    fn preserves_coding_content_without_chrome() {
        let doc = html_document(r#"<html><head><title>Rust API</title></head><body><header>HEADER NOISE</header><nav>NAV NOISE</nav><main><h1>Spawn</h1><p>Spawn a future on the runtime; it must implement Send and have a static lifetime.</p><pre><code>fn main() {
    let x = 1;
}</code></pre><table><tr><th>API</th><th>Return</th></tr><tr><td>spawn</td><td>JoinHandle</td></tr></table><a href="../task">Tasks</a></main><footer>FOOTER NOISE</footer><script>SECRET SCRIPT</script></body></html>"#, "https://docs.example.org/api/spawn").unwrap();
        assert_eq!(doc.title.as_deref(), Some("Rust API"));
        assert!(doc.text.contains("    let x = 1;"), "{}", doc.text);
        assert!(doc.text.contains("JoinHandle"));
        assert!(doc.text.contains("https://docs.example.org/task"));
        assert!(!doc.text.contains("NOISE"));
        assert!(!doc.text.contains("SECRET"));
    }

    #[test]
    fn sparse_semantics_fall_back_and_shells_fail() {
        let doc = html_document(
            "<main>Menu</main><section><h1>Reference</h1><pre>some_api()</pre></section>",
            "https://example.org",
        )
        .unwrap();
        assert!(doc.text.contains("some_api()"));
        assert!(
            html_document(
                "<div id=app>Loading...</div><script src=app.js></script>",
                "https://example.org"
            )
            .unwrap_err()
            .starts_with("unreadable: ")
        );
        assert!(
            html_document(
                "<title>Just a moment...</title><main>Verify you are human</main>",
                "https://example.org"
            )
            .unwrap_err()
            .starts_with("unreadable: ")
        );
    }

    #[test]
    fn long_code_lines_are_not_reflowed() {
        let code = format!(
            "    let endpoint = \"https://example.org/{}\";",
            "a".repeat(400)
        );
        let html = format!("<main><h1>Example</h1><pre><code>{code}</code></pre></main>");
        let document = html_document(&html, "https://example.org").unwrap();
        assert!(
            document.text.contains(&code),
            "Code line was reflowed: {}",
            document.text
        );
    }

    #[test]
    fn sibling_articles_are_not_silently_discarded() {
        let html = format!(
            "<article><h1>API One</h1><p>{}</p></article><article><h1>API Two</h1><p>{}</p></article>",
            "first reference ".repeat(20),
            "second reference ".repeat(20)
        );
        let document = html_document(&html, "https://example.org").unwrap();
        assert!(document.text.contains("API One"));
        assert!(document.text.contains("API Two"));
    }

    #[test]
    fn pathological_depth_is_rejected_before_conversion() {
        let html = format!(
            "{}{}{}",
            "<main>".repeat(12_000),
            "reference ".repeat(20),
            "</main>".repeat(12_000)
        );
        assert!(
            html_document(&html, "https://example.org")
                .unwrap_err()
                .contains("complexity")
        );
    }
}
