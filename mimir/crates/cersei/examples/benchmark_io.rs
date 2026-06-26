//! # Benchmark: Cersei Tool I/O vs Native external client
//!
//! Measures raw tool execution speed (no LLM calls) for common coding agent
//! operations and compares against `claude` CLI when available.
//!
//! Tests:
//! 1. `read_file`               — read a file range
//! 2. `write_to_file`            — write a temp file
//! 3. `replace_symbol`           — whole-symbol source replacement
//! 4. `search_paths_by_glob`     — find *.rs files
//! 5. `search_contents_by_grep`  — search for a pattern
//! 6. bash                     — execute a shell command
//!
//! ```bash
//! cargo run --example benchmark_io --release
//! ```

use cersei::tools::Extensions;
use cersei::tools::permissions::{AllowAll, PermissionGrantStore};
use cersei::tools::tasks::TaskStore;
use cersei::tools::{Tool, ToolContext};
use std::sync::Arc;
use std::time::{Duration, Instant};

const ITERATIONS: u32 = 50;

struct BenchResult {
    name: String,
    total: Duration,
    min: Duration,
    max: Duration,
    iters: u32,
}

impl BenchResult {
    fn avg(&self) -> Duration {
        self.total / self.iters
    }

    fn print(&self) {
        println!(
            "  {:<14} avg={:>8.2}ms  min={:>8.2}ms  max={:>8.2}ms  ({} iters)",
            self.name,
            self.avg().as_secs_f64() * 1000.0,
            self.min.as_secs_f64() * 1000.0,
            self.max.as_secs_f64() * 1000.0,
            self.iters,
        );
    }
}

async fn bench_tool(
    name: &str,
    tool: &dyn Tool,
    input: serde_json::Value,
    ctx: &ToolContext,
    iters: u32,
) -> BenchResult {
    let mut total = Duration::ZERO;
    let mut min = Duration::MAX;
    let mut max = Duration::ZERO;

    // Warmup
    for _ in 0..3 {
        tool.execute(input.clone(), ctx).await;
    }

    for _ in 0..iters {
        let start = Instant::now();
        let _result = tool.execute(input.clone(), ctx).await;
        let elapsed = start.elapsed();
        total += elapsed;
        min = min.min(elapsed);
        max = max.max(elapsed);
    }

    BenchResult {
        name: name.to_string(),
        total,
        min,
        max,
        iters,
    }
}

#[tokio::main]
#[expect(
    clippy::too_many_lines,
    reason = "Benchmark example is intentionally linear so timings stay easy to compare"
)]
async fn main() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;

    // Create a test file for read/edit benchmarks
    let test_file = tmp.path().join("test_file.txt");
    let symbol_file = tmp.path().join("symbol_file.rs");
    let test_content =
        "Hello, world!\nThis is a test file.\nLine three.\nLine four.\nLine five.\n".repeat(100);
    std::fs::write(&test_file, &test_content)?;

    // Create some .rs files for glob/grep
    for i in 0..20 {
        let f = tmp.path().join(format!("mod_{i}.rs"));
        std::fs::write(&f, format!("// module {i}\nfn func_{i}() {{}}\n"))?;
    }

    // Build tool context
    let ctx = ToolContext {
        working_dir: tmp.path().to_path_buf(),
        session_id: "bench".to_string(),
        permission_scope_id: "example-scope".into(),
        cancel_token: tokio_util::sync::CancellationToken::new(),
        permission_grants: PermissionGrantStore::new(),
        task_store: TaskStore::new(),
        tool_runtime: cersei_tools::ToolRuntimeState::new(),
        permissions: Arc::new(AllowAll),
        mcp_manager: None,
        extensions: Extensions::default(),
    };

    // Get tools
    let tools = cersei::tools::all();
    let find_tool =
        |name: &str| -> &dyn Tool { tools.iter().find(|t| t.name() == name).unwrap().as_ref() };

    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║           Mimir Runtime — Tool I/O Benchmark                ║");
    println!("╠══════════════════════════════════════════════════════════════╣");
    println!("║  {ITERATIONS} iterations per test, --release recommended              ║");
    println!("║  Working dir: {:<42}║", tmp.path().display());
    println!("╚══════════════════════════════════════════════════════════════╝\n");

    let mut results: Vec<BenchResult> = Vec::new();

    // ── 1. read_file ─────────────────────────────────────────────────────
    let r = bench_tool(
        "read_file",
        find_tool(cersei::tools::tool_names::READ_FILE),
        serde_json::json!({ "paths": [test_file.display().to_string()] }),
        &ctx,
        ITERATIONS,
    )
    .await;
    r.print();
    results.push(r);

    // ── 2. write_to_file ─────────────────────────────────────────────────
    let write_tool = find_tool(cersei::tools::tool_names::WRITE);
    let mut total = Duration::ZERO;
    let mut min = Duration::MAX;
    let mut max = Duration::ZERO;
    for i in 0..ITERATIONS {
        let input = serde_json::json!({
            "path": tmp.path().join(format!("write_bench_{i}.txt")).display().to_string(),
            "content": "Benchmark content line\n".repeat(50),
        });
        let start = Instant::now();
        write_tool.execute(input, &ctx).await;
        let elapsed = start.elapsed();
        total += elapsed;
        min = min.min(elapsed);
        max = max.max(elapsed);
    }
    let r = BenchResult {
        name: "write_to_file".into(),
        total,
        min,
        max,
        iters: ITERATIONS,
    };
    r.print();
    results.push(r);

    // ── 3. replace_symbol ────────────────────────────────────────────────
    // Re-create the file each iteration since replacement modifies it.
    let edit_tool = find_tool(cersei::tools::tool_names::REPLACE_SYMBOL);
    {
        let mut total = Duration::ZERO;
        let mut min = Duration::MAX;
        let mut max = Duration::ZERO;
        for _ in 0..ITERATIONS {
            std::fs::write(
                &symbol_file,
                "fn greeting() -> &'static str {\n    \"old\"\n}\n",
            )?;
            let input = serde_json::json!({
                "replacements": [{
                    "path": symbol_file.display().to_string(),
                    "symbol": "greeting",
                    "type": "function",
                    "text": "fn greeting() -> &'static str {\n    \"new\"\n}\n"
                }],
            });
            let start = Instant::now();
            edit_tool.execute(input, &ctx).await;
            let elapsed = start.elapsed();
            total += elapsed;
            min = min.min(elapsed);
            max = max.max(elapsed);
        }
        let r = BenchResult {
            name: "replace_symbol".into(),
            total,
            min,
            max,
            iters: ITERATIONS,
        };
        r.print();
        results.push(r);
    }

    // ── 4. search_paths_by_glob ──────────────────────────────────────────
    let r = bench_tool(
        "search_paths_by_glob",
        find_tool(cersei::tools::tool_names::GLOB),
        serde_json::json!({
            "pattern": "**/*.rs",
            "path": tmp.path().display().to_string(),
        }),
        &ctx,
        ITERATIONS,
    )
    .await;
    r.print();
    results.push(r);

    // ── 5. search_contents_by_grep ───────────────────────────────────────
    let r = bench_tool(
        "search_contents_by_grep",
        find_tool(cersei::tools::tool_names::GREP),
        serde_json::json!({
            "pattern": "func_",
            "path": tmp.path().display().to_string(),
        }),
        &ctx,
        ITERATIONS,
    )
    .await;
    r.print();
    results.push(r);

    // ── 6. bash ──────────────────────────────────────────────────────────
    let r = bench_tool(
        "bash",
        find_tool(cersei::tools::tool_names::BASH),
        serde_json::json!({ "command": "echo hello" }),
        &ctx,
        ITERATIONS,
    )
    .await;
    r.print();
    results.push(r);

    // ── Summary ──────────────────────────────────────────────────────────
    println!("\n─── Cersei Summary ───");
    let total_avg: f64 = results.iter().map(|r| r.avg().as_secs_f64() * 1000.0).sum();
    println!(
        "  Combined avg: {:.2}ms across {} tools",
        total_avg,
        results.len()
    );
    println!(
        "  Fastest: {} ({:.2}ms avg)",
        results.iter().min_by_key(|r| r.avg()).unwrap().name,
        results
            .iter()
            .min_by_key(|r| r.avg())
            .unwrap()
            .avg()
            .as_secs_f64()
            * 1000.0,
    );
    println!(
        "  Slowest: {} ({:.2}ms avg)",
        results.iter().max_by_key(|r| r.avg()).unwrap().name,
        results
            .iter()
            .max_by_key(|r| r.avg())
            .unwrap()
            .avg()
            .as_secs_f64()
            * 1000.0,
    );

    // ── External CLI comparison ────────────────────────────────────────────
    println!("\n─── External CLI Comparison ───");
    let claude_path = which::which("claude");
    match claude_path {
        Ok(path) => {
            println!("  Found: {}", path.display());

            // Check if API key is set
            {
                println!("  Benchmarking external CLI startup overhead (--help)...");
                let cli_iters = 5;
                let mut total = Duration::ZERO;
                let mut min = Duration::MAX;
                let mut max = Duration::ZERO;

                for _ in 0..cli_iters {
                    let start = Instant::now();
                    let _ = tokio::process::Command::new(&path)
                        .args(["--help"])
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .output()
                        .await;
                    let elapsed = start.elapsed();
                    total += elapsed;
                    min = min.min(elapsed);
                    max = max.max(elapsed);
                }
                let r = BenchResult {
                    name: "claude --help".into(),
                    total,
                    min,
                    max,
                    iters: cli_iters,
                };
                r.print();

                // Compare Cersei tool dispatch vs External CLI startup
                let cersei_avg = results[0].avg(); // read_file
                let cli_avg = r.avg();
                println!("\n  \x1b[36mCersei read_file vs Claude startup:\x1b[0m");
                println!("    Cersei:  {:.3}ms", cersei_avg.as_secs_f64() * 1000.0);
                println!("    Claude:  {:.3}ms", cli_avg.as_secs_f64() * 1000.0);
                if cli_avg > cersei_avg && cersei_avg.as_nanos() > 0 {
                    println!(
                        "    \x1b[32mCersei is {:.0}× faster for tool dispatch\x1b[0m",
                        cli_avg.as_secs_f64() / cersei_avg.as_secs_f64()
                    );
                }
            }
        }
        Err(_) => {
            println!("  external CLI not found in PATH — skipping comparison.");
        }
    }

    // ── Raw I/O comparison ───────────────────────────────────────────────
    println!("\n─── Raw I/O vs std::fs Baseline ───");
    {
        let iters = ITERATIONS;
        let start = Instant::now();
        for _ in 0..iters {
            let _ = std::fs::read_to_string(&test_file);
        }
        let std_read = start.elapsed() / iters;

        let start = Instant::now();
        for _ in 0..iters {
            std::fs::write(tmp.path().join("raw_bench.txt"), "hello\n")?;
        }
        let std_write = start.elapsed() / iters;

        println!(
            "  std::fs::read  {:.3}ms  vs  Cersei read_file  {:.3}ms  (overhead: {:.3}ms)",
            std_read.as_secs_f64() * 1000.0,
            results[0].avg().as_secs_f64() * 1000.0,
            results[0].avg().saturating_sub(std_read).as_secs_f64() * 1000.0,
        );
        println!(
            "  std::fs::write {:.3}ms  vs  Cersei write_to_file {:.3}ms  (overhead: {:.3}ms)",
            std_write.as_secs_f64() * 1000.0,
            results[1].avg().as_secs_f64() * 1000.0,
            results[1].avg().saturating_sub(std_write).as_secs_f64() * 1000.0,
        );
    }

    println!("\n✓ Benchmark complete.\n");
    Ok(())
}
