//! The process host's periodic `mimir::resources` debug line: process memory
//! and IO from `/proc` (Linux only), the `mimir_types::metrics` counters, and
//! plugin runtime occupancy, as `key=value` pairs.

use std::{
    fmt::{self, Write as _},
    sync::Arc,
    time::Duration,
};

use mimir_plugin::{GuestMemoryUsage, PluginRuntime};

const TARGET: &str = "mimir::resources";
const INTERVAL: Duration = Duration::from_secs(60);

/// `(log key, field)` pairs read from `/proc/self/status`, in KiB.
const STATUS_FIELDS: [(&str, &str); 3] = [
    ("rss_kib", "VmRSS"),
    ("rss_anon_kib", "RssAnon"),
    ("rss_peak_kib", "VmHWM"),
];
/// `(log key, field)` pairs read from `/proc/self/io`: bytes and syscalls.
const IO_FIELDS: [(&str, &str); 6] = [
    ("io_rchar", "rchar"),
    ("io_wchar", "wchar"),
    ("io_syscr", "syscr"),
    ("io_syscw", "syscw"),
    ("io_read_bytes", "read_bytes"),
    ("io_write_bytes", "write_bytes"),
];

/// The process runtime's resource log; dropping it stops the log.
pub(super) struct ResourceLog {
    task: tokio::task::JoinHandle<()>,
    plugins: Option<Arc<PluginRuntime>>,
}

impl ResourceLog {
    /// Starts logging, at once and then every minute, only when
    /// `mimir::resources` debug output is enabled.
    pub(super) fn start(plugins: Option<Arc<PluginRuntime>>) -> Option<Self> {
        if !tracing::enabled!(target: TARGET, tracing::Level::DEBUG) {
            return None;
        }
        let sampled = plugins.clone();
        let task = tokio::spawn(async move {
            let mut interval = tokio::time::interval(INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                interval.tick().await;
                log_sample(sampled.as_deref());
            }
        });
        Some(Self { task, plugins })
    }

    /// Stops the periodic log after one final sample.
    pub(super) fn stop(&self) {
        self.task.abort();
        log_sample(self.plugins.as_deref());
    }
}

impl Drop for ResourceLog {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn log_sample(plugins: Option<&PluginRuntime>) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
    let plugins = plugins.map(PluginSample::capture);
    let line = sample_line(
        &status,
        &io,
        mimir_types::metrics::snapshot(),
        plugins.as_ref(),
    );
    tracing::debug!(target: TARGET, "{line}");
}

fn sample_line(
    status: &str,
    io: &str,
    counters: mimir_types::metrics::Snapshot,
    plugins: Option<&PluginSample>,
) -> String {
    let mut line = String::new();
    let process = proc_fields(status, &STATUS_FIELDS)
        .into_iter()
        .chain(proc_fields(io, &IO_FIELDS));
    for (key, value) in process {
        let _ = write!(line, "{key}={value} ");
    }
    let _ = write!(line, "{counters}");
    if let Some(plugins) = plugins {
        let _ = write!(line, " {plugins}");
    }
    line
}

/// Values of the named `name: value [unit]` lines of a `/proc` file; fields
/// the file lacks are left out.
fn proc_fields(text: &str, fields: &[(&'static str, &str)]) -> Vec<(&'static str, u64)> {
    fields
        .iter()
        .filter_map(|&(key, name)| {
            text.lines().find_map(|line| {
                let (field, value) = line.split_once(':')?;
                if field != name {
                    return None;
                }
                Some((key, value.split_whitespace().next()?.parse().ok()?))
            })
        })
        .collect()
}

struct PluginSample {
    instances: usize,
    observations: usize,
    memory: Vec<GuestMemoryUsage>,
}

impl PluginSample {
    fn capture(runtime: &PluginRuntime) -> Self {
        Self {
            instances: runtime.live_instance_count(),
            observations: runtime.delivered_observation_count(),
            memory: runtime.wasm_memory(),
        }
    }
}

impl fmt::Display for PluginSample {
    /// `wasm[<plugin>]=<live instances>/<live KiB>/<largest instance KiB>`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let live_bytes = self
            .memory
            .iter()
            .map(|usage| usage.live_bytes)
            .sum::<usize>();
        write!(
            formatter,
            "plugin_instances={} plugin_observations={} wasm_live_kib={}",
            self.instances,
            self.observations,
            live_bytes / 1024
        )?;
        for usage in &self.memory {
            write!(
                formatter,
                " wasm[{}]={}/{}/{}",
                usage.plugin_id,
                usage.instances,
                usage.live_bytes / 1024,
                usage.peak_instance_bytes / 1024
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STATUS: &str = "Name:\tmimir\nVmPeak:\t 9000000 kB\nVmHWM:\t 9500000 kB\n\
        VmRSS:\t 9400000 kB\nRssAnon:\t 9300000 kB\nRssFile:\t   90000 kB\nThreads:\t42\n";
    const IO: &str = "rchar: 700\nwchar: 63700000000\nsyscr: 5\nsyscw: 55000000\n\
        read_bytes: 4096\nwrite_bytes: 60000000000\ncancelled_write_bytes: 0\n";

    #[test]
    fn resource_line_reports_process_counters_and_plugins() {
        let counters = mimir_types::metrics::Snapshot {
            plugin_state_writes: 12,
            ..Default::default()
        };
        let plugins = PluginSample {
            instances: 9,
            observations: 31,
            memory: vec![
                GuestMemoryUsage {
                    plugin_id: "dev.example.tracker".into(),
                    instances: 8,
                    live_bytes: 8 << 20,
                    peak_instance_bytes: 2 << 20,
                },
                GuestMemoryUsage {
                    plugin_id: "dev.example.monitor".into(),
                    instances: 1,
                    live_bytes: 1 << 20,
                    peak_instance_bytes: 1 << 20,
                },
            ],
        };

        let line = sample_line(STATUS, IO, counters, Some(&plugins));

        assert!(line.starts_with(
            "rss_kib=9400000 rss_anon_kib=9300000 rss_peak_kib=9500000 io_rchar=700 \
             io_wchar=63700000000 io_syscr=5 io_syscw=55000000 io_read_bytes=4096 \
             io_write_bytes=60000000000 jsonl_cached_sessions=0 "
        ));
        assert!(line.contains(" plugin_state_writes=12 "));
        assert!(line.ends_with(
            " plugin_instances=9 plugin_observations=31 wasm_live_kib=9216 \
             wasm[dev.example.tracker]=8/8192/2048 wasm[dev.example.monitor]=1/1024/1024"
        ));
    }

    #[test]
    fn resource_line_omits_what_the_platform_does_not_report() {
        let line = sample_line("", "", mimir_types::metrics::Snapshot::default(), None);

        assert!(line.starts_with("jsonl_cached_sessions=0 "));
        assert!(!line.contains("rss_kib") && !line.contains("plugin_instances"));
    }

    #[derive(Clone, Default)]
    struct Captured(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Captured {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn resource_log_samples_at_start_every_minute_and_at_stop() {
        let captured = Captured::default();
        let writer = captured.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        let _subscriber = tracing::subscriber::set_default(subscriber);
        let lines = || {
            String::from_utf8(captured.0.lock().unwrap().clone())
                .unwrap()
                .lines()
                .filter(|line| line.contains(" DEBUG mimir::resources: "))
                .count()
        };

        let log = ResourceLog::start(None).expect("debug output enables the resource log");
        tokio::task::yield_now().await;
        assert_eq!(lines(), 1);
        tokio::time::advance(INTERVAL).await;
        tokio::task::yield_now().await;
        assert_eq!(lines(), 2);
        log.stop();
        assert_eq!(lines(), 3);
        tokio::time::advance(INTERVAL).await;
        tokio::task::yield_now().await;
        assert_eq!(lines(), 3, "a stopped log samples no more");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn this_process_reports_memory_and_io() {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();

        let status = proc_fields(&status, &STATUS_FIELDS);
        assert_eq!(
            status.iter().map(|(key, _)| *key).collect::<Vec<_>>(),
            ["rss_kib", "rss_anon_kib", "rss_peak_kib"]
        );
        assert!(status.iter().all(|(_, kib)| *kib > 0));
        // Some sandboxes hide per-process IO accounting.
        if let Ok(io) = std::fs::read_to_string("/proc/self/io") {
            assert_eq!(proc_fields(&io, &IO_FIELDS).len(), IO_FIELDS.len());
        }
    }
}
