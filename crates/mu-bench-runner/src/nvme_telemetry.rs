//! Safe-Rust `/proc/<pid>/{stat,io}` parsers and `NVMe` paging telemetry backfill.

use std::fs;
use std::path::Path;

use mu_bench_schema::StageSplitMetrics;

/// Cumulative process minor and major page fault counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcFaultCounters {
    /// Minor page faults satisfied from memory without storage I/O (`minflt`).
    pub minor_faults: u64,
    /// Major page faults requiring backing storage I/O (`majflt`).
    pub major_faults: u64,
}

impl ProcFaultCounters {
    /// Computes saturating delta counters between `self` (before) and `after`.
    #[must_use]
    pub const fn delta_to(self, after: Self) -> Self {
        Self {
            minor_faults: after.minor_faults.saturating_sub(self.minor_faults),
            major_faults: after.major_faults.saturating_sub(self.major_faults),
        }
    }
}

/// Parses `minflt` (field 10) and `majflt` (field 12) from a Linux `/proc/<pid>/stat` line.
///
/// Splits after the final `')'` so process `comm` names containing spaces or nested parentheses
/// never shift field indices.
#[must_use]
pub fn parse_proc_stat_faults(stat_line: &str) -> Option<ProcFaultCounters> {
    let (_, after_comm) = stat_line.rsplit_once(')')?;
    let mut fields = after_comm.split_whitespace();
    // Fields after `)` begin at field 3 (`state`):
    // idx 0 -> f3 (state), idx 7 -> f10 (minflt), idx 9 -> f12 (majflt).
    let minor_faults = fields.nth(7)?.parse::<u64>().ok()?;
    let major_faults = fields.nth(1)?.parse::<u64>().ok()?;
    Some(ProcFaultCounters {
        minor_faults,
        major_faults,
    })
}

/// Parses `read_bytes: <N>` from a Linux `/proc/<pid>/io` payload.
#[must_use]
pub fn parse_proc_io_read_bytes(io_text: &str) -> Option<u64> {
    for line in io_text.lines() {
        if let Some(rest) = line.strip_prefix("read_bytes:") {
            return rest.trim().parse::<u64>().ok();
        }
    }
    None
}

/// Computes read bandwidth in MiB/s from `bytes_read` and elapsed duration in milliseconds.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn compute_read_mib_per_s(bytes_read: u64, elapsed_ms: f64) -> Option<f64> {
    if !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
        return None;
    }
    let mib = (bytes_read as f64) / (1024.0 * 1024.0);
    let secs = elapsed_ms / 1000.0;
    let rate = mib / secs;
    rate.is_finite().then_some(rate)
}

/// Populates optional `NVMe` paging telemetry fields on `stages.load` from captured
/// `proc_stat_{before,after}` and `proc_io_{before,after}` sidecar files in `model_out` when the
/// workflow script did not already emit them in `stage_metrics.json`.
pub fn backfill_nvme_telemetry(model_out: &Path, elapsed_ms: u64, stages: &mut StageSplitMetrics) {
    if stages.load.minor_page_faults.is_none() || stages.load.major_page_faults.is_none() {
        let before = fs::read_to_string(model_out.join("proc_stat_before"))
            .ok()
            .and_then(|s| parse_proc_stat_faults(&s));
        let after = fs::read_to_string(model_out.join("proc_stat_after"))
            .ok()
            .and_then(|s| parse_proc_stat_faults(&s));
        if let (Some(b), Some(a)) = (before, after) {
            let delta = b.delta_to(a);
            if stages.load.minor_page_faults.is_none() {
                stages.load.minor_page_faults = Some(delta.minor_faults);
            }
            if stages.load.major_page_faults.is_none() {
                stages.load.major_page_faults = Some(delta.major_faults);
            }
        }
    }

    if stages.load.nvme_read_mib_per_s.is_none() {
        let before_bytes = fs::read_to_string(model_out.join("proc_io_before"))
            .ok()
            .and_then(|s| parse_proc_io_read_bytes(&s));
        let after_bytes = fs::read_to_string(model_out.join("proc_io_after"))
            .ok()
            .and_then(|s| parse_proc_io_read_bytes(&s));
        if let (Some(b), Some(a)) = (before_bytes, after_bytes) {
            let delta_bytes = a.saturating_sub(b);
            #[allow(clippy::cast_precision_loss)]
            let dur_ms = if stages.load.load_ms.mean > 0.0 {
                stages.load.load_ms.mean
            } else {
                elapsed_ms as f64
            };
            stages.load.nvme_read_mib_per_s = compute_read_mib_per_s(delta_bytes, dur_ms);
        }
    }

    if stages.load.residency_mode.is_none()
        && let Ok(mode) = fs::read_to_string(model_out.join("residency_mode.txt"))
    {
        let trimmed = mode.trim();
        if !trimmed.is_empty() {
            stages.load.residency_mode = Some(trimmed.to_owned());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mu_bench_schema::LoadStageMetrics;

    #[test]
    fn parse_stat_handles_spaces_and_nested_parens() {
        // f3=R f4=1 f5=1 f6=1 f7=0 f8=-1 f9=4194304 f10(minflt)=4200 f11=0 f12(majflt)=137
        let line = "999 (jero engine (v2)) R 1 1 1 0 -1 4194304 4200 0 137 0 10 2";
        let faults = parse_proc_stat_faults(line).expect("parse stat");
        assert_eq!(faults.minor_faults, 4200);
        assert_eq!(faults.major_faults, 137);
        let delta = ProcFaultCounters {
            minor_faults: 200,
            major_faults: 37,
        }
        .delta_to(faults);
        assert_eq!(delta.minor_faults, 4000);
        assert_eq!(delta.major_faults, 100);
        assert!(parse_proc_stat_faults("malformed").is_none());
    }

    #[test]
    fn parse_io_and_backfill_roundtrip() {
        let sample = "rchar: 123\nwchar: 45\nread_bytes: 104857600\nwrite_bytes: 0\n";
        assert_eq!(parse_proc_io_read_bytes(sample), Some(104_857_600));
        assert!(parse_proc_io_read_bytes("rchar: 1\n").is_none());
        let mib_s = compute_read_mib_per_s(104_857_600, 500.0).expect("rate");
        assert!((mib_s - 200.0).abs() < 1e-6);
        assert!(compute_read_mib_per_s(1024, 0.0).is_none());
        assert!(compute_read_mib_per_s(1024, f64::NAN).is_none());

        let tmp = std::env::temp_dir().join(format!("mu_bench_nvme_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(
            tmp.join("proc_stat_before"),
            "1 (x) R 0 0 0 0 0 0 100 0 10 0 0 0",
        )
        .unwrap();
        fs::write(
            tmp.join("proc_stat_after"),
            "1 (x) R 0 0 0 0 0 0 550 0 85 0 0 0",
        )
        .unwrap();
        fs::write(tmp.join("proc_io_before"), "read_bytes: 0\n").unwrap();
        fs::write(tmp.join("proc_io_after"), "read_bytes: 52428800\n").unwrap();
        fs::write(tmp.join("residency_mode.txt"), "adaptive_zerocopy_nvme\n").unwrap();

        let mut stages = StageSplitMetrics {
            load: LoadStageMetrics::default(),
            ..Default::default()
        };
        backfill_nvme_telemetry(&tmp, 1000, &mut stages);
        let _ = fs::remove_dir_all(&tmp);

        assert_eq!(stages.load.minor_page_faults, Some(450));
        assert_eq!(stages.load.major_page_faults, Some(75));
        assert_eq!(
            stages.load.residency_mode.as_deref(),
            Some("adaptive_zerocopy_nvme")
        );
        assert!(
            stages
                .load
                .nvme_read_mib_per_s
                .is_some_and(|r| (r - 50.0).abs() < 1e-6)
        );
    }
}
