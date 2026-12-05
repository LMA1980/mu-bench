//! Conditional `/proc/set_ai_thread` registration + `sched_setaffinity` wrapper (`ai-pin`).

use anyhow::{Context, Result, bail};

/// Parse a hexadecimal CPU affinity mask (e.g. `0x00FF`, `0xFF00`, `0xFFFF`).
///
/// # Errors
/// Returns an error if `mask_hex` is empty, invalid hex, or zero.
pub fn parse_cpu_mask(mask_hex: &str) -> Result<u64> {
    let trimmed = mask_hex.trim();
    let hex_digits = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex_digits.is_empty() {
        bail!("empty CPU affinity mask");
    }
    let mask = u64::from_str_radix(hex_digits, 16)
        .with_context(|| format!("invalid hex CPU mask '{mask_hex}'"))?;
    if mask == 0 {
        bail!("CPU affinity mask must enable at least one core");
    }
    Ok(mask)
}

/// Pin current thread to `mask_hex`, conditionally write `SYS_gettid` to `/proc/set_ai_thread`
/// when `ai_thread` is `true` and the procfs node exists, and `execvp` into `command`.
///
/// # Errors
/// Returns an error if the mask is invalid, `sched_setaffinity` fails, or `execvp` fails.
#[cfg(target_os = "linux")]
pub fn exec_pinned(mask_hex: &str, ai_thread: bool, command: &[String]) -> Result<()> {
    use std::ffi::CString;
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::Command;

    const X100_MASK: u64 = 0x00FF;
    const A100_MASK: u64 = 0xFF00;

    if command.is_empty() {
        bail!("ai-pin requires a command after '--'");
    }
    let mask = parse_cpu_mask(mask_hex)?;
    let has_ai_proc = Path::new("/proc/set_ai_thread").exists();
    let spans_both_clusters = (mask & X100_MASK) != 0 && (mask & A100_MASK) != 0;

    // On HMP kernels with `/proc/set_ai_thread`, a single thread cannot hold both X100 and A100
    // affinity bits simultaneously; let HMP-aware runtimes pin their own per-cluster workers.
    if !(has_ai_proc && spans_both_clusters) {
        if ai_thread && (mask & A100_MASK) != 0 && has_ai_proc {
            // SAFETY: `syscall(SYS_gettid)` has no side effects and returns the calling kernel TID.
            let tid = unsafe { libc::syscall(libc::SYS_gettid) };
            if tid > 0 {
                let mut f = OpenOptions::new()
                    .write(true)
                    .open("/proc/set_ai_thread")
                    .context("failed opening /proc/set_ai_thread")?;
                let payload = format!("{tid}\n");
                f.write_all(payload.as_bytes())
                    .context("failed writing TID to /proc/set_ai_thread")?;
            }
        }

        // SAFETY: `cpu_set_t` is POD zero-initialized, populated via `CPU_SET` for valid CPU indices `< 64`.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for cpu in 0..64 {
                if (mask & (1u64 << cpu)) != 0 {
                    libc::CPU_SET(cpu, &mut set);
                }
            }
            let rc =
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set);
            if rc != 0 {
                return Err(std::io::Error::last_os_error())
                    .context("sched_setaffinity failed in ai-pin");
            }
        }
    }

    // Verify CString validity early and exec directly.
    let _ = CString::new(command[0].as_str()).context("command contains NUL byte")?;
    let err = Command::new(&command[0]).args(&command[1..]).exec();
    Err(err).with_context(|| format!("failed executing '{}'", command[0]))
}

/// Non-Linux fallback that validates arguments and runs the child process directly.
///
/// # Errors
/// Returns an error if `mask_hex` or `command` is invalid or execution fails.
#[cfg(not(target_os = "linux"))]
pub fn exec_pinned(mask_hex: &str, _ai_thread: bool, command: &[String]) -> Result<()> {
    use std::process::Command;

    if command.is_empty() {
        bail!("ai-pin requires a command after '--'");
    }
    let _ = parse_cpu_mask(mask_hex)?;
    let status = Command::new(&command[0])
        .args(&command[1..])
        .status()
        .with_context(|| format!("failed executing '{}'", command[0]))?;
    std::process::exit(status.code().unwrap_or(1));
}

#[cfg(test)]
mod tests {
    use super::parse_cpu_mask;

    #[test]
    fn cpu_mask_parsing() {
        assert_eq!(parse_cpu_mask("0x00FF").unwrap(), 0x00FF);
        assert_eq!(parse_cpu_mask("FF00").unwrap(), 0xFF00);
        assert!(parse_cpu_mask("0x0").is_err());
        assert!(parse_cpu_mask("").is_err());
    }
}
