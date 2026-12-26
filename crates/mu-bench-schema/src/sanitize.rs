//! Fail-closed machine-metadata scrubber and JSON leakage verifier.

use std::net::Ipv4Addr;

use serde_json::Value;

use crate::error::SchemaError;

/// Runtime configuration for scrubbing machine-specific hostnames, IPs, and filesystem paths.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SanitizerConfig {
    /// Hostnames or node aliases to scrub/forbid (case-insensitive).
    pub hostnames: Vec<String>,
    /// Extra literal tokens to forbid in serialized artifacts.
    pub forbidden_tokens: Vec<String>,
    /// Additional filesystem prefixes to replace with `<WORKSPACE>`.
    pub workspace_prefixes: Vec<String>,
    /// Optional model directory prefix to replace with `<MODEL_DIR>`.
    pub model_dir_prefixes: Vec<String>,
    /// Optional toolchain directory prefix to replace with `<TOOLCHAIN_DIR>`.
    pub toolchain_dir_prefixes: Vec<String>,
}

const DEFAULT_PATH_PREFIXES: &[&str] = &[
    "/home/",
    "/Users/",
    "/private/",
    "/var/",
    "/srv/",
    "/tmp/",
    "/opt/",
    "/run/",
    "/root/",
];

const INTERNAL_DOMAIN_SUFFIXES: &[&str] = &[".internal", ".local", ".home.arpa"];

/// Scrub host-specific paths, hostnames, internal domains, and private/loopback IPv4 literals.
#[must_use]
pub fn sanitize_text(input: &str, cfg: &SanitizerConfig) -> String {
    let mut out = input.to_string();

    for prefix in &cfg.model_dir_prefixes {
        if !prefix.is_empty() {
            out = out.replace(prefix, "<MODEL_DIR>");
        }
    }
    for prefix in &cfg.toolchain_dir_prefixes {
        if !prefix.is_empty() {
            out = out.replace(prefix, "<TOOLCHAIN_DIR>");
        }
    }
    for prefix in &cfg.workspace_prefixes {
        if !prefix.is_empty() {
            out = out.replace(prefix, "<WORKSPACE>");
        }
    }

    for token in &cfg.hostnames {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            out = replace_bounded_token_case_insensitive(&out, trimmed, "<REDACTED_HOST>");
        }
    }
    for token in &cfg.forbidden_tokens {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            out = replace_case_insensitive(&out, trimmed, "<REDACTED_HOST>");
        }
    }

    out = redact_path_prefixes(&out);
    out = redact_ipv4_literals(&out);
    out = redact_internal_domains(&out);
    out
}

/// Sanitize every string value inside a JSON [`Value`] tree in-place.
pub fn sanitize_json_value(value: &mut Value, cfg: &SanitizerConfig) {
    match value {
        Value::String(text) => {
            *text = sanitize_text(text, cfg);
        }
        Value::Array(items) => {
            for item in items {
                sanitize_json_value(item, cfg);
            }
        }
        Value::Object(map) => {
            for val in map.values_mut() {
                sanitize_json_value(val, cfg);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Fail-closed check verifying that serialized JSON contains zero machine-specific metadata.
///
/// # Errors
/// Returns [`SchemaError::MachineLeakage`] if any hostname, forbidden token, private/loopback
/// IPv4 address, internal DNS suffix, or host filesystem path remains in `json_str`.
pub fn assert_zero_machine_leakage(
    json_str: &str,
    cfg: &SanitizerConfig,
) -> Result<(), SchemaError> {
    let parsed: Value = serde_json::from_str(json_str)?;
    scan_value("$", &parsed, cfg)
}

fn scan_value(path: &str, val: &Value, cfg: &SanitizerConfig) -> Result<(), SchemaError> {
    match val {
        Value::String(text) => check_string(path, text, cfg),
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                scan_value(&format!("{path}[{idx}]"), item, cfg)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                let key_path = format!("{path}.{k}");
                check_string(&key_path, k, cfg)?;
                scan_value(&key_path, v, cfg)?;
            }
            Ok(())
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(()),
    }
}

fn check_string(path: &str, text: &str, cfg: &SanitizerConfig) -> Result<(), SchemaError> {
    let lower = text.to_ascii_lowercase();
    for host in &cfg.hostnames {
        let trimmed = host.trim();
        if !trimmed.is_empty() && contains_bounded_token_case_insensitive(&lower, trimmed) {
            return Err(SchemaError::MachineLeakage {
                path: path.to_string(),
                reason: "forbidden host or token identifier present".to_string(),
            });
        }
    }
    for token in &cfg.forbidden_tokens {
        let trimmed = token.trim();
        if !trimmed.is_empty() && lower.contains(&trimmed.to_ascii_lowercase()) {
            return Err(SchemaError::MachineLeakage {
                path: path.to_string(),
                reason: "forbidden host or token identifier present".to_string(),
            });
        }
    }

    for suffix in INTERNAL_DOMAIN_SUFFIXES {
        if contains_domain_suffix(&lower, suffix) {
            return Err(SchemaError::MachineLeakage {
                path: path.to_string(),
                reason: format!("internal DNS domain suffix '{suffix}' present"),
            });
        }
    }

    for prefix in DEFAULT_PATH_PREFIXES {
        if contains_host_path(text, prefix) {
            return Err(SchemaError::MachineLeakage {
                path: path.to_string(),
                reason: format!("host filesystem prefix '{prefix}' present"),
            });
        }
    }

    if let Some(ip) = find_forbidden_ipv4(text) {
        return Err(SchemaError::MachineLeakage {
            path: path.to_string(),
            reason: format!("private/loopback IPv4 literal '{ip}' present"),
        });
    }

    Ok(())
}

fn contains_domain_suffix(lower: &str, suffix: &str) -> bool {
    let mut start = 0;
    while let Some(idx) = lower[start..].find(suffix) {
        let abs = start + idx;
        let after = abs + suffix.len();
        let before_ok = abs > 0 && lower.as_bytes()[abs - 1].is_ascii_alphanumeric();
        let after_ok = after == lower.len() || !lower.as_bytes()[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = abs + suffix.len();
    }
    false
}

fn contains_host_path(text: &str, prefix: &str) -> bool {
    let mut start = 0;
    while let Some(idx) = text[start..].find(prefix) {
        let abs = start + idx;
        let preceded_by_boundary = abs == 0
            || matches!(
                text.as_bytes()[abs - 1],
                b' ' | b'\t' | b'\n' | b'\r' | b'=' | b'"' | b'\'' | b':' | b'(' | b'['
            );
        if preceded_by_boundary {
            return true;
        }
        start = abs + prefix.len();
    }
    false
}

fn redact_path_prefixes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let mut matched = false;
        for prefix in DEFAULT_PATH_PREFIXES {
            if input[i..].starts_with(prefix)
                && (i == 0
                    || matches!(
                        bytes[i - 1],
                        b' ' | b'\t' | b'\n' | b'\r' | b'=' | b'"' | b'\'' | b':' | b'(' | b'['
                    ))
            {
                let mut end = i + prefix.len();
                while end < bytes.len()
                    && !matches!(
                        bytes[end],
                        b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'' | b',' | b';' | b')' | b']'
                    )
                {
                    end += 1;
                }
                out.push_str("<PATH>");
                i = end;
                matched = true;
                break;
            }
        }
        if !matched {
            if let Some(ch) = input[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    out
}

fn redact_internal_domains(input: &str) -> String {
    let mut out = input.to_string();
    for suffix in INTERNAL_DOMAIN_SUFFIXES {
        let mut search_from = 0_usize;
        while search_from < out.len() {
            let lower = out.to_ascii_lowercase();
            let Some(rel) = lower[search_from..].find(suffix) else {
                break;
            };
            let pos = search_from + rel;
            let after = pos + suffix.len();
            if pos == 0
                || !lower.as_bytes()[pos - 1].is_ascii_alphanumeric()
                || (after < lower.len() && lower.as_bytes()[after].is_ascii_alphanumeric())
            {
                search_from = after;
                continue;
            }
            let mut start = pos;
            while start > 0 {
                let b = out.as_bytes()[start - 1];
                if b.is_ascii_alphanumeric() || b == b'-' || b == b'.' {
                    start -= 1;
                } else {
                    break;
                }
            }
            out.replace_range(start..after, "<INTERNAL_HOST>");
            search_from = start + "<INTERNAL_HOST>".len();
        }
    }
    out
}

fn find_forbidden_ipv4(text: &str) -> Option<Ipv4Addr> {
    for token in text.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
        if token.is_empty() || token.matches('.').count() != 3 {
            continue;
        }
        if let Ok(ip) = token.parse::<Ipv4Addr>() {
            if is_forbidden_ipv4(ip) {
                return Some(ip);
            }
        }
    }
    None
}

fn redact_ipv4_literals(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let mut end = i;
            while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'.') {
                end += 1;
            }
            let candidate = &input[i..end];
            if candidate.matches('.').count() == 3 {
                if let Ok(ip) = candidate.parse::<Ipv4Addr>() {
                    if is_forbidden_ipv4(ip) {
                        out.push_str("<REDACTED_IP>");
                        i = end;
                        continue;
                    }
                }
            }
            out.push_str(candidate);
            i = end;
        } else if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

const fn is_forbidden_ipv4(ip: Ipv4Addr) -> bool {
    ip.is_private() || ip.is_loopback() || ip.is_link_local()
}

fn has_non_alnum_boundaries(haystack: &[u8], start: usize, end: usize) -> bool {
    let prev_ok = start == 0 || !haystack[start - 1].is_ascii_alphanumeric();
    let next_ok = end == haystack.len() || !haystack[end].is_ascii_alphanumeric();
    prev_ok && next_ok
}

fn contains_bounded_token_case_insensitive(lower_hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let lower_needle = needle.to_ascii_lowercase();
    let hay_bytes = lower_hay.as_bytes();
    let mut start = 0;
    while let Some(found) = lower_hay[start..].find(&lower_needle) {
        let abs = start + found;
        let end = abs + lower_needle.len();
        if has_non_alnum_boundaries(hay_bytes, abs, end) {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn replace_bounded_token_case_insensitive(
    haystack: &str,
    needle: &str,
    replacement: &str,
) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let lower_hay = haystack.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    let hay_bytes = lower_hay.as_bytes();
    let mut result = String::with_capacity(haystack.len());
    let mut idx = 0;
    while let Some(found) = lower_hay[idx..].find(&lower_needle) {
        let abs = idx + found;
        let end = abs + lower_needle.len();
        if has_non_alnum_boundaries(hay_bytes, abs, end) {
            result.push_str(&haystack[idx..abs]);
            result.push_str(replacement);
            idx = end;
        } else {
            let step = haystack[abs..].chars().next().map_or(1, char::len_utf8);
            result.push_str(&haystack[idx..abs + step]);
            idx = abs + step;
        }
    }
    result.push_str(&haystack[idx..]);
    result
}

fn replace_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_string();
    }
    let lower_hay = haystack.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    let mut result = String::with_capacity(haystack.len());
    let mut idx = 0;
    while let Some(found) = lower_hay[idx..].find(&lower_needle) {
        let abs = idx + found;
        result.push_str(&haystack[idx..abs]);
        result.push_str(replacement);
        idx = abs + lower_needle.len();
    }
    result.push_str(&haystack[idx..]);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_hostname_uses_token_boundaries_without_false_positives() {
        let cfg = SanitizerConfig {
            hostnames: vec!["box".to_string(), "mac".to_string()],
            forbidden_tokens: vec!["secret-tok".to_string()],
            ..SanitizerConfig::default()
        };

        let ok_json = serde_json::json!({
            "companion_commits": {
                "jero-arch-machine": "0123456789abcdef",
                "sandbox_mode": "peak_macs",
                "mailbox_id": "abc"
            }
        })
        .to_string();
        assert!(assert_zero_machine_leakage(&ok_json, &cfg).is_ok());

        let clean = sanitize_text(
            "metric=peak_macs host=mac ssh://box:22 node=mac.local",
            &cfg,
        );
        assert!(clean.contains("metric=peak_macs"));
        assert!(!clean.contains("host=mac"));
        assert!(!clean.contains("://box:"));
        assert!(!clean.contains("mac.local"));

        for bad in [
            serde_json::json!({ "msg": "mac" }).to_string(),
            serde_json::json!({ "msg": "host=mac" }).to_string(),
            serde_json::json!({ "msg": "ssh://box:22" }).to_string(),
            serde_json::json!({ "msg": "prefix-mac-suffix" }).to_string(),
            serde_json::json!({ "msg": "mac.local" }).to_string(),
            serde_json::json!({ "msg": "embed-secret-tok-val" }).to_string(),
        ] {
            assert!(
                matches!(
                    assert_zero_machine_leakage(&bad, &cfg),
                    Err(SchemaError::MachineLeakage { .. })
                ),
                "expected leakage error for {bad}"
            );
        }
    }
}
