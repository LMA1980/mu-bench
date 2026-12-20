//! Deterministic fidelity, perceptual `QoE`, parametric CAD/DFM, and specialized AI evaluators.
//!
//! All functions in this module are pure, `#![forbid(unsafe_code)]`, `wasm32`-compatible, and
//! deterministic so they run identically in `mu-bench-runner`, `mu-bench-web`, and Miri tests.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// Compute word error rate (`WER`) as Levenshtein word edit distance divided by reference length.
///
/// Returns `0.0` for identical non-empty token lists, `0.0` when both are empty, and `1.0` when
/// the reference is empty while the hypothesis is non-empty.
#[must_use]
pub fn compute_word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let ref_words = tokenize_words(reference);
    let hyp_words = tokenize_words(hypothesis);
    if ref_words.is_empty() {
        return if hyp_words.is_empty() { 0.0 } else { 1.0 };
    }
    let cols = hyp_words.len() + 1;
    let mut prev: Vec<usize> = (0..cols).collect();
    let mut curr = vec![0_usize; cols];

    for (i, rw) in ref_words.iter().enumerate() {
        curr[0] = i + 1;
        for (j, hw) in hyp_words.iter().enumerate() {
            let cost = usize::from(rw != hw);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    #[allow(clippy::cast_precision_loss)]
    {
        prev[hyp_words.len()] as f64 / ref_words.len() as f64
    }
}

fn tokenize_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|tok| !tok.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Compute cosine similarity between two equal-length embedding vectors (`CLIP` / `CLAP`).
///
/// Returns `None` when lengths differ, are empty, contain non-finite values, or either norm is `0`.
#[must_use]
pub fn compute_cosine_similarity(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if !xa.is_finite() || !xb.is_finite() {
            return None;
        }
        let fa = f64::from(xa);
        let fb = f64::from(xb);
        dot += fa * fb;
        norm_a += fa * fa;
        norm_b += fb * fb;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1.0e-12 {
        None
    } else {
        Some((dot / denom).clamp(-1.0, 1.0))
    }
}

/// Compute axis-aligned 2D bounding-box Intersection over Union (`[x1, y1, x2, y2]`).
#[must_use]
pub fn compute_box_iou(a: [f32; 4], b: [f32; 4]) -> f64 {
    let ax1 = f64::from(a[0].min(a[2]));
    let ay1 = f64::from(a[1].min(a[3]));
    let ax2 = f64::from(a[0].max(a[2]));
    let ay2 = f64::from(a[1].max(a[3]));
    let bx1 = f64::from(b[0].min(b[2]));
    let by1 = f64::from(b[1].min(b[3]));
    let bx2 = f64::from(b[0].max(b[2]));
    let by2 = f64::from(b[1].max(b[3]));

    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let area_a = (ax2 - ax1).max(0.0) * (ay2 - ay1).max(0.0);
    let area_b = (bx2 - bx1).max(0.0) * (by2 - by1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1.0e-12 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

/// Watertightness and manifold summary for an indexed triangle mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MeshWatertightnessReport {
    /// Total triangles evaluated.
    pub triangle_count: u32,
    /// Triangles containing repeated vertex indices.
    pub degenerate_triangles: u32,
    /// Boundary edges referenced by only 1 triangle.
    pub boundary_edges: u32,
    /// Non-manifold edges referenced by 3 or more triangles.
    pub non_manifold_edges: u32,
    /// True iff `triangle_count > 0` and all counts of defects equal `0`.
    pub is_watertight: bool,
}

/// Check indexed triangle mesh watertightness (every undirected edge has incidence == 2).
#[must_use]
pub fn evaluate_mesh_watertightness(triangles: &[[u32; 3]]) -> MeshWatertightnessReport {
    let mut edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    let mut degenerate: u32 = 0;

    for &[i0, i1, i2] in triangles {
        if i0 == i1 || i1 == i2 || i0 == i2 {
            degenerate = degenerate.saturating_add(1);
            continue;
        }
        for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
            let key = if a < b { (a, b) } else { (b, a) };
            let entry = edge_counts.entry(key).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }

    let mut boundary: u32 = 0;
    let mut non_manifold: u32 = 0;
    for count in edge_counts.into_values() {
        if count == 1 {
            boundary = boundary.saturating_add(1);
        } else if count > 2 {
            non_manifold = non_manifold.saturating_add(1);
        }
    }

    let triangle_count = u32::try_from(triangles.len()).unwrap_or(u32::MAX);
    let is_watertight = triangle_count > 0 && degenerate == 0 && boundary == 0 && non_manifold == 0;

    MeshWatertightnessReport {
        triangle_count,
        degenerate_triangles: degenerate,
        boundary_edges: boundary,
        non_manifold_edges: non_manifold,
        is_watertight,
    }
}

/// Perceptual `QoE` domain classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QoeDomain {
    /// Anime/illustration upscaling and frame interpolation (`LPIPS`, `HPSv2`, `VMAF`, edge sharpness).
    AnimeRestoration,
    /// Audio denoising/restoration/mastering (`UTMOSv2`, `Audiobox`, `LUFS` delta).
    AudioRestoration,
    /// Literary narration and preference reward (`ArmoRM`, spoiler leak count).
    Literature,
    /// Software UX (`OmniParser` a11y recall, sub-50 ms FIM/next-edit latency).
    SoftwareUx,
}

/// Count forbidden spoiler markers appearing case-insensitively in literary output.
#[must_use]
pub fn score_spoiler_leak(output: &str, forbidden_spoilers: &[&str]) -> u32 {
    let lower = output.to_ascii_lowercase();
    let mut leaks: u32 = 0;
    for marker in forbidden_spoilers {
        let m = marker.trim().to_ascii_lowercase();
        if !m.is_empty() && lower.contains(&m) {
            leaks = leaks.saturating_add(1);
        }
    }
    leaks
}

/// Compute absolute integrated loudness deviation (`|measured_lufs - target_lufs|`).
#[must_use]
pub fn score_lufs_delta(target_lufs: f64, measured_lufs: f64) -> Option<f64> {
    if target_lufs.is_finite() && measured_lufs.is_finite() {
        Some((measured_lufs - target_lufs).abs())
    } else {
        None
    }
}

/// Compute 95th-percentile Fill-in-the-Middle / next-edit latency in milliseconds (`< 50 ms` gate).
#[must_use]
pub fn score_fim_latency_p95_ms(samples_ms: &[f64]) -> Option<f64> {
    let mut valid: Vec<f64> = samples_ms
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .collect();
    if valid.is_empty() {
        return None;
    }
    valid.sort_by(f64::total_cmp);
    if valid.len() == 1 {
        return Some(valid[0]);
    }
    #[allow(clippy::cast_precision_loss)]
    let pos = 0.95 * ((valid.len() - 1) as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = pos.floor() as usize;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let hi = pos.ceil() as usize;
    if lo == hi {
        Some(valid[lo])
    } else {
        #[allow(clippy::cast_precision_loss)]
        let frac = pos - (lo as f64);
        Some(valid[lo] + frac * (valid[hi] - valid[lo]))
    }
}

/// Compute recall of expected accessibility / UI control identifiers (`OmniParser` a11y audit).
#[must_use]
pub fn score_a11y_recall(ground_truth_ids: &[&str], detected_ids: &[&str]) -> f64 {
    let expected: BTreeSet<String> = ground_truth_ids
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if expected.is_empty() {
        return 1.0;
    }
    let found: BTreeSet<String> = detected_ids
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let hits = expected.intersection(&found).count();
    #[allow(clippy::cast_precision_loss)]
    {
        hits as f64 / expected.len() as f64
    }
}

/// Structured cleanliness report parsed from an `OpenSCAD` compiler log.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CadDfmLogReport {
    /// Count of `WARNING:` lines.
    pub warning_count: u32,
    /// Count of `ERROR:` lines.
    pub error_count: u32,
    /// Count of `DEPRECATED:` lines.
    pub deprecation_count: u32,
    /// Whether the log references a fallback to legacy CGAL instead of Manifold.
    pub cgal_fallback_detected: bool,
    /// True iff zero warnings, zero errors, zero deprecations, and no CGAL fallback.
    pub is_clean: bool,
}

/// Inspect an `OpenSCAD` CLI log for zero warnings, errors, deprecations, and Manifold compliance.
#[must_use]
pub fn check_openscad_log_clean(log: &str) -> CadDfmLogReport {
    let mut warning_count: u32 = 0;
    let mut error_count: u32 = 0;
    let mut deprecation_count: u32 = 0;
    let mut cgal_fallback_detected = false;

    for line in log.lines() {
        let up = line.trim().to_ascii_uppercase();
        if up.starts_with("WARNING:") || up.contains("WARNING:") {
            warning_count = warning_count.saturating_add(1);
        }
        if up.starts_with("ERROR:") || up.contains("ERROR:") {
            error_count = error_count.saturating_add(1);
        }
        if up.starts_with("DEPRECATED:") || up.contains("DEPRECATED:") {
            deprecation_count = deprecation_count.saturating_add(1);
        }
        if up.contains("FALLING BACK TO CGAL") || up.contains("MANIFOLD NOT AVAILABLE") {
            cgal_fallback_detected = true;
        }
    }

    let is_clean =
        warning_count == 0 && error_count == 0 && deprecation_count == 0 && !cgal_fallback_detected;

    CadDfmLogReport {
        warning_count,
        error_count,
        deprecation_count,
        cgal_fallback_detected,
        is_clean,
    }
}

/// Geometric and kinematic DFM measurements for a compiled parametric CAD assembly.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CadMeshMetrics {
    /// Whether the exported mesh is Manifold and watertight.
    pub is_manifold: bool,
    /// Count of non-manifold or boundary edges.
    pub non_manifold_edges: u32,
    /// Minimum measured wall thickness in millimeters.
    pub min_wall_mm: f64,
    /// Fraction (`0.0..=1.0`) of downward-facing triangles exceeding `45 deg` overhang.
    pub overhang_gt45_ratio: f64,
    /// Intersection volume in `mm^3` at `0 deg` articulation.
    pub intersection_vol_0deg_mm3: f64,
    /// Intersection volume in `mm^3` at `45 deg` articulation.
    pub intersection_vol_45deg_mm3: f64,
    /// Intersection volume in `mm^3` at `90 deg` articulation.
    pub intersection_vol_90deg_mm3: f64,
}

/// Deterministic pass/fail verdict produced by [`evaluate_cad_dfm`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct CadDfmVerdict {
    /// Parsed `OpenSCAD` compiler log report.
    pub log_report: CadDfmLogReport,
    /// Passed Manifold check (`is_manifold && non_manifold_edges == 0`).
    pub manifold_ok: bool,
    /// Passed minimum wall thickness check.
    pub wall_ok: bool,
    /// Passed `>45 deg` overhang ratio check.
    pub overhang_ok: bool,
    /// Passed zero-interference checks across `0/45/90 deg`.
    pub interference_ok: bool,
    /// Composite pass flag across all DFM gates.
    pub passed: bool,
}

/// Evaluate a parametric CAD build against deterministic `OpenSCAD` Manifold and DFM gates.
#[must_use]
pub fn evaluate_cad_dfm(
    metrics: &CadMeshMetrics,
    openscad_log: &str,
    min_wall_mm: f64,
    max_overhang_ratio: f64,
) -> CadDfmVerdict {
    const EPS_VOL: f64 = 1.0e-6;
    let log_report = check_openscad_log_clean(openscad_log);
    let manifold_ok = metrics.is_manifold && metrics.non_manifold_edges == 0;
    let wall_ok = metrics.min_wall_mm.is_finite() && metrics.min_wall_mm >= min_wall_mm;
    let overhang_ok = metrics.overhang_gt45_ratio.is_finite()
        && metrics.overhang_gt45_ratio >= 0.0
        && metrics.overhang_gt45_ratio <= max_overhang_ratio;
    let interference_ok = [
        metrics.intersection_vol_0deg_mm3,
        metrics.intersection_vol_45deg_mm3,
        metrics.intersection_vol_90deg_mm3,
    ]
    .into_iter()
    .all(|v| v.is_finite() && (0.0..=EPS_VOL).contains(&v));
    let passed = log_report.is_clean && manifold_ok && wall_ok && overhang_ok && interference_ok;

    CadDfmVerdict {
        log_report,
        manifold_ok,
        wall_ok,
        overhang_ok,
        interference_ok,
        passed,
    }
}

/// Parsed bounding box and triangle count extracted from an ASCII or binary STL artifact.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StlMeshSummary {
    /// Total triangles parsed.
    pub triangle_count: u32,
    /// Minimum `[x, y, z]` corner.
    pub bbox_min: [f32; 3],
    /// Maximum `[x, y, z]` corner.
    pub bbox_max: [f32; 3],
}

/// Validate an ASCII or binary STL byte payload and extract triangle count + bounding box.
///
/// # Errors
/// Returns a static diagnostic string when the payload is truncated or contains non-finite values.
pub fn summarize_stl_bytes(bytes: &[u8]) -> Result<StlMeshSummary, &'static str> {
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        let expected_len = 84_usize.saturating_add(tri_count.saturating_mul(50));
        if tri_count > 0 && expected_len == bytes.len() {
            return parse_binary_stl(&bytes[84..], tri_count);
        }
    }
    let text = core::str::from_utf8(bytes).map_err(|_| "invalid binary or non-UTF8 ASCII STL")?;
    if !text.trim_start().starts_with("solid") {
        return Err("missing ASCII STL solid header");
    }
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    let mut tri_count: u32 = 0;
    let mut verts_seen: u32 = 0;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("vertex") {
            let mut parts = rest.split_whitespace();
            let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next()) else {
                return Err("malformed ASCII STL vertex");
            };
            let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
            else {
                return Err("non-numeric ASCII STL vertex");
            };
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("non-finite ASCII STL vertex");
            }
            for (axis, v) in [x, y, z].into_iter().enumerate() {
                min_v[axis] = min_v[axis].min(v);
                max_v[axis] = max_v[axis].max(v);
            }
            verts_seen = verts_seen.saturating_add(1);
        } else if trimmed.starts_with("endfacet") {
            tri_count = tri_count.saturating_add(1);
        }
    }
    if tri_count == 0 || verts_seen == 0 {
        return Err("ASCII STL contains zero facets");
    }
    Ok(StlMeshSummary {
        triangle_count: tri_count,
        bbox_min: min_v,
        bbox_max: max_v,
    })
}

fn parse_binary_stl(data: &[u8], tri_count: usize) -> Result<StlMeshSummary, &'static str> {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for t in 0..tri_count {
        let base = t * 50;
        for v_idx in 0..3 {
            let off = base + 12 + v_idx * 12;
            let x = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            let y =
                f32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
            let z =
                f32::from_le_bytes([data[off + 8], data[off + 9], data[off + 10], data[off + 11]]);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("non-finite binary STL vertex");
            }
            for (axis, val) in [x, y, z].into_iter().enumerate() {
                min_v[axis] = min_v[axis].min(val);
                max_v[axis] = max_v[axis].max(val);
            }
        }
    }
    Ok(StlMeshSummary {
        triangle_count: u32::try_from(tri_count).unwrap_or(u32::MAX),
        bbox_min: min_v,
        bbox_max: max_v,
    })
}

/// Compute 95th-percentile `SE(3)` step-to-step control jitter magnitude for VLA robotics actions.
#[must_use]
pub fn compute_se3_jitter_p95(step_deltas: &[[f64; 6]]) -> Option<f64> {
    let mut norms = Vec::with_capacity(step_deltas.len());
    for delta in step_deltas {
        if !delta.iter().all(|v| v.is_finite()) {
            continue;
        }
        let sq: f64 = delta.iter().map(|v| v * v).sum();
        norms.push(sq.sqrt());
    }
    score_fim_latency_p95_ms(&norms)
}

/// Check real-time avatar frame-sync latency (`LivePortrait` `< 40 ms` gate).
#[must_use]
pub fn evaluate_avatar_sync_latency_ms(p95_ms: f64) -> bool {
    p95_ms.is_finite() && (0.0..40.0).contains(&p95_ms)
}

/// Compute CIEDE2000 (`DeltaE00`) perceptual color difference between two CIE `L*a*b*` triples.
///
/// Uses unit parametric weighting factors (`kL = kC = kH = 1.0`).
#[must_use]
pub fn compute_ciede2000(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);

    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let c_bar = f64::midpoint(c1, c2);
    let c_bar_7 = c_bar.powi(7);
    let twenty_five_7 = 25.0_f64.powi(7);
    let g = 0.5 * (1.0 - (c_bar_7 / (c_bar_7 + twenty_five_7)).sqrt());

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = a1p.hypot(b1);
    let c2p = a2p.hypot(b2);

    let h1p = hue_angle_deg(b1, a1p);
    let h2p = hue_angle_deg(b2, a2p);

    let dlp = l2 - l1;
    let dcp = c2p - c1p;

    let dhp_deg = if c1p * c2p == 0.0 {
        0.0
    } else if (h2p - h1p).abs() <= 180.0 {
        h2p - h1p
    } else if h2p - h1p > 180.0 {
        (h2p - h1p) - 360.0
    } else {
        (h2p - h1p) + 360.0
    };
    let dhp = 2.0 * (c1p * c2p).sqrt() * (dhp_deg.to_radians() * 0.5).sin();

    let lbp = f64::midpoint(l1, l2);
    let cbp = f64::midpoint(c1p, c2p);
    let hbp = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        f64::midpoint(h1p, h2p)
    } else if h1p + h2p < 360.0 {
        0.5 * (h1p + h2p + 360.0)
    } else {
        0.5 * (h1p + h2p - 360.0)
    };

    let t = 1.0 - 0.17 * (hbp - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hbp).to_radians().cos()
        + 0.32 * (3.0 * hbp + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hbp - 63.0).to_radians().cos();

    let d_theta = 30.0 * (-((hbp - 275.0) / 25.0).powi(2)).exp();
    let cbp_7 = cbp.powi(7);
    let r_c = 2.0 * (cbp_7 / (cbp_7 + twenty_five_7)).sqrt();
    let lbp_50_sq = (lbp - 50.0).powi(2);
    let s_l = 1.0 + (0.015 * lbp_50_sq) / (20.0 + lbp_50_sq).sqrt();
    let s_c = 1.0 + 0.045 * cbp;
    let s_h = 1.0 + 0.015 * cbp * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let term_l = dlp / s_l;
    let term_c = dcp / s_c;
    let term_h = dhp / s_h;
    (term_l * term_l + term_c * term_c + term_h * term_h + r_t * term_c * term_h)
        .max(0.0)
        .sqrt()
}

fn hue_angle_deg(y: f64, x: f64) -> f64 {
    if y == 0.0 && x == 0.0 {
        0.0
    } else {
        let deg = y.atan2(x).to_degrees();
        if deg < 0.0 { deg + 360.0 } else { deg }
    }
}

/// Compute watermark bit-error rate (`AudioSeal` / `WAM`) across equal-length bit slices.
#[must_use]
pub fn compute_watermark_bit_error_rate(expected_bits: &[u8], decoded_bits: &[u8]) -> Option<f64> {
    if expected_bits.is_empty() || expected_bits.len() != decoded_bits.len() {
        return None;
    }
    let errors = expected_bits
        .iter()
        .zip(decoded_bits.iter())
        .filter(|(e, d)| (**e != 0) != (**d != 0))
        .count();
    #[allow(clippy::cast_precision_loss)]
    {
        Some(errors as f64 / expected_bits.len() as f64)
    }
}

/// Compute Equal Error Rate (`AASIST` anti-spoofing EER) where `FAR == FRR`.
///
/// Higher scores indicate bona fide/genuine samples; lower scores indicate spoofed samples.
#[must_use]
pub fn compute_equal_error_rate(genuine_scores: &[f64], spoof_scores: &[f64]) -> Option<f64> {
    if genuine_scores.is_empty() || spoof_scores.is_empty() {
        return None;
    }
    let mut thresholds: Vec<f64> = genuine_scores
        .iter()
        .chain(spoof_scores.iter())
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if thresholds.is_empty() {
        return None;
    }
    thresholds.sort_by(f64::total_cmp);
    thresholds.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-12);

    let mut best_diff = f64::INFINITY;
    let mut best_eer = 1.0_f64;
    #[allow(clippy::cast_precision_loss)]
    let n_gen = genuine_scores.len() as f64;
    #[allow(clippy::cast_precision_loss)]
    let n_spf = spoof_scores.len() as f64;

    for thr in thresholds {
        let false_reject_cnt = genuine_scores.iter().filter(|&&s| s < thr).count();
        let false_accept_cnt = spoof_scores.iter().filter(|&&s| s >= thr).count();
        #[allow(clippy::cast_precision_loss)]
        let frr = false_reject_cnt as f64 / n_gen;
        #[allow(clippy::cast_precision_loss)]
        let far = false_accept_cnt as f64 / n_spf;
        let diff = (far - frr).abs();
        if diff < best_diff {
            best_diff = diff;
            best_eer = f64::midpoint(far, frr);
        }
    }
    Some(best_eer.clamp(0.0, 1.0))
}

/// Compute 3D volumetric Dice coefficient (`MedSAM` binary segmentation overlap).
#[must_use]
pub fn compute_volumetric_dice(pred_mask: &[bool], gt_mask: &[bool]) -> Option<f64> {
    if pred_mask.is_empty() || pred_mask.len() != gt_mask.len() {
        return None;
    }
    let mut inter: usize = 0;
    let mut pred_pos: usize = 0;
    let mut gt_pos: usize = 0;
    for (&p, &g) in pred_mask.iter().zip(gt_mask.iter()) {
        if p {
            pred_pos += 1;
        }
        if g {
            gt_pos += 1;
        }
        if p && g {
            inter += 1;
        }
    }
    let denom = pred_pos + gt_pos;
    if denom == 0 {
        Some(1.0)
    } else {
        #[allow(clippy::cast_precision_loss)]
        {
            Some((2.0 * inter as f64) / denom as f64)
        }
    }
}

/// Compute ROC `AUROC` via rank-sum Mann-Whitney U (`BIOT` biosignal classifier evaluation).
#[must_use]
pub fn compute_roc_auroc(scores: &[f64], labels: &[bool]) -> Option<f64> {
    if scores.is_empty() || scores.len() != labels.len() {
        return None;
    }
    let mut paired: Vec<(f64, bool)> = scores
        .iter()
        .copied()
        .zip(labels.iter().copied())
        .filter(|(s, _)| s.is_finite())
        .collect();
    let n_pos = paired.iter().filter(|(_, l)| *l).count();
    let n_neg = paired.len().saturating_sub(n_pos);
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    paired.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut rank_sum_pos = 0.0_f64;
    let mut idx = 0_usize;
    while idx < paired.len() {
        let mut end = idx + 1;
        while end < paired.len() && (paired[end].0 - paired[idx].0).abs() <= 1.0e-12 {
            end += 1;
        }
        // Average 1-based rank across tie group.
        #[allow(clippy::cast_precision_loss)]
        let avg_rank = f64::midpoint((idx + 1) as f64, end as f64);
        let pos_in_group = paired[idx..end].iter().filter(|(_, l)| *l).count();
        #[allow(clippy::cast_precision_loss)]
        {
            rank_sum_pos += pos_in_group as f64 * avg_rank;
        }
        idx = end;
    }
    #[allow(clippy::cast_precision_loss)]
    let u = rank_sum_pos - (n_pos as f64 * (n_pos as f64 + 1.0) * 0.5);
    #[allow(clippy::cast_precision_loss)]
    {
        Some((u / (n_pos as f64 * n_neg as f64)).clamp(0.0, 1.0))
    }
}

/// Compute abstention fraction for predictions whose confidence falls below `threshold`.
#[must_use]
pub fn compute_abstention_rate(confidences: &[f64], threshold: f64) -> Option<f64> {
    if confidences.is_empty() || !threshold.is_finite() {
        return None;
    }
    let abstained = confidences
        .iter()
        .filter(|c| !c.is_finite() || **c < threshold)
        .count();
    #[allow(clippy::cast_precision_loss)]
    {
        Some(abstained as f64 / confidences.len() as f64)
    }
}

/// Compute Brier score calibration error (`AKT` / `FSRS` learner recall probabilities).
#[must_use]
pub fn compute_brier_score(probs: &[f64], outcomes: &[bool]) -> Option<f64> {
    if probs.is_empty() || probs.len() != outcomes.len() {
        return None;
    }
    let mut sum = 0.0_f64;
    for (&p, &y) in probs.iter().zip(outcomes.iter()) {
        if !p.is_finite() {
            return None;
        }
        let target = if y { 1.0 } else { 0.0 };
        let diff = p.clamp(0.0, 1.0) - target;
        sum += diff * diff;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        Some(sum / probs.len() as f64)
    }
}

/// Compute binary cross-entropy log-loss (`AKT` / `FSRS` recall calibration).
#[must_use]
pub fn compute_log_loss(probs: &[f64], outcomes: &[bool]) -> Option<f64> {
    const EPS: f64 = 1.0e-7;
    if probs.is_empty() || probs.len() != outcomes.len() {
        return None;
    }
    let mut sum = 0.0_f64;
    for (&p, &y) in probs.iter().zip(outcomes.iter()) {
        if !p.is_finite() {
            return None;
        }
        let pc = p.clamp(EPS, 1.0 - EPS);
        sum += if y { -pc.ln() } else { -(1.0 - pc).ln() };
    }
    #[allow(clippy::cast_precision_loss)]
    {
        Some(sum / probs.len() as f64)
    }
}

/// Compute multi-spectral semantic segmentation mean `IoU` across classes present in ground truth or prediction.
#[must_use]
pub fn compute_multispectral_miou(
    pred_classes: &[u32],
    gt_classes: &[u32],
    num_classes: u32,
) -> Option<f64> {
    if pred_classes.is_empty() || pred_classes.len() != gt_classes.len() || num_classes == 0 {
        return None;
    }
    let n_cls = num_classes as usize;
    let mut inter = vec![0_usize; n_cls];
    let mut union = vec![0_usize; n_cls];
    for (&p, &g) in pred_classes.iter().zip(gt_classes.iter()) {
        let pi = p as usize;
        let gi = g as usize;
        if pi >= n_cls || gi >= n_cls {
            return None;
        }
        if pi == gi {
            inter[pi] += 1;
            union[pi] += 1;
        } else {
            union[pi] += 1;
            union[gi] += 1;
        }
    }
    let mut sum_iou = 0.0_f64;
    let mut active_classes: usize = 0;
    for c in 0..n_cls {
        if union[c] > 0 {
            #[allow(clippy::cast_precision_loss)]
            {
                sum_iou += inter[c] as f64 / union[c] as f64;
            }
            active_classes += 1;
        }
    }
    if active_classes == 0 {
        None
    } else {
        #[allow(clippy::cast_precision_loss)]
        {
            Some(sum_iou / active_classes as f64)
        }
    }
}

/// Compute percentage optimality gap `((candidate - optimal) / optimal) * 100.0` (`VRP` / print-bed nesting).
#[must_use]
pub fn compute_optimality_gap_pct(candidate_cost: f64, optimal_cost: f64) -> Option<f64> {
    if !candidate_cost.is_finite() || !optimal_cost.is_finite() || optimal_cost <= 1.0e-12 {
        return None;
    }
    Some(((candidate_cost - optimal_cost) / optimal_cost) * 100.0)
}

/// Compute empirical conformal prediction coverage and verify `coverage >= 1.0 - alpha`.
#[must_use]
pub fn compute_conformal_coverage(in_set: &[bool], alpha: f64) -> Option<(f64, bool)> {
    if in_set.is_empty() || !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return None;
    }
    let covered = in_set.iter().filter(|&&hit| hit).count();
    #[allow(clippy::cast_precision_loss)]
    let coverage = covered as f64 / in_set.len() as f64;
    Some((coverage, coverage + 1.0e-9 >= (1.0 - alpha)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_fidelity_helpers_work_under_miri() {
        assert!((compute_word_error_rate("the cat sat", "the cat sat")).abs() < 1e-9);
        assert!(
            (compute_word_error_rate("the quick brown fox", "the fast brown fox") - 0.25).abs()
                < 1e-9
        );
        let sim = compute_cosine_similarity(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).unwrap();
        assert!((sim - 1.0).abs() < 1e-6);
        assert!(
            compute_cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])
                .unwrap()
                .abs()
                < 1e-6
        );
        assert!(
            (compute_box_iou([0.0, 0.0, 2.0, 2.0], [1.0, 0.0, 3.0, 2.0]) - (1.0 / 3.0)).abs()
                < 1e-6
        );

        // Closed tetrahedron is watertight; missing a face is not.
        let tetra = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]];
        assert!(evaluate_mesh_watertightness(&tetra).is_watertight);
        let open = [[0, 1, 2], [0, 2, 3], [0, 3, 1]];
        let open_rep = evaluate_mesh_watertightness(&open);
        assert!(!open_rep.is_watertight);
        assert_eq!(open_rep.boundary_edges, 3);
    }

    #[test]
    fn qoe_and_cad_dfm_gates_work_under_miri() {
        assert_eq!(
            score_spoiler_leak("A quiet harbor scene.", &["the butler did it"]),
            0
        );
        assert_eq!(
            score_spoiler_leak("Reveal: the butler did it!", &["the butler did it"]),
            1
        );
        assert!((score_lufs_delta(-14.0, -13.2).unwrap() - 0.8).abs() < 1e-9);
        assert!(score_fim_latency_p95_ms(&[12.0, 18.0, 24.0, 35.0, 42.0]).unwrap() < 50.0);
        assert!((score_a11y_recall(&["submit", "cancel"], &["SUBMIT", "menu"]) - 0.5).abs() < 1e-9);

        let clean_log = "Geometries in cache: 2\nManifold: top-level object valid.\n";
        let good_mesh = CadMeshMetrics {
            is_manifold: true,
            non_manifold_edges: 0,
            min_wall_mm: 2.0,
            overhang_gt45_ratio: 0.08,
            intersection_vol_0deg_mm3: 0.0,
            intersection_vol_45deg_mm3: 0.0,
            intersection_vol_90deg_mm3: 0.0,
        };
        assert!(evaluate_cad_dfm(&good_mesh, clean_log, 1.6, 0.15).passed);

        let bad_log = "WARNING: Object may not be a valid 2-manifold\n";
        let bad_mesh = CadMeshMetrics {
            intersection_vol_45deg_mm3: 1.2,
            ..good_mesh
        };
        let bad_verdict = evaluate_cad_dfm(&bad_mesh, bad_log, 1.6, 0.15);
        assert!(!bad_verdict.passed);
        assert!(!bad_verdict.log_report.is_clean);
        assert!(!bad_verdict.interference_ok);

        let ascii_stl = b"solid tri\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid tri\n";
        let summary = summarize_stl_bytes(ascii_stl).expect("ascii stl");
        assert_eq!(summary.triangle_count, 1);
        assert!((summary.bbox_max[0] - 1.0).abs() < 1e-6);

        let mut bin_stl = vec![0_u8; 84 + 50];
        bin_stl[80..84].copy_from_slice(&1_u32.to_le_bytes());
        bin_stl[96..100].copy_from_slice(&2.5_f32.to_le_bytes()); // v0.x
        let bsum = summarize_stl_bytes(&bin_stl).expect("bin stl");
        assert_eq!(bsum.triangle_count, 1);
        assert!((bsum.bbox_max[0] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn specialized_domain_evaluators_work_under_miri() {
        let jitter = compute_se3_jitter_p95(&[
            [0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0, 0.0, 0.0, 0.0],
        ])
        .unwrap();
        assert!(jitter < 0.05);
        assert!(evaluate_avatar_sync_latency_ms(32.5));
        assert!(!evaluate_avatar_sync_latency_ms(41.0));

        assert!(compute_ciede2000([50.0, 2.6772, -79.7751], [50.0, 2.6772, -79.7751]).abs() < 1e-9);
        let de = compute_ciede2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]);
        assert!((de - 2.0425).abs() < 0.02);

        let ber = compute_watermark_bit_error_rate(&[1, 0, 1, 1], &[1, 0, 0, 1]).unwrap();
        assert!((ber - 0.25).abs() < 1e-9);

        let eer = compute_equal_error_rate(&[0.9, 0.8, 0.7], &[0.1, 0.2, 0.3]).unwrap();
        assert!(eer < 0.2);

        let dice =
            compute_volumetric_dice(&[true, true, false, false], &[true, false, false, false])
                .unwrap();
        assert!((dice - (2.0 / 3.0)).abs() < 1e-6);

        let auroc = compute_roc_auroc(&[0.9, 0.7, 0.3, 0.1], &[true, true, false, false]).unwrap();
        assert!((auroc - 1.0).abs() < 1e-9);

        assert!(
            (compute_abstention_rate(&[0.9, 0.4, 0.2], 0.5).unwrap() - (2.0 / 3.0)).abs() < 1e-6
        );
        assert!(compute_brier_score(&[0.9, 0.1], &[true, false]).unwrap() < 0.02);
        assert!(compute_log_loss(&[0.9, 0.1], &[true, false]).unwrap() < 0.12);

        let miou = compute_multispectral_miou(&[0, 1, 1, 0], &[0, 1, 0, 0], 2).unwrap();
        assert!((miou - f64::midpoint(2.0 / 3.0, 0.5)).abs() < 1e-6);

        let gap = compute_optimality_gap_pct(104.0, 100.0).unwrap();
        assert!((gap - 4.0).abs() < 1e-9);

        let (cov, ok) = compute_conformal_coverage(&[true, true, true, true, false], 0.2).unwrap();
        assert!((cov - 0.8).abs() < 1e-9);
        assert!(ok);
        let (_, bad) = compute_conformal_coverage(&[true, true, false, false], 0.1).unwrap();
        assert!(!bad);
    }
}
