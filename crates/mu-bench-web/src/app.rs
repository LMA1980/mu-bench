//! Leptos 0.8 CSR interactive application for `mu-bench-web`.

use std::cell::RefCell;
use std::collections::BTreeSet;

use gloo_net::http::Request;
use leptos::prelude::*;
use mu_bench_schema::{
    BatchIndex, BatchProgressReport, BatchReport, CellProgressStatus, FilterState,
    HardwareTargetSummary, ModelModality, ReviewArtifactKind, ReviewArtifactRef,
    RuntimeModelResult, StatusFilter, VerificationMetrics, compute_regression_report,
    export_results_csv, render_reproduce_commands,
};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::Closure;
use wasm_bindgen_futures::spawn_local;

use crate::view_model::{
    PortalTab, ProgressRowFilter, artifact_data_url, bar_pct, build_challenge_issue_url,
    clamp_split_pct, collect_qoe_badges, compute_batch_overview, compute_capability_matrix,
    compute_runtime_kpis, filter_comparison, filter_progress_matrix, format_dfm_badge,
    format_duration_ms, format_pillar_summary, format_pipeline_sub_stages,
    format_primary_throughput, format_stl_diff_summary, format_z_slice_label, has_eval_outputs,
    progress_badge, project_3d_points_svg, resolve_eval_review_rows, should_refresh_results,
    status_badge, summarize_active_execution, transition_badge,
};

type IntervalEntry = (i32, Closure<dyn FnMut()>);

thread_local! {
    static PROGRESS_POLLER: RefCell<Option<IntervalEntry>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct LiveRefreshSignals {
    progress: ReadSignal<Option<BatchProgressReport>>,
    set_progress: WriteSignal<Option<BatchProgressReport>>,
    report: ReadSignal<Option<BatchReport>>,
    set_report: WriteSignal<Option<BatchReport>>,
    set_index: WriteSignal<Option<BatchIndex>>,
    set_filter: WriteSignal<FilterState>,
}

async fn fetch_json<T: serde::de::DeserializeOwned>(url: &str) -> Result<T, String> {
    let resp = Request::get(url)
        .cache(web_sys::RequestCache::NoStore)
        .send()
        .await
        .map_err(|e| format!("Network error fetching {url}: {e}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} fetching {url}", resp.status()));
    }
    resp.json::<T>()
        .await
        .map_err(|e| format!("JSON decode error for {url}: {e}"))
}

async fn refresh_active_batch(batch_id: String, force_results: bool, sigs: LiveRefreshSignals) {
    let prev_finished = sigs
        .progress
        .get_untracked()
        .map_or(0, |p| p.finished_cells);
    let (have_results, have_runtimes, prev_generated_at) = sigs
        .report
        .get_untracked()
        .map_or((0, 0, String::new()), |r| {
            (r.results.len(), r.runtimes.len(), r.generated_at_utc)
        });
    let p_url = format!("/data/batches/{batch_id}/progress.json");
    let need_results = if let Ok(prog) = fetch_json::<BatchProgressReport>(&p_url).await {
        let need = force_results
            || should_refresh_results(&prog, prev_finished, have_results, have_runtimes);
        sigs.set_progress.set(Some(prog));
        need
    } else {
        force_results
    };

    if need_results {
        let r_url = format!("/data/batches/{batch_id}/results.json");
        if let Ok(rep) = fetch_json::<BatchReport>(&r_url).await {
            let changed = force_results
                || rep.results.len() != have_results
                || rep.runtimes.len() != have_runtimes
                || rep.generated_at_utc != prev_generated_at;
            if changed {
                if have_runtimes == 0
                    && !rep.runtimes.is_empty()
                    && read_query_param("runtimes").is_none()
                {
                    sigs.set_filter.update(|f| {
                        for rt in &rep.runtimes {
                            f.selected_runtimes.insert(rt.runtime_id.clone());
                        }
                    });
                }
                sigs.set_report.set(Some(rep));
            }
        }
        if let Ok(idx) = fetch_json::<BatchIndex>("/data/batches/index.json").await {
            sigs.set_index.set(Some(idx));
        }
    }
}

async fn fetch_batch_report_and_progress(
    batch_id: &str,
) -> Result<(BatchReport, BatchProgressReport, bool), String> {
    let results_url = format!("/data/batches/{batch_id}/results.json");
    let progress_url = format!("/data/batches/{batch_id}/progress.json");
    match fetch_json::<BatchReport>(&results_url).await {
        Ok(rep) => {
            let prog = match fetch_json::<BatchProgressReport>(&progress_url).await {
                Ok(p) => p,
                Err(_) => BatchProgressReport::from_batch_report(&rep),
            };
            Ok((rep, prog, true))
        }
        Err(err) => match fetch_json::<BatchProgressReport>(&progress_url).await {
            Ok(prog) => {
                let placeholder = BatchReport {
                    schema_version: prog.schema_version.clone(),
                    batch_id: prog.batch_id.clone(),
                    generated_at_utc: prog.updated_at_utc.clone(),
                    hardware_target: HardwareTargetSummary::default(),
                    runtimes: Vec::new(),
                    models: Vec::new(),
                    eval_suite: Vec::new(),
                    modality_eval_suite: Vec::new(),
                    results: Vec::new(),
                };
                Ok((placeholder, prog, false))
            }
            Err(_) => Err(err),
        },
    }
}

fn read_query_param(key: &str) -> Option<String> {
    let window = web_sys::window()?;
    let search = window.location().search().ok()?;
    let trimmed = search.strip_prefix('?').unwrap_or(&search);
    for pair in trimmed.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key && !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

fn sync_url_query(
    batch: &str,
    compare: Option<&str>,
    runtimes: &BTreeSet<String>,
    tab: PortalTab,
    modality: Option<ModelModality>,
) {
    if let Some(window) = web_sys::window() {
        if let Ok(history) = window.history() {
            let mut params = vec![format!("batch={batch}")];
            if let Some(cmp) = compare {
                if !cmp.is_empty() {
                    params.push(format!("compare={cmp}"));
                }
            }
            if !runtimes.is_empty() {
                let joined: Vec<&str> = runtimes.iter().map(String::as_str).collect();
                params.push(format!("runtimes={}", joined.join(",")));
            }
            if let Some(m) = modality {
                params.push(format!("modality={}", m.as_str()));
            }
            if tab != PortalTab::Stages {
                params.push(format!("tab={}", tab.as_query_str()));
            }
            let new_url = format!("?{}", params.join("&"));
            let _ =
                history.replace_state_with_url(&wasm_bindgen::JsValue::NULL, "", Some(&new_url));
        }
    }
}

fn copy_to_clipboard(text: &str) {
    if let Some(window) = web_sys::window() {
        let clipboard = window.navigator().clipboard();
        let _ = clipboard.write_text(text);
    }
}

fn format_opt_pct(val: Option<f64>) -> String {
    val.map_or_else(|| "—".to_string(), |v| format!("{v:.1}%"))
}

fn render_overview_strip(rows: &[RuntimeModelResult]) -> AnyView {
    let ov = compute_batch_overview(rows);
    let mean_str = format_opt_pct(ov.mean_accuracy_pct);
    let med_str = format_opt_pct(ov.median_accuracy_pct);
    let det_str = if ov.verified_cells > 0 {
        format!("{}/{}", ov.deterministic_cells, ov.verified_cells)
    } else {
        "—".to_string()
    };
    view! {
        <section class="overview-strip">
            <div class="overview-card">
                <span class="overview-lbl">"Execution Success"</span>
                <strong class="overview-val">{format!("{}/{} · {:.1}%", ov.supported_cells, ov.evaluated_cells, ov.success_rate_pct)}</strong>
                <span class="overview-sub">{format!("{} refused / skipped / error", ov.refused_or_failed_cells)}</span>
            </div>
            <div class="overview-card">
                <span class="overview-lbl">"Mean Answer Accuracy"</span>
                <strong class="overview-val">{mean_str}</strong>
                <span class="overview-sub">{format!("across {} scored runs", ov.scored_cells)}</span>
            </div>
            <div class="overview-card">
                <span class="overview-lbl">"Median Answer Accuracy"</span>
                <strong class="overview-val">{med_str}</strong>
                <span class="overview-sub">"5-pillar composite (0–100%)"</span>
            </div>
            <div class="overview-card">
                <span class="overview-lbl">"Greedy Determinism (T=0)"</span>
                <strong class="overview-val">{det_str}</strong>
                <span class="overview-sub">"repeatable token output"</span>
            </div>
        </section>
    }
    .into_any()
}

fn render_accuracy_cell(
    result: &RuntimeModelResult,
    expanded_evals: ReadSignal<BTreeSet<(String, String, String)>>,
    set_expanded_evals: WriteSignal<BTreeSet<(String, String, String)>>,
) -> AnyView {
    let Some(v) = result.verification.as_ref() else {
        return view! { <span class="cell-sub">"—"</span> }.into_any();
    };
    let det_note = if v.deterministic {
        format!("✓ T=0 ({}×)", v.repeats)
    } else {
        format!("⚠ non-det ({}×)", v.repeats)
    };
    let review_btn = render_review_toggle_button(result, expanded_evals, set_expanded_evals);
    let Some(acc) = v.answer_accuracy_pct() else {
        return view! {
            <div class="cell-sub">"—"</div>
            <div class="cell-sub">{det_note}</div>
            {review_btn}
        }
        .into_any();
    };
    let score_line = match (v.eval_items_passed, v.eval_items_total) {
        (Some(p), Some(t)) if t > 0 => format!("{acc:.1}% ({p}/{t})"),
        _ => format!("{acc:.1}%"),
    };
    let pct_w = bar_pct(acc, 100.0);
    let pillar_line = format_pillar_summary(v);
    view! {
        <div class="cell-main">{score_line}</div>
        <div class="bar-track"><div class="bar-fill accuracy" style=format!("width: {pct_w:.1}%")></div></div>
        {pillar_line.map(|(compact, tip)| view! { <div class="cell-sub" title=tip>{compact}</div> })}
        <div class="cell-sub">{det_note}</div>
        {review_btn}
    }
    .into_any()
}

fn cell_review_key(result: &RuntimeModelResult) -> (String, String, String) {
    (
        result.model_id.clone(),
        result.runtime_id.clone(),
        result.profile_id.clone(),
    )
}

fn render_review_toggle_button(
    result: &RuntimeModelResult,
    expanded_evals: ReadSignal<BTreeSet<(String, String, String)>>,
    set_expanded_evals: WriteSignal<BTreeSet<(String, String, String)>>,
) -> Option<AnyView> {
    if !has_eval_outputs(result) {
        return None;
    }
    let count = result.verification.as_ref().map_or(0, |v| v.items.len());
    let key = cell_review_key(result);
    let key_label = key.clone();
    Some(
        view! {
            <button
                class="btn-review-toggle"
                on:click=move |_| {
                    let k = key.clone();
                    set_expanded_evals.update(|set| {
                        if !set.remove(&k) {
                            set.insert(k);
                        }
                    });
                }
            >
                {move || if expanded_evals.get().contains(&key_label) {
                    "Hide Outputs".to_string()
                } else {
                    format!("Review Outputs ({count})")
                }}
            </button>
        }
        .into_any(),
    )
}

fn render_image_artifact(
    url: String,
    caption: String,
    boxes: Vec<mu_bench_schema::SpatialBoxOverlay>,
) -> AnyView {
    let alt_txt = caption.clone();
    view! {
        <div class="review-image-stage">
            <img class="review-image" loading="lazy" src=url.clone() alt=alt_txt />
            {(!boxes.is_empty()).then(|| {
                let rects = boxes
                    .into_iter()
                    .map(|b| {
                        let x = (b.x1.clamp(0.0, 1.0)) * 100.0;
                        let y = (b.y1.clamp(0.0, 1.0)) * 100.0;
                        let w = (b.x2 - b.x1).clamp(0.01, 1.0) * 100.0;
                        let h = (b.y2 - b.y1).clamp(0.01, 1.0) * 100.0;
                        let ty = (y - 1.2).max(3.5);
                        let lbl = format!("{} ({:.2})", b.label, b.score);
                        view! {
                            <g>
                                <rect
                                    x=format!("{x:.2}")
                                    y=format!("{y:.2}")
                                    width=format!("{w:.2}")
                                    height=format!("{h:.2}")
                                    fill="none"
                                    stroke="#58a6ff"
                                    stroke-width="0.8"
                                />
                                <text
                                    x=format!("{x:.2}")
                                    y=format!("{ty:.2}")
                                    fill="#58a6ff"
                                    font-size="3.4"
                                    font-family="ui-monospace, Menlo, monospace"
                                >
                                    {lbl}
                                </text>
                            </g>
                        }
                    })
                    .collect_view();
                view! {
                    <svg class="review-box-overlay" viewBox="0 0 100 100" preserveAspectRatio="none">
                        {rects}
                    </svg>
                }
            })}
        </div>
        <div class="review-artifact-meta">
            <span>{caption}</span>
            <a class="dl-btn-inline" href=url target="_blank" rel="noopener">"Open Image ↗"</a>
        </div>
    }
    .into_any()
}

fn render_3d_artifact(url: String, caption: String, points: &[[f32; 3]]) -> AnyView {
    let views = [("Iso", "iso"), ("Front", "front"), ("Top", "top")]
        .into_iter()
        .map(|(label, mode)| {
            let projected = project_3d_points_svg(points, mode);
            let circles = projected
                .into_iter()
                .map(|(cx, cy)| {
                    view! {
                        <circle
                            cx=format!("{cx:.1}")
                            cy=format!("{cy:.1}")
                            r="2.2"
                            fill="#58a6ff"
                            fill-opacity="0.88"
                        />
                    }
                })
                .collect_view();
            view! {
                <figure class="review-3d-pane">
                    <svg class="review-3d-svg" viewBox="-110 -110 220 220">
                        <rect x="-108" y="-108" width="216" height="216" rx="8" fill="#090d13" stroke="#30363d" stroke-width="1.5" />
                        <line x1="-96" y1="0" x2="96" y2="0" stroke="#21262d" stroke-width="1" />
                        <line x1="0" y1="-96" x2="0" y2="96" stroke="#21262d" stroke-width="1" />
                        {circles}
                    </svg>
                    <figcaption>{label}</figcaption>
                </figure>
            }
        })
        .collect_view();
    view! {
        <div class="review-3d-strip">{views}</div>
        <div class="review-artifact-meta">
            <span>{caption}</span>
            <a class="dl-btn-inline" href=url download>"Download GLB/PLY"</a>
        </div>
    }
    .into_any()
}

fn render_image_compare_artifact(
    url_a: &str,
    url_b: String,
    art: &ReviewArtifactRef,
    caption: String,
) -> AnyView {
    let label_a = art
        .compare_label_a
        .clone()
        .unwrap_or_else(|| "Before".to_string());
    let label_b = art
        .compare_label_b
        .clone()
        .unwrap_or_else(|| "After".to_string());
    let (split_pct, set_split_pct) = signal(50.0_f64);
    let clip_style = move || {
        let pct = clamp_split_pct(split_pct.get());
        format!("clip-path: inset(0 {:.2}% 0 0);", 100.0 - pct)
    };
    let line_style = move || format!("left: {:.2}%;", clamp_split_pct(split_pct.get()));
    view! {
        <div class="compare-slider-stage">
            <img class="review-image compare-img-base" loading="lazy" src=url_b.clone() alt=label_b.clone() />
            <div class="compare-img-overlay" style=clip_style>
                <img class="review-image" loading="lazy" src=url_a.to_string() alt=label_a.clone() />
            </div>
            <div class="compare-divider" style=line_style></div>
            <span class="compare-tag compare-tag-a">{label_a}</span>
            <span class="compare-tag compare-tag-b">{label_b}</span>
        </div>
        <div class="compare-slider-controls">
            <input
                type="range"
                class="compare-slider-input"
                min="0"
                max="100"
                step="1"
                prop:value=move || format!("{:.0}", split_pct.get())
                on:input=move |ev| {
                    if let Ok(v) = event_target_value(&ev).parse::<f64>() {
                        set_split_pct.set(clamp_split_pct(v));
                    }
                }
                aria-label="Before and after comparison split"
            />
            <span class="cell-sub">{move || format!("{:.0}%", split_pct.get())}</span>
        </div>
        <div class="review-artifact-meta">
            <span>{caption}</span>
            <a class="dl-btn-inline" href=url_b target="_blank" rel="noopener">"Open After ↗"</a>
        </div>
    }
    .into_any()
}

fn render_audio_compare_artifact(
    url_a: &str,
    url_b: String,
    art: &ReviewArtifactRef,
    caption: String,
) -> AnyView {
    let label_a = art
        .compare_label_a
        .clone()
        .unwrap_or_else(|| "A: Raw".to_string());
    let label_b = art
        .compare_label_b
        .clone()
        .unwrap_or_else(|| "B: Enhanced".to_string());
    let (active_b, set_active_b) = signal(false);
    let ref_a = NodeRef::<leptos::html::Audio>::new();
    let ref_b = NodeRef::<leptos::html::Audio>::new();

    let switch_to = move |to_b: bool| {
        if let (Some(el_a), Some(el_b)) = (ref_a.get(), ref_b.get()) {
            let (src, dst) = if to_b { (&el_a, &el_b) } else { (&el_b, &el_a) };
            let t = src.current_time();
            let was_playing = !src.paused();
            let _ = src.pause();
            dst.set_current_time(t);
            if was_playing {
                let _ = dst.play();
            }
        }
        set_active_b.set(to_b);
    };

    view! {
        <div class="audio-ab-bar" role="group" aria-label="A/B audio comparison">
            <button
                type="button"
                class=move || if active_b.get() { "modality-pill" } else { "modality-pill active" }
                on:click=move |_| switch_to(false)
            >
                {label_a.clone()}
            </button>
            <button
                type="button"
                class=move || if active_b.get() { "modality-pill active" } else { "modality-pill" }
                on:click=move |_| switch_to(true)
            >
                {label_b.clone()}
            </button>
        </div>
        <div class=move || if active_b.get() { "audio-hidden" } else { "" }>
            <audio node_ref=ref_a class="review-audio" controls preload="metadata" src=url_a.to_string()></audio>
        </div>
        <div class=move || if active_b.get() { "" } else { "audio-hidden" }>
            <audio node_ref=ref_b class="review-audio" controls preload="metadata" src=url_b.clone()></audio>
        </div>
        <div class="review-artifact-meta">
            <span>{caption}</span>
            <a class="dl-btn-inline" href=url_b download>"Download B"</a>
        </div>
    }
    .into_any()
}

fn render_cad_dfm_header(art: &ReviewArtifactRef) -> Option<AnyView> {
    format_dfm_badge(art).map(|(lbl, cls, warn_txt)| {
        view! {
            <div class="cad-dfm-bar">
                <span class=format!("status-pill {cls}")>{lbl}</span>
                <span class="cell-sub">{warn_txt}</span>
            </div>
        }
        .into_any()
    })
}

fn render_cad_ortho_artifact(url: String, art: &ReviewArtifactRef, caption: String) -> AnyView {
    let dfm_bar = render_cad_dfm_header(art);
    let points = &art.preview_points_3d;
    let views = [
        ("Iso", "iso"),
        ("Top", "top"),
        ("Front", "front"),
        ("Right", "right"),
    ]
    .into_iter()
    .map(|(label, mode)| {
        let projected = project_3d_points_svg(points, mode);
        let circles = projected
            .into_iter()
            .map(|(cx, cy)| {
                view! {
                    <circle
                        cx=format!("{cx:.1}")
                        cy=format!("{cy:.1}")
                        r="2.2"
                        fill="#58a6ff"
                        fill-opacity="0.88"
                    />
                }
            })
            .collect_view();
        view! {
            <figure class="review-3d-pane">
                <svg class="review-3d-svg" viewBox="-110 -110 220 220">
                    <rect x="-108" y="-108" width="216" height="216" rx="8" fill="#090d13" stroke="#30363d" stroke-width="1.5" />
                    <line x1="-96" y1="0" x2="96" y2="0" stroke="#21262d" stroke-width="1" />
                    <line x1="0" y1="-96" x2="0" y2="96" stroke="#21262d" stroke-width="1" />
                    {circles}
                </svg>
                <figcaption>{label}</figcaption>
            </figure>
        }
    })
    .collect_view();
    view! {
        {dfm_bar}
        <div class="cad-ortho-grid">{views}</div>
        <div class="review-artifact-meta">
            <span>{caption}</span>
            <a class="dl-btn-inline" href=url download>"Download STL/GLB"</a>
        </div>
    }
    .into_any()
}

fn render_cad_z_slice_artifact(url: String, art: &ReviewArtifactRef, caption: String) -> AnyView {
    let dfm_bar = render_cad_dfm_header(art);
    let heights: Vec<f32> = if art.z_slice_heights_mm.is_empty() {
        vec![0.2, 2.0, 5.0]
    } else {
        art.z_slice_heights_mm.clone()
    };
    let (selected_idx, set_selected_idx) = signal(0_usize);
    let heights_for_lbl = heights.clone();
    let pills = heights
        .into_iter()
        .enumerate()
        .map(|(idx, z_mm)| {
            let lbl = format_z_slice_label(z_mm);
            view! {
                <button
                    type="button"
                    class=move || if selected_idx.get() == idx { "modality-pill active" } else { "modality-pill" }
                    on:click=move |_| set_selected_idx.set(idx)
                >
                    {lbl}
                </button>
            }
        })
        .collect_view();
    view! {
        {dfm_bar}
        <div class="z-slice-pills" role="group" aria-label="Z-height cross-section slices">{pills}</div>
        <div class="review-image-stage">
            <img class="review-image" loading="lazy" src=url.clone() alt=caption.clone() />
            <div class="z-slice-badge">
                {move || {
                    heights_for_lbl
                        .get(selected_idx.get())
                        .copied()
                        .map_or_else(|| "z=0.2mm".to_string(), format_z_slice_label)
                }}
            </div>
        </div>
        <div class="review-artifact-meta">
            <span>{caption}</span>
            <a class="dl-btn-inline" href=url target="_blank" rel="noopener">"Open Slice ↗"</a>
        </div>
    }
    .into_any()
}

fn render_cad_stl_diff_artifact(
    url_a: String,
    url_b: Option<String>,
    art: &ReviewArtifactRef,
    caption: String,
) -> AnyView {
    let dfm_bar = render_cad_dfm_header(art);
    let (added_txt, removed_txt) = format_stl_diff_summary(art);
    view! {
        {dfm_bar}
        <div class="stl-diff-legend">
            <span class="status-pill stl-diff-added">{format!("Added {added_txt}")}</span>
            <span class="status-pill stl-diff-removed">{format!("Removed {removed_txt}")}</span>
        </div>
        <div class="review-image-stage">
            <img class="review-image" loading="lazy" src=url_a.clone() alt=caption.clone() />
        </div>
        <div class="review-artifact-meta">
            <span>{caption}</span>
            <div class="repro-links">
                <a class="dl-btn-inline" href=url_a download>"Rev A STL"</a>
                {url_b.map(|ub| view! { <a class="dl-btn-inline" href=ub download>"Rev B STL"</a> })}
            </div>
        </div>
    }
    .into_any()
}

fn render_artifact_preview(batch_id: &str, art: &ReviewArtifactRef) -> Option<AnyView> {
    let url = artifact_data_url(batch_id, &art.rel_path)?;
    let compare_url = art
        .compare_rel_path
        .as_deref()
        .and_then(|p| artifact_data_url(batch_id, p));
    let caption = art.caption.clone().unwrap_or_else(|| art.rel_path.clone());
    let sha_short: String = art.sha256.chars().take(12).collect();
    let meta_line = format!(
        "{} · {} B · sha256:{sha_short}",
        art.mime_type, art.byte_len
    );

    let body = match art.kind {
        ReviewArtifactKind::Audio => view! {
            <audio class="review-audio" controls preload="metadata" src=url.clone()></audio>
            <div class="review-artifact-meta">
                <span>{caption}</span>
                <a class="dl-btn-inline" href=url download>"Download Audio"</a>
            </div>
        }
        .into_any(),
        ReviewArtifactKind::Video => view! {
            <video class="review-video" controls preload="metadata" playsinline muted src=url.clone()></video>
            <div class="review-artifact-meta">
                <span>{caption}</span>
                <a class="dl-btn-inline" href=url download>"Download Video"</a>
            </div>
        }
        .into_any(),
        ReviewArtifactKind::Image => render_image_artifact(url, caption, art.boxes.clone()),
        ReviewArtifactKind::ImageComparePair => {
            if let Some(url_b) = compare_url {
                render_image_compare_artifact(&url, url_b, art, caption)
            } else {
                render_image_artifact(url, caption, art.boxes.clone())
            }
        }
        ReviewArtifactKind::AudioComparePair => {
            if let Some(url_b) = compare_url {
                render_audio_compare_artifact(&url, url_b, art, caption)
            } else {
                view! {
                    <audio class="review-audio" controls preload="metadata" src=url.clone()></audio>
                    <div class="review-artifact-meta">
                        <span>{caption}</span>
                        <a class="dl-btn-inline" href=url download>"Download Audio"</a>
                    </div>
                }
                .into_any()
            }
        }
        ReviewArtifactKind::CadOrthoGrid => render_cad_ortho_artifact(url, art, caption),
        ReviewArtifactKind::CadZSlice => render_cad_z_slice_artifact(url, art, caption),
        ReviewArtifactKind::CadStlDiff => {
            render_cad_stl_diff_artifact(url, compare_url, art, caption)
        }
        ReviewArtifactKind::Svg => {
            let rel_path_disp = art.rel_path.clone();
            let sha_full = art.sha256.clone();
            view! {
                {leptos::html::iframe()
                    .class("review-svg-sandbox")
                    .attr("sandbox", "")
                    .attr("referrerpolicy", "no-referrer")
                    .attr("loading", "lazy")
                    .attr("src", url.clone())
                    .attr("title", "Sandboxed SVG output")}
                <details class="review-xml-details">
                    <summary>"Inspect SVG XML & SHA-256"</summary>
                    <div class="cell-sub">{format!("Path: {rel_path_disp}")}</div>
                    <div class="cell-sub"><code>{format!("sha256:{sha_full}")}</code></div>
                    <a class="dl-btn-inline" href=url target="_blank" rel="noopener">"Open raw SVG source ↗"</a>
                </details>
            }
            .into_any()
        }
        ReviewArtifactKind::Model3d => {
            render_3d_artifact(url, caption, &art.preview_points_3d)
        }
        ReviewArtifactKind::JsonOverlay => view! {
            <div class="review-artifact-meta">
                <span>{caption}</span>
                <a class="dl-btn-inline" href=url target="_blank" rel="noopener">"Open JSON overlay ↗"</a>
            </div>
        }
        .into_any(),
    };

    Some(
        view! {
            <div class="review-artifact-card">
                {body}
                <div class="cell-sub"><code>{meta_line}</code></div>
            </div>
        }
        .into_any(),
    )
}

fn render_eval_review_drawer(
    report: &BatchReport,
    result: &RuntimeModelResult,
    colspan: usize,
) -> AnyView {
    let rows = resolve_eval_review_rows(report, result);
    let summary = result
        .verification
        .as_ref()
        .and_then(|v| match (v.eval_items_passed, v.eval_items_total) {
            (Some(p), Some(t)) if t > 0 => Some(format!("{p}/{t} passed")),
            _ => None,
        })
        .unwrap_or_else(|| format!("{} items", rows.len()));
    let batch_id = report.batch_id.clone();

    let item_rows = rows
        .into_iter()
        .map(|row| {
            let (v_lbl, v_cls) = if row.passed {
                ("PASS", "ok")
            } else {
                ("FAIL", "err")
            };
            let challenge_url = build_challenge_issue_url(&batch_id, result, &row);
            let is_empty_out = row.output.trim().is_empty();
            let metric_summary = row.metric_summary.clone();
            let artifact_cards: Vec<AnyView> = row
                .artifacts
                .iter()
                .filter_map(|art| render_artifact_preview(&batch_id, art))
                .collect();
            let has_artifacts = !artifact_cards.is_empty();
            view! {
                <tr>
                    <td><span class=format!("status-pill {v_cls}")>{v_lbl}</span></td>
                    <td>
                        <div class="cell-main"><code>{row.id}</code></div>
                        <div class="cell-sub">{format!("{} · {}", row.category, row.scoring_method)}</div>
                        {metric_summary.map(|ms| view! { <div class="metric-pill">{ms}</div> })}
                    </td>
                    <td><pre class="eval-output-box">{row.prompt}</pre></td>
                    <td><pre class="eval-output-box">{row.expected_answer}</pre></td>
                    <td>
                        {if is_empty_out && !has_artifacts {
                            view! { <span class="empty-output-tag">"(empty output)"</span> }.into_any()
                        } else if is_empty_out {
                            view! { <span class="empty-output-tag">"(media artifact attached)"</span> }.into_any()
                        } else {
                            view! { <pre class="eval-output-box">{row.output}</pre> }.into_any()
                        }}
                        {has_artifacts.then(|| view! {
                            <div class="review-artifacts-grid">{artifact_cards}</div>
                        })}
                    </td>
                    <td>
                        <a
                            class="challenge-link"
                            href=challenge_url
                            target="_blank"
                            rel="noopener"
                        >
                            "Challenge Verdict ↗"
                        </a>
                    </td>
                </tr>
            }
        })
        .collect_view();

    view! {
        <tr class="eval-drawer-row">
            <td colspan=colspan>
                <div class="eval-drawer">
                    <div class="eval-drawer-head">
                        <div>
                            <strong>{format!("{} · {} ({})", result.display_name, result.runtime_id, result.profile_id)}</strong>
                            <span class="cell-sub">{format!(" — {summary}")}</span>
                        </div>
                        <span class="cell-sub">"Captured prompt/output records can be challenged via GitHub and re-scored offline."</span>
                    </div>
                    <div class="table-wrap">
                        <table class="eval-subtable">
                            <thead>
                                <tr>
                                    <th>"Verdict"</th>
                                    <th>"Item / Pillar"</th>
                                    <th>"Prompt"</th>
                                    <th>"Expected"</th>
                                    <th>"Captured Output"</th>
                                    <th>"Challenge"</th>
                                </tr>
                            </thead>
                            <tbody>{item_rows}</tbody>
                        </table>
                    </div>
                </div>
            </td>
        </tr>
    }
    .into_any()
}

fn extract_stage_display(
    stages: Option<&mu_bench_schema::StageSplitMetrics>,
    max_prefill: f64,
    max_decode: f64,
) -> (
    String,
    String,
    String,
    String,
    f64,
    String,
    String,
    String,
    String,
    f64,
) {
    match stages {
        Some(s) => (
            format!("{:.0} ms", s.load.load_ms.mean),
            format!("{:.0} MiB", s.load.peak_rss_mib),
            format!(
                "{:.1} ± {:.1} ms",
                s.prefill.ttft_ms.mean, s.prefill.ttft_ms.stddev
            ),
            format!(
                "{:.2} ± {:.2}",
                s.prefill.prefill_tok_per_s.mean, s.prefill.prefill_tok_per_s.stddev
            ),
            bar_pct(s.prefill.prefill_tok_per_s.mean, max_prefill),
            format!("{:.2} GB/s", s.compute.effective_mem_bw_gbps),
            format!("{:.1} GOPS", s.compute.estimated_gops),
            format!("{:.1} ms", s.decode.tpot_ms.mean),
            format!(
                "{:.2} ± {:.2}",
                s.decode.decode_tok_per_s.mean, s.decode.decode_tok_per_s.stddev
            ),
            bar_pct(s.decode.decode_tok_per_s.mean, max_decode),
        ),
        None => (
            "—".into(),
            "—".into(),
            "—".into(),
            "—".into(),
            0.0,
            "—".into(),
            "—".into(),
            "—".into(),
            "—".into(),
            0.0,
        ),
    }
}

fn render_stages_row(
    report: &BatchReport,
    r: &RuntimeModelResult,
    prev_model_id: Option<&str>,
    max_prefill: f64,
    max_decode: f64,
    expanded_evals: ReadSignal<BTreeSet<(String, String, String)>>,
    set_expanded_evals: WriteSignal<BTreeSet<(String, String, String)>>,
) -> AnyView {
    let is_new_model_group = prev_model_id.is_some_and(|prev| prev != r.model_id);
    let row_class = if is_new_model_group {
        "model-group-start"
    } else {
        ""
    };
    let (badge_txt, badge_cls) = status_badge(r.status);
    let modality = r.resolved_modality(report);
    let primary_tp = format_primary_throughput(r, modality);
    let sub_stages = r
        .stages
        .as_ref()
        .and_then(|s| s.modality_pipeline.as_ref())
        .and_then(format_pipeline_sub_stages);
    let (
        load_txt,
        rss_txt,
        ttft_txt,
        pref_txt,
        pref_pct,
        bw_txt,
        gops_txt,
        tpot_txt,
        dec_txt,
        dec_pct,
    ) = extract_stage_display(r.stages.as_ref(), max_prefill, max_decode);
    let timing_txt =
        if r.run_timing.runtime_only_ms() > 0 || r.run_timing.build_and_install_ms() > 0 {
            format!(
                "{} / {}",
                format_duration_ms(r.run_timing.build_and_install_ms()),
                format_duration_ms(r.run_timing.runtime_only_ms())
            )
        } else {
            "—".to_string()
        };
    let diag_txt = r.diagnostic.clone().unwrap_or_default();
    let acc_cell = render_accuracy_cell(r, expanded_evals, set_expanded_evals);
    let key = cell_review_key(r);
    let can_expand = has_eval_outputs(r);
    let report_for_drawer = report.clone();
    let result_for_drawer = r.clone();
    view! {
        <tr class=row_class>
            <td>
                <div class="cell-main">{r.display_name.clone()}</div>
                <div class="cell-sub">{format!("W{} · {} · {} · {} · {:.2} GiB", r.wave, modality.short_label(), r.architecture, r.quantization, r.size_gib)}</div>
            </td>
            <td>
                <div class="cell-main">{r.runtime_id.clone()}</div>
                <div class="cell-sub">{r.profile_id.clone()}</div>
            </td>
            <td>
                <span class=format!("status-pill {badge_cls}")>{badge_txt}</span>
                {(!diag_txt.is_empty()).then(|| view! { <div class="diag-note">{diag_txt}</div> })}
            </td>
            <td>{acc_cell}</td>
            <td>
                <div>{load_txt}</div>
                <div class="cell-sub">{rss_txt}</div>
            </td>
            <td>
                <div class="cell-main">{format!("{pref_txt} tok/s")}</div>
                <div class="bar-track"><div class="bar-fill prefill" style=format!("width: {pref_pct:.1}%")></div></div>
                <div class="cell-sub">{format!("TTFT {ttft_txt}")}</div>
            </td>
            <td>
                <div>{bw_txt}</div>
                <div class="cell-sub">{gops_txt}</div>
            </td>
            <td>
                {if let Some((tp_val, tp_unit)) = primary_tp {
                    view! {
                        <div class="cell-main">{format!("{tp_val} {tp_unit}")}</div>
                        {sub_stages.map(|ss| view! { <div class="cell-sub">{ss}</div> })}
                    }
                    .into_any()
                } else {
                    view! {
                        <div class="cell-main">{format!("{dec_txt} tok/s")}</div>
                        <div class="bar-track"><div class="bar-fill decode" style=format!("width: {dec_pct:.1}%")></div></div>
                        <div class="cell-sub">{format!("TPOT {tpot_txt}")}</div>
                        {sub_stages.map(|ss| view! { <div class="cell-sub">{ss}</div> })}
                    }
                    .into_any()
                }}
            </td>
            <td>{timing_txt}</td>
        </tr>
        {move || {
            if can_expand && expanded_evals.get().contains(&key) {
                Some(render_eval_review_drawer(&report_for_drawer, &result_for_drawer, 9))
            } else {
                None
            }
        }}
    }
    .into_any()
}

fn render_stages_tab(
    report: &BatchReport,
    filtered_rows: &[RuntimeModelResult],
    max_prefill: f64,
    max_decode: f64,
    expanded_evals: ReadSignal<BTreeSet<(String, String, String)>>,
    set_expanded_evals: WriteSignal<BTreeSet<(String, String, String)>>,
) -> AnyView {
    let rows_view = filtered_rows
        .iter()
        .enumerate()
        .map(|(idx, r)| {
            let prev = idx
                .checked_sub(1)
                .map(|p| filtered_rows[p].model_id.as_str());
            render_stages_row(
                report,
                r,
                prev,
                max_prefill,
                max_decode,
                expanded_evals,
                set_expanded_evals,
            )
        })
        .collect_view();

    view! {
        <div class="table-wrap">
            <table class="data-table">
                <thead>
                    <tr>
                        <th>"Model (Wave · Arch · Quant)"</th>
                        <th>"Runtime / Profile"</th>
                        <th>"Status / Outcome"</th>
                        <th>"Accuracy (5-Pillar)"</th>
                        <th>"Load (ms / RSS)"</th>
                        <th>"Prefill (tok/s · TTFT)"</th>
                        <th>"Compute (BW · GOPS)"</th>
                        <th>"Decode (tok/s · TPOT)"</th>
                        <th>"Build / Runtime"</th>
                    </tr>
                </thead>
                <tbody>{rows_view}</tbody>
            </table>
        </div>
    }
    .into_any()
}

fn render_accuracy_row(
    report: &BatchReport,
    row: &RuntimeModelResult,
    is_new_model_group: bool,
    expanded_evals: ReadSignal<BTreeSet<(String, String, String)>>,
    set_expanded_evals: WriteSignal<BTreeSet<(String, String, String)>>,
) -> AnyView {
    let row_class = if is_new_model_group {
        "model-group-start"
    } else {
        ""
    };
    let (badge_txt, badge_cls) = status_badge(row.status);
    let verif = row.verification.as_ref();
    let comp_val = verif.and_then(VerificationMetrics::answer_accuracy_pct);
    let comp_txt = match (
        comp_val,
        verif.and_then(|m| m.eval_items_passed),
        verif.and_then(|m| m.eval_items_total),
    ) {
        (Some(comp), Some(passed), Some(total)) if total > 0 => {
            format!("{comp:.1}% ({passed}/{total})")
        }
        (Some(comp), _, _) => format!("{comp:.1}%"),
        _ => "—".to_string(),
    };
    let comp_w = bar_pct(comp_val.unwrap_or(0.0), 100.0);
    let mmlu_txt = format_opt_pct(verif.and_then(|m| m.mmlu_pro_pct));
    let gsm_txt = format_opt_pct(verif.and_then(|m| m.gsm8k_pct));
    let he_txt = format_opt_pct(verif.and_then(|m| m.humaneval_pct));
    let if_txt = format_opt_pct(verif.and_then(|m| m.ifeval_pct));
    let tqa_txt = format_opt_pct(verif.and_then(|m| m.truthfulqa_pct));
    let det_txt = match verif {
        Some(m) if m.deterministic => format!("Deterministic ({}×)", m.repeats),
        Some(m) => format!("Non-deterministic ({}×)", m.repeats),
        None => "—".to_string(),
    };
    let digest_txt = verif
        .and_then(|m| m.greedy_token_digest.as_ref())
        .map(|d| format!("sha:{d}"))
        .unwrap_or_default();
    let review_btn = render_review_toggle_button(row, expanded_evals, set_expanded_evals);
    let key = cell_review_key(row);
    let can_expand = has_eval_outputs(row);
    let report_for_drawer = report.clone();
    let result_for_drawer = row.clone();
    view! {
        <tr class=row_class>
            <td>
                <div class="cell-main">{row.display_name.clone()}</div>
                <div class="cell-sub">{format!("W{} · {} · {} · {:.2} GiB", row.wave, row.architecture, row.quantization, row.size_gib)}</div>
            </td>
            <td>
                <div class="cell-main">{row.runtime_id.clone()}</div>
                <div class="cell-sub">{row.profile_id.clone()}</div>
            </td>
            <td><span class=format!("status-pill {badge_cls}")>{badge_txt}</span></td>
            <td>
                <div class="cell-main">{comp_txt}</div>
                {comp_val.map(|_| view! { <div class="bar-track"><div class="bar-fill accuracy" style=format!("width: {comp_w:.1}%")></div></div> })}
                {review_btn}
            </td>
            <td>{mmlu_txt}</td>
            <td>{gsm_txt}</td>
            <td>{he_txt}</td>
            <td>{if_txt}</td>
            <td>{tqa_txt}</td>
            <td>
                <div>{det_txt}</div>
                {(!digest_txt.is_empty()).then(|| view! { <div class="cell-sub"><code>{digest_txt}</code></div> })}
            </td>
        </tr>
        {move || {
            if can_expand && expanded_evals.get().contains(&key) {
                Some(render_eval_review_drawer(&report_for_drawer, &result_for_drawer, 10))
            } else {
                None
            }
        }}
    }
    .into_any()
}

fn render_accuracy_tab(
    report: &BatchReport,
    filtered_rows: &[RuntimeModelResult],
    expanded_evals: ReadSignal<BTreeSet<(String, String, String)>>,
    set_expanded_evals: WriteSignal<BTreeSet<(String, String, String)>>,
) -> AnyView {
    let rows_view = filtered_rows
        .iter()
        .enumerate()
        .map(|(idx, r)| {
            let is_new_model_group = idx > 0 && filtered_rows[idx - 1].model_id != r.model_id;
            render_accuracy_row(
                report,
                r,
                is_new_model_group,
                expanded_evals,
                set_expanded_evals,
            )
        })
        .collect_view();

    view! {
        <div class="table-wrap">
            <table class="data-table">
                <thead>
                    <tr>
                        <th>"Model (Wave · Arch · Quant)"</th>
                        <th>"Runtime / Profile"</th>
                        <th>"Outcome"</th>
                        <th>"Composite Accuracy"</th>
                        <th>"Reasoning (MMLU-Pro)"</th>
                        <th>"Math (GSM8K)"</th>
                        <th>"Coding (HumanEval)"</th>
                        <th>"Instruction (IFEval)"</th>
                        <th>"Calibration (TruthfulQA)"</th>
                        <th>"Determinism (T=0)"</th>
                    </tr>
                </thead>
                <tbody>{rows_view}</tbody>
            </table>
        </div>
    }
    .into_any()
}

fn render_qoe_badges_cell(
    report: &BatchReport,
    filter: &FilterState,
    modality: ModelModality,
) -> AnyView {
    let qoe_badges = collect_qoe_badges(report, filter, modality);
    if qoe_badges.is_empty() {
        view! { <span class="cell-sub">"—"</span> }.into_any()
    } else {
        let pills = qoe_badges
            .into_iter()
            .map(|b| {
                let cls = if b.passed { "ok" } else { "err" };
                view! { <span class=format!("status-pill {cls}")>{b.label}</span> }
            })
            .collect_view();
        view! { <div class="qoe-pill-row">{pills}</div> }.into_any()
    }
}

fn render_capabilities_tab(report: &BatchReport, filter: &FilterState) -> AnyView {
    let matrix = compute_capability_matrix(report, filter);
    if matrix.rows.is_empty() || matrix.columns.is_empty() {
        return view! {
            <div class="empty-panel">
                "No modality capability data matches the current runtime, wave, or modality filter."
            </div>
        }
        .into_any();
    }

    let head_cols = matrix
        .columns
        .iter()
        .map(|(_, display_name, _, profile_name)| {
            view! {
                <th class="matrix-col-head">
                    <div>{display_name.clone()}</div>
                    <div class="cell-sub">{profile_name.clone()}</div>
                </th>
            }
        })
        .collect_view();

    let body_rows = matrix
        .rows
        .into_iter()
        .map(|row| {
            let unit_label = row.modality.primary_throughput_unit().label();
            let cells = row
                .cells
                .into_iter()
                .map(|c| {
                    let cls = if c.evaluated_count == 0 {
                        "muted"
                    } else if c.supported_count == c.evaluated_count {
                        "ok"
                    } else if c.supported_count > 0 {
                        "warn"
                    } else {
                        "err"
                    };
                    let qual_txt = c
                        .mean_quality_pct
                        .map_or_else(|| "—".to_string(), |v| format!("Q {v:.1}%"));
                    let tp_txt = c.median_primary_throughput.map_or_else(
                        || "—".to_string(),
                        |v| format!("{v:.2} {}", c.throughput_unit_label),
                    );
                    view! {
                        <td class="cap-cell">
                            <span class=format!("status-pill {cls}")>
                                {format!("{}/{}", c.supported_count, c.evaluated_count)}
                            </span>
                            <div class="cell-sub">{qual_txt}</div>
                            <div class="cell-sub">{tp_txt}</div>
                        </td>
                    }
                })
                .collect_view();
            let qoe_cell_view = render_qoe_badges_cell(report, filter, row.modality);
            view! {
                <tr>
                    <td class="sticky-col">
                        <div class="cell-main">{row.modality.short_label()}</div>
                        <div class="cell-sub">
                            {format!("{} · {} catalog · {unit_label}", row.modality.as_str(), row.catalog_models)}
                        </div>
                    </td>
                    {cells}
                    <td class="cap-cell">{qoe_cell_view}</td>
                </tr>
            }
        })
        .collect_view();

    view! {
        <div class="matrix-wrap">
            <table class="matrix-table">
                <thead>
                    <tr>
                        <th class="sticky-col">
                            <div>"Modality"</div>
                            <div class="cell-sub">"Catalog · Unit"</div>
                        </th>
                        {head_cols}
                        <th class="matrix-col-head">
                            <div>"QoE / DFM Gates"</div>
                            <div class="cell-sub">"Pass / Total"</div>
                        </th>
                    </tr>
                </thead>
                <tbody>{body_rows}</tbody>
            </table>
        </div>
    }
    .into_any()
}

fn render_history_tab(
    report: &BatchReport,
    baseline: Option<BatchReport>,
    filter: &FilterState,
) -> AnyView {
    let Some(base_rep) = baseline else {
        return view! {
            <div class="empty-panel">
                "Select a baseline batch in 'Compare Against' above to view month-over-month improvements vs. regressions."
            </div>
        }
        .into_any();
    };
    let cmp = compute_regression_report(report, &base_rep);
    let deltas = filter_comparison(&cmp, filter);
    view! {
        <div class="history-panel">
            <div class="history-summary">
                <span class="status-pill ok">{format!("{} Improved (>+3%)", cmp.improved_count)}</span>
                <span class="status-pill ok">{format!("{} Newly Supported", cmp.newly_supported_count)}</span>
                <span class="status-pill err">{format!("{} Regressed (<-3%)", cmp.regressed_count)}</span>
                <span class="status-pill err">{format!("{} Newly Broken", cmp.newly_broken_count)}</span>
                <span class="status-pill ok">{format!("{} Accuracy Improved", cmp.accuracy_improved_count)}</span>
                <span class="status-pill err">{format!("{} Accuracy Regressed", cmp.accuracy_regressed_count)}</span>
            </div>
            <div class="table-wrap">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>"Model"</th>
                            <th>"Runtime"</th>
                            <th>"Change"</th>
                            <th>"Accuracy (Base → Cur)"</th>
                            <th>"Decode (Base → Cur)"</th>
                            <th>"Prefill (Base → Cur)"</th>
                            <th>"TTFT Delta"</th>
                        </tr>
                    </thead>
                    <tbody>
                        {deltas
                            .into_iter()
                            .map(|d| {
                                let (b_txt, b_cls) = transition_badge(d.transition);
                                let acc_txt = match (d.baseline_accuracy_pct, d.current_accuracy_pct, d.accuracy_delta_pp) {
                                    (Some(b), Some(c), Some(dp)) => format!("{b:.1}% → {c:.1}% ({dp:+.1} pp)"),
                                    (None, Some(c), _) => format!("— → {c:.1}%"),
                                    _ => "—".to_string(),
                                };
                                let dec_txt = match (d.baseline_decode_tps, d.current_decode_tps, d.decode_delta_pct) {
                                    (Some(b), Some(c), Some(p)) => format!("{b:.2} → {c:.2} ({p:+.1}%)"),
                                    _ => "—".to_string(),
                                };
                                let pref_txt = match (d.baseline_prefill_tps, d.current_prefill_tps, d.prefill_delta_pct) {
                                    (Some(b), Some(c), Some(p)) => format!("{b:.1} → {c:.1} ({p:+.1}%)"),
                                    _ => "—".to_string(),
                                };
                                let ttft_txt = d.ttft_delta_pct.map_or_else(|| "—".to_string(), |p| format!("{p:+.1}%"));
                                view! {
                                    <tr>
                                        <td>{d.display_name.clone()}</td>
                                        <td>{format!("{} ({})", d.runtime_id, d.profile_id)}</td>
                                        <td><span class=format!("status-pill {b_cls}")>{b_txt}</span></td>
                                        <td>{acc_txt}</td>
                                        <td>{dec_txt}</td>
                                        <td>{pref_txt}</td>
                                        <td>{ttft_txt}</td>
                                    </tr>
                                }
                            })
                            .collect_view()}
                    </tbody>
                </table>
            </div>
        </div>
    }
    .into_any()
}

/// Root Leptos CSR component.
#[component]
#[allow(clippy::too_many_lines, clippy::must_use_candidate)]
pub fn App() -> impl IntoView {
    let (index_sig, set_index) = signal::<Option<BatchIndex>>(None);
    let (report_sig, set_report) = signal::<Option<BatchReport>>(None);
    let (progress_sig, set_progress) = signal::<Option<BatchProgressReport>>(None);
    let (baseline_sig, set_baseline) = signal::<Option<BatchReport>>(None);
    let (error_sig, set_error) = signal::<Option<String>>(None);
    let (loading_sig, set_loading) = signal::<bool>(true);

    let (filter_sig, set_filter) = signal::<FilterState>(FilterState::default());
    let (prog_row_filter_sig, set_prog_row_filter) =
        signal::<ProgressRowFilter>(ProgressRowFilter::All);
    let initial_tab = read_query_param("tab")
        .map(|s| PortalTab::from_query_str(&s))
        .unwrap_or_default();
    let has_explicit_tab = read_query_param("tab").is_some();
    let (tab_sig, set_tab) = signal::<PortalTab>(initial_tab);
    let (copied_sig, set_copied) = signal::<Option<String>>(None);
    let (expanded_evals_sig, set_expanded_evals) =
        signal::<BTreeSet<(String, String, String)>>(BTreeSet::new());
    let refresh_sigs = LiveRefreshSignals {
        progress: progress_sig,
        set_progress,
        report: report_sig,
        set_report,
        set_index,
        set_filter,
    };

    let extra_prog_runtimes = Memo::new(move |_| {
        progress_sig
            .get()
            .map(|p| {
                p.columns
                    .into_iter()
                    .map(|c| (c.runtime_id, c.runtime_display_name))
                    .collect::<Vec<(String, String)>>()
            })
            .unwrap_or_default()
    });

    // 5-second auto-poll while the selected batch reports `state == running`.
    if let Some(window) = web_sys::window() {
        let cb = Closure::wrap(Box::new(move || {
            let is_running = progress_sig
                .get_untracked()
                .is_some_and(|p| p.state.is_running());
            if !is_running {
                return;
            }
            let active_batch = filter_sig.get_untracked().batch_id;
            if active_batch.is_empty() {
                return;
            }
            spawn_local(refresh_active_batch(active_batch, false, refresh_sigs));
        }) as Box<dyn FnMut()>);
        if let Ok(handle) = window.set_interval_with_callback_and_timeout_and_arguments_0(
            cb.as_ref().unchecked_ref(),
            5_000,
        ) {
            PROGRESS_POLLER.with(|slot| {
                let mut borrow = slot.borrow_mut();
                if let Some((old_handle, _)) = borrow.take() {
                    window.clear_interval_with_handle(old_handle);
                }
                *borrow = Some((handle, cb));
            });
        }
    }
    on_cleanup(|| {
        if let Some(window) = web_sys::window() {
            PROGRESS_POLLER.with(|slot| {
                if let Some((handle, _)) = slot.borrow_mut().take() {
                    window.clear_interval_with_handle(handle);
                }
            });
        }
    });

    // Initial load: fetch /data/batches/index.json -> default to latest batch + all runtimes selected
    Effect::new(move || {
        spawn_local(async move {
            set_loading.set(true);
            match fetch_json::<BatchIndex>("/data/batches/index.json").await {
                Ok(idx) => {
                    let requested_batch =
                        read_query_param("batch").unwrap_or_else(|| idx.latest_batch_id.clone());
                    let target_batch = if idx.batches.iter().any(|b| b.batch_id == requested_batch)
                    {
                        requested_batch
                    } else {
                        idx.latest_batch_id.clone()
                    };
                    match fetch_batch_report_and_progress(&target_batch).await {
                        Ok((rep, prog, has_results)) => {
                            let mut init_filter = FilterState::from_index_and_report(&idx, &rep);
                            if let Some(q_rt) = read_query_param("runtimes") {
                                let subset: BTreeSet<String> = q_rt
                                    .split(',')
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .map(ToString::to_string)
                                    .collect();
                                if !subset.is_empty() {
                                    init_filter.selected_runtimes = subset;
                                }
                            } else {
                                for col in &prog.columns {
                                    init_filter.selected_runtimes.insert(col.runtime_id.clone());
                                }
                            }
                            if let Some(q_cmp) = read_query_param("compare") {
                                if idx.batches.iter().any(|b| b.batch_id == q_cmp) {
                                    init_filter.baseline_batch_id = Some(q_cmp);
                                }
                            }
                            if let Some(q_mod) = read_query_param("modality") {
                                init_filter.modality = ModelModality::from_query_str(&q_mod);
                            }

                            let base_id = init_filter.baseline_batch_id.clone();
                            if !has_explicit_tab && !has_results && prog.state.is_running() {
                                set_tab.set(PortalTab::Progress);
                            }
                            set_index.set(Some(idx));
                            set_report.set(Some(rep));
                            set_progress.set(Some(prog));
                            set_filter.set(init_filter);
                            set_error.set(None);

                            if let Some(bid) = base_id {
                                if let Ok(base_rep) = fetch_json::<BatchReport>(&format!(
                                    "/data/batches/{bid}/results.json"
                                ))
                                .await
                                {
                                    set_baseline.set(Some(base_rep));
                                }
                            }
                        }
                        Err(e) => set_error.set(Some(e)),
                    }
                }
                Err(e) => set_error.set(Some(e)),
            }
            set_loading.set(false);
        });
    });

    let on_select_batch = move |new_batch_id: String| {
        if new_batch_id.is_empty() {
            return;
        }
        spawn_local(async move {
            set_loading.set(true);
            match fetch_batch_report_and_progress(&new_batch_id).await {
                Ok((rep, prog, has_results)) => {
                    let cur_tab = if !has_results && prog.state.is_running() {
                        set_tab.set(PortalTab::Progress);
                        PortalTab::Progress
                    } else {
                        tab_sig.get_untracked()
                    };
                    set_filter.update(|f| {
                        f.batch_id.clone_from(&rep.batch_id);
                        // Keep all newly discovered runtimes selected if none match.
                        let mut valid: BTreeSet<String> =
                            rep.runtimes.iter().map(|r| r.runtime_id.clone()).collect();
                        for col in &prog.columns {
                            valid.insert(col.runtime_id.clone());
                        }
                        if f.selected_runtimes.is_empty()
                            || f.selected_runtimes.intersection(&valid).count() == 0
                        {
                            f.selected_runtimes = valid;
                        }
                        sync_url_query(
                            &f.batch_id,
                            f.baseline_batch_id.as_deref(),
                            &f.selected_runtimes,
                            cur_tab,
                            f.modality,
                        );
                    });
                    set_report.set(Some(rep));
                    set_progress.set(Some(prog));
                    set_error.set(None);
                }
                Err(e) => set_error.set(Some(e)),
            }
            set_loading.set(false);
        });
    };

    let on_select_baseline = move |base_batch_id: String| {
        let cur_tab = tab_sig.get_untracked();
        set_filter.update(|f| {
            f.baseline_batch_id = if base_batch_id.is_empty() {
                None
            } else {
                Some(base_batch_id.clone())
            };
            sync_url_query(
                &f.batch_id,
                f.baseline_batch_id.as_deref(),
                &f.selected_runtimes,
                cur_tab,
                f.modality,
            );
        });
        if base_batch_id.is_empty() {
            set_baseline.set(None);
            return;
        }
        spawn_local(async move {
            if let Ok(rep) =
                fetch_json::<BatchReport>(&format!("/data/batches/{base_batch_id}/results.json"))
                    .await
            {
                set_baseline.set(Some(rep));
            }
        });
    };

    view! {
        <div class="shell">
            <header class="topbar">
                <div class="brand">
                    <span class="brand-badge">"K3 · RVA23"</span>
                    <div>
                        <h1>"SpacemiT K3 Monthly AI Runtime Benchmark"</h1>
                        <p class="subtitle">
                            "Stage-split telemetry (Load · Prefill · Compute · Decode), 5-pillar answer accuracy, execution success & regression history"
                        </p>
                    </div>
                </div>

                <div class="batch-controls">
                    <label class="ctrl-group">
                        <span>"Batch (Default: Latest)"</span>
                        <select
                            class="input-select"
                            on:change=move |ev| on_select_batch(event_target_value(&ev))
                        >
                            {move || {
                                let cur = filter_sig.get().batch_id;
                                index_sig
                                    .get()
                                    .map(|idx| {
                                        idx.batches
                                            .into_iter()
                                            .map(|b| {
                                                let is_latest = b.batch_id == idx.latest_batch_id;
                                                let selected = b.batch_id == cur;
                                                let tot_pairs = b.total_pairs();
                                                let succ_pct = b.success_rate_pct();
                                                let label = if is_latest {
                                                    format!("{} (Latest · {}/{} · {:.1}% ok)", b.batch_id, b.supported_pairs, tot_pairs, succ_pct)
                                                } else {
                                                    format!("{} ({}/{} · {:.1}% ok)", b.batch_id, b.supported_pairs, tot_pairs, succ_pct)
                                                };
                                                view! {
                                                    <option value=b.batch_id selected=selected>{label}</option>
                                                }
                                            })
                                            .collect_view()
                                    })
                                    .unwrap_or_default()
                            }}
                        </select>
                    </label>

                    <label class="ctrl-group">
                        <span>"Compare Against"</span>
                        <select
                            class="input-select"
                            on:change=move |ev| on_select_baseline(event_target_value(&ev))
                        >
                            <option value="">"None"</option>
                            {move || {
                                let cur_base = filter_sig.get().baseline_batch_id.unwrap_or_default();
                                index_sig
                                    .get()
                                    .map(|idx| {
                                        idx.batches
                                            .into_iter()
                                            .map(|b| {
                                                let selected = b.batch_id == cur_base;
                                                let bid = b.batch_id.clone();
                                                view! {
                                                    <option value=bid selected=selected>{b.batch_id}</option>
                                                }
                                            })
                                            .collect_view()
                                    })
                                    .unwrap_or_default()
                            }}
                        </select>
                    </label>
                </div>
            </header>

            {move || {
                error_sig.get().map(|err| {
                    view! {
                        <div class="alert-err">
                            <strong>"Failed to load benchmark data: "</strong>
                            <span>{err}</span>
                        </div>
                    }
                })
            }}

            {move || {
                if loading_sig.get() && report_sig.get().is_none() {
                    return view! {
                        <div class="loading-box">"Loading SpacemiT K3 benchmark batch..."</div>
                    }
                    .into_any();
                }

                let Some(report) = report_sig.get() else {
                    return view! { <div class="loading-box">"No published batches available yet."</div> }.into_any();
                };

                // Deduplicate runtime list preserving order from report and progress columns.
                let mut unique_runtimes: Vec<(String, String, String)> = Vec::new();
                let mut seen_ids = BTreeSet::new();
                for rt in &report.runtimes {
                    if seen_ids.insert(rt.runtime_id.clone()) {
                        unique_runtimes.push((
                            rt.runtime_id.clone(),
                            rt.display_name.clone(),
                            rt.provenance.short_sha.clone(),
                        ));
                    }
                }
                for (col_rt_id, col_rt_name) in extra_prog_runtimes.get() {
                    if seen_ids.insert(col_rt_id.clone()) {
                        unique_runtimes.push((col_rt_id, col_rt_name, "queued".to_string()));
                    }
                }

                let filter = filter_sig.get();
                let cur_tab_for_chips = tab_sig.get();
                let kpis = compute_runtime_kpis(&report, &filter);
                let filtered_rows: Vec<RuntimeModelResult> = filter
                    .filter_results(&report)
                    .into_iter()
                    .cloned()
                    .collect();
                let max_decode = filtered_rows
                    .iter()
                    .filter_map(|r| r.stages.as_ref().map(|s| s.decode.decode_tok_per_s.mean))
                    .fold(1.0_f64, f64::max);
                let max_prefill = filtered_rows
                    .iter()
                    .filter_map(|r| r.stages.as_ref().map(|s| s.prefill.prefill_tok_per_s.mean))
                    .fold(1.0_f64, f64::max);

                let hw = report.hardware_target.clone();
                let batch_id_for_links = report.batch_id.clone();
                let report_for_select_all = report.clone();
                let report_for_csv = report.clone();
                let filter_for_csv = filter.clone();
                let filter_for_progress = filter.clone();
                let report_for_stages = report.clone();
                let report_for_caps = report.clone();
                let filter_for_caps = filter.clone();
                let report_for_accuracy = report.clone();
                let report_for_history = report.clone();
                let report_for_repro = report.clone();
                let report_for_raw = report.clone();
                let overview_view = render_overview_strip(&filtered_rows);

                let mut present_modalities = BTreeSet::new();
                for m in &report.models {
                    present_modalities.insert(m.modality);
                }
                for r in &report.results {
                    present_modalities.insert(r.resolved_modality(&report));
                }
                let ordered_modalities: Vec<ModelModality> = ModelModality::ALL
                    .into_iter()
                    .filter(|m| present_modalities.contains(m))
                    .collect();

                let switch_tab = move |next_tab: PortalTab| {
                    set_tab.set(next_tab);
                    let f = filter_sig.get_untracked();
                    sync_url_query(
                        &f.batch_id,
                        f.baseline_batch_id.as_deref(),
                        &f.selected_runtimes,
                        next_tab,
                        f.modality,
                    );
                };
                let live_banner_view = if cur_tab_for_chips == PortalTab::Progress {
                    None
                } else {
                    progress_sig
                        .get()
                        .filter(|p| p.state.is_running())
                        .map(|p| render_live_banner(&p, switch_tab, refresh_sigs))
                };

                view! {
                    <section class="hw-strip">
                        <span><strong>"SoC: "</strong>{hw.soc}</span>
                        <span><strong>"Arch: "</strong>{hw.arch}</span>
                        <span><strong>"Topology: "</strong>{hw.cluster_topology}</span>
                        <span><strong>"RAM / Memlock: "</strong>{format!("{} GiB / {} GiB", hw.total_ram_gib, hw.memlock_ceiling_gib)}</span>
                        <span><strong>"Kernel: "</strong>{hw.kernel_release}</span>
                        <span><strong>"Published: "</strong>{report.generated_at_utc.clone()}</span>
                    </section>

                    <section class="filter-bar">
                        <div class="runtime-chips">
                            <span class="chip-label">"Runtimes:"</span>
                            <button
                                class="chip-action"
                                on:click=move |_| {
                                    let prog_cols = progress_sig.get_untracked();
                                    let cur_t = tab_sig.get_untracked();
                                    set_filter.update(|f| {
                                        f.select_all_runtimes(&report_for_select_all);
                                        if let Some(p) = &prog_cols {
                                            for col in &p.columns {
                                                f.selected_runtimes.insert(col.runtime_id.clone());
                                            }
                                        }
                                        sync_url_query(&f.batch_id, f.baseline_batch_id.as_deref(), &f.selected_runtimes, cur_t, f.modality);
                                    });
                                }
                            >
                                "Select All"
                            </button>
                            {unique_runtimes
                                .into_iter()
                                .map(|(rt_id, rt_name, short_sha)| {
                                    let active = filter.selected_runtimes.contains(&rt_id);
                                    let toggle_id = rt_id.clone();
                                    let only_id = rt_id.clone();
                                    view! {
                                        <div class=if active { "chip-wrap active" } else { "chip-wrap" }>
                                            <button
                                                class="chip-toggle"
                                                on:click=move |_| {
                                                    set_filter.update(|f| {
                                                        f.toggle_runtime(&toggle_id);
                                                        sync_url_query(&f.batch_id, f.baseline_batch_id.as_deref(), &f.selected_runtimes, cur_tab_for_chips, f.modality);
                                                    });
                                                }
                                            >
                                                <span class="chip-check">{if active { "✓" } else { "○" }}</span>
                                                <span>{rt_name}</span>
                                                <code>{short_sha}</code>
                                            </button>
                                            <button
                                                class="chip-only"
                                                title="Show only this runtime"
                                                on:click=move |_| {
                                                    set_filter.update(|f| {
                                                        f.select_only_runtime(&only_id);
                                                        sync_url_query(&f.batch_id, f.baseline_batch_id.as_deref(), &f.selected_runtimes, cur_tab_for_chips, f.modality);
                                                    });
                                                }
                                            >
                                                "only"
                                            </button>
                                        </div>
                                    }
                                })
                                .collect_view()}
                        </div>

                        <div class="modality-pills" role="tablist" aria-label="Filter by modality">
                            <button
                                class=move || if filter_sig.get().modality.is_none() { "modality-pill active" } else { "modality-pill" }
                                on:click=move |_| {
                                    set_filter.update(|f| {
                                        f.modality = None;
                                        sync_url_query(&f.batch_id, f.baseline_batch_id.as_deref(), &f.selected_runtimes, cur_tab_for_chips, f.modality);
                                    });
                                }
                            >
                                "All Modalities"
                            </button>
                            {ordered_modalities
                                .into_iter()
                                .map(|m| {
                                    let is_active = filter.modality == Some(m);
                                    view! {
                                        <button
                                            class=if is_active { "modality-pill active" } else { "modality-pill" }
                                            on:click=move |_| {
                                                set_filter.update(|f| {
                                                    f.modality = if f.modality == Some(m) { None } else { Some(m) };
                                                    sync_url_query(&f.batch_id, f.baseline_batch_id.as_deref(), &f.selected_runtimes, cur_tab_for_chips, f.modality);
                                                });
                                            }
                                        >
                                            {m.short_label()}
                                        </button>
                                    }
                                })
                                .collect_view()}
                        </div>

                        <div class="secondary-filters">
                            <input
                                type="search"
                                class="input-search"
                                placeholder="Filter model, arch, quant (e.g. qwen, Q8_0, bitnet)..."
                                prop:value=move || filter_sig.get().search_query
                                on:input=move |ev| {
                                    let val = event_target_value(&ev);
                                    set_filter.update(|f| f.search_query = val);
                                }
                            />
                            <select
                                class="input-select"
                                on:change=move |ev| {
                                    let val = event_target_value(&ev);
                                    set_filter.update(|f| f.wave = val.parse::<u8>().ok());
                                }
                            >
                                <option value="">"All Waves (W1–W8)"</option>
                                {(1..=8)
                                    .map(|w| view! { <option value=w.to_string()>{format!("Wave {w}")}</option> })
                                    .collect_view()}
                            </select>
                            <select
                                class="input-select"
                                on:change=move |ev| {
                                    let val = event_target_value(&ev);
                                    set_filter.update(|f| {
                                        f.status = match val.as_str() {
                                            "supported" => StatusFilter::SupportedOnly,
                                            "failures" => StatusFilter::FailuresOnly,
                                            _ => StatusFilter::All,
                                        };
                                    });
                                }
                            >
                                <option value="all">"All Statuses"</option>
                                <option value="supported">"Supported Only"</option>
                                <option value="failures">"Refusals / Errors Only"</option>
                            </select>
                        </div>
                    </section>

                    <nav class="tabs">
                        <button
                            class=move || if tab_sig.get() == PortalTab::Stages { "tab active" } else { "tab" }
                            on:click=move |_| switch_tab(PortalTab::Stages)
                        >
                            "Stage-Split Comparison"
                        </button>
                        <button
                            class=move || if tab_sig.get() == PortalTab::Capabilities { "tab active" } else { "tab" }
                            on:click=move |_| switch_tab(PortalTab::Capabilities)
                        >
                            "Capability Matrix"
                        </button>
                        <button
                            class=move || if tab_sig.get() == PortalTab::Progress { "tab active" } else { "tab" }
                            on:click=move |_| switch_tab(PortalTab::Progress)
                        >
                            {move || {
                                let live_suffix = progress_sig.get().map(|p| {
                                    if p.state.is_running() {
                                        format!(" ({}/{} · LIVE)", p.finished_cells, p.total_cells)
                                    } else {
                                        format!(" ({}/{})", p.finished_cells, p.total_cells)
                                    }
                                }).unwrap_or_default();
                                format!("Batch Progress{live_suffix}")
                            }}
                        </button>
                        <button
                            class=move || if tab_sig.get() == PortalTab::Accuracy { "tab active" } else { "tab" }
                            on:click=move |_| switch_tab(PortalTab::Accuracy)
                        >
                            "Answer Accuracy & Pillars"
                        </button>
                        <button
                            class=move || if tab_sig.get() == PortalTab::History { "tab active" } else { "tab" }
                            on:click=move |_| switch_tab(PortalTab::History)
                        >
                            "History: Improvements vs Regressions"
                        </button>
                        <button
                            class=move || if tab_sig.get() == PortalTab::Reproduce { "tab active" } else { "tab" }
                            on:click=move |_| switch_tab(PortalTab::Reproduce)
                        >
                            "Reproduce & Source Provenance"
                        </button>
                        <button
                            class=move || if tab_sig.get() == PortalTab::RawData { "tab active" } else { "tab" }
                            on:click=move |_| switch_tab(PortalTab::RawData)
                        >
                            "Raw Data & Exports"
                        </button>
                    </nav>

                    {live_banner_view}

                    {overview_view}

                    <section class="kpi-grid">
                        {kpis
                            .into_iter()
                            .map(|k| {
                                let succ_txt = format!("{:.0}% ({}/{})", k.success_rate_pct, k.supported_count, k.total_count);
                                let mean_acc = format_opt_pct(k.mean_accuracy_pct);
                                let med_acc = format_opt_pct(k.median_accuracy_pct);
                                let det_txt = if k.verified_count > 0 {
                                    format!("{}/{} T=0", k.deterministic_count, k.verified_count)
                                } else {
                                    "—".to_string()
                                };
                                view! {
                                    <div class="kpi-card">
                                        <div class="kpi-head">
                                            <div>
                                                <div class="kpi-title">{k.display_name}</div>
                                                <div class="kpi-sub">{k.profile_name}</div>
                                            </div>
                                            <a class="sha-pill" href=k.tree_url target="_blank" rel="noopener">
                                                {k.short_sha}
                                            </a>
                                        </div>
                                        <div class="kpi-metrics">
                                            <div>
                                                <span class="lbl">"Success Rate"</span>
                                                <strong>{succ_txt}</strong>
                                            </div>
                                            <div>
                                                <span class="lbl">"Mean Accuracy"</span>
                                                <strong>{mean_acc}</strong>
                                            </div>
                                            <div>
                                                <span class="lbl">"Determinism"</span>
                                                <strong>{det_txt}</strong>
                                            </div>
                                            <div>
                                                <span class="lbl">"Median Prefill"</span>
                                                <strong>{format!("{:.1} tok/s", k.median_prefill_tps)}</strong>
                                            </div>
                                            <div>
                                                <span class="lbl">"Median Decode"</span>
                                                <strong>{format!("{:.2} tok/s", k.median_decode_tps)}</strong>
                                            </div>
                                            <div>
                                                <span class="lbl">"Peak DRAM BW"</span>
                                                <strong>{format!("{:.2} GB/s", k.peak_bw_gbps)}</strong>
                                            </div>
                                            <div>
                                                <span class="lbl">"Median Accuracy"</span>
                                                <strong>{med_acc}</strong>
                                            </div>
                                            <div>
                                                <span class="lbl">"Build+Install"</span>
                                                <strong>{if k.build_install_s > 0.0 { format!("{:.1}s", k.build_install_s) } else { "—".to_string() }}</strong>
                                            </div>
                                            <div>
                                                <span class="lbl">"Runtime-Only"</span>
                                                <strong>{if k.runtime_only_s > 0.0 { format!("{:.1}s", k.runtime_only_s) } else { "—".to_string() }}</strong>
                                            </div>
                                        </div>
                                    </div>
                                }
                            })
                            .collect_view()}
                    </section>

                    {move || match tab_sig.get() {
                        PortalTab::Stages => render_stages_tab(
                            &report_for_stages,
                            &filtered_rows,
                            max_prefill,
                            max_decode,
                            expanded_evals_sig,
                            set_expanded_evals,
                        ),
                        PortalTab::Capabilities => {
                            render_capabilities_tab(&report_for_caps, &filter_for_caps)
                        }
                        PortalTab::Progress => {
                            let prog = progress_sig.get();
                            render_progress_tab(
                                prog.as_ref(),
                                &filter_for_progress,
                                prog_row_filter_sig.get(),
                                set_prog_row_filter,
                                refresh_sigs,
                            )
                        }
                        PortalTab::Accuracy => render_accuracy_tab(
                            &report_for_accuracy,
                            &filtered_rows,
                            expanded_evals_sig,
                            set_expanded_evals,
                        ),
                        PortalTab::History => render_history_tab(&report_for_history, baseline_sig.get(), &filter),
                        PortalTab::Reproduce => {
                            let cards = filter
                                .filter_runtimes(&report_for_repro)
                                .into_iter()
                                .map(|rt| {
                                    let cmd_txt = render_reproduce_commands(rt, None);
                                    let copy_txt = cmd_txt.clone();
                                    let rt_key = format!("{}-{}", rt.runtime_id, rt.profile_id);
                                    let rt_key_btn = rt_key.clone();
                                    let bid = batch_id_for_links.clone();
                                    let lock_link = rt.provenance.lockfile_rel_path.as_ref().map(|rel| {
                                        format!("/data/batches/{bid}/{rel}")
                                    });
                                    let build_s = format_duration_ms(rt.timing.build_and_install_ms());
                                    let run_s = format_duration_ms(rt.timing.runtime_only_ms());
                                    view! {
                                        <div class="repro-card">
                                            <div class="repro-head">
                                                <div>
                                                    <h3>{format!("{} · {}", rt.display_name, rt.profile_display_name)}</h3>
                                                    <div class="cell-sub">{format!("License: {} · Branch: {} · Commit: {}", rt.license, rt.provenance.branch, rt.provenance.commit_sha)}</div>
                                                </div>
                                                <div class="repro-links">
                                                    <a href=rt.provenance.tree_url.clone() target="_blank" rel="noopener">"Browse Source"</a>
                                                    <a href=rt.provenance.archive_url.clone() target="_blank" rel="noopener">"Download Archive"</a>
                                                    {lock_link.map(|href| view! { <a href=href target="_blank" rel="noopener">"Cargo.lock"</a> })}
                                                </div>
                                            </div>
                                            <div class="tech-grid">
                                                <span><strong>"Cluster/Mask: "</strong>{format!("{} ({})", rt.technical_config.cpu_cluster, rt.technical_config.cpu_affinity_mask)}</span>
                                                <span><strong>"Threads/VLEN: "</strong>{format!("{}T · {}b · IME={}", rt.technical_config.threads, rt.technical_config.vlen_bits, rt.technical_config.ime_matrix)}</span>
                                                <span><strong>"Toolchain: "</strong>{rt.technical_config.compiler_toolchain.clone()}</span>
                                                <span><strong>"Build+Install / Runtime: "</strong>{format!("{build_s} / {run_s}")}</span>
                                                <span><strong>"Compile Flags: "</strong><code>{rt.technical_config.compile_flags.join(" ")}</code></span>
                                                <span><strong>"Runtime Flags: "</strong><code>{rt.technical_config.runtime_flags.join(" ")}</code></span>
                                            </div>
                                            <pre class="code-box">{cmd_txt}</pre>
                                            <button
                                                class="btn-copy"
                                                on:click=move |_| {
                                                    copy_to_clipboard(&copy_txt);
                                                    set_copied.set(Some(rt_key_btn.clone()));
                                                }
                                            >
                                                {move || if copied_sig.get().as_deref() == Some(rt_key.as_str()) { "Copied ✓" } else { "Copy Reproduction Script" }}
                                            </button>
                                        </div>
                                    }
                                })
                                .collect_view();
                            view! { <div class="repro-grid">{cards}</div> }.into_any()
                        }
                        PortalTab::RawData => {
                            let bid = report_for_raw.batch_id.clone();
                            let csv_preview = export_results_csv(&report_for_csv, &filter_for_csv);
                            let json_pretty = serde_json::to_string_pretty(&report_for_raw).unwrap_or_default();
                            let preview_slice: String = json_pretty.chars().take(12_000).collect();
                            view! {
                                <div class="raw-panel">
                                    <div class="download-row">
                                        <a class="dl-btn" href=format!("/data/batches/{bid}/progress.json") target="_blank">"Download progress.json"</a>
                                        <a class="dl-btn" href=format!("/data/batches/{bid}/results.json") target="_blank">"Download results.json"</a>
                                        <a class="dl-btn" href=format!("/data/batches/{bid}/results.csv") target="_blank">"Download results.csv"</a>
                                        <a class="dl-btn" href=format!("/data/batches/{bid}/manifest.json") target="_blank">"Download manifest.json"</a>
                                        <a class="dl-btn" href="/data/batches/index.json" target="_blank">"Download index.json"</a>
                                    </div>
                                    <h3>"Filtered CSV Preview"</h3>
                                    <pre class="code-box">{csv_preview}</pre>
                                    <h3>"Sanitized Batch JSON Preview (first 12 KB)"</h3>
                                    <pre class="code-box">{preview_slice}</pre>
                                </div>
                            }
                            .into_any()
                        }
                    }}
                }
                .into_any()
            }}
        </div>
    }
}

fn render_live_banner(
    progress: &BatchProgressReport,
    switch_tab: impl Fn(PortalTab) + Copy + 'static,
    refresh_sigs: LiveRefreshSignals,
) -> AnyView {
    let total = progress.total_cells.max(1);
    #[allow(clippy::cast_precision_loss)]
    let fin_pct = (progress.finished_cells as f64 / total as f64) * 100.0;
    let active_line = summarize_active_execution(progress);
    let bid = progress.batch_id.clone();

    view! {
        <div class="prog-strip live-banner">
            <div class="prog-stats">
                <span class="prog-pill processing">"RUNNING · auto-refresh 5s"</span>
                <span>
                    <strong>{format!("{} / {}", progress.finished_cells, progress.total_cells)}</strong>
                    {format!(" cells finished ({fin_pct:.1}%)")}
                </span>
                {active_line.map(|txt| view! { <span class="live-active-cell">{format!("Active: {txt}")}</span> })}
                <span class="cell-sub">{format!("Updated: {}", progress.updated_at_utc)}</span>
            </div>
            <div class="prog-controls">
                <button
                    class="chip-action"
                    on:click=move |_| switch_tab(PortalTab::Progress)
                >
                    "View Progress Matrix"
                </button>
                <button
                    class="chip-action"
                    on:click=move |_| {
                        spawn_local(refresh_active_batch(bid.clone(), true, refresh_sigs));
                    }
                >
                    "Refresh Now"
                </button>
            </div>
        </div>
    }
    .into_any()
}

fn render_progress_tab(
    progress_opt: Option<&BatchProgressReport>,
    filter: &FilterState,
    row_filter: ProgressRowFilter,
    set_row_filter: WriteSignal<ProgressRowFilter>,
    refresh_sigs: LiveRefreshSignals,
) -> AnyView {
    let Some(progress) = progress_opt else {
        return view! {
            <div class="empty-panel">"No progress matrix available for this batch yet."</div>
        }
        .into_any();
    };

    let filtered = filter_progress_matrix(progress, filter, row_filter);
    let header_view = render_progress_header(progress, row_filter, set_row_filter, refresh_sigs);
    let table_view = render_progress_matrix_table(progress, &filtered);

    view! {
        <section class="progress-panel">
            {header_view}
            {table_view}
        </section>
    }
    .into_any()
}

fn render_progress_header(
    progress: &BatchProgressReport,
    row_filter: ProgressRowFilter,
    set_row_filter: WriteSignal<ProgressRowFilter>,
    refresh_sigs: LiveRefreshSignals,
) -> AnyView {
    let total = progress.total_cells.max(1);
    #[allow(clippy::cast_precision_loss)]
    let fin_pct = (progress.finished_cells as f64 / total as f64) * 100.0;
    #[allow(clippy::cast_precision_loss)]
    let proc_pct = (progress.processing_cells as f64 / total as f64) * 100.0;
    let refresh_batch = progress.batch_id.clone();
    let (state_label, state_cls) = if progress.state.is_running() {
        ("RUNNING · auto-refresh 5s", "processing")
    } else {
        ("FINISHED", "finished")
    };

    view! {
        <div>
            <div class="prog-strip">
                <div class="prog-stats">
                    <span class=format!("prog-pill {state_cls}")>{state_label}</span>
                    <span>
                        <strong>{format!("{} / {}", progress.finished_cells, progress.total_cells)}</strong>
                        {format!(" finished ({fin_pct:.1}%)")}
                    </span>
                    <span class="prog-pill pending">{format!("pending: {}", progress.pending_cells)}</span>
                    <span class="prog-pill processing">{format!("processing: {}", progress.processing_cells)}</span>
                    <span class="prog-pill finished">{format!("finished: {}", progress.finished_cells)}</span>
                    <span class="cell-sub">{format!("Updated: {}", progress.updated_at_utc)}</span>
                </div>

                <div class="prog-controls">
                    <select
                        class="input-select"
                        on:change=move |ev| {
                            let next = match event_target_value(&ev).as_str() {
                                "incomplete" => ProgressRowFilter::IncompleteOnly,
                                "pending" => ProgressRowFilter::PendingOnly,
                                "processing" => ProgressRowFilter::ProcessingOnly,
                                "finished" => ProgressRowFilter::FinishedOnly,
                                _ => ProgressRowFilter::All,
                            };
                            set_row_filter.set(next);
                        }
                    >
                        <option value="all" selected=move || row_filter == ProgressRowFilter::All>"All Matrix Rows"</option>
                        <option value="incomplete" selected=move || row_filter == ProgressRowFilter::IncompleteOnly>"Incomplete Rows Only"</option>
                        <option value="processing" selected=move || row_filter == ProgressRowFilter::ProcessingOnly>"Has Processing Cell"</option>
                        <option value="pending" selected=move || row_filter == ProgressRowFilter::PendingOnly>"Has Pending Cell"</option>
                        <option value="finished" selected=move || row_filter == ProgressRowFilter::FinishedOnly>"All Cells Finished"</option>
                    </select>
                    <button
                        class="chip-action"
                        on:click=move |_| {
                            spawn_local(refresh_active_batch(refresh_batch.clone(), true, refresh_sigs));
                        }
                    >
                        "Refresh Now"
                    </button>
                </div>
            </div>

            <div class="prog-bar-outer" title=format!("{fin_pct:.1}% finished")>
                <div class="prog-bar-finished" style=format!("width: {fin_pct:.2}%")></div>
                <div class="prog-bar-processing" style=format!("width: {proc_pct:.2}%")></div>
            </div>
        </div>
    }
    .into_any()
}

fn render_progress_matrix_table(
    progress: &BatchProgressReport,
    filtered: &crate::view_model::FilteredProgressMatrix<'_>,
) -> AnyView {
    view! {
        <div class="matrix-wrap">
            <table class="matrix-table">
                <thead>
                    <tr>
                        <th class="sticky-col">
                            <div>{format!("Model ({} / {})", filtered.rows.len(), progress.rows.len())}</div>
                            <div class="cell-sub">"Quant · Wave"</div>
                        </th>
                        {filtered
                            .columns
                            .iter()
                            .map(|(_, col)| {
                                let (_, col_cls) = progress_badge(col.status);
                                let phase_line = match (&col.active_phase, &col.active_model_id) {
                                    (Some(ph), Some(mid)) => format!("{ph}: {mid}"),
                                    (Some(ph), None) => format!("phase: {ph}"),
                                    _ => progress_badge(col.status).0.to_string(),
                                };
                                view! {
                                    <th class="matrix-col-head">
                                        <div>{col.runtime_display_name.clone()}</div>
                                        <div class="cell-sub">{col.profile_display_name.clone()}</div>
                                        <div class="cell-outcome">
                                            <span class=format!("prog-pill {col_cls}")>{phase_line}</span>
                                        </div>
                                    </th>
                                }
                            })
                            .collect_view()}
                    </tr>
                </thead>
                <tbody>
                    {filtered
                        .rows
                        .iter()
                        .map(|(row, cells)| {
                            view! {
                                <tr>
                                    <td class="sticky-col">
                                        <div class="cell-title">{row.display_name.clone()}</div>
                                        <div class="cell-sub">
                                            {format!("{} · {} · W{} · {:.2} GiB", row.model_id, row.quantization, row.wave, row.size_gib)}
                                        </div>
                                    </td>
                                    {cells
                                        .iter()
                                        .map(|cell_opt| {
                                            let status = cell_opt
                                                .map_or(CellProgressStatus::Pending, |c| c.status);
                                            let (lbl, cls) = progress_badge(status);
                                            let outcome_note = cell_opt
                                                .and_then(|c| c.result_status)
                                                .map(|rs| status_badge(rs).0);
                                            view! {
                                                <td class="matrix-cell">
                                                    <span class=format!("prog-pill {cls}")>{lbl}</span>
                                                    {outcome_note.map(|n| view! { <div class="cell-outcome">{n}</div> })}
                                                </td>
                                            }
                                        })
                                        .collect_view()}
                                </tr>
                            }
                        })
                        .collect_view()}
                </tbody>
            </table>
        </div>
    }
    .into_any()
}
