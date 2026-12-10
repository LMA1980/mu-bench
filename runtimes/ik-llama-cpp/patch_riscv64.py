#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Idempotent riscv64 / RVA23 portability patcher for upstream ik_llama.cpp."""

from __future__ import annotations

import json
import pathlib
import sys

SENTINEL = "/* mu-bench riscv64 patch */"
PROVENANCE_NOTE = (
    "runtimes/ik-llama-cpp/patch_riscv64.py "
    "(RVA23/RVV 1.0 portability & non-IQK fallback)"
)


def _read_normalized(path: pathlib.Path) -> str:
    if not path.is_file():
        raise RuntimeError(f"Expected upstream file not found: {path}")
    return path.read_text(encoding="utf-8", errors="strict").replace("\r\n", "\n")


def _replace_once(
    text: str, rel_path: str, old: str, new: str, label: str
) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Anchor mismatch in {rel_path} ({label}): expected 1 match, found {count}"
        )
    return text.replace(old, new, 1)


def _patch_file(src_dir: pathlib.Path, rel_path: str, transform) -> bool:
    path = src_dir / rel_path
    text = _read_normalized(path)
    if SENTINEL in text:
        return False
    updated = transform(text, rel_path)
    if SENTINEL not in updated:
        raise RuntimeError(f"Transform for {rel_path} did not emit sentinel")
    path.write_text(updated, encoding="utf-8")
    return True


def _patch_ggml_c(text: str, rel_path: str) -> str:
    old = (
        "inline static __m128 ggml_v_softcap(__m128 x, float s_before, float s_after) {\n"
        "    const __m128 one = _mm_set1_ps(1.0f);\n"
        "    const __m128 exp_two_x = ggml_v_expf(_mm_mul_ps(x, _mm_set1_ps(2.f*s_before)));\n"
        "    const __m128 th = _mm_div_ps(_mm_sub_ps(exp_two_x, one), _mm_add_ps(exp_two_x, one));\n"
        "    return _mm_mul_ps(th, _mm_set1_ps(s_after));\n"
        "}\n"
        "\n"
        "#endif // __ARM_NEON / __AVX2__ / __SSE2__"
    )
    new = (
        "inline static __m128 ggml_v_softcap(__m128 x, float s_before, float s_after) {\n"
        "    const __m128 one = _mm_set1_ps(1.0f);\n"
        "    const __m128 exp_two_x = ggml_v_expf(_mm_mul_ps(x, _mm_set1_ps(2.f*s_before)));\n"
        "    const __m128 th = _mm_div_ps(_mm_sub_ps(exp_two_x, one), _mm_add_ps(exp_two_x, one));\n"
        "    return _mm_mul_ps(th, _mm_set1_ps(s_after));\n"
        "}\n"
        "\n"
        "#else\n"
        f"{SENTINEL}\n"
        "inline static void ggml_vec_sigmoid_mul_f32(int n, const float * x, const float * y, float * z) {\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        z[i] = y[i] / (1.0f + expf(-x[i]));\n"
        "    }\n"
        "}\n"
        "\n"
        "inline static void ggml_vec_simd_sigmoid_f32(int n, const float * x, float * y) {\n"
        "    ggml_vec_sigmoid_f32(n, y, x);\n"
        "}\n"
        "\n"
        "#endif // __ARM_NEON / __AVX2__ / __SSE2__"
    )
    return _replace_once(text, rel_path, old, new, "scalar sigmoid fallback")


def _patch_iqk_gemm_ktquants(text: str, rel_path: str) -> str:
    old = (
        '#include "iqk_common.h"\n'
        '#include "iqk_gemm_ktquants.h"\n'
        '#include "ggml.h"\n'
        '#include "tq-lut-i8.h"\n'
        "\n"
        "#ifdef IQK_IMPLEMENT\n"
        "\n"
        '#include "ggml-impl.h"'
    )
    new = (
        f"{SENTINEL}\n"
        '#include "iqk_common.h"\n'
        '#include "iqk_gemm_ktquants.h"\n'
        '#include "ggml.h"\n'
        "\n"
        "#ifdef IQK_IMPLEMENT\n"
        "\n"
        '#include "ggml-impl.h"\n'
        '#include "tq-lut-i8.h"'
    )
    return _replace_once(text, rel_path, old, new, "tq-lut-i8.h guard")


def _patch_iqk_cpu_ops(text: str, rel_path: str) -> str:
    old = (
        '#include "iqk_cpu_ops.h"\n'
        '#include "iqk_utils.h"\n'
        '#include "iqk_common.h"\n'
        '#include "ggml.h"'
    )
    new = (
        '#include "iqk_cpu_ops.h"\n'
        '#include "iqk_utils.h"\n'
        '#include "iqk_common.h"\n'
        '#include "ggml.h"\n'
        f"{SENTINEL}\n"
        "#ifndef IQK_IMPLEMENT\n"
        '#include "ggml-impl.h"\n'
        "#define GGML_COMMON_DECL_C\n"
        "#define GGML_COMMON_IMPL_C\n"
        '#include "ggml-common.h"\n'
        "#endif"
    )
    return _replace_once(text, rel_path, old, new, "non-IQK ggml headers")


def _patch_iqk_quantize(text: str, rel_path: str) -> str:
    old_q8_0_open = (
        "                y[i].qs[4*j + 3] = vgetq_lane_s32(vi, 3);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "#else\n"
        "    for (int i = 0; i < nb; i++) {\n"
        "        int i4 = i/4, ir = i%4;\n"
        "        // Load elements into 4 AVX vectors\n"
        "        __m256 v0 = _mm256_loadu_ps( x );"
    )
    new_q8_0_open = (
        "                y[i].qs[4*j + 3] = vgetq_lane_s32(vi, 3);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "#elif defined(__AVX2__)\n"
        "    for (int i = 0; i < nb; i++) {\n"
        "        int i4 = i/4, ir = i%4;\n"
        "        // Load elements into 4 AVX vectors\n"
        "        __m256 v0 = _mm256_loadu_ps( x );"
    )
    text = _replace_once(
        text, rel_path, old_q8_0_open, new_q8_0_open, "q8_0_x4 AVX2 guard"
    )

    old_q8_0_close = (
        "        if (i < nb4) {\n"
        "            _mm256_storeu_si256((__m256i *)y4[i4].qs + ir, i0);\n"
        "        } else {\n"
        "            _mm256_storeu_si256((__m256i *)y[i].qs, i0);\n"
        "        }\n"
        "    }\n"
        "#endif\n"
        "}\n"
        "\n"
        "namespace {\n"
        "template <typename Block, typename Block_x4>\n"
        "void quantize_row_q8_1_x4_T("
    )
    new_q8_0_close = (
        "        if (i < nb4) {\n"
        "            _mm256_storeu_si256((__m256i *)y4[i4].qs + ir, i0);\n"
        "        } else {\n"
        "            _mm256_storeu_si256((__m256i *)y[i].qs, i0);\n"
        "        }\n"
        "    }\n"
        "#else\n"
        f"    {SENTINEL}\n"
        "    for (int i = 0; i < nb; i++) {\n"
        "        const int i4 = i / 4, ir = i % 4;\n"
        "        float amax = 0.0f;\n"
        "        for (int j = 0; j < 32; j++) {\n"
        "            const float v = fabsf(x[i * 32 + j]);\n"
        "            if (v > amax) amax = v;\n"
        "        }\n"
        "        const float d = amax / 127.0f;\n"
        "        const float id = d != 0.0f ? 1.0f / d : 0.0f;\n"
        "        if (i < nb4) {\n"
        "            y4[i4].d[ir] = GGML_FP32_TO_FP16(d);\n"
        "        } else {\n"
        "            y[i].d = GGML_FP32_TO_FP16(d);\n"
        "        }\n"
        "        int8_t * dst_qs = (i < nb4) ? (y4[i4].qs + 32 * ir) : y[i].qs;\n"
        "        for (int j = 0; j < 32; j++) {\n"
        "            int q = (int) roundf(x[i * 32 + j] * id);\n"
        "            q = std::max(-127, std::min(127, q));\n"
        "            dst_qs[j] = (int8_t) q;\n"
        "        }\n"
        "    }\n"
        "#endif\n"
        "}\n"
        "\n"
        "namespace {\n"
        "template <typename Block, typename Block_x4>\n"
        "void quantize_row_q8_1_x4_T("
    )
    text = _replace_once(
        text, rel_path, old_q8_0_close, new_q8_0_close, "q8_0_x4 scalar fallback"
    )

    old_q8_1_open = (
        "                y[i].s = GGML_FP32_TO_BF16(d * vaddvq_s32(accv)).bits;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "#else\n"
        "    for (int i = 0; i < nb; i++) {\n"
        "        int i4 = i/4, ir = i%4;\n"
        "        // Load elements into 4 AVX vectors\n"
        "        __m256 v0 = _mm256_loadu_ps( x );"
    )
    new_q8_1_open = (
        "                y[i].s = GGML_FP32_TO_BF16(d * vaddvq_s32(accv)).bits;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "#elif defined(__AVX2__)\n"
        "    for (int i = 0; i < nb; i++) {\n"
        "        int i4 = i/4, ir = i%4;\n"
        "        // Load elements into 4 AVX vectors\n"
        "        __m256 v0 = _mm256_loadu_ps( x );"
    )
    text = _replace_once(
        text, rel_path, old_q8_1_open, new_q8_1_open, "q8_1_x4_T AVX2 guard"
    )

    old_q8_1_close = (
        "        if (i < nb4) {\n"
        "            _mm256_storeu_si256((__m256i *)y4[i4].qs + ir, i0);\n"
        "        } else {\n"
        "            _mm256_storeu_si256((__m256i *)y[i].qs, i0);\n"
        "        }\n"
        "    }\n"
        "#endif\n"
        "}\n"
        "}\n"
        "\n"
        "void quantize_row_q8_1_x4("
    )
    new_q8_1_close = (
        "        if (i < nb4) {\n"
        "            _mm256_storeu_si256((__m256i *)y4[i4].qs + ir, i0);\n"
        "        } else {\n"
        "            _mm256_storeu_si256((__m256i *)y[i].qs, i0);\n"
        "        }\n"
        "    }\n"
        "#else\n"
        "    for (int i = 0; i < nb; i++) {\n"
        "        const int i4 = i / 4, ir = i % 4;\n"
        "        float amax = 0.0f;\n"
        "        for (int j = 0; j < QK8_1; j++) {\n"
        "            const float v = fabsf(x[i * QK8_1 + j]);\n"
        "            if (v > amax) amax = v;\n"
        "        }\n"
        "        float d = amax / 127.0f;\n"
        "        if constexpr (std::is_same_v<Block, block_q8_1>) {\n"
        "            if (i < nb4) {\n"
        "                y4[i4].d[ir] = GGML_FP32_TO_FP16(d);\n"
        "            } else {\n"
        "                y[i].d = GGML_FP32_TO_FP16(d);\n"
        "            }\n"
        "        } else {\n"
        "            auto t = GGML_FP32_TO_BF16(d);\n"
        "            d = ggml_bf16_to_fp32(t);\n"
        "            if (i < nb4) {\n"
        "                y4[i4].d[ir] = t.bits;\n"
        "            } else {\n"
        "                y[i].d = t.bits;\n"
        "            }\n"
        "        }\n"
        "        const float id = d > 0.0f ? 1.0f / d : 0.0f;\n"
        "        int8_t * dst_qs = (i < nb4) ? (y4[i4].qs + QK8_1 * ir) : y[i].qs;\n"
        "        int isum = 0;\n"
        "        for (int j = 0; j < QK8_1; j++) {\n"
        "            int q = (int) roundf(x[i * QK8_1 + j] * id);\n"
        "            q = std::max(-127, std::min(127, q));\n"
        "            dst_qs[j] = (int8_t) q;\n"
        "            isum += q;\n"
        "        }\n"
        "        if constexpr (std::is_same_v<Block, block_q8_1>) {\n"
        "            if (i < nb4) {\n"
        "                y4[i4].d[ir + 4] = GGML_FP32_TO_FP16(d * isum);\n"
        "            } else {\n"
        "                y[i].s = GGML_FP32_TO_FP16(d * isum);\n"
        "            }\n"
        "        } else {\n"
        "            if (i < nb4) {\n"
        "                auto * i16 = (int16_t *) y4[i4].d;\n"
        "                i16[ir + 4] = (int16_t) isum;\n"
        "            } else {\n"
        "                auto * i16 = (int16_t *) &y[i].s;\n"
        "                i16[0] = (int16_t) isum;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "#endif\n"
        "}\n"
        "}\n"
        "\n"
        "void quantize_row_q8_1_x4("
    )
    text = _replace_once(
        text, rel_path, old_q8_1_close, new_q8_1_close, "q8_1_x4_T scalar fallback"
    )

    old_repack_q8_kv = (
        "            vst1q_s8_x2(qy + 96 + 128*ib, m3);\n"
        "#else\n"
        "            // TODO\n"
        "            for (int l = 0; l < 4; ++l) {\n"
        "                for (int k = 0; k < 8; ++k) for (int i = 0; i < 4; ++i) {\n"
        "                    y[ib].qs[32*l+4*k+i+  0] = x8[k][ib].qs[i+4*l+ 0];\n"
        "                    y[ib].qs[32*l+4*k+i+128] = x8[k][ib].qs[i+4*l+16];\n"
        "                }\n"
        "            }\n"
        "#endif"
    )
    new_repack_q8_kv = (
        "            vst1q_s8_x2(qy + 96 + 128*ib, m3);\n"
        "#else\n"
        "            for (int l = 0; l < 4; ++l) {\n"
        "                for (int k = 0; k < 8; ++k) {\n"
        "                    for (int i = 0; i < 4; ++i) {\n"
        "                        qy[128 * ib + 32 * l + 4 * k + i] = x8[k][16 * ib + 4 * l + i];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "#endif"
    )
    return _replace_once(
        text, rel_path, old_repack_q8_kv, new_repack_q8_kv, "repack_q8_KV scalar fallback"
    )


def _patch_iqk_mul_mat(text: str, rel_path: str) -> str:
    marker = "\n#else  // IQK_IMPLEMENT\n"
    count = text.count(marker)
    if count != 1:
        raise RuntimeError(
            f"Anchor mismatch in {rel_path} (IQK_IMPLEMENT #else): expected 1 match, found {count}"
        )
    prefix, _ = text.split(marker, 1)
    replacement = (
        f"\n#else  // IQK_IMPLEMENT\n"
        f"{SENTINEL}\n\n"
        "#include <algorithm>\n"
        "#include <cmath>\n"
        "#include <utility>\n\n"
        '#include "ggml-impl.h"\n'
        '#include "iqk_mul_mat.h"\n\n'
        'extern "C" IQK_API bool iqk_mul_mat(long, long, long,\n'
        "        int, const void *, long,\n"
        "        int, const void *, long,\n"
        "        float *, long, int, int) {\n"
        "    return false;\n"
        "}\n\n"
        'extern "C" IQK_API bool iqk_mul_mat_4d(long, long, long,\n'
        "        long, long, long, long,\n"
        "        long, long, long, long, long, long,\n"
        "        int, const void *, long,\n"
        "        int, const void *, long,\n"
        "        float *, long, int, int) {\n"
        "    return false;\n"
        "}\n\n"
        'extern "C" IQK_API bool iqk_mul_mat_moe(long, long, long, int,\n'
        "        int, const void *, long,\n"
        "        int, const void *, long,\n"
        "        float *, long, long, const void *, int, int) {\n"
        "    return false;\n"
        "}\n\n"
        'extern "C" IQK_API bool iqk_moe_fused_up_gate(long, long, long, int, int,\n'
        "        int, const void *, const void *, long,\n"
        "        int, const void *, long,\n"
        "        const char *, const char *,\n"
        "        float *, long, long, const void *, float,\n"
        "        float, float, int, int) {\n"
        "    return false;\n"
        "}\n\n"
        'extern "C" IQK_API int iqk_dequant_type(int type, int) {\n'
        "    return type;\n"
        "}\n\n"
        'extern "C" IQK_API void iqk_topk_moe(int n_experts, int n_experts_used, int nrows, const float * logits,\n'
        "        float * weights, int32_t * ids, int ith, int nth) {\n"
        "    const int npt = (nrows + nth - 1) / nth;\n"
        "    const int first = ith * npt;\n"
        "    const int last = std::min(nrows, first + npt);\n"
        "    for (int row = first; row < last; ++row) {\n"
        "        const float * row_logits = logits + row * n_experts;\n"
        "        float * row_weights = weights + row * n_experts_used;\n"
        "        int32_t * row_ids = ids + row * n_experts;\n"
        "        for (int j = 0; j < n_experts; ++j) {\n"
        "            row_ids[j] = j;\n"
        "        }\n"
        "        std::partial_sort(row_ids, row_ids + n_experts_used, row_ids + n_experts,\n"
        "                [row_logits](int i1, int i2) { return row_logits[i1] > row_logits[i2]; });\n"
        "        const float max_l = row_logits[row_ids[0]];\n"
        "        float sum = 0.0f;\n"
        "        for (int j = 0; j < n_experts_used; ++j) {\n"
        "            const float p = expf(row_logits[row_ids[j]] - max_l);\n"
        "            row_weights[j] = p;\n"
        "            sum += p;\n"
        "        }\n"
        "        for (int j = n_experts_used; j < n_experts; ++j) {\n"
        "            sum += expf(row_logits[row_ids[j]] - max_l);\n"
        "        }\n"
        "        const float norm = 1.0f / sum;\n"
        "        for (int j = 0; j < n_experts_used; ++j) {\n"
        "            row_weights[j] *= norm;\n"
        "        }\n"
        "    }\n"
        "}\n\n"
        'extern "C" IQK_API bool iqk_fused_delta_net(int, int, int, int, int, int,\n'
        "        size_t, size_t, size_t,\n"
        "        const float *, const float *, const float *, const float *, const float *,\n"
        "        const float *, float *, float *, float *, int, int, int) {\n"
        "    return false;\n"
        "}\n\n"
        'extern "C" IQK_API bool iqk_indexer_topk(struct ggml_tensor *, void *, barrier_t, void *, int, int) {\n'
        "    return false;\n"
        "}\n\n"
        'extern "C" IQK_API size_t iqk_idx_topk_work_buffer_size(const struct ggml_tensor *, int) {\n'
        "    return 0;\n"
        "}\n\n"
        "#endif\n"
    )
    return prefix + replacement


def _patch_iqk_flash_attn(text: str, rel_path: str) -> str:
    marker = "\n#else\n\nbool iqk_flash_attn_noalibi("
    count = text.count(marker)
    if count != 1:
        raise RuntimeError(
            f"Anchor mismatch in {rel_path} (flash_attn #else): expected 1 match, found {count}"
        )
    prefix, _ = text.split(marker, 1)
    replacement = (
        f"\n#else\n"
        f"{SENTINEL}\n\n"
        'extern "C" IQK_API size_t iqk_fa_work_buffer_size(const struct ggml_tensor *, int) {\n'
        "    return 0;\n"
        "}\n\n"
        'extern "C" IQK_API bool iqk_flash_attn_noalibi(\n'
        "        int, int, float,\n"
        "        int, int, long, long,\n"
        "        int, int, long, long,\n"
        "        int, int, long, long,\n"
        "        int, int, long,\n"
        "        int, int, int, int, int, int,\n"
        "        int, int, int, int,\n"
        "        const void *, const void *, const void *, const void *, const void *,\n"
        "        float, float, float *,\n"
        "        void *, barrier_t, void *,\n"
        "        int, int, int, const struct ggml_tensor *) {\n"
        "    return false;\n"
        "}\n\n"
        "#endif\n"
    )
    return prefix + replacement


def _patch_src_llama_cpp(text: str, rel_path: str) -> str:
    old = "    cparams.fused_idx_topk   = params.fused_idx_topk;"
    new = (
        "    cparams.fused_idx_topk   = params.fused_idx_topk;\n"
        f"    {SENTINEL}\n"
        "#if !defined(__AVX2__) && !defined(__ARM_FEATURE_DOTPROD)\n"
        "    cparams.fused_moe_up_gate = false;\n"
        "    cparams.fused_up_gate     = false;\n"
        "    cparams.fused_idx_topk    = false;\n"
        "#endif"
    )
    return _replace_once(text, rel_path, old, new, "non-IQK fused op clamp")


def _update_provenance(prov_path: pathlib.Path) -> None:
    if not prov_path.is_file():
        return
    doc = json.loads(prov_path.read_text(encoding="utf-8"))
    applied = doc.setdefault("patches_applied", [])
    if PROVENANCE_NOTE not in applied:
        applied.append(PROVENANCE_NOTE)
    prov_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    if len(argv) < 2 or len(argv) > 3:
        sys.stderr.write(
            "Usage: patch_riscv64.py <src_dir> [provenance_json_path]\n"
        )
        return 2

    src_dir = pathlib.Path(argv[1])
    if not src_dir.is_dir():
        sys.stderr.write(f"Source directory not found: {src_dir}\n")
        return 1

    patches = [
        ("ggml/src/ggml.c", _patch_ggml_c),
        ("ggml/src/iqk/iqk_gemm_ktquants.cpp", _patch_iqk_gemm_ktquants),
        ("ggml/src/iqk/iqk_cpu_ops.cpp", _patch_iqk_cpu_ops),
        ("ggml/src/iqk/iqk_quantize.cpp", _patch_iqk_quantize),
        ("ggml/src/iqk/iqk_mul_mat.cpp", _patch_iqk_mul_mat),
        ("ggml/src/iqk/iqk_flash_attn.cpp", _patch_iqk_flash_attn),
        ("src/llama.cpp", _patch_src_llama_cpp),
    ]

    modified = 0
    for rel_path, fn in patches:
        if _patch_file(src_dir, rel_path, fn):
            modified += 1

    if len(argv) == 3:
        _update_provenance(pathlib.Path(argv[2]))

    print(f"patch_riscv64.py: applied {modified} file patches ({len(patches)} checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
