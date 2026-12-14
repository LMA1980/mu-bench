use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn write_fixture_file(root: &Path, rel: &str, content: &str) {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fixture parent dir");
    }
    fs::write(path, content).expect("write fixture file");
}

fn create_upstream_fixture(src_dir: &Path) {
    create_ggml_fixtures(src_dir);
    create_iqk_quantize_fixture(src_dir);
    create_iqk_dispatch_and_llama_fixtures(src_dir);
}

fn create_ggml_fixtures(src_dir: &Path) {
    write_fixture_file(
        src_dir,
        "ggml/src/ggml.c",
        "inline static __m128 ggml_v_softcap(__m128 x, float s_before, float s_after) {\n\
         \x20   const __m128 one = _mm_set1_ps(1.0f);\n\
         \x20   const __m128 exp_two_x = ggml_v_expf(_mm_mul_ps(x, _mm_set1_ps(2.f*s_before)));\n\
         \x20   const __m128 th = _mm_div_ps(_mm_sub_ps(exp_two_x, one), _mm_add_ps(exp_two_x, one));\n\
         \x20   return _mm_mul_ps(th, _mm_set1_ps(s_after));\n\
         }\n\
         \n\
         #endif // __ARM_NEON / __AVX2__ / __SSE2__\n",
    );

    write_fixture_file(
        src_dir,
        "ggml/src/iqk/iqk_gemm_ktquants.cpp",
        "#include \"iqk_common.h\"\n\
         #include \"iqk_gemm_ktquants.h\"\n\
         #include \"ggml.h\"\n\
         #include \"tq-lut-i8.h\"\n\
         \n\
         #ifdef IQK_IMPLEMENT\n\
         \n\
         #include \"ggml-impl.h\"\n\
         #endif\n",
    );

    write_fixture_file(
        src_dir,
        "ggml/src/iqk/iqk_cpu_ops.cpp",
        "#define IQK_IMPLEMENT\n\
         #include \"iqk_cpu_ops.h\"\n\
         #include \"iqk_utils.h\"\n\
         #include \"iqk_common.h\"\n\
         #include \"ggml.h\"\n",
    );
}

fn create_iqk_quantize_fixture(src_dir: &Path) {
    write_fixture_file(
        src_dir,
        "ggml/src/iqk/iqk_quantize.cpp",
        "                y[i].qs[4*j + 3] = vgetq_lane_s32(vi, 3);\n\
         \x20           }\n\
         \x20       }\n\
         \x20   }\n\
         #else\n\
         \x20   for (int i = 0; i < nb; i++) {\n\
         \x20       int i4 = i/4, ir = i%4;\n\
         \x20       // Load elements into 4 AVX vectors\n\
         \x20       __m256 v0 = _mm256_loadu_ps( x );\n\
         \x20       if (i < nb4) {\n\
         \x20           _mm256_storeu_si256((__m256i *)y4[i4].qs + ir, i0);\n\
         \x20       } else {\n\
         \x20           _mm256_storeu_si256((__m256i *)y[i].qs, i0);\n\
         \x20       }\n\
         \x20   }\n\
         #endif\n\
         }\n\
         \n\
         namespace {\n\
         template <typename Block, typename Block_x4>\n\
         void quantize_row_q8_1_x4_T(const float * x, Block * y, int64_t k) {\n\
         \x20   if (1) {\n\
         \x20       if (1) {\n\
         \x20           if (1) {\n\
         \x20               y[i].s = GGML_FP32_TO_BF16(d * vaddvq_s32(accv)).bits;\n\
         \x20           }\n\
         \x20       }\n\
         \x20   }\n\
         #else\n\
         \x20   for (int i = 0; i < nb; i++) {\n\
         \x20       int i4 = i/4, ir = i%4;\n\
         \x20       // Load elements into 4 AVX vectors\n\
         \x20       __m256 v0 = _mm256_loadu_ps( x );\n\
         \x20       if (i < nb4) {\n\
         \x20           _mm256_storeu_si256((__m256i *)y4[i4].qs + ir, i0);\n\
         \x20       } else {\n\
         \x20           _mm256_storeu_si256((__m256i *)y[i].qs, i0);\n\
         \x20       }\n\
         \x20   }\n\
         #endif\n\
         }\n\
         }\n\
         \n\
         void quantize_row_q8_1_x4(const float * x, void * vy, int64_t k) {}\n\
         \n\
         static void repack_q8_KV(int64_t nrows, int64_t n_per_row, const char * cx, char * cy, bool online) {\n\
         \x20   for (int ib = 0; ib < n_per_row/16; ++ib) {\n\
         #ifdef __AVX2__\n\
         \x20       (void) ib;\n\
         #elif defined __ARM_NEON\n\
         \x20           vst1q_s8_x2(qy + 96 + 128*ib, m3);\n\
         #else\n\
         \x20           // TODO\n\
         \x20           for (int l = 0; l < 4; ++l) {\n\
         \x20               for (int k = 0; k < 8; ++k) for (int i = 0; i < 4; ++i) {\n\
         \x20                   y[ib].qs[32*l+4*k+i+  0] = x8[k][ib].qs[i+4*l+ 0];\n\
         \x20                   y[ib].qs[32*l+4*k+i+128] = x8[k][ib].qs[i+4*l+16];\n\
         \x20               }\n\
         \x20           }\n\
         #endif\n\
         \x20   }\n\
         }\n",
    );
}

fn create_iqk_dispatch_and_llama_fixtures(src_dir: &Path) {
    // Exercise CRLF normalization as present in upstream ik_llama.cpp.
    write_fixture_file(
        src_dir,
        "ggml/src/iqk/iqk_mul_mat.cpp",
        "#if defined IQK_IMPLEMENT\r\n\
         bool iqk_dummy() { return true; }\r\n\
         #else  // IQK_IMPLEMENT\r\n\
         #include \"ggml-impl.h\"\r\n\
         extern \"C\" IQK_API bool iqk_mul_mat(int, long, long, long, int, const void *, long, int, const void *, long, float *, long, int, int) {\r\n\
         \x20   GGML_ABORT(\"Unsupported CPU. You may need to manually set compilation flags\\n\");\r\n\
         \x20   return false;\r\n\
         }\r\n\
         #endif\r\n",
    );

    write_fixture_file(
        src_dir,
        "ggml/src/iqk/iqk_flash_attn.cpp",
        "#if defined IQK_IMPLEMENT && defined GGML_IQK_FLASH_ATTENTION\n\
         bool iqk_fa_dummy() { return true; }\n\
         #else\n\
         \n\
         bool iqk_flash_attn_noalibi(int type_q) {\n\
         \x20   return false;\n\
         }\n\
         \n\
         #endif\n",
    );

    write_fixture_file(
        src_dir,
        "src/llama.cpp",
        "    cparams.dsa = params.dsa;\n\
         \x20   cparams.fused_idx_topk   = params.fused_idx_topk;\n\
         \x20   cparams.swa_compress     = params.swa_compress;\n",
    );
}

const PATCHED_FILES: [&str; 7] = [
    "ggml/src/ggml.c",
    "ggml/src/iqk/iqk_gemm_ktquants.cpp",
    "ggml/src/iqk/iqk_cpu_ops.cpp",
    "ggml/src/iqk/iqk_quantize.cpp",
    "ggml/src/iqk/iqk_mul_mat.cpp",
    "ggml/src/iqk/iqk_flash_attn.cpp",
    "src/llama.cpp",
];

#[test]
fn ik_llama_riscv64_patcher_is_idempotent_and_records_provenance() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("repo root");
    let patcher: PathBuf = repo_root.join("runtimes/ik-llama-cpp/patch_riscv64.py");
    assert!(patcher.is_file(), "missing patcher {}", patcher.display());

    let tmp_root = std::env::temp_dir().join(format!("ik_llama_patch_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    let src_dir = tmp_root.join("src");
    create_upstream_fixture(&src_dir);

    let prov_path = tmp_root.join("provenance.json");
    fs::write(
        &prov_path,
        r#"{"short_sha":"acb18b1d","patches_applied":[]}"#,
    )
    .expect("write provenance");

    let run1 = Command::new("python3")
        .arg(&patcher)
        .arg(&src_dir)
        .arg(&prov_path)
        .output()
        .expect("run patch_riscv64.py first pass");
    assert!(
        run1.status.success(),
        "first pass failed: {}",
        String::from_utf8_lossy(&run1.stderr)
    );

    let ggml_c = fs::read_to_string(src_dir.join("ggml/src/ggml.c")).unwrap();
    assert!(ggml_c.contains("ggml_vec_simd_sigmoid_f32"));
    assert!(ggml_c.contains("ggml_vec_sigmoid_mul_f32"));

    let iqk_cpu = fs::read_to_string(src_dir.join("ggml/src/iqk/iqk_cpu_ops.cpp")).unwrap();
    assert!(iqk_cpu.contains("#define GGML_COMMON_DECL_C"));

    let iqk_q = fs::read_to_string(src_dir.join("ggml/src/iqk/iqk_quantize.cpp")).unwrap();
    assert_eq!(iqk_q.matches("#elif defined(__AVX2__)").count(), 2);
    assert!(iqk_q.contains("qy[128 * ib + 32 * l + 4 * k + i] = x8[k][16 * ib + 4 * l + i];"));
    assert!(!iqk_q.contains("y[ib].qs[32*l+4*k+i"));

    let iqk_mm = fs::read_to_string(src_dir.join("ggml/src/iqk/iqk_mul_mat.cpp")).unwrap();
    assert!(iqk_mm.contains("iqk_topk_moe"));
    assert!(!iqk_mm.contains("GGML_ABORT(\"Unsupported CPU"));

    let iqk_fa = fs::read_to_string(src_dir.join("ggml/src/iqk/iqk_flash_attn.cpp")).unwrap();
    assert!(iqk_fa.contains("iqk_fa_work_buffer_size"));

    let llama_cpp = fs::read_to_string(src_dir.join("src/llama.cpp")).unwrap();
    assert!(llama_cpp.contains("cparams.fused_moe_up_gate = false;"));

    let prov: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&prov_path).unwrap()).unwrap();
    assert_eq!(prov["patches_applied"].as_array().unwrap().len(), 1);

    let first_pass_contents: Vec<Vec<u8>> = PATCHED_FILES
        .iter()
        .map(|rel| fs::read(src_dir.join(rel)).unwrap())
        .collect();

    let run2 = Command::new("python3")
        .arg(&patcher)
        .arg(&src_dir)
        .arg(&prov_path)
        .output()
        .expect("run patch_riscv64.py second pass");
    assert!(
        run2.status.success(),
        "second pass failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );

    let second_pass_contents: Vec<Vec<u8>> = PATCHED_FILES
        .iter()
        .map(|rel| fs::read(src_dir.join(rel)).unwrap())
        .collect();
    assert_eq!(first_pass_contents, second_pass_contents);

    let prov_after: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&prov_path).unwrap()).unwrap();
    assert_eq!(prov_after["patches_applied"].as_array().unwrap().len(), 1);

    let _ = fs::remove_dir_all(&tmp_root);
}
