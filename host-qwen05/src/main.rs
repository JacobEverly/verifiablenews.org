use methods::{QWEN05_INFERENCE_ELF, QWEN05_INFERENCE_ID};
use risc0_zkvm::{default_executor, default_prover, ExecutorEnv};
use std::fs;
use std::path::Path;
use std::time::Instant;

// Model constants (must match guest)
const HIDDEN_SIZE: usize = 896;
const INTERMEDIATE_SIZE: usize = 4864;
const NUM_HEADS: usize = 14;
const NUM_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 128
const NUM_LAYERS: usize = 24;
const VOCAB_SIZE: usize = 151936;
const ACT_SCALE: i32 = 65536;
const ACT_SHIFT: i32 = 16;
// Per-row weight scales loaded from binary files (no global WEIGHT_SHIFT)

// Layer weight element counts (i16 weights = 2 bytes each)
const Q_PROJ_ELEMS: usize = HIDDEN_SIZE * HIDDEN_SIZE;
const K_PROJ_ELEMS: usize = KV_DIM * HIDDEN_SIZE;
const V_PROJ_ELEMS: usize = KV_DIM * HIDDEN_SIZE;
const O_PROJ_ELEMS: usize = HIDDEN_SIZE * HIDDEN_SIZE;
const GATE_PROJ_ELEMS: usize = INTERMEDIATE_SIZE * HIDDEN_SIZE;
const UP_PROJ_ELEMS: usize = INTERMEDIATE_SIZE * HIDDEN_SIZE;
const DOWN_PROJ_ELEMS: usize = HIDDEN_SIZE * INTERMEDIATE_SIZE;

// ============================================================
// Weight loading
// ============================================================

const W32_SHIFT: i32 = 24; // i32 weight scale = 2^24

struct LayerWeights {
    q_scale: Vec<i32>,
    q_proj: Vec<i16>,
    k_scale: Vec<i32>,
    k_proj: Vec<i16>,
    v_scale: Vec<i32>,
    v_proj: Vec<i16>,
    o_scale: Vec<i32>,
    o_proj: Vec<i16>,
    gate_scale: Vec<i32>,
    gate_proj: Vec<i16>,
    up_scale: Vec<i32>,
    up_proj: Vec<i16>,
    down_scale: Vec<i32>,
    down_proj: Vec<i16>,
    q_bias: Vec<i32>,
    k_bias: Vec<i32>,
    v_bias: Vec<i32>,
    input_ln: Vec<i32>,
    post_attn_ln: Vec<i32>,
    // Optional i32 high-precision weights for V-proj and O-proj
    v_proj_i32: Option<Vec<i32>>,
    o_proj_i32: Option<Vec<i32>>,
}

struct LayerHints {
    q_hint: Vec<i64>,
    k_hint: Vec<i64>,
    v_hint: Vec<i64>,
    o_hint: Vec<i64>,
    gate_hint: Vec<i64>,
    up_hint: Vec<i64>,
    down_hint: Vec<i64>,
}

fn slice_i16(data: &[u8], offset: usize, count: usize) -> Vec<i16> {
    let byte_len = count * 2;
    data[offset..offset + byte_len]
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect()
}

fn slice_i32(data: &[u8], offset: usize, count: usize) -> Vec<i32> {
    let byte_len = count * 4;
    data[offset..offset + byte_len]
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn load_i16_from_file(path: &Path) -> Vec<i16> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    bytes.chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect()
}

fn load_i32_from_file(path: &Path) -> Vec<i32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    assert!(bytes.len() % 4 == 0);
    bytes.chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn load_layer_weights(weights_dir: &Path, layer: usize) -> LayerWeights {
    let layer_path = weights_dir.join(format!("layer{}.bin", layer));
    let data = fs::read(&layer_path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", layer_path.display(), e));

    let mut offset = 0;
    // Format: [scale_i32, matrix_i16] pairs for 7 projections, then biases, then norms
    let q_scale = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let q_proj = slice_i16(&data, offset, Q_PROJ_ELEMS); offset += Q_PROJ_ELEMS * 2;
    let k_scale = slice_i32(&data, offset, KV_DIM); offset += KV_DIM * 4;
    let k_proj = slice_i16(&data, offset, K_PROJ_ELEMS); offset += K_PROJ_ELEMS * 2;
    let v_scale = slice_i32(&data, offset, KV_DIM); offset += KV_DIM * 4;
    let v_proj = slice_i16(&data, offset, V_PROJ_ELEMS); offset += V_PROJ_ELEMS * 2;
    let o_scale = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let o_proj = slice_i16(&data, offset, O_PROJ_ELEMS); offset += O_PROJ_ELEMS * 2;
    let gate_scale = slice_i32(&data, offset, INTERMEDIATE_SIZE); offset += INTERMEDIATE_SIZE * 4;
    let gate_proj = slice_i16(&data, offset, GATE_PROJ_ELEMS); offset += GATE_PROJ_ELEMS * 2;
    let up_scale = slice_i32(&data, offset, INTERMEDIATE_SIZE); offset += INTERMEDIATE_SIZE * 4;
    let up_proj = slice_i16(&data, offset, UP_PROJ_ELEMS); offset += UP_PROJ_ELEMS * 2;
    let down_scale = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let down_proj = slice_i16(&data, offset, DOWN_PROJ_ELEMS); offset += DOWN_PROJ_ELEMS * 2;
    let q_bias = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let k_bias = slice_i32(&data, offset, KV_DIM); offset += KV_DIM * 4;
    let v_bias = slice_i32(&data, offset, KV_DIM); offset += KV_DIM * 4;
    let input_ln = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let post_attn_ln = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;

    assert!(offset == data.len(),
        "Layer {}: parsed {} bytes but file has {} bytes", layer, offset, data.len());

    // Try loading i32 high-precision V/O weights
    let v32_path = weights_dir.join(format!("layer{}_v32.bin", layer));
    let v_proj_i32 = if v32_path.exists() {
        let bytes = fs::read(&v32_path).unwrap();
        assert!(bytes.len() == V_PROJ_ELEMS * 4, "v32 size mismatch");
        Some(bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect())
    } else { None };

    let o32_path = weights_dir.join(format!("layer{}_o32.bin", layer));
    let o_proj_i32 = if o32_path.exists() {
        let bytes = fs::read(&o32_path).unwrap();
        assert!(bytes.len() == O_PROJ_ELEMS * 4, "o32 size mismatch");
        Some(bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect())
    } else { None };

    if layer == 0 {
        if v_proj_i32.is_some() { eprintln!("  Using i32 V-proj weights (scale=2^{})", W32_SHIFT); }
        if o_proj_i32.is_some() { eprintln!("  Using i32 O-proj weights (scale=2^{})", W32_SHIFT); }
    }

    LayerWeights {
        q_scale, q_proj, k_scale, k_proj, v_scale, v_proj,
        o_scale, o_proj, gate_scale, gate_proj, up_scale, up_proj,
        down_scale, down_proj,
        q_bias, k_bias, v_bias,
        input_ln, post_attn_ln,
        v_proj_i32, o_proj_i32,
    }
}

// ============================================================
// Native forward pass math (for hint generation)
// ============================================================

#[inline(always)]
fn fmul(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> ACT_SHIFT) as i32
}

fn isqrt(x: i64) -> i64 {
    if x <= 0 { return 1; }
    let mut r = x;
    for _ in 0..32 {
        let next = (r + x / r) / 2;
        if next >= r { break; }
        r = next;
    }
    if r == 0 { 1 } else { r }
}

fn rms_norm(input: &[i32], gamma: &[i32], output: &mut [i32]) {
    let n = input.len();
    let mut sum_sq: i64 = 0;
    for i in 0..n {
        sum_sq += (input[i] as i64) * (input[i] as i64);
    }
    let mean_sq = sum_sq / n as i64;
    let rms = isqrt(mean_sq);
    let rms = if rms == 0 { 1 } else { rms };
    for i in 0..n {
        let normed = (input[i] as i64 * ACT_SCALE as i64) / rms;
        output[i] = ((normed * gamma[i] as i64) >> ACT_SHIFT) as i32;
    }
}

fn matmul_i64(weight: &[i16], cols: usize, input: &[i32], output: &mut [i64], rows: usize) {
    for i in 0..rows {
        let mut sum: i64 = 0;
        let base = i * cols;
        for j in 0..cols {
            sum += weight[base + j] as i64 * input[j] as i64;
        }
        output[i] = sum;
    }
}

fn matmul_w16(weight: &[i16], cols: usize, input: &[i32], output: &mut [i32], rows: usize, scales: &[i32]) {
    for i in 0..rows {
        let mut sum: i64 = 0;
        let base = i * cols;
        for j in 0..cols {
            sum += weight[base + j] as i64 * input[j] as i64;
        }
        output[i] = (sum / scales[i] as i64) as i32;
    }
}

fn matmul_w32(weight: &[i32], cols: usize, input: &[i32], output: &mut [i32], rows: usize) {
    // i32 weights with fixed scale 2^W32_SHIFT. Dequant: output = sum >> W32_SHIFT
    for i in 0..rows {
        let mut sum: i64 = 0;
        let base = i * cols;
        for j in 0..cols {
            sum += weight[base + j] as i64 * input[j] as i64;
        }
        output[i] = (sum >> W32_SHIFT) as i32;
    }
}

fn host_transformer_layer(
    input: &[i32], output: &mut [i32], pos: usize,
    layer_idx: usize, max_positions: usize,
    k_cache: &mut [i32], v_cache: &mut [i32],
    lw: &LayerWeights,
) {
    let mut normed = vec![0i32; HIDDEN_SIZE];
    rms_norm(input, &lw.input_ln, &mut normed);

    let mut q = vec![0i32; HIDDEN_SIZE];
    let mut k = vec![0i32; KV_DIM];
    let mut v = vec![0i32; KV_DIM];
    matmul_w16(&lw.q_proj, HIDDEN_SIZE, &normed, &mut q, HIDDEN_SIZE, &lw.q_scale);
    matmul_w16(&lw.k_proj, HIDDEN_SIZE, &normed, &mut k, KV_DIM, &lw.k_scale);
    if let Some(ref v32) = lw.v_proj_i32 {
        matmul_w32(v32, HIDDEN_SIZE, &normed, &mut v, KV_DIM);
    } else {
        matmul_w16(&lw.v_proj, HIDDEN_SIZE, &normed, &mut v, KV_DIM, &lw.v_scale);
    }

    for i in 0..HIDDEN_SIZE { q[i] += lw.q_bias[i]; }
    for i in 0..KV_DIM { k[i] += lw.k_bias[i]; v[i] += lw.v_bias[i]; }

    for h in 0..NUM_HEADS {
        apply_rope(&mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
    }
    for h in 0..NUM_KV_HEADS {
        apply_rope(&mut k[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
    }

    let cache_offset = layer_idx * max_positions * KV_DIM + pos * KV_DIM;
    k_cache[cache_offset..cache_offset + KV_DIM].copy_from_slice(&k);
    v_cache[cache_offset..cache_offset + KV_DIM].copy_from_slice(&v);

    let kv_group = NUM_HEADS / NUM_KV_HEADS;
    let seq_len = pos + 1;
    let mut attn_out = vec![0i32; HIDDEN_SIZE];

    for h in 0..NUM_HEADS {
        let kv_h = h / kv_group;
        let q_off = h * HEAD_DIM;
        let mut max_score = i32::MIN;
        let mut scores = vec![0i32; seq_len];
        for t in 0..seq_len {
            let k_off = layer_idx * max_positions * KV_DIM + t * KV_DIM + kv_h * HEAD_DIM;
            let mut dot: i64 = 0;
            for d in 0..HEAD_DIM { dot += q[q_off + d] as i64 * k_cache[k_off + d] as i64; }
            scores[t] = (dot >> 19) as i32;
            if scores[t] > max_score { max_score = scores[t]; }
        }
        let mut sum_exp: i64 = 0;
        let mut weighted_v = vec![0i64; HEAD_DIM];
        for t in 0..seq_len {
            let w = int_exp(scores[t] - max_score) as i64;
            sum_exp += w;
            let v_off = layer_idx * max_positions * KV_DIM + t * KV_DIM + kv_h * HEAD_DIM;
            for d in 0..HEAD_DIM { weighted_v[d] += w * v_cache[v_off + d] as i64; }
        }
        let sum_exp = if sum_exp == 0 { 1 } else { sum_exp };
        for d in 0..HEAD_DIM {
            attn_out[h * HEAD_DIM + d] = (weighted_v[d] / sum_exp) as i32;
        }
    }

    let mut attn_proj = vec![0i32; HIDDEN_SIZE];
    if let Some(ref o32) = lw.o_proj_i32 {
        matmul_w32(o32, HIDDEN_SIZE, &attn_out, &mut attn_proj, HIDDEN_SIZE);
    } else {
        matmul_w16(&lw.o_proj, HIDDEN_SIZE, &attn_out, &mut attn_proj, HIDDEN_SIZE, &lw.o_scale);
    }

    let mut residual = vec![0i32; HIDDEN_SIZE];
    for i in 0..HIDDEN_SIZE { residual[i] = input[i] + attn_proj[i]; }

    rms_norm(&residual, &lw.post_attn_ln, &mut normed);

    let mut gate = vec![0i32; INTERMEDIATE_SIZE];
    let mut up = vec![0i32; INTERMEDIATE_SIZE];
    matmul_w16(&lw.gate_proj, HIDDEN_SIZE, &normed, &mut gate, INTERMEDIATE_SIZE, &lw.gate_scale);
    matmul_w16(&lw.up_proj, HIDDEN_SIZE, &normed, &mut up, INTERMEDIATE_SIZE, &lw.up_scale);

    let mut mlp_h = vec![0i32; INTERMEDIATE_SIZE];
    for i in 0..INTERMEDIATE_SIZE { mlp_h[i] = fmul(silu(gate[i]), up[i]); }

    let mut mlp_out = vec![0i32; HIDDEN_SIZE];
    matmul_w16(&lw.down_proj, INTERMEDIATE_SIZE, &mlp_h, &mut mlp_out, HIDDEN_SIZE, &lw.down_scale);

    for i in 0..HIDDEN_SIZE { output[i] = residual[i] + mlp_out[i]; }
}

fn silu(x: i32) -> i32 {
    // Piecewise linear sigmoid with 40 segments (max error ~1.1% for |SiLU|>0.05)
    // Table: round(sigmoid(x_float) * ACT_SCALE) at x_float = -5.0, -4.75, ..., 4.75, 5.0
    const SIG_TABLE: [i32; 41] = [
        439, 562, 720, 922, 1179, 1506, 1921, 2446, 3108, 3938,
        4971, 6249, 7812, 9702, 11955, 14595, 17625, 21025, 24743, 28693,
        32768, 36843, 40793, 44511, 47911, 50941, 53581, 55834, 57724, 59287,
        60565, 61598, 62428, 63090, 63615, 64030, 64357, 64614, 64816, 64974,
        65097,
    ];
    const SEG_WIDTH: i32 = ACT_SCALE / 4; // 0.25 per segment
    let threshold = 5 * ACT_SCALE;
    if x >= threshold { return x; }
    if x <= -threshold { return 0; }
    let shifted = x + 5 * ACT_SCALE;
    let seg = (shifted / SEG_WIDTH) as usize;
    let seg = if seg > 39 { 39 } else { seg };
    let frac = shifted - seg as i32 * SEG_WIDTH;
    let sigmoid = SIG_TABLE[seg] + ((SIG_TABLE[seg + 1] - SIG_TABLE[seg]) * frac) / SEG_WIDTH;
    fmul(x, sigmoid)
}

fn int_cos_sin(theta_fixed: i64) -> (i32, i32) {
    const TWO_PI: i64 = 411775;
    const HALF_PI: i64 = 102944;
    const PI: i64 = 205887;
    const SCALE: i64 = ACT_SCALE as i64;

    let mut t = theta_fixed % TWO_PI;
    if t < 0 { t += TWO_PI; }

    let (sin_sign, cos_sign, angle) = if t < HALF_PI {
        (1i64, 1i64, t)
    } else if t < PI {
        (1, -1, PI - t)
    } else if t < PI + HALF_PI {
        (-1, -1, t - PI)
    } else {
        (-1, 1, TWO_PI - t)
    };

    let x = angle;
    let x2 = (x * x) / SCALE;
    let x3 = (x2 * x) / SCALE;
    let x4 = (x2 * x2) / SCALE;
    let x5 = (x4 * x) / SCALE;

    let sin_val = sin_sign * (x - x3 / 6 + x5 / 120);
    let cos_val = cos_sign * (SCALE - x2 / 2 + x4 / 24);

    (
        cos_val.clamp(-SCALE, SCALE) as i32,
        sin_val.clamp(-SCALE, SCALE) as i32,
    )
}

fn apply_rope(vec: &mut [i32], pos: usize, head_dim: usize) {
    // Qwen2.5 uses half-split RoPE: pair (d, d+half) not (d, d+1)
    // freq_scaled[i] = round(1000000^(-i/32) * 65536), rope_theta=1000000
    let freq_scaled: [i64; 32] = [
        65536, 42558, 27636, 17947, 11654, 7568, 4915, 3191,
        2072, 1346, 874, 568, 369, 239, 155, 101,
        66, 43, 28, 18, 12, 8, 5, 3,
        2, 1, 1, 1, 0, 0, 0, 0,
    ];
    let half = head_dim / 2;
    for i in 0..half {
        let freq = freq_scaled[i.min(31)];
        let theta = pos as i64 * freq;
        let (cos_t, sin_t) = int_cos_sin(theta);
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i]        = fmul(x0, cos_t) - fmul(x1, sin_t);
        vec[i + half] = fmul(x0, sin_t) + fmul(x1, cos_t);
    }
}

fn int_exp(x: i32) -> i32 {
    // Must match guest exactly for Freivalds consistency
    if x >= 0 { return ACT_SCALE; }
    if x < -393216 { return 0; }
    const EXP_TABLE: [i32; 7] = [65536, 24109, 8869, 3263, 1200, 442, 162];
    let neg_x = (-x) as usize;
    let idx = neg_x / 65536;
    let frac = (neg_x % 65536) as i32;
    if idx >= 6 { return 0; }
    let y0 = EXP_TABLE[idx];
    let y1 = EXP_TABLE[idx + 1];
    y0 + ((y1 - y0) * frac) / 65536
}

// ============================================================
// Native prefill forward pass: generates i64 hints
// ============================================================

fn generate_prefill_hints(
    embed: &[i16],
    layers: &[LayerWeights],
    input_tokens: &[u32],
    max_positions: usize,
) -> (Vec<LayerHints>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let seq_len = input_tokens.len();

    // Embed all tokens (i16 at scale ACT_SCALE — direct cast to i32)
    let mut hidden = vec![0i32; seq_len * HIDDEN_SIZE];
    for t in 0..seq_len {
        let tok = input_tokens[t] as usize;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] = embed[base + i] as i32;
            }
        }
    }

    // KV caches sized for prefill + decode
    let mut k_cache = vec![0i32; NUM_LAYERS * max_positions * KV_DIM];
    let mut v_cache = vec![0i32; NUM_LAYERS * max_positions * KV_DIM];

    // Debug: print embedding hidden state for last token
    {
        let t = seq_len - 1;
        let sq: f64 = (0..HIDDEN_SIZE).map(|i| { let v = hidden[t * HIDDEN_SIZE + i] as f64; v * v }).sum();
        let rms = (sq / HIDDEN_SIZE as f64).sqrt();
        eprintln!("  Embed: rms={:.1} float_equiv_rms={:.4}", rms, rms / ACT_SCALE as f64);
    }

    let kv_group = NUM_HEADS / NUM_KV_HEADS;
    let mut all_hints: Vec<LayerHints> = Vec::with_capacity(NUM_LAYERS);

    for layer_idx in 0..NUM_LAYERS {
        let lw = &layers[layer_idx];

        // RMS norm
        let mut normed = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.input_ln,
                &mut normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // Q, K, V matmuls → i64 hints
        let mut q_hint = vec![0i64; seq_len * HIDDEN_SIZE];
        let mut k_hint = vec![0i64; seq_len * KV_DIM];
        let mut v_hint = vec![0i64; seq_len * KV_DIM];

        for t in 0..seq_len {
            matmul_i64(&lw.q_proj, HIDDEN_SIZE,
                &normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut q_hint[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE], HIDDEN_SIZE);
            matmul_i64(&lw.k_proj, HIDDEN_SIZE,
                &normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut k_hint[t * KV_DIM..(t + 1) * KV_DIM], KV_DIM);
            matmul_i64(&lw.v_proj, HIDDEN_SIZE,
                &normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut v_hint[t * KV_DIM..(t + 1) * KV_DIM], KV_DIM);
        }

        // Truncate + bias for continued forward pass (per-row scale division)
        let mut q_trunc = vec![0i32; seq_len * HIDDEN_SIZE];
        let mut k_trunc = vec![0i32; seq_len * KV_DIM];
        let mut v_trunc = vec![0i32; seq_len * KV_DIM];
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                q_trunc[t * HIDDEN_SIZE + i] = (q_hint[t * HIDDEN_SIZE + i] / lw.q_scale[i] as i64) as i32 + lw.q_bias[i];
            }
            for i in 0..KV_DIM {
                k_trunc[t * KV_DIM + i] = (k_hint[t * KV_DIM + i] / lw.k_scale[i] as i64) as i32 + lw.k_bias[i];
            }
            // V: always use hint-based truncation to match guest
            for i in 0..KV_DIM {
                v_trunc[t * KV_DIM + i] = (v_hint[t * KV_DIM + i] / lw.v_scale[i] as i64) as i32 + lw.v_bias[i];
            }
        }

        // RoPE + KV cache
        for t in 0..seq_len {
            for h in 0..NUM_HEADS {
                apply_rope(
                    &mut q_trunc[t * HIDDEN_SIZE + h * HEAD_DIM..t * HIDDEN_SIZE + (h + 1) * HEAD_DIM],
                    t, HEAD_DIM,
                );
            }
            for h in 0..NUM_KV_HEADS {
                apply_rope(
                    &mut k_trunc[t * KV_DIM + h * HEAD_DIM..t * KV_DIM + (h + 1) * HEAD_DIM],
                    t, HEAD_DIM,
                );
            }
            let cache_base = layer_idx * max_positions * KV_DIM + t * KV_DIM;
            k_cache[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&k_trunc[t * KV_DIM..(t + 1) * KV_DIM]);
            v_cache[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&v_trunc[t * KV_DIM..(t + 1) * KV_DIM]);
        }

        // Causal attention
        let mut attn_out = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            let attn_seq_len = t + 1;
            for h in 0..NUM_HEADS {
                let kv_h = h / kv_group;
                let q_off = t * HIDDEN_SIZE + h * HEAD_DIM;

                let mut max_score = i32::MIN;
                let mut scores = vec![0i32; attn_seq_len];
                for s in 0..attn_seq_len {
                    let k_off = layer_idx * max_positions * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
                    let mut dot: i64 = 0;
                    for d in 0..HEAD_DIM {
                        dot += q_trunc[q_off + d] as i64 * k_cache[k_off + d] as i64;
                    }
                    scores[s] = (dot >> 19) as i32;
                    if scores[s] > max_score { max_score = scores[s]; }
                }

                let mut sum_exp: i64 = 0;
                let mut weighted_v = vec![0i64; HEAD_DIM];
                for s in 0..attn_seq_len {
                    let w = int_exp(scores[s] - max_score) as i64;
                    sum_exp += w;
                    let v_off = layer_idx * max_positions * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        weighted_v[d] += w * v_cache[v_off + d] as i64;
                    }
                }

                let sum_exp = if sum_exp == 0 { 1 } else { sum_exp };
                let ao_base = t * HIDDEN_SIZE + h * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    attn_out[ao_base + d] = (weighted_v[d] / sum_exp) as i32;
                }
            }
        }

        // O projection + residual (always use hint-based i16 path to match guest)
        let mut o_hint = vec![0i64; seq_len * HIDDEN_SIZE];
        let mut residual = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            matmul_i64(&lw.o_proj, HIDDEN_SIZE,
                &attn_out[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut o_hint[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE], HIDDEN_SIZE);
        }
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                residual[t * HIDDEN_SIZE + i] =
                    hidden[t * HIDDEN_SIZE + i] + (o_hint[t * HIDDEN_SIZE + i] / lw.o_scale[i] as i64) as i32;
            }
        }

        // Post-attention norm
        let mut normed2 = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &residual[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.post_attn_ln,
                &mut normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // Gate, Up hints
        let mut gate_hint = vec![0i64; seq_len * INTERMEDIATE_SIZE];
        let mut up_hint = vec![0i64; seq_len * INTERMEDIATE_SIZE];
        for t in 0..seq_len {
            matmul_i64(&lw.gate_proj, HIDDEN_SIZE,
                &normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut gate_hint[t * INTERMEDIATE_SIZE..(t + 1) * INTERMEDIATE_SIZE], INTERMEDIATE_SIZE);
            matmul_i64(&lw.up_proj, HIDDEN_SIZE,
                &normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut up_hint[t * INTERMEDIATE_SIZE..(t + 1) * INTERMEDIATE_SIZE], INTERMEDIATE_SIZE);
        }

        // SiLU(gate) * up → down_input (per-row scales)
        let mut down_input = vec![0i32; seq_len * INTERMEDIATE_SIZE];
        for t in 0..seq_len {
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_hint[t * INTERMEDIATE_SIZE + i] / lw.gate_scale[i] as i64) as i32;
                let u = (up_hint[t * INTERMEDIATE_SIZE + i] / lw.up_scale[i] as i64) as i32;
                down_input[t * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
            }
        }

        // Down hint
        let mut down_hint = vec![0i64; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            matmul_i64(&lw.down_proj, INTERMEDIATE_SIZE,
                &down_input[t * INTERMEDIATE_SIZE..(t + 1) * INTERMEDIATE_SIZE],
                &mut down_hint[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE], HIDDEN_SIZE);
        }

        // Update hidden (down_proj per-row scale)
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] =
                    residual[t * HIDDEN_SIZE + i] + (down_hint[t * HIDDEN_SIZE + i] / lw.down_scale[i] as i64) as i32;
            }
        }

        all_hints.push(LayerHints {
            q_hint, k_hint, v_hint, o_hint,
            gate_hint, up_hint, down_hint,
        });

        // Per-layer diagnostics
        let t = seq_len - 1;
        let rms_f = |s: &[i32], off: usize, n: usize| -> f64 {
            let sq: f64 = (0..n).map(|i| { let v = s[off + i] as f64; v * v }).sum();
            (sq / n as f64).sqrt() / ACT_SCALE as f64
        };
        let h_rms = rms_f(&hidden, t * HIDDEN_SIZE, HIDDEN_SIZE);
        let r_rms = rms_f(&residual, t * HIDDEN_SIZE, HIDDEN_SIZE);
        eprintln!("  L{:>2}: hidden_rms={:.4} resid_rms={:.4}",
            layer_idx, h_rms, r_rms);
    }

    // Return hints + final hidden state (last token after all layers) + KV caches
    let final_hidden = hidden[(seq_len - 1) * HIDDEN_SIZE..seq_len * HIDDEN_SIZE].to_vec();
    (all_hints, final_hidden, k_cache, v_cache)
}

// ============================================================
// Decode hint generation (autoregressive with i64 hint collection)
// ============================================================

const EOS_TOKEN: u32 = 151643;

fn argmax_like_guest(
    embed: &[i16], final_h: &[i32], valid_tokens: &[u32], generated: &[u32],
) -> u32 {
    // Must match guest's argmax_logits exactly
    let mut best_tok = 0u32;
    let mut best_val = i64::MIN;
    for &v in valid_tokens {
        let v_usize = v as usize;
        if v_usize >= VOCAB_SIZE { continue; }
        let mut sum: i64 = 0;
        let base = v_usize * HIDDEN_SIZE;
        for j in 0..HIDDEN_SIZE {
            sum += embed[base + j] as i64 * final_h[j] as i64;
        }
        if sum > 0 {
            for &g in generated {
                if g == v { sum /= 2; break; }
            }
        } else {
            for &g in generated {
                if g == v { sum *= 2; break; }
            }
        }
        if sum > best_val {
            best_val = sum;
            best_tok = v;
        }
    }
    best_tok
}

fn generate_decode_hints(
    embed: &[i16],
    layers: &[LayerWeights],
    final_norm: &[i32],
    valid_tokens: &[u32],
    prefill_final_hidden: &[i32],
    k_cache: &mut [i32],
    v_cache: &mut [i32],
    seq_len: usize,
    max_output_tokens: usize,
    max_positions: usize,
) -> (Vec<u32>, Vec<LayerHints>) {
    // Returns (output_tokens, per_layer_decode_hints)
    // Each LayerHints entry holds concatenated hints for ALL decode tokens at that layer

    let kv_group = NUM_HEADS / NUM_KV_HEADS;

    // First token from prefill
    let mut final_h = vec![0i32; HIDDEN_SIZE];
    rms_norm(prefill_final_hidden, final_norm, &mut final_h);
    let first_tok = argmax_like_guest(embed, &final_h, valid_tokens, &[]);

    let mut output_tokens: Vec<u32> = vec![first_tok];

    if first_tok == EOS_TOKEN {
        return (output_tokens, vec![]);
    }

    // Initialize per-layer hint accumulators
    let mut all_decode_hints: Vec<LayerHints> = (0..NUM_LAYERS).map(|_| LayerHints {
        q_hint: vec![], k_hint: vec![], v_hint: vec![],
        o_hint: vec![], gate_hint: vec![], up_hint: vec![], down_hint: vec![],
    }).collect();

    for step in 0..(max_output_tokens - 1) {
        let prev_tok = *output_tokens.last().unwrap();
        if prev_tok == EOS_TOKEN { break; }

        // Embed previous token
        let mut hidden = vec![0i32; HIDDEN_SIZE];
        let tok_usize = prev_tok as usize;
        if tok_usize < VOCAB_SIZE {
            let base = tok_usize * HIDDEN_SIZE;
            for i in 0..HIDDEN_SIZE {
                hidden[i] = embed[base + i] as i32;
            }
        }

        let pos = seq_len + step;

        for l in 0..NUM_LAYERS {
            let lw = &layers[l];

            // RMS norm
            let mut normed = vec![0i32; HIDDEN_SIZE];
            rms_norm(&hidden, &lw.input_ln, &mut normed);

            // Q, K, V → i64 hints
            let mut q_h = vec![0i64; HIDDEN_SIZE];
            let mut k_h = vec![0i64; KV_DIM];
            let mut v_h = vec![0i64; KV_DIM];
            matmul_i64(&lw.q_proj, HIDDEN_SIZE, &normed, &mut q_h, HIDDEN_SIZE);
            matmul_i64(&lw.k_proj, HIDDEN_SIZE, &normed, &mut k_h, KV_DIM);
            matmul_i64(&lw.v_proj, HIDDEN_SIZE, &normed, &mut v_h, KV_DIM);

            // Truncate + bias
            let mut q = vec![0i32; HIDDEN_SIZE];
            let mut k = vec![0i32; KV_DIM];
            let mut v = vec![0i32; KV_DIM];
            for i in 0..HIDDEN_SIZE {
                q[i] = (q_h[i] / lw.q_scale[i] as i64) as i32 + lw.q_bias[i];
            }
            for i in 0..KV_DIM {
                k[i] = (k_h[i] / lw.k_scale[i] as i64) as i32 + lw.k_bias[i];
                v[i] = (v_h[i] / lw.v_scale[i] as i64) as i32 + lw.v_bias[i];
            }

            // RoPE
            for h in 0..NUM_HEADS {
                apply_rope(&mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
            }
            for h in 0..NUM_KV_HEADS {
                apply_rope(&mut k[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
            }

            // KV cache
            let cache_offset = l * max_positions * KV_DIM + pos * KV_DIM;
            k_cache[cache_offset..cache_offset + KV_DIM].copy_from_slice(&k);
            v_cache[cache_offset..cache_offset + KV_DIM].copy_from_slice(&v);

            // Attention
            let attn_len = pos + 1;
            let mut attn_out = vec![0i32; HIDDEN_SIZE];
            for h in 0..NUM_HEADS {
                let kv_h = h / kv_group;
                let q_off = h * HEAD_DIM;
                let mut max_score = i32::MIN;
                let mut scores = vec![0i32; attn_len];
                for s in 0..attn_len {
                    let k_off = l * max_positions * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
                    let mut dot: i64 = 0;
                    for d in 0..HEAD_DIM {
                        dot += q[q_off + d] as i64 * k_cache[k_off + d] as i64;
                    }
                    scores[s] = (dot >> 19) as i32;
                    if scores[s] > max_score { max_score = scores[s]; }
                }
                let mut sum_exp: i64 = 0;
                let mut weighted_v = vec![0i64; HEAD_DIM];
                for s in 0..attn_len {
                    let w = int_exp(scores[s] - max_score) as i64;
                    sum_exp += w;
                    let v_off = l * max_positions * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        weighted_v[d] += w * v_cache[v_off + d] as i64;
                    }
                }
                let sum_exp = if sum_exp == 0 { 1 } else { sum_exp };
                for d in 0..HEAD_DIM {
                    attn_out[h * HEAD_DIM + d] = (weighted_v[d] / sum_exp) as i32;
                }
            }

            // O-proj → i64 hint
            let mut o_h = vec![0i64; HIDDEN_SIZE];
            matmul_i64(&lw.o_proj, HIDDEN_SIZE, &attn_out, &mut o_h, HIDDEN_SIZE);

            // Residual
            let mut residual = vec![0i32; HIDDEN_SIZE];
            for i in 0..HIDDEN_SIZE {
                residual[i] = hidden[i] + (o_h[i] / lw.o_scale[i] as i64) as i32;
            }

            // Post-attention norm
            let mut normed2 = vec![0i32; HIDDEN_SIZE];
            rms_norm(&residual, &lw.post_attn_ln, &mut normed2);

            // Gate, up → i64 hints
            let mut gate_h = vec![0i64; INTERMEDIATE_SIZE];
            let mut up_h = vec![0i64; INTERMEDIATE_SIZE];
            matmul_i64(&lw.gate_proj, HIDDEN_SIZE, &normed2, &mut gate_h, INTERMEDIATE_SIZE);
            matmul_i64(&lw.up_proj, HIDDEN_SIZE, &normed2, &mut up_h, INTERMEDIATE_SIZE);

            // SiLU(gate) * up
            let mut down_input = vec![0i32; INTERMEDIATE_SIZE];
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_h[i] / lw.gate_scale[i] as i64) as i32;
                let u = (up_h[i] / lw.up_scale[i] as i64) as i32;
                down_input[i] = fmul(silu(g), u);
            }

            // Down → i64 hint
            let mut down_h = vec![0i64; HIDDEN_SIZE];
            matmul_i64(&lw.down_proj, INTERMEDIATE_SIZE, &down_input, &mut down_h, HIDDEN_SIZE);

            // Update hidden
            for i in 0..HIDDEN_SIZE {
                hidden[i] = residual[i] + (down_h[i] / lw.down_scale[i] as i64) as i32;
            }

            // Append hints for this token
            all_decode_hints[l].q_hint.extend_from_slice(&q_h);
            all_decode_hints[l].k_hint.extend_from_slice(&k_h);
            all_decode_hints[l].v_hint.extend_from_slice(&v_h);
            all_decode_hints[l].o_hint.extend_from_slice(&o_h);
            all_decode_hints[l].gate_hint.extend_from_slice(&gate_h);
            all_decode_hints[l].up_hint.extend_from_slice(&up_h);
            all_decode_hints[l].down_hint.extend_from_slice(&down_h);
        }

        // Argmax (must match guest exactly)
        rms_norm(&hidden, final_norm, &mut final_h);
        let tok = argmax_like_guest(embed, &final_h, valid_tokens, &output_tokens);
        output_tokens.push(tok);
    }

    // decode_count = tokens that were actually embedded and processed through layers
    let decode_count = output_tokens.len() - 1;
    eprintln!("Decode hint generation: {} output tokens, {} decode steps", output_tokens.len(), decode_count);

    (output_tokens, all_decode_hints)
}

// ============================================================
// Main
// ============================================================

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::filter::EnvFilter::from_default_env())
        .init();

    // Parse CLI args
    let args: Vec<String> = std::env::args().collect();
    let mut num_tokens = 5;
    let mut input_file: Option<String> = None;
    let mut max_output_tokens: u32 = 100;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tokens" => {
                i += 1;
                num_tokens = args[i].parse::<usize>().expect("--tokens must be a number");
            }
            "--input-file" => {
                i += 1;
                input_file = Some(args[i].clone());
            }
            "--output-tokens" => {
                i += 1;
                max_output_tokens = args[i].parse::<u32>().expect("--output-tokens must be a number");
            }
            "--prove" => {}
            "--host-predict" => {}
            other => {
                eprintln!("Unknown argument: {}", other);
            }
        }
        i += 1;
    }

    // Load input tokens
    let input_tokens: Vec<u32> = if let Some(ref path) = input_file {
        let content = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("Failed to read input file {}: {}", path, e));
        serde_json::from_str(&content)
            .unwrap_or_else(|e| panic!("Failed to parse input file as JSON array: {}", e))
    } else {
        let all_tokens: Vec<u32> = vec![
            785, 3840, 315, 24231, 702, 17247, 27061, 279, 6481, 18414,
            315, 3738, 34917, 13, 5542, 279, 29658, 2849, 11, 12677,
            1483, 22148, 24231, 7611, 311, 2736, 6770, 34784, 13, 576,
            668, 95305, 11, 458, 13833, 25009, 5392, 11, 572, 1483,
            304, 279, 220, 17, 303, 9294, 18040, 311, 2736, 4285,
        ];
        if num_tokens > all_tokens.len() {
            num_tokens = all_tokens.len();
        }
        all_tokens[..num_tokens].to_vec()
    };

    let weights_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("model-qwen05")
        .join("weights");

    let num_input = input_tokens.len();

    println!("=== Verifiable LLM Inference (Freivalds-Optimized Prefill) ===");
    println!("Model: Qwen2.5-0.5B-Instruct (24 layers, 494M params)");
    println!("Quantization: W16A32 (i16 weights, i32 activations)");
    println!("Optimization: Freivalds prefill + decode (mod 2^31-1, 1 rep)");
    println!("Input: {} tokens, Max output: {} tokens", num_input, max_output_tokens);

    // --- Load weights ---
    println!("\nLoading weights from {}...", weights_dir.display());
    let load_start = Instant::now();

    // Load i16 embedding (high precision) for host-predict, plus i8 for guest env
    let embed16_path = weights_dir.join("embed16.bin");
    let embed_data_i16 = load_i16_from_file(&embed16_path);
    assert!(embed_data_i16.len() == VOCAB_SIZE * HIDDEN_SIZE,
        "embed16.bin: expected {} elements, got {}", VOCAB_SIZE * HIDDEN_SIZE, embed_data_i16.len());
    println!("  embed16.bin: {} MB (i16, scale=ACT_SCALE)", embed_data_i16.len() * 2 / 1024 / 1024);

    // i8 embed no longer needed — guest now uses i16 embedding directly

    let layers: Vec<LayerWeights> = (0..NUM_LAYERS)
        .map(|i| {
            let lw = load_layer_weights(&weights_dir, i);
            if i < 2 || i >= NUM_LAYERS - 1 {
                let layer_path = weights_dir.join(format!("layer{}.bin", i));
                let size = fs::metadata(&layer_path).unwrap().len();
                println!("  layer{}.bin: {:.2} MB", i, size as f64 / 1024.0 / 1024.0);
            } else if i == 2 {
                println!("  ... (layers 2-{} similar)", NUM_LAYERS - 2);
            }
            lw
        })
        .collect();

    let norm_path = weights_dir.join("norm.bin");
    let final_norm = load_i32_from_file(&norm_path);
    assert!(final_norm.len() == HIDDEN_SIZE);

    // Load English-only token list for restricted argmax
    let eng_path = weights_dir.join("english_tokens.bin");
    let eng_data = std::fs::read(&eng_path).expect("Failed to read english_tokens.bin");
    let valid_token_count = u32::from_le_bytes(eng_data[0..4].try_into().unwrap());
    let valid_tokens: Vec<u32> = (0..valid_token_count as usize)
        .map(|i| u32::from_le_bytes(eng_data[4 + i * 4..8 + i * 4].try_into().unwrap()))
        .collect();
    println!("  english_tokens.bin: {} valid tokens", valid_tokens.len());

    let load_time = load_start.elapsed();
    println!("Weight loading time: {:?}", load_time);

    // --- Generate prefill hints ---
    println!("\n--- Generating Prefill Hints (Native Forward Pass) ---");
    let hint_start = Instant::now();
    let total_positions = input_tokens.len() + max_output_tokens as usize;
    let (all_hints, final_hidden, mut k_cache, mut v_cache) =
        generate_prefill_hints(&embed_data_i16, &layers, &input_tokens, total_positions);
    let hint_time = hint_start.elapsed();

    let total_hint_elements: usize = all_hints.iter().map(|h| {
        h.q_hint.len() + h.k_hint.len() + h.v_hint.len() +
        h.o_hint.len() + h.gate_hint.len() + h.up_hint.len() + h.down_hint.len()
    }).sum();
    println!("Hint generation: {:?} ({:.1} MB hint data)",
             hint_time, (total_hint_elements * 8) as f64 / 1024.0 / 1024.0);

    // --host-predict: autoregressive generation using native forward pass, skip zkVM
    let do_host_predict = std::env::args().any(|a| a == "--host-predict");
    if do_host_predict {
        const EOS_TOKEN: u32 = 151645; // <|im_end|>

        // Dump final hidden state for comparison with float32
        let dump_path = "/tmp/int_hidden.json";
        let hidden_json: Vec<String> = final_hidden.iter().map(|x| x.to_string()).collect();
        fs::write(dump_path, format!("[{}]", hidden_json.join(","))).unwrap();
        eprintln!("Dumped final hidden state to {}", dump_path);

        // Per-layer hidden states are dumped in generate_prefill_hints via DUMP_LAYERS env var

        let rep_penalty: f64 = std::env::var("REP_PENALTY")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
        if rep_penalty != 1.0 {
            eprintln!("Repetition penalty: {}", rep_penalty);
        }

        let argmax_restricted = |hidden: &[i32], generated: &[u32], verbose: bool| -> (u32, i64) {
            let mut final_h = vec![0i32; HIDDEN_SIZE];
            rms_norm(hidden, &final_norm, &mut final_h);
            let mut scores: Vec<(u32, i64)> = Vec::new();
            for &v in &valid_tokens {
                let v_usize = v as usize;
                if v_usize >= VOCAB_SIZE { continue; }
                let mut sum: i64 = 0;
                let base = v_usize * HIDDEN_SIZE;
                for j in 0..HIDDEN_SIZE {
                    sum += embed_data_i16[base + j] as i64 * final_h[j] as i64;
                }
                // Apply repetition penalty
                if rep_penalty != 1.0 && generated.contains(&v) {
                    if sum > 0 {
                        sum = (sum as f64 / rep_penalty) as i64;
                    } else {
                        sum = (sum as f64 * rep_penalty) as i64;
                    }
                }
                scores.push((v, sum));
            }
            scores.sort_by(|a, b| b.1.cmp(&a.1));
            if verbose && scores.len() >= 5 {
                eprint!("  Top5:");
                for i in 0..5 {
                    eprint!(" {}({})", scores[i].0, scores[i].1);
                }
                eprintln!();
            }
            (scores[0].0, scores[0].1)
        };

        // First token from prefill
        let (first_tok, first_logit) = argmax_restricted(&final_hidden, &[], true);
        println!("\n=== Host-Predict Autoregressive Generation ===");
        println!("Token 0: {} (logit={})", first_tok, first_logit);

        let mut output_tokens: Vec<u32> = vec![first_tok];
        let seq_len = input_tokens.len();

        // Autoregressive decode loop
        for step in 1..max_output_tokens as usize {
            let prev_tok = *output_tokens.last().unwrap();
            if prev_tok == EOS_TOKEN {
                println!("  [EOS reached at step {}]", step);
                break;
            }

            // Embed the previous token (i16 at ACT_SCALE — direct cast)
            let mut hidden = vec![0i32; HIDDEN_SIZE];
            let tok_usize = prev_tok as usize;
            if tok_usize < VOCAB_SIZE {
                let base = tok_usize * HIDDEN_SIZE;
                for i in 0..HIDDEN_SIZE {
                    hidden[i] = embed_data_i16[base + i] as i32;
                }
            }

            // Run through all 24 layers
            let pos = seq_len + step - 1; // position in sequence
            let mut layer_out = vec![0i32; HIDDEN_SIZE];
            for l in 0..NUM_LAYERS {
                host_transformer_layer(
                    &hidden, &mut layer_out, pos,
                    l, total_positions,
                    &mut k_cache, &mut v_cache,
                    &layers[l],
                );
                std::mem::swap(&mut hidden, &mut layer_out);
            }

            // Argmax
            let verbose = step < 10;
            let (tok, logit) = argmax_restricted(&hidden, &output_tokens, verbose);
            println!("Token {}: {} (logit={})", step, tok, logit);
            output_tokens.push(tok);
        }

        println!("\n=== Generated {} tokens ===", output_tokens.len());
        println!("Token IDs: {:?}", output_tokens);
        println!("Total time: {:?}", load_start.elapsed());
        return;
    }

    // --- Generate Decode Hints ---
    println!("\n--- Generating Decode Hints (Native Forward Pass) ---");
    let decode_hint_start = Instant::now();
    let (decode_output_tokens, decode_hints) = generate_decode_hints(
        &embed_data_i16, &layers, &final_norm, &valid_tokens,
        &final_hidden, &mut k_cache, &mut v_cache,
        num_input, max_output_tokens as usize, total_positions,
    );
    let decode_hint_time = decode_hint_start.elapsed();
    let decode_step_count = if decode_output_tokens.len() > 1 { decode_output_tokens.len() - 1 } else { 0 };
    let decode_hint_elements: usize = decode_hints.iter().map(|h| {
        h.q_hint.len() + h.k_hint.len() + h.v_hint.len() +
        h.o_hint.len() + h.gate_hint.len() + h.up_hint.len() + h.down_hint.len()
    }).sum();
    println!("Decode hints: {:?} ({:.1} MB, {} steps, {} output tokens)",
        decode_hint_time, (decode_hint_elements * 8) as f64 / 1024.0 / 1024.0,
        decode_step_count, decode_output_tokens.len());
    if !decode_output_tokens.is_empty() {
        let display: Vec<String> = decode_output_tokens.iter().map(|t| t.to_string()).collect();
        println!("  Output tokens (host): [{}]", display.join(", "));
    }

    // --- Build ExecutorEnv ---
    println!("\n--- Phase 1: Execution ---");
    println!("Streaming weights + hints to guest...");

    let build_env = |env_builder: &mut risc0_zkvm::ExecutorEnvBuilder<'_>| {
        // 1. Input tokens (serde)
        env_builder.write(&input_tokens).unwrap();
        // 2. Max output tokens (serde)
        env_builder.write(&max_output_tokens).unwrap();
        // 3. Embedding table (i16, raw)
        env_builder.write_slice(&embed_data_i16);
        // 4. Per-layer: weights + hints
        for l in 0..NUM_LAYERS {
            let lw = &layers[l];
            let lh = &all_hints[l];

            // Weights (per-row scales before each matrix)
            env_builder.write_slice(&lw.q_scale);
            env_builder.write_slice(&lw.q_proj);
            env_builder.write_slice(&lw.k_scale);
            env_builder.write_slice(&lw.k_proj);
            env_builder.write_slice(&lw.v_scale);
            env_builder.write_slice(&lw.v_proj);
            env_builder.write_slice(&lw.o_scale);
            env_builder.write_slice(&lw.o_proj);
            env_builder.write_slice(&lw.gate_scale);
            env_builder.write_slice(&lw.gate_proj);
            env_builder.write_slice(&lw.up_scale);
            env_builder.write_slice(&lw.up_proj);
            env_builder.write_slice(&lw.down_scale);
            env_builder.write_slice(&lw.down_proj);
            env_builder.write_slice(&lw.q_bias);
            env_builder.write_slice(&lw.k_bias);
            env_builder.write_slice(&lw.v_bias);
            env_builder.write_slice(&lw.input_ln);
            env_builder.write_slice(&lw.post_attn_ln);

            // Hints (i64)
            env_builder.write_slice(&lh.q_hint);
            env_builder.write_slice(&lh.k_hint);
            env_builder.write_slice(&lh.v_hint);
            env_builder.write_slice(&lh.o_hint);
            env_builder.write_slice(&lh.gate_hint);
            env_builder.write_slice(&lh.up_hint);
            env_builder.write_slice(&lh.down_hint);
        }
        // 5. Final norm
        env_builder.write_slice(&final_norm);
        // 6. English token list for restricted argmax
        env_builder.write(&valid_token_count).unwrap();
        env_builder.write_slice(&valid_tokens);
        // 7. Decode data (output tokens + per-layer hints)
        let num_output = decode_output_tokens.len() as u32;
        let decode_steps = decode_step_count as u32;
        env_builder.write(&num_output).unwrap();
        env_builder.write_slice(&decode_output_tokens);
        env_builder.write(&decode_steps).unwrap();
        if decode_steps > 0 {
            for l in 0..NUM_LAYERS {
                let dh = &decode_hints[l];
                env_builder.write_slice(&dh.q_hint);
                env_builder.write_slice(&dh.k_hint);
                env_builder.write_slice(&dh.v_hint);
                env_builder.write_slice(&dh.o_hint);
                env_builder.write_slice(&dh.gate_hint);
                env_builder.write_slice(&dh.up_hint);
                env_builder.write_slice(&dh.down_hint);
            }
        }
    };

    let mut env_builder = ExecutorEnv::builder();
    build_env(&mut env_builder);
    let env = env_builder.build().unwrap();

    let start = Instant::now();
    let executor = default_executor();
    let session = executor.execute(env, QWEN05_INFERENCE_ELF).unwrap();
    let exec_time = start.elapsed();

    let (in_toks, out_toks, profile): (Vec<u32>, Vec<u32>, Vec<u64>) = session.journal.decode().unwrap();

    println!("\nExecution Trace Generated:");
    println!("  Input tokens:  {} tokens", in_toks.len());
    println!("  Output tokens: {} tokens", out_toks.len());
    if !out_toks.is_empty() {
        let display: Vec<String> = out_toks.iter().map(|t| t.to_string()).collect();
        println!("  Output tokens: [{}]", display.join(", "));
    }
    println!("  Segments:      {}", session.segments.len());
    let total_cycles: u64 = session.segments.iter().map(|s| s.cycles as u64).sum();
    println!("  Total cycles:  {:>12}", total_cycles);
    println!("  Exec time:     {:?}", exec_time);
    println!("  Journal size:  {} bytes", session.journal.bytes.len());

    // Display cycle profile
    if profile.len() >= 30 {
        println!("\n--- Cycle Profile ---");
        println!("  Weight+hint loading: {:>14} ({:.1}%)", profile[0], profile[0] as f64 / total_cycles as f64 * 100.0);
        println!("  Embedding:           {:>14} ({:.1}%)", profile[25], profile[25] as f64 / total_cycles as f64 * 100.0);

        let mut layer_total: u64 = 0;
        for l in 0..NUM_LAYERS {
            layer_total += profile[l + 1];
        }
        println!("  Layers (total):      {:>14} ({:.1}%)", layer_total, layer_total as f64 / total_cycles as f64 * 100.0);
        for l in 0..NUM_LAYERS {
            let pct = profile[l + 1] as f64 / total_cycles as f64 * 100.0;
            println!("    Layer {:>2}:          {:>14} ({:.1}%)", l, profile[l + 1], pct);
        }
        println!("  Final norm:          {:>14} ({:.1}%)", profile[26], profile[26] as f64 / total_cycles as f64 * 100.0);
        println!("  Logits/argmax:       {:>14} ({:.1}%)", profile[27], profile[27] as f64 / total_cycles as f64 * 100.0);
        println!("  ---");
        println!("  Total prefill:       {:>14} ({:.1}%)", profile[28], profile[28] as f64 / total_cycles as f64 * 100.0);
        println!("  Total decode:        {:>14} ({:.1}%)", profile[29], profile[29] as f64 / total_cycles as f64 * 100.0);
        let accounted = profile[0] + profile[28] + profile[29];
        let overhead = total_cycles.saturating_sub(accounted);
        println!("  Overhead/other:      {:>14} ({:.1}%)", overhead, overhead as f64 / total_cycles as f64 * 100.0);
    }

    // Phase 2: Prove (optional)
    let do_prove = std::env::args().any(|a| a == "--prove");
    if do_prove {
        println!("\n--- Phase 2: ZK Proof Generation ---");

        let mut env_builder2 = ExecutorEnv::builder();
        build_env(&mut env_builder2);
        let env2 = env_builder2.build().unwrap();

        let start = Instant::now();
        let prover = default_prover();
        let prove_info = prover.prove(env2, QWEN05_INFERENCE_ELF).unwrap();
        let prove_time = start.elapsed();

        let receipt = prove_info.receipt;
        receipt.verify(QWEN05_INFERENCE_ID).unwrap();

        let (proven_in, proven_out, _): (Vec<u32>, Vec<u32>, Vec<u64>) = receipt.journal.decode().unwrap();

        println!("\nProof Generated and Verified:");
        println!("  Proven input:  {} tokens", proven_in.len());
        println!("  Proven output: {} tokens", proven_out.len());
        println!("  Prove time:    {:?}", prove_time);
    } else {
        println!("\n(Run with --prove to generate a ZK proof.)");
    }

    println!("\n=== Summary ===");
    println!("Qwen2.5-0.5B: {} input → {} output tokens. Prefill + Decode: Freivalds-verified (1 rep).",
             num_input, out_toks.len());
}
