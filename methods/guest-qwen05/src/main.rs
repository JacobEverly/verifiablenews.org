#![no_main]

/// Qwen2.5-0.5B-Instruct autoregressive inference with Freivalds verification.
///
/// Layer-first approach for both prefill and decode:
///   - Prefill: Freivalds-verified matmuls batched over all input tokens
///   - Decode: Freivalds-verified matmuls batched over all decode tokens
///   - Attention computed sequentially per token (not batchable)
///
/// Uses modular arithmetic with Mersenne prime p = 2^31 - 1 for Freivalds.
/// Fiat-Shamir: random vector derived from hash of hint data.
/// 1 repetition for ~2^-31 soundness.
///
/// Weights streamed from host via raw byte I/O (word-aligned, no serde overhead).
/// Hints streamed as raw i64 slices (prefill + decode).

use risc0_zkvm::guest::env;

risc0_zkvm::guest::entry!(main);

// Model constants — Qwen2.5-0.5B-Instruct
const HIDDEN_SIZE: usize = 896;
const INTERMEDIATE_SIZE: usize = 4864;
const NUM_HEADS: usize = 14;
const NUM_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const NUM_LAYERS: usize = 24;
const VOCAB_SIZE: usize = 151936;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 128

// Quantization constants
const ACT_SCALE: i32 = 65536;
const ACT_SHIFT: i32 = 16;
// Per-row weight scales loaded from binary files (no global WEIGHT_SHIFT)

// Mersenne prime for Freivalds verification
const P: u64 = (1u64 << 31) - 1;

// EOS token for Qwen2.5
const EOS_TOKEN: u32 = 151643;

// ============================================================
// Raw I/O helpers
// ============================================================

fn read_i8_raw(count: usize) -> Vec<i8> {
    let word_count = (count + 3) / 4;
    let mut words = vec![0u32; word_count];
    env::read_slice(&mut words);
    let mut result = Vec::with_capacity(count);
    for &w in &words {
        let b = w.to_le_bytes();
        for &byte in &b {
            if result.len() < count {
                result.push(byte as i8);
            }
        }
    }
    result
}

fn read_i16_raw(count: usize) -> Vec<i16> {
    let word_count = (count + 1) / 2;
    let mut words = vec![0u32; word_count];
    env::read_slice(&mut words);
    let mut result = Vec::with_capacity(count);
    for &w in &words {
        let b = w.to_le_bytes();
        if result.len() < count {
            result.push(i16::from_le_bytes([b[0], b[1]]));
        }
        if result.len() < count {
            result.push(i16::from_le_bytes([b[2], b[3]]));
        }
    }
    result
}

fn read_i32_raw(count: usize) -> Vec<i32> {
    let mut buf = vec![0i32; count];
    env::read_slice(&mut buf);
    buf
}

fn read_i64_raw(count: usize) -> Vec<i64> {
    let mut buf = vec![0i64; count];
    env::read_slice(&mut buf);
    buf
}

fn read_u32_raw(count: usize) -> Vec<u32> {
    let mut buf = vec![0u32; count];
    env::read_slice(&mut buf);
    buf
}

// ============================================================
// Modular arithmetic for Freivalds
// ============================================================

#[inline(always)]
fn mod_p(x: u64) -> u64 {
    let mut r = (x & P) + (x >> 31);
    r = (r & P) + (r >> 31);
    if r >= P { r -= P; }
    r
}

// Division-free mod P for i16 weights (|x| < 2^15 ≪ P, no reduction needed)
#[inline(always)]
fn i16_mod_p(x: i16) -> u64 {
    if x >= 0 { x as u64 } else { (P as i64 + x as i64) as u64 }
}

// Division-free mod P for i32 activations (|x| < 2^31 ≤ P+1)
#[inline(always)]
fn i32_mod_p(x: i32) -> u64 {
    let xi = x as i64;
    if xi >= 0 {
        if xi as u64 >= P { 0 } else { xi as u64 }
    } else {
        let r = xi + P as i64;
        if r >= 0 { r as u64 } else { (r + P as i64) as u64 }
    }
}

// Division-free mod P for i64 hints (uses bit manipulation via mod_p)
#[inline(always)]
fn i64_mod_p(x: i64) -> u64 {
    if x >= 0 {
        mod_p(x as u64)
    } else {
        let pos = mod_p((-x) as u64);
        if pos == 0 { 0 } else { P - pos }
    }
}

#[inline(always)]
fn mul_mod_p(a: u64, b: u64) -> u64 {
    mod_p(a * b)
}

#[inline(always)]
fn add_mod_p(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P { s - P } else { s }
}

// ============================================================
// FNV-1a hash for Fiat-Shamir
// ============================================================

fn hash_i64_slice(data: &[i64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in data {
        let bytes = x.to_le_bytes();
        for &b in &bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn hash_combine(h1: u64, h2: u64) -> u64 {
    let mut h = h1;
    let bytes = h2.to_le_bytes();
    for &b in &bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn gen_random_vector(seed: u64, len: usize) -> Vec<u64> {
    let mut r = Vec::with_capacity(len);
    let mut state = seed;
    for _ in 0..len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let val = mod_p(state >> 1);
        r.push(if val == 0 { 1 } else { val });
    }
    r
}

// ============================================================
// Freivalds verification
// ============================================================

fn freivalds_verify(
    weight: &[i16], cols: usize, rows: usize,
    input: &[i32],
    hint: &[i64],
    r: &[u64],
    seq_len: usize,
) {
    let mut xr = vec![0u64; cols];
    for t in 0..seq_len {
        let rt = r[t];
        let x_base = t * cols;
        for j in 0..cols {
            let x_mod = i32_mod_p(input[x_base + j]);
            xr[j] = add_mod_p(xr[j], mul_mod_p(x_mod, rt));
        }
    }

    let mut w_xr = vec![0u64; rows];
    for i in 0..rows {
        let mut sum = 0u64;
        let w_base = i * cols;
        for j in 0..cols {
            let w_mod = i16_mod_p(weight[w_base + j]);
            sum = add_mod_p(sum, mul_mod_p(w_mod, xr[j]));
        }
        w_xr[i] = sum;
    }

    let mut yr = vec![0u64; rows];
    for t in 0..seq_len {
        let rt = r[t];
        let y_base = t * rows;
        for i in 0..rows {
            let y_mod = i64_mod_p(hint[y_base + i]);
            yr[i] = add_mod_p(yr[i], mul_mod_p(y_mod, rt));
        }
    }

    for i in 0..rows {
        assert!(w_xr[i] == yr[i], "Freivalds failed at row {}", i);
    }
}

// ============================================================
// Math functions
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

#[inline(always)]
fn int_exp(x: i32) -> i32 {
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
// Transformer layer (direct matmul, used for decode)
// ============================================================

fn transformer_layer(
    input: &[i32],
    output: &mut [i32],
    pos: usize,
    k_cache: &mut [i32],
    v_cache: &mut [i32],
    q_proj: &[i16], k_proj: &[i16], v_proj: &[i16], o_proj: &[i16],
    gate_proj: &[i16], up_proj: &[i16], down_proj: &[i16],
    q_bias: &[i32], k_bias: &[i32], v_bias: &[i32],
    q_scale: &[i32], k_scale: &[i32], v_scale: &[i32], o_scale: &[i32],
    gate_scale: &[i32], up_scale: &[i32], down_scale: &[i32],
    input_ln: &[i32], post_attn_ln: &[i32],
) {
    let mut normed = vec![0i32; HIDDEN_SIZE];
    rms_norm(input, input_ln, &mut normed);

    let mut q = vec![0i32; HIDDEN_SIZE];
    let mut k = vec![0i32; KV_DIM];
    let mut v = vec![0i32; KV_DIM];

    matmul_w16(q_proj, HIDDEN_SIZE, &normed, &mut q, HIDDEN_SIZE, q_scale);
    matmul_w16(k_proj, HIDDEN_SIZE, &normed, &mut k, KV_DIM, k_scale);
    matmul_w16(v_proj, HIDDEN_SIZE, &normed, &mut v, KV_DIM, v_scale);

    for i in 0..HIDDEN_SIZE { q[i] += q_bias[i]; }
    for i in 0..KV_DIM { k[i] += k_bias[i]; v[i] += v_bias[i]; }

    for h in 0..NUM_HEADS {
        apply_rope(&mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
    }
    for h in 0..NUM_KV_HEADS {
        apply_rope(&mut k[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
    }

    let cache_offset = pos * KV_DIM;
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
            let k_off = t * KV_DIM + kv_h * HEAD_DIM;
            let mut dot: i64 = 0;
            for d in 0..HEAD_DIM {
                dot += q[q_off + d] as i64 * k_cache[k_off + d] as i64;
            }
            scores[t] = (dot >> 19) as i32;
            if scores[t] > max_score { max_score = scores[t]; }
        }

        let mut sum_exp: i64 = 0;
        let mut weighted_v = vec![0i64; HEAD_DIM];

        for t in 0..seq_len {
            let w = int_exp(scores[t] - max_score) as i64;
            sum_exp += w;
            let v_off = t * KV_DIM + kv_h * HEAD_DIM;
            for d in 0..HEAD_DIM {
                weighted_v[d] += w * v_cache[v_off + d] as i64;
            }
        }

        let sum_exp = if sum_exp == 0 { 1 } else { sum_exp };
        for d in 0..HEAD_DIM {
            attn_out[h * HEAD_DIM + d] = (weighted_v[d] / sum_exp) as i32;
        }
    }

    let mut attn_proj = vec![0i32; HIDDEN_SIZE];
    matmul_w16(o_proj, HIDDEN_SIZE, &attn_out, &mut attn_proj, HIDDEN_SIZE, o_scale);

    let mut residual = vec![0i32; HIDDEN_SIZE];
    for i in 0..HIDDEN_SIZE { residual[i] = input[i] + attn_proj[i]; }

    rms_norm(&residual, post_attn_ln, &mut normed);

    let mut gate = vec![0i32; INTERMEDIATE_SIZE];
    let mut up = vec![0i32; INTERMEDIATE_SIZE];
    matmul_w16(gate_proj, HIDDEN_SIZE, &normed, &mut gate, INTERMEDIATE_SIZE, gate_scale);
    matmul_w16(up_proj, HIDDEN_SIZE, &normed, &mut up, INTERMEDIATE_SIZE, up_scale);

    let mut mlp_h = vec![0i32; INTERMEDIATE_SIZE];
    for i in 0..INTERMEDIATE_SIZE { mlp_h[i] = fmul(silu(gate[i]), up[i]); }

    let mut mlp_out = vec![0i32; HIDDEN_SIZE];
    matmul_w16(down_proj, INTERMEDIATE_SIZE, &mlp_h, &mut mlp_out, HIDDEN_SIZE, down_scale);

    for i in 0..HIDDEN_SIZE { output[i] = residual[i] + mlp_out[i]; }
}

// ============================================================
// Helpers
// ============================================================

fn argmax_logits(embed: &[i16], final_h: &[i32], valid_tokens: &[u32], generated: &[u32]) -> u32 {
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
        // Repetition penalty: if token was already generated, halve its score
        if sum > 0 {
            for &g in generated {
                if g == v {
                    sum /= 2;
                    break;
                }
            }
        } else {
            for &g in generated {
                if g == v {
                    sum *= 2; // make negative scores more negative
                    break;
                }
            }
        }
        if sum > best_val {
            best_val = sum;
            best_tok = v as u32;
        }
    }
    best_tok
}

fn embed_token(embed: &[i16], tok: u32, hidden: &mut [i32]) {
    let tok = tok as usize;
    if tok < VOCAB_SIZE {
        let base = tok * HIDDEN_SIZE;
        for i in 0..HIDDEN_SIZE {
            hidden[i] = embed[base + i] as i32;
        }
    } else {
        for i in 0..HIDDEN_SIZE { hidden[i] = 0; }
    }
}

// ============================================================
// Main
// ============================================================

fn main() {
    // Read input tokens and max_output_tokens
    let input_tokens: Vec<u32> = env::read();
    let max_output_tokens: u32 = env::read();
    let seq_len = input_tokens.len();
    let total_positions = seq_len + max_output_tokens as usize;

    // Profiling: 30 slots
    // 0=weight+hint loading, 1-24=per-layer (accumulated), 25=embedding,
    // 26=final norm, 27=logits/argmax, 28=total prefill, 29=total decode
    let mut profile = vec![0u64; 30];

    // --- Read embedding (i16 at ACT_SCALE) ---
    let c_load = env::cycle_count();
    let embed = read_i16_raw(VOCAB_SIZE * HIDDEN_SIZE);

    // --- Read layer weights + hints (layer-first for prefill) ---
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
    }

    // Embed all input tokens (i16 at ACT_SCALE — direct cast to i32)
    let c_embed = env::cycle_count();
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
    profile[25] = env::cycle_count() - c_embed;

    // KV caches sized for total_positions (prefill + decode)
    let layer_cache_size = total_positions * KV_DIM;
    let mut all_k = vec![0i32; NUM_LAYERS * layer_cache_size];
    let mut all_v = vec![0i32; NUM_LAYERS * layer_cache_size];

    // ================================================================
    // PREFILL: Layer-first with Freivalds verification
    // ================================================================
    let c_prefill = env::cycle_count();

    let mut layers: Vec<LayerWeights> = Vec::with_capacity(NUM_LAYERS);

    for layer_idx in 0..NUM_LAYERS {
        let c_layer = env::cycle_count();

        // Read layer weights (keep for decode phase)
        // Format: [scale, matrix] pairs for each of 7 projections, then biases, then norms
        let lw = LayerWeights {
            q_scale: read_i32_raw(HIDDEN_SIZE),
            q_proj: read_i16_raw(HIDDEN_SIZE * HIDDEN_SIZE),
            k_scale: read_i32_raw(KV_DIM),
            k_proj: read_i16_raw(KV_DIM * HIDDEN_SIZE),
            v_scale: read_i32_raw(KV_DIM),
            v_proj: read_i16_raw(KV_DIM * HIDDEN_SIZE),
            o_scale: read_i32_raw(HIDDEN_SIZE),
            o_proj: read_i16_raw(HIDDEN_SIZE * HIDDEN_SIZE),
            gate_scale: read_i32_raw(INTERMEDIATE_SIZE),
            gate_proj: read_i16_raw(INTERMEDIATE_SIZE * HIDDEN_SIZE),
            up_scale: read_i32_raw(INTERMEDIATE_SIZE),
            up_proj: read_i16_raw(INTERMEDIATE_SIZE * HIDDEN_SIZE),
            down_scale: read_i32_raw(HIDDEN_SIZE),
            down_proj: read_i16_raw(HIDDEN_SIZE * INTERMEDIATE_SIZE),
            q_bias: read_i32_raw(HIDDEN_SIZE),
            k_bias: read_i32_raw(KV_DIM),
            v_bias: read_i32_raw(KV_DIM),
            input_ln: read_i32_raw(HIDDEN_SIZE),
            post_attn_ln: read_i32_raw(HIDDEN_SIZE),
        };

        // Read 7 hint arrays (pre-truncation i64 matmul results from host)
        let q_hint = read_i64_raw(seq_len * HIDDEN_SIZE);
        let k_hint = read_i64_raw(seq_len * KV_DIM);
        let v_hint = read_i64_raw(seq_len * KV_DIM);
        let o_hint = read_i64_raw(seq_len * HIDDEN_SIZE);
        let gate_hint = read_i64_raw(seq_len * INTERMEDIATE_SIZE);
        let up_hint = read_i64_raw(seq_len * INTERMEDIATE_SIZE);
        let down_hint = read_i64_raw(seq_len * HIDDEN_SIZE);

        // Fiat-Shamir randomness from all hints
        let mut seed = hash_i64_slice(&q_hint);
        seed = hash_combine(seed, hash_i64_slice(&k_hint));
        seed = hash_combine(seed, hash_i64_slice(&v_hint));
        seed = hash_combine(seed, hash_i64_slice(&o_hint));
        seed = hash_combine(seed, hash_i64_slice(&gate_hint));
        seed = hash_combine(seed, hash_i64_slice(&up_hint));
        seed = hash_combine(seed, hash_i64_slice(&down_hint));

        let r1 = gen_random_vector(seed, seq_len);

        // RMS norm all tokens
        let mut normed = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.input_ln,
                &mut normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // Verify Q, K, V (1 rep, ~2^-31 soundness)
        freivalds_verify(&lw.q_proj, HIDDEN_SIZE, HIDDEN_SIZE, &normed, &q_hint, &r1, seq_len);
        freivalds_verify(&lw.k_proj, HIDDEN_SIZE, KV_DIM, &normed, &k_hint, &r1, seq_len);
        freivalds_verify(&lw.v_proj, HIDDEN_SIZE, KV_DIM, &normed, &v_hint, &r1, seq_len);

        // Truncate + bias (per-row scale division instead of global WEIGHT_SHIFT)
        let mut q_vals = vec![0i32; seq_len * HIDDEN_SIZE];
        let mut k_vals = vec![0i32; seq_len * KV_DIM];
        let mut v_vals = vec![0i32; seq_len * KV_DIM];
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                q_vals[t * HIDDEN_SIZE + i] = (q_hint[t * HIDDEN_SIZE + i] / lw.q_scale[i] as i64) as i32 + lw.q_bias[i];
            }
            for i in 0..KV_DIM {
                k_vals[t * KV_DIM + i] = (k_hint[t * KV_DIM + i] / lw.k_scale[i] as i64) as i32 + lw.k_bias[i];
                v_vals[t * KV_DIM + i] = (v_hint[t * KV_DIM + i] / lw.v_scale[i] as i64) as i32 + lw.v_bias[i];
            }
        }

        // RoPE + KV cache
        for t in 0..seq_len {
            for h in 0..NUM_HEADS {
                apply_rope(
                    &mut q_vals[t * HIDDEN_SIZE + h * HEAD_DIM..t * HIDDEN_SIZE + (h + 1) * HEAD_DIM],
                    t, HEAD_DIM,
                );
            }
            for h in 0..NUM_KV_HEADS {
                apply_rope(
                    &mut k_vals[t * KV_DIM + h * HEAD_DIM..t * KV_DIM + (h + 1) * HEAD_DIM],
                    t, HEAD_DIM,
                );
            }
            let cache_base = layer_idx * layer_cache_size + t * KV_DIM;
            all_k[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&k_vals[t * KV_DIM..(t + 1) * KV_DIM]);
            all_v[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&v_vals[t * KV_DIM..(t + 1) * KV_DIM]);
        }

        // Causal attention
        let kv_group = NUM_HEADS / NUM_KV_HEADS;
        let mut attn_out = vec![0i32; seq_len * HIDDEN_SIZE];

        for t in 0..seq_len {
            let attn_seq_len = t + 1;
            for h in 0..NUM_HEADS {
                let kv_h = h / kv_group;
                let q_off = t * HIDDEN_SIZE + h * HEAD_DIM;

                let mut max_score = i32::MIN;
                let mut scores = vec![0i32; attn_seq_len];
                for s in 0..attn_seq_len {
                    let k_off = layer_idx * layer_cache_size + s * KV_DIM + kv_h * HEAD_DIM;
                    let mut dot: i64 = 0;
                    for d in 0..HEAD_DIM {
                        dot += q_vals[q_off + d] as i64 * all_k[k_off + d] as i64;
                    }
                    scores[s] = (dot >> 19) as i32;
                    if scores[s] > max_score { max_score = scores[s]; }
                }

                let mut sum_exp: i64 = 0;
                let mut weighted_v = vec![0i64; HEAD_DIM];
                for s in 0..attn_seq_len {
                    let w = int_exp(scores[s] - max_score) as i64;
                    sum_exp += w;
                    let v_off = layer_idx * layer_cache_size + s * KV_DIM + kv_h * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        weighted_v[d] += w * all_v[v_off + d] as i64;
                    }
                }

                let sum_exp = if sum_exp == 0 { 1 } else { sum_exp };
                let ao_base = t * HIDDEN_SIZE + h * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    attn_out[ao_base + d] = (weighted_v[d] / sum_exp) as i32;
                }
            }
        }

        // Verify O
        freivalds_verify(&lw.o_proj, HIDDEN_SIZE, HIDDEN_SIZE, &attn_out, &o_hint, &r1, seq_len);

        // Residual (o_proj uses per-row scale)
        let mut residual = vec![0i32; seq_len * HIDDEN_SIZE];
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

        // Verify gate, up
        freivalds_verify(&lw.gate_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &normed2, &gate_hint, &r1, seq_len);
        freivalds_verify(&lw.up_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &normed2, &up_hint, &r1, seq_len);

        // SiLU(gate) * up (per-row scales)
        let mut down_input = vec![0i32; seq_len * INTERMEDIATE_SIZE];
        for t in 0..seq_len {
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_hint[t * INTERMEDIATE_SIZE + i] / lw.gate_scale[i] as i64) as i32;
                let u = (up_hint[t * INTERMEDIATE_SIZE + i] / lw.up_scale[i] as i64) as i32;
                down_input[t * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
            }
        }

        // Verify down
        freivalds_verify(&lw.down_proj, INTERMEDIATE_SIZE, HIDDEN_SIZE, &down_input, &down_hint, &r1, seq_len);

        // Final residual → update hidden (down_proj uses per-row scale)
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] =
                    residual[t * HIDDEN_SIZE + i] + (down_hint[t * HIDDEN_SIZE + i] / lw.down_scale[i] as i64) as i32;
            }
        }

        profile[layer_idx + 1] += env::cycle_count() - c_layer;
        layers.push(lw);
    }

    // Read final norm
    let final_norm = read_i32_raw(HIDDEN_SIZE);
    // Read English-only token list for restricted argmax
    let valid_token_count: u32 = env::read();
    let valid_tokens = read_u32_raw(valid_token_count as usize);
    profile[0] = env::cycle_count() - c_load;

    // First output token from prefill hidden state (last token)
    let c_norm = env::cycle_count();
    let mut final_h = vec![0i32; HIDDEN_SIZE];
    rms_norm(&hidden[(seq_len - 1) * HIDDEN_SIZE..seq_len * HIDDEN_SIZE], &final_norm, &mut final_h);
    profile[26] += env::cycle_count() - c_norm;

    let c_logits = env::cycle_count();
    let first_tok = argmax_logits(&embed, &final_h, &valid_tokens, &[]);
    profile[27] += env::cycle_count() - c_logits;

    profile[28] = env::cycle_count() - c_prefill;

    // ================================================================
    // DECODE: Layer-first with Freivalds verification
    // ================================================================
    let c_decode = env::cycle_count();

    // Read decode data from host
    let num_decode_output: u32 = env::read();
    let decode_output_tokens = read_u32_raw(num_decode_output as usize);
    let decode_step_count: u32 = env::read();

    // Verify first token matches prefill argmax
    assert!(decode_output_tokens[0] == first_tok,
        "First token mismatch: host={} guest={}", decode_output_tokens[0], first_tok);

    if decode_step_count > 0 {
        let dc = decode_step_count as usize;

        // Embed all decode tokens upfront
        let c_embed = env::cycle_count();
        let mut decode_hidden = vec![0i32; dc * HIDDEN_SIZE];
        for s in 0..dc {
            let tok = decode_output_tokens[s] as usize;
            if tok < VOCAB_SIZE {
                let base = tok * HIDDEN_SIZE;
                for i in 0..HIDDEN_SIZE {
                    decode_hidden[s * HIDDEN_SIZE + i] = embed[base + i] as i32;
                }
            }
        }
        profile[25] += env::cycle_count() - c_embed;

        let kv_group = NUM_HEADS / NUM_KV_HEADS;

        // Layer-first: process all decode tokens through each layer
        for layer_idx in 0..NUM_LAYERS {
            let c_layer = env::cycle_count();
            let lw = &layers[layer_idx];

            // Read decode hints for this layer
            let dq_hint = read_i64_raw(dc * HIDDEN_SIZE);
            let dk_hint = read_i64_raw(dc * KV_DIM);
            let dv_hint = read_i64_raw(dc * KV_DIM);
            let do_hint = read_i64_raw(dc * HIDDEN_SIZE);
            let dgate_hint = read_i64_raw(dc * INTERMEDIATE_SIZE);
            let dup_hint = read_i64_raw(dc * INTERMEDIATE_SIZE);
            let ddown_hint = read_i64_raw(dc * HIDDEN_SIZE);

            // Fiat-Shamir randomness from all hints
            let mut seed = hash_i64_slice(&dq_hint);
            seed = hash_combine(seed, hash_i64_slice(&dk_hint));
            seed = hash_combine(seed, hash_i64_slice(&dv_hint));
            seed = hash_combine(seed, hash_i64_slice(&do_hint));
            seed = hash_combine(seed, hash_i64_slice(&dgate_hint));
            seed = hash_combine(seed, hash_i64_slice(&dup_hint));
            seed = hash_combine(seed, hash_i64_slice(&ddown_hint));
            let r1 = gen_random_vector(seed, dc);

            // Process tokens sequentially, saving inputs for batch Freivalds
            let mut saved_normed = vec![0i32; dc * HIDDEN_SIZE];
            let mut saved_attn_out = vec![0i32; dc * HIDDEN_SIZE];
            let mut saved_normed2 = vec![0i32; dc * HIDDEN_SIZE];
            let mut saved_down_input = vec![0i32; dc * INTERMEDIATE_SIZE];

            for s in 0..dc {
                let pos = seq_len + s;

                // RMS norm (save for Freivalds)
                rms_norm(
                    &decode_hidden[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE],
                    &lw.input_ln,
                    &mut saved_normed[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE],
                );

                // Q/K/V from hints (trust, verify later in batch)
                let mut q = vec![0i32; HIDDEN_SIZE];
                let mut k_val = vec![0i32; KV_DIM];
                let mut v_val = vec![0i32; KV_DIM];
                for i in 0..HIDDEN_SIZE {
                    q[i] = (dq_hint[s * HIDDEN_SIZE + i] / lw.q_scale[i] as i64) as i32 + lw.q_bias[i];
                }
                for i in 0..KV_DIM {
                    k_val[i] = (dk_hint[s * KV_DIM + i] / lw.k_scale[i] as i64) as i32 + lw.k_bias[i];
                    v_val[i] = (dv_hint[s * KV_DIM + i] / lw.v_scale[i] as i64) as i32 + lw.v_bias[i];
                }

                // RoPE
                for h in 0..NUM_HEADS {
                    apply_rope(&mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
                }
                for h in 0..NUM_KV_HEADS {
                    apply_rope(&mut k_val[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
                }

                // KV cache update
                let cache_base = layer_idx * layer_cache_size + pos * KV_DIM;
                all_k[cache_base..cache_base + KV_DIM].copy_from_slice(&k_val);
                all_v[cache_base..cache_base + KV_DIM].copy_from_slice(&v_val);

                // Attention (sequential — attends to all positions 0..pos+1)
                let attn_len = pos + 1;
                for h in 0..NUM_HEADS {
                    let kv_h = h / kv_group;
                    let q_off = h * HEAD_DIM;
                    let mut max_score = i32::MIN;
                    let mut scores = vec![0i32; attn_len];
                    for t in 0..attn_len {
                        let k_off = layer_idx * layer_cache_size + t * KV_DIM + kv_h * HEAD_DIM;
                        let mut dot: i64 = 0;
                        for d in 0..HEAD_DIM {
                            dot += q[q_off + d] as i64 * all_k[k_off + d] as i64;
                        }
                        scores[t] = (dot >> 19) as i32;
                        if scores[t] > max_score { max_score = scores[t]; }
                    }
                    let mut sum_exp: i64 = 0;
                    let mut weighted_v = vec![0i64; HEAD_DIM];
                    for t in 0..attn_len {
                        let w = int_exp(scores[t] - max_score) as i64;
                        sum_exp += w;
                        let v_off = layer_idx * layer_cache_size + t * KV_DIM + kv_h * HEAD_DIM;
                        for d in 0..HEAD_DIM {
                            weighted_v[d] += w * all_v[v_off + d] as i64;
                        }
                    }
                    let sum_exp = if sum_exp == 0 { 1 } else { sum_exp };
                    let ao_base = s * HIDDEN_SIZE + h * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        saved_attn_out[ao_base + d] = (weighted_v[d] / sum_exp) as i32;
                    }
                }

                // O-proj residual (trust hint)
                let mut residual = vec![0i32; HIDDEN_SIZE];
                for i in 0..HIDDEN_SIZE {
                    residual[i] = decode_hidden[s * HIDDEN_SIZE + i]
                        + (do_hint[s * HIDDEN_SIZE + i] / lw.o_scale[i] as i64) as i32;
                }

                // Post-attention norm (save for Freivalds)
                rms_norm(
                    &residual,
                    &lw.post_attn_ln,
                    &mut saved_normed2[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE],
                );

                // SiLU(gate) * up → down_input (save for Freivalds)
                for i in 0..INTERMEDIATE_SIZE {
                    let g = (dgate_hint[s * INTERMEDIATE_SIZE + i] / lw.gate_scale[i] as i64) as i32;
                    let u = (dup_hint[s * INTERMEDIATE_SIZE + i] / lw.up_scale[i] as i64) as i32;
                    saved_down_input[s * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
                }

                // Update hidden (trust down hint)
                for i in 0..HIDDEN_SIZE {
                    decode_hidden[s * HIDDEN_SIZE + i] =
                        residual[i] + (ddown_hint[s * HIDDEN_SIZE + i] / lw.down_scale[i] as i64) as i32;
                }
            }

            // Batch Freivalds verification (1 rep, ~2^-31 soundness)
            freivalds_verify(&lw.q_proj, HIDDEN_SIZE, HIDDEN_SIZE, &saved_normed, &dq_hint, &r1, dc);
            freivalds_verify(&lw.k_proj, HIDDEN_SIZE, KV_DIM, &saved_normed, &dk_hint, &r1, dc);
            freivalds_verify(&lw.v_proj, HIDDEN_SIZE, KV_DIM, &saved_normed, &dv_hint, &r1, dc);
            freivalds_verify(&lw.o_proj, HIDDEN_SIZE, HIDDEN_SIZE, &saved_attn_out, &do_hint, &r1, dc);
            freivalds_verify(&lw.gate_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &saved_normed2, &dgate_hint, &r1, dc);
            freivalds_verify(&lw.up_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &saved_normed2, &dup_hint, &r1, dc);
            freivalds_verify(&lw.down_proj, INTERMEDIATE_SIZE, HIDDEN_SIZE, &saved_down_input, &ddown_hint, &r1, dc);

            profile[layer_idx + 1] += env::cycle_count() - c_layer;
        }

        // Verify argmax chain
        let c_logits = env::cycle_count();
        let mut all_generated: Vec<u32> = vec![first_tok];
        for s in 0..dc {
            let mut fh = vec![0i32; HIDDEN_SIZE];
            rms_norm(
                &decode_hidden[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE],
                &final_norm,
                &mut fh,
            );
            let tok = argmax_logits(&embed, &fh, &valid_tokens, &all_generated);
            assert!(tok == decode_output_tokens[s + 1],
                "Argmax mismatch at step {}: got {} expected {}", s, tok, decode_output_tokens[s + 1]);
            all_generated.push(tok);
        }
        profile[27] += env::cycle_count() - c_logits;
    }

    let output_tokens = decode_output_tokens;
    profile[29] = env::cycle_count() - c_decode;

    // Commit result
    env::commit(&(input_tokens, output_tokens, profile));
}
