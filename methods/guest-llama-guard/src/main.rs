#![no_main]

/// Llama-Guard-3-1B safety classifier with Freivalds verification.
///
/// Unified batch approach: ALL tokens (input + decode) processed in a single
/// pass per layer. The host pre-computes output tokens and provides hints
/// for the entire batch. No separate decode phase needed.
///
/// Key features:
///   - No biases (attention_bias=false, mlp_bias=false)
///   - Separate lm_head (tie_word_embeddings=false) — restricted to ~22 tokens
///   - RoPE frequencies read from host (Llama3 scaling, theta=500000)
///   - Mersenne prime p = 2^31 - 1 for Freivalds (1 rep, ~2^-31 soundness)

use risc0_zkvm::guest::env;

risc0_zkvm::guest::entry!(main);

// Model constants — Llama-Guard-3-1B
const HIDDEN_SIZE: usize = 2048;
const INTERMEDIATE_SIZE: usize = 8192;
const NUM_HEADS: usize = 32;
const NUM_KV_HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const NUM_LAYERS: usize = 16;
const VOCAB_SIZE: usize = 128256;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 512

// Quantization constants
const ACT_SCALE: i32 = 65536;
const ACT_SHIFT: i32 = 16;

// Mersenne prime for Freivalds verification
const P: u64 = (1u64 << 31) - 1;

// EOS tokens for Llama-Guard-3
const EOS_EOT_ID: u32 = 128009;   // <|eot_id|>
const EOS_END_TEXT: u32 = 128001;  // <|end_of_text|>

// ============================================================
// Raw I/O helpers
// ============================================================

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

// Division-free mod P for i8 weights (|x| < 2^7 ≪ P, no reduction needed)
#[inline(always)]
fn i8_mod_p(x: i8) -> u64 {
    if x >= 0 { x as u64 } else { (P as i64 + x as i64) as u64 }
}

// Division-free mod P for i32 activations (|x| ≤ P+1 for all i32)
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
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_combine(h1: u64, h2: u64) -> u64 {
    let mut h = h1;
    h ^= h2;
    h.wrapping_mul(0x100000001b3)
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
// Freivalds verification (split xr + lazy accumulation)
// ============================================================

fn compute_xr(input: &[i32], r: &[u64], batch_len: usize, cols: usize, xr: &mut [u64]) {
    for j in 0..cols { xr[j] = 0; }
    for t in 0..batch_len {
        let rt = r[t];
        let x_base = t * cols;
        for j in 0..cols {
            let x_mod = i32_mod_p(input[x_base + j]);
            xr[j] = add_mod_p(xr[j], mul_mod_p(x_mod, rt));
        }
    }
}

fn freivalds_verify_with_xr(
    weight: &[i8], cols: usize, rows: usize,
    hint: &[i64],
    r: &[u64],
    batch_len: usize,
    xr: &[u64], w_xr: &mut [u64], yr: &mut [u64],
) {
    // W × xr with lazy accumulation: split positive/negative weights,
    // accumulate without per-element mod_p. For i8 weights (|w| ≤ 128)
    // and xr[j] < P ≈ 2^31, max sum ≤ 8192 * 128 * 2^31 = 2^51, fits u64.
    for i in 0..rows {
        let mut sum_pos: u64 = 0;
        let mut sum_neg: u64 = 0;
        let w_base = i * cols;
        for j in 0..cols {
            let w = weight[w_base + j];
            if w >= 0 {
                sum_pos += w as u64 * xr[j];
            } else {
                sum_neg += (-(w as i32)) as u64 * xr[j];
            }
        }
        let pos_mod = mod_p(sum_pos);
        let neg_mod = mod_p(sum_neg);
        w_xr[i] = if pos_mod >= neg_mod { pos_mod - neg_mod } else { pos_mod + P - neg_mod };
    }

    // Y × r
    for i in 0..rows { yr[i] = 0; }
    for t in 0..batch_len {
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

fn silu(x: i32) -> i32 {
    const SIG_TABLE: [i32; 41] = [
        439, 562, 720, 922, 1179, 1506, 1921, 2446, 3108, 3938,
        4971, 6249, 7812, 9702, 11955, 14595, 17625, 21025, 24743, 28693,
        32768, 36843, 40793, 44511, 47911, 50941, 53581, 55834, 57724, 59287,
        60565, 61598, 62428, 63090, 63615, 64030, 64357, 64614, 64816, 64974,
        65097,
    ];
    const SEG_WIDTH: i32 = ACT_SCALE / 4;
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

fn apply_rope(vec: &mut [i32], pos: usize, rope_freqs: &[i64]) {
    // Llama uses half-split RoPE: pair (d, d+half) not (d, d+1)
    let half = vec.len() / 2;
    for i in 0..half {
        let freq = rope_freqs[i.min(rope_freqs.len() - 1)];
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
// Helpers
// ============================================================

fn argmax_logits(lm_head_restricted: &[i16], final_h: &[i32], valid_tokens: &[u32]) -> u32 {
    let mut best_tok = 0u32;
    let mut best_val = i64::MIN;
    for (idx, &v) in valid_tokens.iter().enumerate() {
        let mut sum: i64 = 0;
        let base = idx * HIDDEN_SIZE;
        for j in 0..HIDDEN_SIZE {
            sum += lm_head_restricted[base + j] as i64 * final_h[j] as i64;
        }
        if sum > best_val {
            best_val = sum;
            best_tok = v;
        }
    }
    best_tok
}

// ============================================================
// Main — Unified batch (prefill + decode in one pass)
// ============================================================

fn main() {
    // Read input tokens and pre-computed output tokens
    let input_tokens: Vec<u32> = env::read();
    let output_tokens: Vec<u32> = env::read();
    let seq_len = input_tokens.len();
    let n_out = output_tokens.len();
    // Decode tokens = output_tokens[0..n-1] (last output is from final argmax, not embedded)
    let n_decode = if n_out > 0 { n_out - 1 } else { 0 };
    let batch_len = seq_len + n_decode;

    // Profiling: 20 slots
    // 0=total loading, 1-16=per-layer, 17=embedding, 18=final norm, 19=logits/argmax
    let mut profile = vec![0u64; 20];

    // Intra-layer profiling (captured for layer 0, representative of all layers)
    // 0=weight I/O, 1=hint I/O, 2=hash, 3=rms_norm1,
    // 4=Freivalds QKV (xr + 3 verifies), 5=truncation QKV, 6=RoPE+KV,
    // 7=attention, 8=Freivalds O (xr + verify), 9=residual (attn),
    // 10=rms_norm2, 11=Freivalds gate+up (xr + 2 verifies),
    // 12=SiLU+mul+trunc, 13=Freivalds down (xr + verify), 14=residual (MLP)
    let mut intra_profile = vec![0u64; 15];

    // --- Read embedding table (i16) ---
    let c_load = env::cycle_count();
    let embed = read_i16_raw(VOCAB_SIZE * HIDDEN_SIZE);

    // --- Read RoPE frequencies (i64, HEAD_DIM/2 = 32 values) ---
    let rope_freqs = read_i64_raw(HEAD_DIM / 2);

    // --- Embed ALL tokens (input + decode) ---
    let c_embed = env::cycle_count();
    let mut hidden = vec![0i32; batch_len * HIDDEN_SIZE];
    for t in 0..seq_len {
        let tok = input_tokens[t] as usize;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] = embed[base + i] as i32;
            }
        }
    }
    for s in 0..n_decode {
        let tok = output_tokens[s] as usize;
        let t = seq_len + s;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] = embed[base + i] as i32;
            }
        }
    }
    profile[17] = env::cycle_count() - c_embed;

    // KV caches sized for batch_len positions
    let layer_cache_size = batch_len * KV_DIM;
    let mut all_k = vec![0i32; NUM_LAYERS * layer_cache_size];
    let mut all_v = vec![0i32; NUM_LAYERS * layer_cache_size];

    // ================================================================
    // UNIFIED BATCH: Layer-first with Freivalds verification
    // Process ALL batch_len tokens through each layer, then drop weights.
    // ================================================================

    struct LayerWeights {
        q_scale: Vec<i32>,
        q_proj: Vec<i8>,
        k_scale: Vec<i32>,
        k_proj: Vec<i8>,
        v_scale: Vec<i32>,
        v_proj: Vec<i8>,
        o_scale: Vec<i32>,
        o_proj: Vec<i8>,
        gate_scale: Vec<i32>,
        gate_proj: Vec<i8>,
        up_scale: Vec<i32>,
        up_proj: Vec<i8>,
        down_scale: Vec<i32>,
        down_proj: Vec<i8>,
        input_ln: Vec<i32>,
        post_attn_ln: Vec<i32>,
    }

    // Pre-allocate working buffers (reused across all 16 layers)
    let mut normed = vec![0i32; batch_len * HIDDEN_SIZE];
    let mut q_vals = vec![0i32; batch_len * HIDDEN_SIZE];
    let mut k_vals = vec![0i32; batch_len * KV_DIM];
    let mut v_vals = vec![0i32; batch_len * KV_DIM];
    let mut attn_out = vec![0i32; batch_len * HIDDEN_SIZE];
    let mut residual = vec![0i32; batch_len * HIDDEN_SIZE];
    let mut normed2 = vec![0i32; batch_len * HIDDEN_SIZE];
    let mut down_input = vec![0i32; batch_len * INTERMEDIATE_SIZE];
    let mut scores = vec![0i32; batch_len]; // max attention length
    let mut weighted_v = vec![0i64; HEAD_DIM];

    // Pre-allocate Freivalds verification buffers (max dimension across all 7 verifications)
    let fv_max = if INTERMEDIATE_SIZE > HIDDEN_SIZE { INTERMEDIATE_SIZE } else { HIDDEN_SIZE };
    let mut fv_xr = vec![0u64; fv_max];
    let mut fv_wxr = vec![0u64; fv_max];
    let mut fv_yr = vec![0u64; fv_max];

    for layer_idx in 0..NUM_LAYERS {
        let c_layer = env::cycle_count();
        let is_profiled = layer_idx == 0;

        // Read layer weights: 7 × (scale + i8 matrix) + 2 norms, NO biases
        let c0 = env::cycle_count();
        let lw = LayerWeights {
            q_scale: read_i32_raw(HIDDEN_SIZE),
            q_proj: read_i8_raw(HIDDEN_SIZE * HIDDEN_SIZE),
            k_scale: read_i32_raw(KV_DIM),
            k_proj: read_i8_raw(KV_DIM * HIDDEN_SIZE),
            v_scale: read_i32_raw(KV_DIM),
            v_proj: read_i8_raw(KV_DIM * HIDDEN_SIZE),
            o_scale: read_i32_raw(HIDDEN_SIZE),
            o_proj: read_i8_raw(HIDDEN_SIZE * HIDDEN_SIZE),
            gate_scale: read_i32_raw(INTERMEDIATE_SIZE),
            gate_proj: read_i8_raw(INTERMEDIATE_SIZE * HIDDEN_SIZE),
            up_scale: read_i32_raw(INTERMEDIATE_SIZE),
            up_proj: read_i8_raw(INTERMEDIATE_SIZE * HIDDEN_SIZE),
            down_scale: read_i32_raw(HIDDEN_SIZE),
            down_proj: read_i8_raw(HIDDEN_SIZE * INTERMEDIATE_SIZE),
            input_ln: read_i32_raw(HIDDEN_SIZE),
            post_attn_ln: read_i32_raw(HIDDEN_SIZE),
        };
        if is_profiled { intra_profile[0] = env::cycle_count() - c0; }

        // Read 7 hint arrays for ALL batch_len tokens (prefill + decode combined)
        let c1 = env::cycle_count();
        let q_hint = read_i64_raw(batch_len * HIDDEN_SIZE);
        let k_hint = read_i64_raw(batch_len * KV_DIM);
        let v_hint = read_i64_raw(batch_len * KV_DIM);
        let o_hint = read_i64_raw(batch_len * HIDDEN_SIZE);
        let gate_hint = read_i64_raw(batch_len * INTERMEDIATE_SIZE);
        let up_hint = read_i64_raw(batch_len * INTERMEDIATE_SIZE);
        let down_hint = read_i64_raw(batch_len * HIDDEN_SIZE);
        if is_profiled { intra_profile[1] = env::cycle_count() - c1; }

        // Fiat-Shamir randomness from all hints
        let c2 = env::cycle_count();
        let mut seed = hash_i64_slice(&q_hint);
        seed = hash_combine(seed, hash_i64_slice(&k_hint));
        seed = hash_combine(seed, hash_i64_slice(&v_hint));
        seed = hash_combine(seed, hash_i64_slice(&o_hint));
        seed = hash_combine(seed, hash_i64_slice(&gate_hint));
        seed = hash_combine(seed, hash_i64_slice(&up_hint));
        seed = hash_combine(seed, hash_i64_slice(&down_hint));
        let r1 = gen_random_vector(seed, batch_len);
        if is_profiled { intra_profile[2] = env::cycle_count() - c2; }

        // RMS norm all tokens
        let c3 = env::cycle_count();
        for t in 0..batch_len {
            rms_norm(
                &hidden[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.input_ln,
                &mut normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }
        if is_profiled { intra_profile[3] = env::cycle_count() - c3; }

        // Verify Q, K, V — shared xr from normed (1 xr computation, 3 verifies)
        let c4 = env::cycle_count();
        compute_xr(&normed, &r1, batch_len, HIDDEN_SIZE, &mut fv_xr);
        freivalds_verify_with_xr(&lw.q_proj, HIDDEN_SIZE, HIDDEN_SIZE, &q_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        freivalds_verify_with_xr(&lw.k_proj, HIDDEN_SIZE, KV_DIM, &k_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        freivalds_verify_with_xr(&lw.v_proj, HIDDEN_SIZE, KV_DIM, &v_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        if is_profiled { intra_profile[4] = env::cycle_count() - c4; }

        // Truncate (NO bias — Llama-Guard has attention_bias=false)
        let c5 = env::cycle_count();
        for t in 0..batch_len {
            for i in 0..HIDDEN_SIZE {
                q_vals[t * HIDDEN_SIZE + i] = (q_hint[t * HIDDEN_SIZE + i] / lw.q_scale[i] as i64) as i32;
            }
            for i in 0..KV_DIM {
                k_vals[t * KV_DIM + i] = (k_hint[t * KV_DIM + i] / lw.k_scale[i] as i64) as i32;
                v_vals[t * KV_DIM + i] = (v_hint[t * KV_DIM + i] / lw.v_scale[i] as i64) as i32;
            }
        }
        if is_profiled { intra_profile[5] = env::cycle_count() - c5; }

        // RoPE + KV cache
        let c6 = env::cycle_count();
        for t in 0..batch_len {
            for h in 0..NUM_HEADS {
                apply_rope(
                    &mut q_vals[t * HIDDEN_SIZE + h * HEAD_DIM..t * HIDDEN_SIZE + (h + 1) * HEAD_DIM],
                    t, &rope_freqs,
                );
            }
            for h in 0..NUM_KV_HEADS {
                apply_rope(
                    &mut k_vals[t * KV_DIM + h * HEAD_DIM..t * KV_DIM + (h + 1) * HEAD_DIM],
                    t, &rope_freqs,
                );
            }
            let cache_base = layer_idx * layer_cache_size + t * KV_DIM;
            all_k[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&k_vals[t * KV_DIM..(t + 1) * KV_DIM]);
            all_v[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&v_vals[t * KV_DIM..(t + 1) * KV_DIM]);
        }
        if is_profiled { intra_profile[6] = env::cycle_count() - c6; }

        // Causal attention (each position t attends to 0..t)
        let c7 = env::cycle_count();
        let kv_group = NUM_HEADS / NUM_KV_HEADS;

        for t in 0..batch_len {
            let attn_seq_len = t + 1;
            for h in 0..NUM_HEADS {
                let kv_h = h / kv_group;
                let q_off = t * HIDDEN_SIZE + h * HEAD_DIM;

                let mut max_score = i32::MIN;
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
                for d in 0..HEAD_DIM { weighted_v[d] = 0; }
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
        if is_profiled { intra_profile[7] = env::cycle_count() - c7; }

        // Verify O (unique input: attn_out)
        let c8 = env::cycle_count();
        compute_xr(&attn_out, &r1, batch_len, HIDDEN_SIZE, &mut fv_xr);
        freivalds_verify_with_xr(&lw.o_proj, HIDDEN_SIZE, HIDDEN_SIZE, &o_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        if is_profiled { intra_profile[8] = env::cycle_count() - c8; }

        // Residual (o_proj per-row scale, NO bias)
        let c9 = env::cycle_count();
        for t in 0..batch_len {
            for i in 0..HIDDEN_SIZE {
                residual[t * HIDDEN_SIZE + i] =
                    hidden[t * HIDDEN_SIZE + i] + (o_hint[t * HIDDEN_SIZE + i] / lw.o_scale[i] as i64) as i32;
            }
        }
        if is_profiled { intra_profile[9] = env::cycle_count() - c9; }

        // Post-attention norm
        let c10 = env::cycle_count();
        for t in 0..batch_len {
            rms_norm(
                &residual[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.post_attn_ln,
                &mut normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }
        if is_profiled { intra_profile[10] = env::cycle_count() - c10; }

        // Verify gate + up — shared xr from normed2 (1 xr computation, 2 verifies)
        let c11 = env::cycle_count();
        compute_xr(&normed2, &r1, batch_len, HIDDEN_SIZE, &mut fv_xr);
        freivalds_verify_with_xr(&lw.gate_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &gate_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        freivalds_verify_with_xr(&lw.up_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &up_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        if is_profiled { intra_profile[11] = env::cycle_count() - c11; }

        // SiLU(gate) * up (per-row scales, NO bias)
        let c12 = env::cycle_count();
        for t in 0..batch_len {
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_hint[t * INTERMEDIATE_SIZE + i] / lw.gate_scale[i] as i64) as i32;
                let u = (up_hint[t * INTERMEDIATE_SIZE + i] / lw.up_scale[i] as i64) as i32;
                down_input[t * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
            }
        }
        if is_profiled { intra_profile[12] = env::cycle_count() - c12; }

        // Verify down (unique input: down_input)
        let c13 = env::cycle_count();
        compute_xr(&down_input, &r1, batch_len, INTERMEDIATE_SIZE, &mut fv_xr);
        freivalds_verify_with_xr(&lw.down_proj, INTERMEDIATE_SIZE, HIDDEN_SIZE, &down_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        if is_profiled { intra_profile[13] = env::cycle_count() - c13; }

        // Final residual → update hidden (down_proj per-row scale, NO bias)
        let c14 = env::cycle_count();
        for t in 0..batch_len {
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] =
                    residual[t * HIDDEN_SIZE + i] + (down_hint[t * HIDDEN_SIZE + i] / lw.down_scale[i] as i64) as i32;
            }
        }
        if is_profiled { intra_profile[14] = env::cycle_count() - c14; }

        profile[layer_idx + 1] = env::cycle_count() - c_layer;
        // lw dropped here — not stored, ~58 MB freed per layer
    }

    // Read final norm + restricted argmax data
    let final_norm = read_i32_raw(HIDDEN_SIZE);
    let valid_token_count: u32 = env::read();
    let valid_tokens = read_u32_raw(valid_token_count as usize);
    let lm_head_restricted = read_i16_raw(valid_token_count as usize * HIDDEN_SIZE);
    profile[0] = env::cycle_count() - c_load;

    // Verify argmax chain: each output token must match the model's prediction
    let c_logits = env::cycle_count();
    for i in 0..n_out {
        let pos = seq_len - 1 + i; // positions: last_input, first_decode, ...
        let mut fh = vec![0i32; HIDDEN_SIZE];
        rms_norm(
            &hidden[pos * HIDDEN_SIZE..(pos + 1) * HIDDEN_SIZE],
            &final_norm,
            &mut fh,
        );
        let tok = argmax_logits(&lm_head_restricted, &fh, &valid_tokens);
        assert!(tok == output_tokens[i],
            "Argmax mismatch at output {}: got {} expected {}", i, tok, output_tokens[i]);
    }
    profile[19] = env::cycle_count() - c_logits;

    // Commit verified result (includes intra-layer profile for layer 0)
    env::commit(&(input_tokens, output_tokens, profile, intra_profile));
}
