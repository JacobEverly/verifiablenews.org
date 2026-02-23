/// Llama-Guard-3-1B safety classifier with Freivalds verification (OpenVM port).
///
/// Identical math and verification logic to the RISC Zero version.
/// Key differences:
///   - Uses openvm::io for I/O instead of risc0_zkvm::guest::env
///   - Receives pre-embedded hidden states (host pre-embeds tokens)
///   - No cycle profiling (OpenVM doesn't expose cycle_count)
///   - Output via reveal_u32 instead of env::commit

use openvm::io::{read, read_vec, reveal_u32};

// Model constants — Llama-Guard-3-1B
const HIDDEN_SIZE: usize = 2048;
const INTERMEDIATE_SIZE: usize = 8192;
const NUM_HEADS: usize = 32;
const NUM_KV_HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const NUM_LAYERS: usize = 16;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 512

// Quantization constants
const ACT_SCALE: i32 = 65536;
const ACT_SHIFT: i32 = 16;

// Mersenne prime for Freivalds verification
const P: u64 = (1u64 << 31) - 1;

// EOS tokens for Llama-Guard-3 (used by host for decode termination)
#[allow(dead_code)]
const EOS_EOT_ID: u32 = 128009;   // <|eot_id|>
#[allow(dead_code)]
const EOS_END_TEXT: u32 = 128001;  // <|end_of_text|>

// ============================================================
// Raw I/O helpers (read_vec returns bytes from one write_bytes call)
// ============================================================

fn read_i8_vec() -> Vec<i8> {
    let bytes = read_vec();
    bytes.into_iter().map(|b| b as i8).collect()
}

fn read_i16_vec() -> Vec<i16> {
    let bytes = read_vec();
    bytes.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn read_i32_vec() -> Vec<i32> {
    let bytes = read_vec();
    bytes.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i64_vec() -> Vec<i64> {
    let bytes = read_vec();
    bytes.chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn read_u32_vec() -> Vec<u32> {
    let bytes = read_vec();
    bytes.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ============================================================
// Modular arithmetic for Freivalds (identical to RISC Zero version)
// ============================================================

#[inline(always)]
fn mod_p(x: u64) -> u64 {
    let mut r = (x & P) + (x >> 31);
    r = (r & P) + (r >> 31);
    if r >= P { r -= P; }
    r
}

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
// FNV-1a hash for Fiat-Shamir (identical to RISC Zero version)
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
// Math functions (identical to RISC Zero version)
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
    // Read input tokens and pre-computed output tokens (serde)
    let input_tokens: Vec<u32> = read();
    let output_tokens: Vec<u32> = read();
    let seq_len = input_tokens.len();
    let n_out = output_tokens.len();
    let n_decode = if n_out > 0 { n_out - 1 } else { 0 };
    let batch_len = seq_len + n_decode;

    // Read pre-embedded hidden states (host pre-embeds all tokens)
    // This replaces reading the full 501 MB embed table
    let mut hidden = read_i32_vec();
    assert!(hidden.len() == batch_len * HIDDEN_SIZE,
        "Expected {} pre-embedded values, got {}", batch_len * HIDDEN_SIZE, hidden.len());

    // Read RoPE frequencies (i64, HEAD_DIM/2 = 32 values)
    let rope_freqs = read_i64_vec();

    // KV caches sized for batch_len positions
    let layer_cache_size = batch_len * KV_DIM;
    let mut all_k = vec![0i32; NUM_LAYERS * layer_cache_size];
    let mut all_v = vec![0i32; NUM_LAYERS * layer_cache_size];

    // ================================================================
    // UNIFIED BATCH: Layer-first with Freivalds verification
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
    let mut scores = vec![0i32; batch_len];
    let mut weighted_v = vec![0i64; HEAD_DIM];

    // Pre-allocate Freivalds verification buffers
    let fv_max = if INTERMEDIATE_SIZE > HIDDEN_SIZE { INTERMEDIATE_SIZE } else { HIDDEN_SIZE };
    let mut fv_xr = vec![0u64; fv_max];
    let mut fv_wxr = vec![0u64; fv_max];
    let mut fv_yr = vec![0u64; fv_max];

    for layer_idx in 0..NUM_LAYERS {
        // Read layer weights: 7 × (scale + i8 matrix) + 2 norms, NO biases
        let lw = LayerWeights {
            q_scale: read_i32_vec(),
            q_proj: read_i8_vec(),
            k_scale: read_i32_vec(),
            k_proj: read_i8_vec(),
            v_scale: read_i32_vec(),
            v_proj: read_i8_vec(),
            o_scale: read_i32_vec(),
            o_proj: read_i8_vec(),
            gate_scale: read_i32_vec(),
            gate_proj: read_i8_vec(),
            up_scale: read_i32_vec(),
            up_proj: read_i8_vec(),
            down_scale: read_i32_vec(),
            down_proj: read_i8_vec(),
            input_ln: read_i32_vec(),
            post_attn_ln: read_i32_vec(),
        };

        // Read 7 hint arrays for ALL batch_len tokens
        let q_hint = read_i64_vec();
        let k_hint = read_i64_vec();
        let v_hint = read_i64_vec();
        let o_hint = read_i64_vec();
        let gate_hint = read_i64_vec();
        let up_hint = read_i64_vec();
        let down_hint = read_i64_vec();

        // Fiat-Shamir randomness from all hints
        let mut seed = hash_i64_slice(&q_hint);
        seed = hash_combine(seed, hash_i64_slice(&k_hint));
        seed = hash_combine(seed, hash_i64_slice(&v_hint));
        seed = hash_combine(seed, hash_i64_slice(&o_hint));
        seed = hash_combine(seed, hash_i64_slice(&gate_hint));
        seed = hash_combine(seed, hash_i64_slice(&up_hint));
        seed = hash_combine(seed, hash_i64_slice(&down_hint));
        let r1 = gen_random_vector(seed, batch_len);

        // RMS norm all tokens
        for t in 0..batch_len {
            rms_norm(
                &hidden[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.input_ln,
                &mut normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // Verify Q, K, V — shared xr from normed
        compute_xr(&normed, &r1, batch_len, HIDDEN_SIZE, &mut fv_xr);
        freivalds_verify_with_xr(&lw.q_proj, HIDDEN_SIZE, HIDDEN_SIZE, &q_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        freivalds_verify_with_xr(&lw.k_proj, HIDDEN_SIZE, KV_DIM, &k_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        freivalds_verify_with_xr(&lw.v_proj, HIDDEN_SIZE, KV_DIM, &v_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);

        // Truncate (NO bias)
        for t in 0..batch_len {
            for i in 0..HIDDEN_SIZE {
                q_vals[t * HIDDEN_SIZE + i] = (q_hint[t * HIDDEN_SIZE + i] / lw.q_scale[i] as i64) as i32;
            }
            for i in 0..KV_DIM {
                k_vals[t * KV_DIM + i] = (k_hint[t * KV_DIM + i] / lw.k_scale[i] as i64) as i32;
                v_vals[t * KV_DIM + i] = (v_hint[t * KV_DIM + i] / lw.v_scale[i] as i64) as i32;
            }
        }

        // RoPE + KV cache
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

        // Causal attention (each position t attends to 0..t)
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

        // Verify O (unique input: attn_out)
        compute_xr(&attn_out, &r1, batch_len, HIDDEN_SIZE, &mut fv_xr);
        freivalds_verify_with_xr(&lw.o_proj, HIDDEN_SIZE, HIDDEN_SIZE, &o_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);

        // Residual (o_proj per-row scale, NO bias)
        for t in 0..batch_len {
            for i in 0..HIDDEN_SIZE {
                residual[t * HIDDEN_SIZE + i] =
                    hidden[t * HIDDEN_SIZE + i] + (o_hint[t * HIDDEN_SIZE + i] / lw.o_scale[i] as i64) as i32;
            }
        }

        // Post-attention norm
        for t in 0..batch_len {
            rms_norm(
                &residual[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.post_attn_ln,
                &mut normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // Verify gate + up — shared xr from normed2
        compute_xr(&normed2, &r1, batch_len, HIDDEN_SIZE, &mut fv_xr);
        freivalds_verify_with_xr(&lw.gate_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &gate_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);
        freivalds_verify_with_xr(&lw.up_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &up_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);

        // SiLU(gate) * up (per-row scales, NO bias)
        for t in 0..batch_len {
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_hint[t * INTERMEDIATE_SIZE + i] / lw.gate_scale[i] as i64) as i32;
                let u = (up_hint[t * INTERMEDIATE_SIZE + i] / lw.up_scale[i] as i64) as i32;
                down_input[t * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
            }
        }

        // Verify down (unique input: down_input)
        compute_xr(&down_input, &r1, batch_len, INTERMEDIATE_SIZE, &mut fv_xr);
        freivalds_verify_with_xr(&lw.down_proj, INTERMEDIATE_SIZE, HIDDEN_SIZE, &down_hint, &r1, batch_len, &fv_xr, &mut fv_wxr, &mut fv_yr);

        // Final residual → update hidden (down_proj per-row scale, NO bias)
        for t in 0..batch_len {
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] =
                    residual[t * HIDDEN_SIZE + i] + (down_hint[t * HIDDEN_SIZE + i] / lw.down_scale[i] as i64) as i32;
            }
        }
        // lw dropped here — ~58 MB freed per layer
    }

    // Read final norm + restricted argmax data
    let final_norm = read_i32_vec();
    let _valid_token_count: u32 = read();
    let valid_tokens = read_u32_vec();
    let lm_head_restricted = read_i16_vec();

    // Verify argmax chain: each output token must match the model's prediction
    for i in 0..n_out {
        let pos = seq_len - 1 + i;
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

    // Pack output into 32-byte public values (OpenVM limit: 8 u32s).
    // Layout: [input_len, n_out, fnv_hash_lo, fnv_hash_hi, out_tok_0..3]
    // The FNV-1a hash of the input tokens lets the verifier confirm the input.
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in &input_tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    reveal_u32(input_tokens.len() as u32, 0);
    reveal_u32(n_out as u32, 1);
    reveal_u32(h as u32, 2);           // FNV hash low 32 bits
    reveal_u32((h >> 32) as u32, 3);   // FNV hash high 32 bits
    for i in 0..usize::min(n_out, 4) {
        reveal_u32(output_tokens[i], 4 + i);
    }
}
