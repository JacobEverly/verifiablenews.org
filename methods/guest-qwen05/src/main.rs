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
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 2 * 64 = 128

// Quantization constants
const ACT_SCALE: i32 = 256;
const ACT_SHIFT: i32 = 8;
const WEIGHT_SHIFT: i32 = 6; // log2(64)

/// Mersenne prime for modular Freivalds verification
const P: u64 = (1u64 << 31) - 1;

// EOS token for Qwen2.5
const EOS_TOKEN: u32 = 151643;

// ============================================================
// Raw I/O helpers (word-aligned, no serde overhead)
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
// Modular arithmetic helpers
// ============================================================

#[inline(always)]
fn mod_p(x: u64) -> u64 {
    let mut r = (x & P) + (x >> 31);
    r = (r & P) + (r >> 31);
    if r >= P { r -= P; }
    r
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
// FNV-1a hash for Fiat-Shamir randomness derivation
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

/// Verify W × X == Y using modular Freivalds.
///
/// W: [rows × cols] i8 weights (row-major)
/// X: [seq_len][cols] i32 inputs (row-major)
/// Y: [seq_len][rows] i64 hints (row-major, pre-truncation)
/// r: [seq_len] random vector mod P
///
/// Checks: W × (X × r) == Y × r (mod P)
fn freivalds_verify(
    weight: &[i8], cols: usize, rows: usize,
    input: &[i32],
    hint: &[i64],
    r: &[u64],
    seq_len: usize,
) {
    // Step 1: Xr[j] = sum_t X[t][j] * r[t]  (mod P)
    let mut xr = vec![0u64; cols];
    for t in 0..seq_len {
        let rt = r[t];
        let x_base = t * cols;
        for j in 0..cols {
            let x_mod = i64_mod_p(input[x_base + j] as i64);
            xr[j] = add_mod_p(xr[j], mul_mod_p(x_mod, rt));
        }
    }

    // Step 2: W_Xr[i] = sum_j W[i][j] * Xr[j]  (mod P)
    let mut w_xr = vec![0u64; rows];
    for i in 0..rows {
        let mut sum = 0u64;
        let w_base = i * cols;
        for j in 0..cols {
            let w_mod = i64_mod_p(weight[w_base + j] as i64);
            sum = add_mod_p(sum, mul_mod_p(w_mod, xr[j]));
        }
        w_xr[i] = sum;
    }

    // Step 3: Yr[i] = sum_t Y[t][i] * r[t]  (mod P)
    let mut yr = vec![0u64; rows];
    for t in 0..seq_len {
        let rt = r[t];
        let y_base = t * rows;
        for i in 0..rows {
            let y_mod = i64_mod_p(hint[y_base + i]);
            yr[i] = add_mod_p(yr[i], mul_mod_p(y_mod, rt));
        }
    }

    // Step 4: Check W_Xr == Yr
    for i in 0..rows {
        assert!(
            w_xr[i] == yr[i],
            "Freivalds verification failed at row {}: {} != {}",
            i, w_xr[i], yr[i]
        );
    }
}

// ============================================================
// Standard math functions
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
    let threshold = 4 * ACT_SCALE;
    let sigmoid = if x < -threshold { 0i32 }
    else if x > threshold { ACT_SCALE }
    else { x / 8 + ACT_SCALE / 2 };
    fmul(x, sigmoid)
}

fn int_cos_sin(theta_fixed: i64) -> (i32, i32) {
    const TWO_PI: i64 = 1608;
    const HALF_PI: i64 = 402;
    const PI: i64 = 804;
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
    let freq_denom: [i64; 32] = [
        1, 2, 2, 4, 6, 9, 13, 21,
        32, 49, 75, 115, 178, 274, 422, 649,
        1000, 1540, 2371, 3652, 5623, 8660, 13335, 20535,
        31623, 48697, 74989, 115478, 177828, 273842, 421697, 649382,
    ];

    for i in (0..head_dim).step_by(2) {
        let pair = i / 2;
        let denom = freq_denom[pair.min(31)];
        let theta = (pos as i64 * ACT_SCALE as i64) / denom;
        let (cos_t, sin_t) = int_cos_sin(theta);
        let x0 = vec[i];
        let x1 = vec[i + 1];
        vec[i] = fmul(x0, cos_t) - fmul(x1, sin_t);
        vec[i + 1] = fmul(x0, sin_t) + fmul(x1, cos_t);
    }
}

#[inline(always)]
fn int_exp(x: i32) -> i32 {
    if x >= 0 { return ACT_SCALE; }
    if x < -1536 { return 0; }
    const EXP_TABLE: [i32; 7] = [256, 94, 35, 13, 5, 2, 1];
    let neg_x = (-x) as usize;
    let idx = neg_x / 256;
    let frac = (neg_x % 256) as i32;
    if idx >= 6 { return 0; }
    let y0 = EXP_TABLE[idx];
    let y1 = EXP_TABLE[idx + 1];
    y0 + ((y1 - y0) * frac) / 256
}

// ============================================================
// Helpers
// ============================================================

fn argmax_logits(embed: &[i8], final_h: &[i32], valid_tokens: &[u32], generated: &[u32]) -> u32 {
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
        // Repetition penalty: halve positive scores, double negative scores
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
                    sum *= 2;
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

// ============================================================
// Main: Layer-first processing with Freivalds verification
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

    // --- Read embedding ---
    let c_load = env::cycle_count();
    let embed = read_i8_raw(VOCAB_SIZE * HIDDEN_SIZE);

    // --- Embedding (all input tokens) ---
    let c_embed = env::cycle_count();
    let mut hidden = vec![0i32; seq_len * HIDDEN_SIZE];
    for t in 0..seq_len {
        let tok = input_tokens[t] as usize;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] = (embed[base + i] as i32) * (ACT_SCALE / 64);
            }
        }
    }
    profile[25] = env::cycle_count() - c_embed;

    // KV caches sized for total_positions (prefill + decode)
    let layer_cache_size = total_positions * KV_DIM;
    let mut all_k = vec![0i32; NUM_LAYERS * layer_cache_size];
    let mut all_v = vec![0i32; NUM_LAYERS * layer_cache_size];

    // Layer weights stored for reuse in decode phase
    struct LayerWeights {
        q_proj: Vec<i8>,
        k_proj: Vec<i8>,
        v_proj: Vec<i8>,
        o_proj: Vec<i8>,
        gate_proj: Vec<i8>,
        up_proj: Vec<i8>,
        down_proj: Vec<i8>,
        q_bias: Vec<i32>,
        k_bias: Vec<i32>,
        v_bias: Vec<i32>,
        input_ln: Vec<i32>,
        post_attn_ln: Vec<i32>,
    }

    // ================================================================
    // PREFILL: Layer-first with Freivalds verification (1 rep)
    // ================================================================
    let c_prefill = env::cycle_count();

    let mut layers: Vec<LayerWeights> = Vec::with_capacity(NUM_LAYERS);

    for layer_idx in 0..NUM_LAYERS {
        let c_layer = env::cycle_count();

        // Read layer weights (keep for decode phase)
        let lw = LayerWeights {
            q_proj: read_i8_raw(HIDDEN_SIZE * HIDDEN_SIZE),
            k_proj: read_i8_raw(KV_DIM * HIDDEN_SIZE),
            v_proj: read_i8_raw(KV_DIM * HIDDEN_SIZE),
            o_proj: read_i8_raw(HIDDEN_SIZE * HIDDEN_SIZE),
            gate_proj: read_i8_raw(INTERMEDIATE_SIZE * HIDDEN_SIZE),
            up_proj: read_i8_raw(INTERMEDIATE_SIZE * HIDDEN_SIZE),
            down_proj: read_i8_raw(HIDDEN_SIZE * INTERMEDIATE_SIZE),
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

        // Derive Fiat-Shamir randomness from all hints for this layer
        let mut seed = hash_i64_slice(&q_hint);
        seed = hash_combine(seed, hash_i64_slice(&k_hint));
        seed = hash_combine(seed, hash_i64_slice(&v_hint));
        seed = hash_combine(seed, hash_i64_slice(&o_hint));
        seed = hash_combine(seed, hash_i64_slice(&gate_hint));
        seed = hash_combine(seed, hash_i64_slice(&up_hint));
        seed = hash_combine(seed, hash_i64_slice(&down_hint));

        let r1 = gen_random_vector(seed, seq_len);

        // --- Step 1: RMS norm all tokens ---
        let mut normed = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.input_ln,
                &mut normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // --- Step 2: Verify Q, K, V hints (1 rep, ~2^-31 soundness) ---
        freivalds_verify(&lw.q_proj, HIDDEN_SIZE, HIDDEN_SIZE, &normed, &q_hint, &r1, seq_len);
        freivalds_verify(&lw.k_proj, HIDDEN_SIZE, KV_DIM, &normed, &k_hint, &r1, seq_len);
        freivalds_verify(&lw.v_proj, HIDDEN_SIZE, KV_DIM, &normed, &v_hint, &r1, seq_len);

        // Truncate Q, K, V hints to i32 and add biases
        let mut q_vals = vec![0i32; seq_len * HIDDEN_SIZE];
        let mut k_vals = vec![0i32; seq_len * KV_DIM];
        let mut v_vals = vec![0i32; seq_len * KV_DIM];
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                q_vals[t * HIDDEN_SIZE + i] = (q_hint[t * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32 + lw.q_bias[i];
            }
            for i in 0..KV_DIM {
                k_vals[t * KV_DIM + i] = (k_hint[t * KV_DIM + i] >> WEIGHT_SHIFT) as i32 + lw.k_bias[i];
                v_vals[t * KV_DIM + i] = (v_hint[t * KV_DIM + i] >> WEIGHT_SHIFT) as i32 + lw.v_bias[i];
            }
        }

        // --- Step 3: RoPE + KV cache ---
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

        // --- Step 4: Causal attention (per token) ---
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
                    scores[s] = (dot >> 11) as i32;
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

        // --- Step 5: Verify O hint ---
        freivalds_verify(&lw.o_proj, HIDDEN_SIZE, HIDDEN_SIZE, &attn_out, &o_hint, &r1, seq_len);

        // Residual connection
        let mut residual = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                residual[t * HIDDEN_SIZE + i] =
                    hidden[t * HIDDEN_SIZE + i] + (o_hint[t * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32;
            }
        }

        // --- Step 6: Post-attention norm ---
        let mut normed2 = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &residual[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.post_attn_ln,
                &mut normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // --- Step 7: Verify gate, up hints ---
        freivalds_verify(&lw.gate_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &normed2, &gate_hint, &r1, seq_len);
        freivalds_verify(&lw.up_proj, HIDDEN_SIZE, INTERMEDIATE_SIZE, &normed2, &up_hint, &r1, seq_len);

        // --- Step 8: SiLU(gate) * up ---
        let mut down_input = vec![0i32; seq_len * INTERMEDIATE_SIZE];
        for t in 0..seq_len {
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_hint[t * INTERMEDIATE_SIZE + i] >> WEIGHT_SHIFT) as i32;
                let u = (up_hint[t * INTERMEDIATE_SIZE + i] >> WEIGHT_SHIFT) as i32;
                down_input[t * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
            }
        }

        // --- Step 9: Verify down hint ---
        freivalds_verify(&lw.down_proj, INTERMEDIATE_SIZE, HIDDEN_SIZE, &down_input, &down_hint, &r1, seq_len);

        // --- Step 10: Final residual ---
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] =
                    residual[t * HIDDEN_SIZE + i] + (down_hint[t * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32;
            }
        }

        profile[layer_idx + 1] = env::cycle_count() - c_layer;
        layers.push(lw);
    }

    // --- Read final norm + English token list ---
    let final_norm = read_i32_raw(HIDDEN_SIZE);
    let valid_token_count: u32 = env::read();
    let valid_tokens = read_u32_raw(valid_token_count as usize);
    profile[0] = env::cycle_count() - c_load;

    // --- First output token from prefill hidden state (last token) ---
    let c_norm = env::cycle_count();
    let mut final_h = vec![0i32; HIDDEN_SIZE];
    rms_norm(&hidden[(seq_len - 1) * HIDDEN_SIZE..seq_len * HIDDEN_SIZE], &final_norm, &mut final_h);
    profile[26] += env::cycle_count() - c_norm;

    let c_logits = env::cycle_count();
    let first_tok = argmax_logits(&embed, &final_h, &valid_tokens, &[]);
    profile[27] += env::cycle_count() - c_logits;

    profile[28] = env::cycle_count() - c_prefill;

    // ================================================================
    // DECODE: Layer-first with Freivalds verification (1 rep)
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
                    decode_hidden[s * HIDDEN_SIZE + i] = (embed[base + i] as i32) * (ACT_SCALE / 64);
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
                    q[i] = (dq_hint[s * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32 + lw.q_bias[i];
                }
                for i in 0..KV_DIM {
                    k_val[i] = (dk_hint[s * KV_DIM + i] >> WEIGHT_SHIFT) as i32 + lw.k_bias[i];
                    v_val[i] = (dv_hint[s * KV_DIM + i] >> WEIGHT_SHIFT) as i32 + lw.v_bias[i];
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
                        scores[t] = (dot >> 11) as i32;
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
                        + (do_hint[s * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32;
                }

                // Post-attention norm (save for Freivalds)
                rms_norm(
                    &residual,
                    &lw.post_attn_ln,
                    &mut saved_normed2[s * HIDDEN_SIZE..(s + 1) * HIDDEN_SIZE],
                );

                // SiLU(gate) * up → down_input (save for Freivalds)
                for i in 0..INTERMEDIATE_SIZE {
                    let g = (dgate_hint[s * INTERMEDIATE_SIZE + i] >> WEIGHT_SHIFT) as i32;
                    let u = (dup_hint[s * INTERMEDIATE_SIZE + i] >> WEIGHT_SHIFT) as i32;
                    saved_down_input[s * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
                }

                // Update hidden (trust down hint)
                for i in 0..HIDDEN_SIZE {
                    decode_hidden[s * HIDDEN_SIZE + i] =
                        residual[i] + (ddown_hint[s * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32;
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
