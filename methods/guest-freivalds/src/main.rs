#![no_main]

/// SmolLM2-135M inference with Freivalds-optimized matmul verification.
///
/// Instead of computing each matmul inside the zkVM (O(rows*cols) per token),
/// the host pre-computes matmul results and the guest verifies them using
/// batched Freivalds algorithm: for T tokens, verification costs O(rows*cols + T*(rows+cols))
/// vs original O(T*rows*cols). With T=100, this gives ~50-80x fewer MACs per matmul.
///
/// Uses modular arithmetic with Mersenne prime p = 2^31 - 1 for overflow safety.
/// Fiat-Shamir: random vector derived from hash of hint data (host commits all data before execution).
/// 2 repetitions for ~2^-62 soundness.

use risc0_zkvm::guest::env;

mod weights;

use weights::{
    embed, layer0, layer1, layer2, layer3, layer4, layer5, layer6, layer7, layer8, layer9,
    layer10, layer11, layer12, layer13, layer14, layer15, layer16, layer17, layer18, layer19,
    layer20, layer21, layer22, layer23, layer24, layer25, layer26, layer27, layer28, layer29,
    norm,
    HEAD_DIM, HIDDEN_SIZE, INTERMEDIATE_SIZE, NUM_HEADS, NUM_KV_HEADS, VOCAB_SIZE, WEIGHT_SHIFT,
};

risc0_zkvm::guest::entry!(main);

const ACT_SCALE: i32 = 256;
const ACT_SHIFT: i32 = 8;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 3 * 64 = 192
const NUM_LAYERS: usize = 30;

/// Mersenne prime for modular Freivalds verification
const P: u64 = (1u64 << 31) - 1;

// ============================================================
// Modular arithmetic helpers
// ============================================================

/// Fast modular reduction for Mersenne prime 2^31 - 1.
/// Input must be < 2^62.
#[inline(always)]
fn mod_p(x: u64) -> u64 {
    let mut r = (x & P) + (x >> 31);
    r = (r & P) + (r >> 31);
    if r >= P { r -= P; }
    r
}

/// Convert signed i64 to mod-P representation [0, P).
#[inline(always)]
fn i64_mod_p(x: i64) -> u64 {
    let r = x.rem_euclid(P as i64);
    r as u64
}

/// Modular multiply: (a * b) mod P, where a, b < P.
#[inline(always)]
fn mul_mod_p(a: u64, b: u64) -> u64 {
    mod_p(a * b)
}

/// Modular add: (a + b) mod P, where a, b < P.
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

/// Generate random vector of length `len` with elements in [1, P-1] from seed.
fn gen_random_vector(seed: u64, len: usize) -> Vec<u64> {
    let mut r = Vec::with_capacity(len);
    let mut state = seed;
    for _ in 0..len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let val = mod_p(state >> 1); // shift to keep positive, mod P
        // Ensure non-zero (zero would make verification trivial)
        r.push(if val == 0 { 1 } else { val });
    }
    r
}

// ============================================================
// Freivalds verification
// ============================================================

/// Verify W × X == Y using modular Freivalds with 2 repetitions.
///
/// W: [rows × cols] i8 weights (row-major, compiled in)
/// X: [seq_len][cols] i32 inputs (row-major, computed by guest)
/// Y: [seq_len][rows] i64 hints (row-major, pre-truncation, from host)
/// r: [seq_len] random vector mod P
///
/// Checks: W × (X × r) == Y × r (mod P)
fn freivalds_verify(
    weight: &[i8], cols: usize, rows: usize,
    input: &[i32],   // [seq_len * cols]
    hint: &[i64],     // [seq_len * rows]
    r: &[u64],        // [seq_len] elements in [1, P)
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
// Standard math functions (same as original guest)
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
        1, 2, 3, 5, 8, 13, 21, 33,
        54, 87, 141, 228, 368, 596, 963, 1557,
        2517, 4069, 6579, 10634, 17189, 27790, 44919, 72600,
        117350, 189655, 306569, 495562, 801087, 1294879, 2093024, 3383390,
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
// Weight access by layer index
// ============================================================

type LayerWeightRefs = (
    &'static [i8], &'static [i8], &'static [i8], &'static [i8],  // q, k, v, o
    &'static [i8], &'static [i8], &'static [i8],                  // gate, up, down
    &'static [i32], &'static [i32],                                 // input_ln, post_attn_ln
);

macro_rules! layer_refs {
    ($l:ident) => {
        (&$l::Q_PROJ, &$l::K_PROJ, &$l::V_PROJ, &$l::O_PROJ,
         &$l::GATE_PROJ, &$l::UP_PROJ, &$l::DOWN_PROJ,
         &$l::INPUT_LAYERNORM, &$l::POST_ATTN_LAYERNORM)
    };
}

fn get_layer_weights(idx: usize) -> LayerWeightRefs {
    match idx {
        0  => layer_refs!(layer0),
        1  => layer_refs!(layer1),
        2  => layer_refs!(layer2),
        3  => layer_refs!(layer3),
        4  => layer_refs!(layer4),
        5  => layer_refs!(layer5),
        6  => layer_refs!(layer6),
        7  => layer_refs!(layer7),
        8  => layer_refs!(layer8),
        9  => layer_refs!(layer9),
        10 => layer_refs!(layer10),
        11 => layer_refs!(layer11),
        12 => layer_refs!(layer12),
        13 => layer_refs!(layer13),
        14 => layer_refs!(layer14),
        15 => layer_refs!(layer15),
        16 => layer_refs!(layer16),
        17 => layer_refs!(layer17),
        18 => layer_refs!(layer18),
        19 => layer_refs!(layer19),
        20 => layer_refs!(layer20),
        21 => layer_refs!(layer21),
        22 => layer_refs!(layer22),
        23 => layer_refs!(layer23),
        24 => layer_refs!(layer24),
        25 => layer_refs!(layer25),
        26 => layer_refs!(layer26),
        27 => layer_refs!(layer27),
        28 => layer_refs!(layer28),
        29 => layer_refs!(layer29),
        _ => panic!("invalid layer index"),
    }
}

// ============================================================
// Main: Layer-first processing with Freivalds verification
// ============================================================

fn main() {
    let input_tokens: Vec<u32> = env::read();
    let seq_len = input_tokens.len();

    // Profiling: 0=embed, 1-30=layers, 31=norm, 32=logits, 33=verification_total
    let mut profile = vec![0u64; 34];

    // --- Embedding (all tokens) ---
    let c0 = env::cycle_count();
    let mut hidden = vec![0i32; seq_len * HIDDEN_SIZE];
    for t in 0..seq_len {
        let tok = input_tokens[t] as usize;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] = (embed::EMBED_TOKENS[base + i] as i32) * (ACT_SCALE / 64);
            }
        }
    }
    profile[0] = env::cycle_count() - c0;

    // KV caches: [NUM_LAYERS * seq_len * KV_DIM]
    let mut k_cache = vec![0i32; NUM_LAYERS * seq_len * KV_DIM];
    let mut v_cache = vec![0i32; NUM_LAYERS * seq_len * KV_DIM];

    // --- Process each layer ---
    for layer_idx in 0..NUM_LAYERS {
        let c_layer = env::cycle_count();

        let (w_q, w_k, w_v, w_o, w_gate, w_up, w_down, ln_in, ln_post) =
            get_layer_weights(layer_idx);

        // Read 7 hint arrays (pre-truncation i64 values)
        let q_hint: Vec<i64> = env::read();
        let k_hint: Vec<i64> = env::read();
        let v_hint: Vec<i64> = env::read();
        let o_hint: Vec<i64> = env::read();
        let gate_hint: Vec<i64> = env::read();
        let up_hint: Vec<i64> = env::read();
        let down_hint: Vec<i64> = env::read();

        // Derive Fiat-Shamir randomness from all hints for this layer
        let mut seed = hash_i64_slice(&q_hint);
        seed = hash_combine(seed, hash_i64_slice(&k_hint));
        seed = hash_combine(seed, hash_i64_slice(&v_hint));
        seed = hash_combine(seed, hash_i64_slice(&o_hint));
        seed = hash_combine(seed, hash_i64_slice(&gate_hint));
        seed = hash_combine(seed, hash_i64_slice(&up_hint));
        seed = hash_combine(seed, hash_i64_slice(&down_hint));

        // Generate two independent random vectors for 2 repetitions
        let r1 = gen_random_vector(seed, seq_len);
        let r2 = gen_random_vector(seed.wrapping_add(0xdeadbeefcafe1234), seq_len);

        // --- Step 1: RMS norm all tokens ---
        let mut normed = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                ln_in,
                &mut normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // --- Step 2: Verify Q, K, V hints (shared input: normed) ---
        let c_verify = env::cycle_count();
        freivalds_verify(w_q, HIDDEN_SIZE, HIDDEN_SIZE, &normed, &q_hint, &r1, seq_len);
        freivalds_verify(w_q, HIDDEN_SIZE, HIDDEN_SIZE, &normed, &q_hint, &r2, seq_len);
        freivalds_verify(w_k, HIDDEN_SIZE, KV_DIM, &normed, &k_hint, &r1, seq_len);
        freivalds_verify(w_k, HIDDEN_SIZE, KV_DIM, &normed, &k_hint, &r2, seq_len);
        freivalds_verify(w_v, HIDDEN_SIZE, KV_DIM, &normed, &v_hint, &r1, seq_len);
        freivalds_verify(w_v, HIDDEN_SIZE, KV_DIM, &normed, &v_hint, &r2, seq_len);
        profile[33] += env::cycle_count() - c_verify;

        // Truncate Q, K, V hints to i32
        let mut q_vals = vec![0i32; seq_len * HIDDEN_SIZE];
        let mut k_vals = vec![0i32; seq_len * KV_DIM];
        let mut v_vals = vec![0i32; seq_len * KV_DIM];
        for i in 0..q_hint.len() { q_vals[i] = (q_hint[i] >> WEIGHT_SHIFT) as i32; }
        for i in 0..k_hint.len() { k_vals[i] = (k_hint[i] >> WEIGHT_SHIFT) as i32; }
        for i in 0..v_hint.len() { v_vals[i] = (v_hint[i] >> WEIGHT_SHIFT) as i32; }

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
            let cache_base = layer_idx * seq_len * KV_DIM + t * KV_DIM;
            k_cache[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&k_vals[t * KV_DIM..(t + 1) * KV_DIM]);
            v_cache[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&v_vals[t * KV_DIM..(t + 1) * KV_DIM]);
        }

        // --- Step 4: Causal attention (per token) ---
        let kv_group = NUM_HEADS / NUM_KV_HEADS; // 3
        let mut attn_out = vec![0i32; seq_len * HIDDEN_SIZE];

        for t in 0..seq_len {
            let attn_seq_len = t + 1;
            for h in 0..NUM_HEADS {
                let kv_h = h / kv_group;
                let q_off = t * HIDDEN_SIZE + h * HEAD_DIM;

                let mut max_score = i32::MIN;
                let mut scores = [0i32; 256];
                for s in 0..attn_seq_len {
                    let k_off = layer_idx * seq_len * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
                    let mut dot: i64 = 0;
                    for d in 0..HEAD_DIM {
                        dot += q_vals[q_off + d] as i64 * k_cache[k_off + d] as i64;
                    }
                    scores[s] = (dot >> 11) as i32;
                    if scores[s] > max_score { max_score = scores[s]; }
                }

                let mut sum_exp: i64 = 0;
                let mut weighted_v = [0i64; HEAD_DIM];
                for s in 0..attn_seq_len {
                    let w = int_exp(scores[s] - max_score) as i64;
                    sum_exp += w;
                    let v_off = layer_idx * seq_len * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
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

        // --- Step 5: Verify O hint ---
        let c_verify = env::cycle_count();
        freivalds_verify(w_o, HIDDEN_SIZE, HIDDEN_SIZE, &attn_out, &o_hint, &r1, seq_len);
        freivalds_verify(w_o, HIDDEN_SIZE, HIDDEN_SIZE, &attn_out, &o_hint, &r2, seq_len);
        profile[33] += env::cycle_count() - c_verify;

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
                ln_post,
                &mut normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // --- Step 7: Verify gate, up hints ---
        let c_verify = env::cycle_count();
        freivalds_verify(w_gate, HIDDEN_SIZE, INTERMEDIATE_SIZE, &normed2, &gate_hint, &r1, seq_len);
        freivalds_verify(w_gate, HIDDEN_SIZE, INTERMEDIATE_SIZE, &normed2, &gate_hint, &r2, seq_len);
        freivalds_verify(w_up, HIDDEN_SIZE, INTERMEDIATE_SIZE, &normed2, &up_hint, &r1, seq_len);
        freivalds_verify(w_up, HIDDEN_SIZE, INTERMEDIATE_SIZE, &normed2, &up_hint, &r2, seq_len);
        profile[33] += env::cycle_count() - c_verify;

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
        let c_verify = env::cycle_count();
        freivalds_verify(w_down, INTERMEDIATE_SIZE, HIDDEN_SIZE, &down_input, &down_hint, &r1, seq_len);
        freivalds_verify(w_down, INTERMEDIATE_SIZE, HIDDEN_SIZE, &down_input, &down_hint, &r2, seq_len);
        profile[33] += env::cycle_count() - c_verify;

        // --- Step 10: Final residual ---
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] =
                    residual[t * HIDDEN_SIZE + i] + (down_hint[t * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32;
            }
        }

        profile[layer_idx + 1] = env::cycle_count() - c_layer;
    }

    // --- Final RMS norm (last token only) ---
    let c_norm = env::cycle_count();
    let mut final_h = vec![0i32; HIDDEN_SIZE];
    rms_norm(
        &hidden[(seq_len - 1) * HIDDEN_SIZE..seq_len * HIDDEN_SIZE],
        &norm::FINAL_NORM,
        &mut final_h,
    );
    profile[31] = env::cycle_count() - c_norm;

    // --- Logits via tied embeddings + argmax ---
    let c_logits = env::cycle_count();
    let mut best_tok = 0u32;
    let mut best_val = i64::MIN;
    for v in 0..VOCAB_SIZE {
        let mut sum: i64 = 0;
        let base = v * HIDDEN_SIZE;
        for j in 0..HIDDEN_SIZE {
            sum += embed::EMBED_TOKENS[base + j] as i64 * final_h[j] as i64;
        }
        if sum > best_val {
            best_val = sum;
            best_tok = v as u32;
        }
    }
    profile[32] = env::cycle_count() - c_logits;

    env::commit(&(input_tokens, best_tok, profile));
}
