#![no_main]

/// Qwen2.5-1.5B multi-token inference inside RISC Zero R0VM
///
/// Full 28-layer Llama-style forward pass in i8/i32 fixed-point arithmetic (W8A32).
/// Architecture: Qwen2ForCausalLM with GQA (12 Q heads, 2 KV heads)
/// Weights: i8 (scale=64), Activations: i32 (scale=256)
/// Weights streamed from host via env::read() (too large to compile-in).
/// Supports 500+ input tokens with KV cache and causal attention.

use risc0_zkvm::guest::env;

risc0_zkvm::guest::entry!(main);

// Model constants
const HIDDEN_SIZE: usize = 1536;
const INTERMEDIATE_SIZE: usize = 8960;
const NUM_HEADS: usize = 12;
const NUM_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const NUM_LAYERS: usize = 28;
const VOCAB_SIZE: usize = 151936;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 2 * 128 = 256

// Quantization constants
const ACT_SCALE: i32 = 256;
const ACT_SHIFT: i32 = 8;
const WEIGHT_SHIFT: i32 = 6; // log2(64)

// Layer binary layout sizes (bytes)
const Q_PROJ_SIZE: usize = HIDDEN_SIZE * HIDDEN_SIZE;       // 1536*1536 = 2,359,296
const K_PROJ_SIZE: usize = KV_DIM * HIDDEN_SIZE;            // 256*1536 = 393,216
const V_PROJ_SIZE: usize = KV_DIM * HIDDEN_SIZE;            // 256*1536 = 393,216
const O_PROJ_SIZE: usize = HIDDEN_SIZE * HIDDEN_SIZE;       // 1536*1536 = 2,359,296
const GATE_PROJ_SIZE: usize = INTERMEDIATE_SIZE * HIDDEN_SIZE; // 8960*1536 = 13,762,560
const UP_PROJ_SIZE: usize = INTERMEDIATE_SIZE * HIDDEN_SIZE;   // 8960*1536 = 13,762,560
const DOWN_PROJ_SIZE: usize = HIDDEN_SIZE * INTERMEDIATE_SIZE; // 1536*8960 = 13,762,560

/// Fixed-point multiply for two ACT_SCALE-encoded values
#[inline(always)]
fn fmul(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> ACT_SHIFT) as i32
}

/// Integer square root via Newton's method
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

/// RMS Norm: output[i] = (input[i] / rms) * gamma[i]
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

/// Matrix-vector multiply with i8 weights and i32 activations (W8A32).
fn matmul_w8(weight: &[i8], cols: usize, input: &[i32], output: &mut [i32], rows: usize) {
    for i in 0..rows {
        let mut sum: i64 = 0;
        let base = i * cols;
        for j in 0..cols {
            sum += weight[base + j] as i64 * input[j] as i64;
        }
        output[i] = (sum >> WEIGHT_SHIFT) as i32;
    }
}

/// SiLU = x * sigmoid(x), piecewise linear sigmoid
fn silu(x: i32) -> i32 {
    let threshold = 4 * ACT_SCALE;
    let sigmoid = if x < -threshold { 0i32 }
    else if x > threshold { ACT_SCALE }
    else { x / 8 + ACT_SCALE / 2 };
    fmul(x, sigmoid)
}

/// Integer cos and sin with range reduction.
/// theta_fixed is in ACT_SCALE (256) units.
/// Returns (cos, sin) both in ACT_SCALE units.
fn int_cos_sin(theta_fixed: i64) -> (i32, i32) {
    const TWO_PI: i64 = 1608;   // 2*pi*256
    const HALF_PI: i64 = 402;   // pi/2*256
    const PI: i64 = 804;        // pi*256
    const SCALE: i64 = ACT_SCALE as i64;

    // Range reduce to [0, 2*pi)
    let mut t = theta_fixed % TWO_PI;
    if t < 0 { t += TWO_PI; }

    // Determine quadrant and reduce to [0, pi/2]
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

/// Apply RoPE with proper range-reduced trig.
/// Qwen2.5: rope_theta=1,000,000, head_dim=128 (64 pairs)
fn apply_rope(vec: &mut [i32], pos: usize, head_dim: usize) {
    // Precomputed denominators for 1000000^(2i/128) for each pair index (0..64)
    // freq = 1 / (1000000^(2i/128))
    // denom = 1000000^(2i/128) = round(1000000^(i/64))
    let freq_denom: [i64; 64] = [
        1, 1, 2, 2, 2, 3, 4, 5,
        6, 7, 9, 11, 13, 17, 21, 25,
        32, 39, 49, 60, 75, 93, 115, 143,
        178, 221, 274, 340, 422, 523, 649, 806,
        1000, 1241, 1540, 1911, 2371, 2943, 3652, 4532,
        5623, 6978, 8660, 10746, 13335, 16548, 20535, 25483,
        31623, 39242, 48697, 60430, 74989, 93057, 115478, 143301,
        177828, 220673, 273842, 339821, 421697, 523299, 649382, 805842,
    ];

    for i in (0..head_dim).step_by(2) {
        let pair = i / 2;
        let denom = freq_denom[pair.min(63)];
        let theta = (pos as i64 * ACT_SCALE as i64) / denom;

        let (cos_t, sin_t) = int_cos_sin(theta);

        let x0 = vec[i];
        let x1 = vec[i + 1];
        vec[i] = fmul(x0, cos_t) - fmul(x1, sin_t);
        vec[i + 1] = fmul(x0, sin_t) + fmul(x1, cos_t);
    }
}

/// Integer exp approximation for non-positive values (used in softmax).
/// Input x is in ACT_SCALE units, x <= 0.
/// Output is in ACT_SCALE units.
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

/// Single transformer layer with KV cache for multi-token attention.
/// Qwen2.5-specific: Q/K/V projections have biases; O projection does not.
fn transformer_layer(
    input: &[i32],
    output: &mut [i32],
    pos: usize,
    k_cache: &mut [i32],
    v_cache: &mut [i32],
    q_proj: &[i8], k_proj: &[i8], v_proj: &[i8], o_proj: &[i8],
    gate_proj: &[i8], up_proj: &[i8], down_proj: &[i8],
    q_bias: &[i32], k_bias: &[i32], v_bias: &[i32],
    input_ln: &[i32], post_attn_ln: &[i32],
) {
    let mut normed = vec![0i32; HIDDEN_SIZE];
    rms_norm(input, input_ln, &mut normed);

    // QKV projections
    let mut q = vec![0i32; HIDDEN_SIZE]; // 1536 = 12 heads * 128 dim
    let mut k = vec![0i32; KV_DIM];      // 256 = 2 * 128
    let mut v = vec![0i32; KV_DIM];

    matmul_w8(q_proj, HIDDEN_SIZE, &normed, &mut q, HIDDEN_SIZE);
    matmul_w8(k_proj, HIDDEN_SIZE, &normed, &mut k, KV_DIM);
    matmul_w8(v_proj, HIDDEN_SIZE, &normed, &mut v, KV_DIM);

    // Add biases (Qwen2.5 has Q/K/V biases)
    for i in 0..HIDDEN_SIZE {
        q[i] += q_bias[i];
    }
    for i in 0..KV_DIM {
        k[i] += k_bias[i];
        v[i] += v_bias[i];
    }

    // RoPE
    for h in 0..NUM_HEADS {
        apply_rope(&mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
    }
    for h in 0..NUM_KV_HEADS {
        apply_rope(&mut k[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, HEAD_DIM);
    }

    // Store K and V into cache at current position
    let cache_offset = pos * KV_DIM;
    k_cache[cache_offset..cache_offset + KV_DIM].copy_from_slice(&k);
    v_cache[cache_offset..cache_offset + KV_DIM].copy_from_slice(&v);

    // Causal attention with softmax over positions 0..=pos
    let kv_group = NUM_HEADS / NUM_KV_HEADS; // 6
    let seq_len = pos + 1;
    let mut attn_out = vec![0i32; HIDDEN_SIZE];

    for h in 0..NUM_HEADS {
        let kv_h = h / kv_group;
        let q_off = h * HEAD_DIM;

        // Compute attention scores: dot(Q, K[t]) / sqrt(head_dim)
        // head_dim=128, sqrt(128)=~11.31
        // Q and K at ACT_SCALE=256. dot of 128 elements at scale 256*256=65536.
        // >> 8 rescales to 256, then divide by ~11.31.
        // We approximate: (dot >> 11) * 181 >> 8
        // Because: dot >> 8 / 11.31 ≈ dot >> 8 * (256/11.31) >> 8 ≈ dot >> 8 * 22.6 >> 8
        // Actually: (dot >> 11) gives dot/(256*8), we want dot/(256*11.31)
        // Better: (dot >> 8) / 2896 * 256 = dot / (2896) ... let's use the plan's formula:
        // (dot >> 11) * 181 >> 8 ≈ dot / (2^11 / 181 * 256) = dot / (2^11 * 256 / 181)
        // = dot / (524288 / 181) = dot / 2897 ≈ dot / (256 * 11.31) ✓
        let mut max_score = i32::MIN;
        let mut scores = [0i32; 512]; // supports 500+ tokens

        for t in 0..seq_len {
            let k_off = t * KV_DIM + kv_h * HEAD_DIM;
            let mut dot: i64 = 0;
            for d in 0..HEAD_DIM {
                dot += q[q_off + d] as i64 * k_cache[k_off + d] as i64;
            }
            scores[t] = (((dot >> 11) * 181) >> 8) as i32;
            if scores[t] > max_score { max_score = scores[t]; }
        }

        // Softmax: exp(score - max) weighted sum of V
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

        // Normalize
        let sum_exp = if sum_exp == 0 { 1 } else { sum_exp };
        for d in 0..HEAD_DIM {
            attn_out[h * HEAD_DIM + d] = (weighted_v[d] / sum_exp) as i32;
        }
    }

    // Output projection + residual (no bias on O projection)
    let mut attn_proj = vec![0i32; HIDDEN_SIZE];
    matmul_w8(o_proj, HIDDEN_SIZE, &attn_out, &mut attn_proj, HIDDEN_SIZE);

    let mut residual = vec![0i32; HIDDEN_SIZE];
    for i in 0..HIDDEN_SIZE {
        residual[i] = input[i] + attn_proj[i];
    }

    // Post-attn norm + MLP
    rms_norm(&residual, post_attn_ln, &mut normed);

    let mut gate = vec![0i32; INTERMEDIATE_SIZE];
    let mut up = vec![0i32; INTERMEDIATE_SIZE];
    matmul_w8(gate_proj, HIDDEN_SIZE, &normed, &mut gate, INTERMEDIATE_SIZE);
    matmul_w8(up_proj, HIDDEN_SIZE, &normed, &mut up, INTERMEDIATE_SIZE);

    let mut mlp_h = vec![0i32; INTERMEDIATE_SIZE];
    for i in 0..INTERMEDIATE_SIZE {
        mlp_h[i] = fmul(silu(gate[i]), up[i]);
    }

    let mut mlp_out = vec![0i32; HIDDEN_SIZE];
    matmul_w8(down_proj, INTERMEDIATE_SIZE, &mlp_h, &mut mlp_out, HIDDEN_SIZE);

    for i in 0..HIDDEN_SIZE {
        output[i] = residual[i] + mlp_out[i];
    }
}

/// Helper: read a Vec<i8> from host and return it
fn read_i8_vec() -> Vec<i8> {
    env::read::<Vec<i8>>()
}

/// Helper: read a Vec<i32> from host and return it
fn read_i32_vec() -> Vec<i32> {
    env::read::<Vec<i32>>()
}

fn main() {
    // Step 1: Read input tokens
    let input_tokens: Vec<u32> = env::read();
    let seq_len = input_tokens.len();

    // Step 2: Read embedding table
    let embed: Vec<i8> = read_i8_vec();
    assert!(embed.len() == VOCAB_SIZE * HIDDEN_SIZE);

    // Step 3: Read all 28 layers' weights
    // Each layer: 7 i8 weight matrices + 3 i32 bias vectors + 2 i32 norm vectors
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

    let mut layers: Vec<LayerWeights> = Vec::with_capacity(NUM_LAYERS);
    for _layer_idx in 0..NUM_LAYERS {
        layers.push(LayerWeights {
            q_proj: read_i8_vec(),
            k_proj: read_i8_vec(),
            v_proj: read_i8_vec(),
            o_proj: read_i8_vec(),
            gate_proj: read_i8_vec(),
            up_proj: read_i8_vec(),
            down_proj: read_i8_vec(),
            q_bias: read_i32_vec(),
            k_bias: read_i32_vec(),
            v_bias: read_i32_vec(),
            input_ln: read_i32_vec(),
            post_attn_ln: read_i32_vec(),
        });
    }

    // Step 4: Read final norm
    let final_norm: Vec<i32> = read_i32_vec();
    assert!(final_norm.len() == HIDDEN_SIZE);

    // Step 5: Allocate KV caches
    let layer_cache_size = seq_len * KV_DIM;
    let mut all_k = vec![0i32; NUM_LAYERS * layer_cache_size];
    let mut all_v = vec![0i32; NUM_LAYERS * layer_cache_size];

    let mut hidden = vec![0i32; HIDDEN_SIZE];
    let mut layer_out = vec![0i32; HIDDEN_SIZE];

    // Step 6: Process each input token through the full model
    for pos in 0..seq_len {
        let tok = input_tokens[pos] as usize;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for i in 0..HIDDEN_SIZE {
                hidden[i] = (embed[base + i] as i32) * (ACT_SCALE / 64);
            }
        } else {
            for i in 0..HIDDEN_SIZE {
                hidden[i] = 0;
            }
        }

        // All 28 layers
        for l in 0..NUM_LAYERS {
            let lw = &layers[l];
            let k_start = l * layer_cache_size;
            let k_end = k_start + layer_cache_size;
            let v_start = l * layer_cache_size;
            let v_end = v_start + layer_cache_size;

            // We need split borrows for k and v caches
            transformer_layer(
                &hidden, &mut layer_out, pos,
                &mut all_k[k_start..k_end],
                &mut all_v[v_start..v_end],
                &lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.o_proj,
                &lw.gate_proj, &lw.up_proj, &lw.down_proj,
                &lw.q_bias, &lw.k_bias, &lw.v_bias,
                &lw.input_ln, &lw.post_attn_ln,
            );
            hidden.copy_from_slice(&layer_out);
        }
    }

    // Step 7: Final RMSNorm on the last token's output
    let mut final_h = vec![0i32; HIDDEN_SIZE];
    rms_norm(&hidden, &final_norm, &mut final_h);

    // Step 8: Logits via tied embeddings (i8 embed * i32 hidden) + argmax
    let mut best_tok = 0u32;
    let mut best_val = i64::MIN;
    for v in 0..VOCAB_SIZE {
        let mut sum: i64 = 0;
        let base = v * HIDDEN_SIZE;
        for j in 0..HIDDEN_SIZE {
            sum += embed[base + j] as i64 * final_h[j] as i64;
        }
        if sum > best_val {
            best_val = sum;
            best_tok = v as u32;
        }
    }

    // Step 9: Commit result
    env::commit(&(input_tokens, best_tok));
}
