#![no_main]

/// SmolLM2-135M multi-token inference inside RISC Zero R0VM
///
/// Full 30-layer Llama forward pass in i8/i32 fixed-point arithmetic (W8A32).
/// Architecture: LlamaForCausalLM with GQA (9 Q heads, 3 KV heads)
/// Weights: i8 (scale=64), Activations: i32 (scale=256)
/// Supports consuming 100+ input tokens with KV cache and causal attention.
/// Includes cycle-count profiling for performance analysis.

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
    // 2*pi in ACT_SCALE units = round(2 * pi * 256) = 1608
    const TWO_PI: i64 = 1608;
    const HALF_PI: i64 = 402;  // pi/2 * 256
    const PI: i64 = 804;       // pi * 256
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

    // angle is now in [0, pi/2] in ACT_SCALE units
    // Taylor series: sin(x) = x - x^3/6 + x^5/120
    //                cos(x) = 1 - x^2/2 + x^4/24
    // where x = angle / SCALE (actual radians)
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

/// Apply RoPE with proper range-reduced trig. SmolLM2: rope_theta=100000, head_dim=64
fn apply_rope(vec: &mut [i32], pos: usize, head_dim: usize) {
    // Precomputed denominators for 100000^(2i/64) for each pair index (0..32)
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

/// Integer exp approximation for non-positive values (used in softmax).
/// Input x is in ACT_SCALE units, x <= 0.
/// Output is in ACT_SCALE units.
#[inline(always)]
fn int_exp(x: i32) -> i32 {
    if x >= 0 { return ACT_SCALE; }
    if x < -1536 { return 0; } // exp(-6) ~ 0.0025, negligible

    // Lookup table: exp(-k) * 256 for k = 0, 1, 2, 3, 4, 5, 6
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
fn transformer_layer(
    input: &[i32],
    output: &mut [i32],
    pos: usize,
    k_cache: &mut [i32], // [max_seq * KV_DIM]
    v_cache: &mut [i32], // [max_seq * KV_DIM]
    q_proj: &[i8], k_proj: &[i8], v_proj: &[i8], o_proj: &[i8],
    gate_proj: &[i8], up_proj: &[i8], down_proj: &[i8],
    input_ln: &[i32], post_attn_ln: &[i32],
) {
    let mut normed = vec![0i32; HIDDEN_SIZE];
    rms_norm(input, input_ln, &mut normed);

    // QKV projections
    let mut q = vec![0i32; HIDDEN_SIZE]; // 576 = 9 heads * 64 dim
    let mut k = vec![0i32; KV_DIM];      // 192 = 3 * 64
    let mut v = vec![0i32; KV_DIM];

    matmul_w8(q_proj, HIDDEN_SIZE, &normed, &mut q, HIDDEN_SIZE);
    matmul_w8(k_proj, HIDDEN_SIZE, &normed, &mut k, KV_DIM);
    matmul_w8(v_proj, HIDDEN_SIZE, &normed, &mut v, KV_DIM);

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
    let kv_group = NUM_HEADS / NUM_KV_HEADS; // 3
    let seq_len = pos + 1;
    let mut attn_out = vec![0i32; HIDDEN_SIZE];

    for h in 0..NUM_HEADS {
        let kv_h = h / kv_group;
        let q_off = h * HEAD_DIM;

        // Compute attention scores: dot(Q, K[t]) / sqrt(head_dim) for t=0..=pos
        // Q and K are at ACT_SCALE=256. dot product of 64 elements at scale 256*256=65536.
        // >> 8 rescales to 256, then >> 3 divides by sqrt(64)=8. Combined: >> 11.
        let mut max_score = i32::MIN;
        // Use a fixed-size buffer -- 128 is enough for our 100-token target
        let mut scores = [0i32; 256];

        for t in 0..seq_len {
            let k_off = t * KV_DIM + kv_h * HEAD_DIM;
            let mut dot: i64 = 0;
            for d in 0..HEAD_DIM {
                dot += q[q_off + d] as i64 * k_cache[k_off + d] as i64;
            }
            scores[t] = (dot >> 11) as i32;
            if scores[t] > max_score { max_score = scores[t]; }
        }

        // Softmax: exp(score - max) weighted sum of V
        let mut sum_exp: i64 = 0;
        let mut weighted_v = [0i64; HEAD_DIM];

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

    // Output projection + residual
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

/// Macro to call transformer_layer with a specific layer module's weights + KV cache
macro_rules! run_layer {
    ($layer:ident, $input:expr, $output:expr, $pos:expr, $k_cache:expr, $v_cache:expr) => {
        transformer_layer(
            $input, $output, $pos,
            $k_cache, $v_cache,
            &$layer::Q_PROJ, &$layer::K_PROJ, &$layer::V_PROJ, &$layer::O_PROJ,
            &$layer::GATE_PROJ, &$layer::UP_PROJ, &$layer::DOWN_PROJ,
            &$layer::INPUT_LAYERNORM, &$layer::POST_ATTN_LAYERNORM,
        )
    };
}

/// Profiled version of run_layer! that accumulates cycle counts
macro_rules! run_layer_profiled {
    ($layer:ident, $idx:expr, $profile:expr, $input:expr, $output:expr, $pos:expr, $k_cache:expr, $v_cache:expr) => {
        {
            let _c0 = env::cycle_count();
            run_layer!($layer, $input, $output, $pos, $k_cache, $v_cache);
            $profile[$idx] += env::cycle_count() - _c0;
        }
    };
}

fn main() {
    let input_tokens: Vec<u32> = env::read();
    let seq_len = input_tokens.len();

    // Allocate KV caches: 2 flat arrays for all 30 layers
    // Layout: layer_idx * seq_len * KV_DIM + pos * KV_DIM + kv_h * HEAD_DIM + d
    let layer_cache_size = seq_len * KV_DIM;
    let mut all_k = vec![0i32; 30 * layer_cache_size];
    let mut all_v = vec![0i32; 30 * layer_cache_size];

    let mut hidden = vec![0i32; HIDDEN_SIZE];
    let mut layer_out = vec![0i32; HIDDEN_SIZE];

    // Profiling: 0=embed, 1-30=layers, 31=norm, 32=logits
    let mut profile = vec![0u64; 33];

    // Process each input token through the full model
    for pos in 0..seq_len {
        let c_embed = env::cycle_count();
        let tok = input_tokens[pos] as usize;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for i in 0..HIDDEN_SIZE {
                hidden[i] = (embed::EMBED_TOKENS[base + i] as i32) * (ACT_SCALE / 64);
            }
        } else {
            for i in 0..HIDDEN_SIZE {
                hidden[i] = 0;
            }
        }
        profile[0] += env::cycle_count() - c_embed;

        // All 30 layers with cycle-count profiling
        run_layer_profiled!(layer0,  1,  profile, &hidden, &mut layer_out, pos, &mut all_k[0*layer_cache_size..1*layer_cache_size],   &mut all_v[0*layer_cache_size..1*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer1,  2,  profile, &hidden, &mut layer_out, pos, &mut all_k[1*layer_cache_size..2*layer_cache_size],   &mut all_v[1*layer_cache_size..2*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer2,  3,  profile, &hidden, &mut layer_out, pos, &mut all_k[2*layer_cache_size..3*layer_cache_size],   &mut all_v[2*layer_cache_size..3*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer3,  4,  profile, &hidden, &mut layer_out, pos, &mut all_k[3*layer_cache_size..4*layer_cache_size],   &mut all_v[3*layer_cache_size..4*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer4,  5,  profile, &hidden, &mut layer_out, pos, &mut all_k[4*layer_cache_size..5*layer_cache_size],   &mut all_v[4*layer_cache_size..5*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer5,  6,  profile, &hidden, &mut layer_out, pos, &mut all_k[5*layer_cache_size..6*layer_cache_size],   &mut all_v[5*layer_cache_size..6*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer6,  7,  profile, &hidden, &mut layer_out, pos, &mut all_k[6*layer_cache_size..7*layer_cache_size],   &mut all_v[6*layer_cache_size..7*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer7,  8,  profile, &hidden, &mut layer_out, pos, &mut all_k[7*layer_cache_size..8*layer_cache_size],   &mut all_v[7*layer_cache_size..8*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer8,  9,  profile, &hidden, &mut layer_out, pos, &mut all_k[8*layer_cache_size..9*layer_cache_size],   &mut all_v[8*layer_cache_size..9*layer_cache_size]);   hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer9,  10, profile, &hidden, &mut layer_out, pos, &mut all_k[9*layer_cache_size..10*layer_cache_size],  &mut all_v[9*layer_cache_size..10*layer_cache_size]);  hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer10, 11, profile, &hidden, &mut layer_out, pos, &mut all_k[10*layer_cache_size..11*layer_cache_size], &mut all_v[10*layer_cache_size..11*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer11, 12, profile, &hidden, &mut layer_out, pos, &mut all_k[11*layer_cache_size..12*layer_cache_size], &mut all_v[11*layer_cache_size..12*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer12, 13, profile, &hidden, &mut layer_out, pos, &mut all_k[12*layer_cache_size..13*layer_cache_size], &mut all_v[12*layer_cache_size..13*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer13, 14, profile, &hidden, &mut layer_out, pos, &mut all_k[13*layer_cache_size..14*layer_cache_size], &mut all_v[13*layer_cache_size..14*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer14, 15, profile, &hidden, &mut layer_out, pos, &mut all_k[14*layer_cache_size..15*layer_cache_size], &mut all_v[14*layer_cache_size..15*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer15, 16, profile, &hidden, &mut layer_out, pos, &mut all_k[15*layer_cache_size..16*layer_cache_size], &mut all_v[15*layer_cache_size..16*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer16, 17, profile, &hidden, &mut layer_out, pos, &mut all_k[16*layer_cache_size..17*layer_cache_size], &mut all_v[16*layer_cache_size..17*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer17, 18, profile, &hidden, &mut layer_out, pos, &mut all_k[17*layer_cache_size..18*layer_cache_size], &mut all_v[17*layer_cache_size..18*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer18, 19, profile, &hidden, &mut layer_out, pos, &mut all_k[18*layer_cache_size..19*layer_cache_size], &mut all_v[18*layer_cache_size..19*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer19, 20, profile, &hidden, &mut layer_out, pos, &mut all_k[19*layer_cache_size..20*layer_cache_size], &mut all_v[19*layer_cache_size..20*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer20, 21, profile, &hidden, &mut layer_out, pos, &mut all_k[20*layer_cache_size..21*layer_cache_size], &mut all_v[20*layer_cache_size..21*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer21, 22, profile, &hidden, &mut layer_out, pos, &mut all_k[21*layer_cache_size..22*layer_cache_size], &mut all_v[21*layer_cache_size..22*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer22, 23, profile, &hidden, &mut layer_out, pos, &mut all_k[22*layer_cache_size..23*layer_cache_size], &mut all_v[22*layer_cache_size..23*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer23, 24, profile, &hidden, &mut layer_out, pos, &mut all_k[23*layer_cache_size..24*layer_cache_size], &mut all_v[23*layer_cache_size..24*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer24, 25, profile, &hidden, &mut layer_out, pos, &mut all_k[24*layer_cache_size..25*layer_cache_size], &mut all_v[24*layer_cache_size..25*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer25, 26, profile, &hidden, &mut layer_out, pos, &mut all_k[25*layer_cache_size..26*layer_cache_size], &mut all_v[25*layer_cache_size..26*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer26, 27, profile, &hidden, &mut layer_out, pos, &mut all_k[26*layer_cache_size..27*layer_cache_size], &mut all_v[26*layer_cache_size..27*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer27, 28, profile, &hidden, &mut layer_out, pos, &mut all_k[27*layer_cache_size..28*layer_cache_size], &mut all_v[27*layer_cache_size..28*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer28, 29, profile, &hidden, &mut layer_out, pos, &mut all_k[28*layer_cache_size..29*layer_cache_size], &mut all_v[28*layer_cache_size..29*layer_cache_size]); hidden.copy_from_slice(&layer_out);
        run_layer_profiled!(layer29, 30, profile, &hidden, &mut layer_out, pos, &mut all_k[29*layer_cache_size..30*layer_cache_size], &mut all_v[29*layer_cache_size..30*layer_cache_size]);

        // For non-final positions, copy output for next iteration
        if pos < seq_len - 1 {
            hidden.copy_from_slice(&layer_out);
        }
    }

    // Final RMSNorm on the last token's output
    let c_norm = env::cycle_count();
    let mut final_h = vec![0i32; HIDDEN_SIZE];
    rms_norm(&layer_out, &norm::FINAL_NORM, &mut final_h);
    profile[31] += env::cycle_count() - c_norm;

    // Logits via tied embeddings (i8 embed * i32 hidden)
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
    profile[32] += env::cycle_count() - c_logits;

    env::commit(&(input_tokens, best_tok, profile));
}
