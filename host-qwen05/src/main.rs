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
const WEIGHT_SHIFT: i32 = 6;
const ACT_SCALE: i32 = 256;
const ACT_SHIFT: i32 = 8;

const EOS_TOKEN: u32 = 151643;

// Layer binary layout sizes (for parsing .bin files)
const Q_PROJ_BYTES: usize = HIDDEN_SIZE * HIDDEN_SIZE;
const K_PROJ_BYTES: usize = KV_DIM * HIDDEN_SIZE;
const V_PROJ_BYTES: usize = KV_DIM * HIDDEN_SIZE;
const O_PROJ_BYTES: usize = HIDDEN_SIZE * HIDDEN_SIZE;
const GATE_PROJ_BYTES: usize = INTERMEDIATE_SIZE * HIDDEN_SIZE;
const UP_PROJ_BYTES: usize = INTERMEDIATE_SIZE * HIDDEN_SIZE;
const DOWN_PROJ_BYTES: usize = HIDDEN_SIZE * INTERMEDIATE_SIZE;

// ============================================================
// Weight loading from binary .bin files
// ============================================================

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

struct LayerHints {
    q_hint: Vec<i64>,
    k_hint: Vec<i64>,
    v_hint: Vec<i64>,
    o_hint: Vec<i64>,
    gate_hint: Vec<i64>,
    up_hint: Vec<i64>,
    down_hint: Vec<i64>,
}

fn slice_i8(data: &[u8], offset: usize, len: usize) -> Vec<i8> {
    data[offset..offset + len].iter().map(|&b| b as i8).collect()
}

fn slice_i32(data: &[u8], offset: usize, count: usize) -> Vec<i32> {
    let byte_len = count * 4;
    data[offset..offset + byte_len]
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn load_i8_from_file(path: &Path) -> Vec<i8> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    bytes.into_iter().map(|b| b as i8).collect()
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
    let q_proj = slice_i8(&data, offset, Q_PROJ_BYTES); offset += Q_PROJ_BYTES;
    let k_proj = slice_i8(&data, offset, K_PROJ_BYTES); offset += K_PROJ_BYTES;
    let v_proj = slice_i8(&data, offset, V_PROJ_BYTES); offset += V_PROJ_BYTES;
    let o_proj = slice_i8(&data, offset, O_PROJ_BYTES); offset += O_PROJ_BYTES;
    let gate_proj = slice_i8(&data, offset, GATE_PROJ_BYTES); offset += GATE_PROJ_BYTES;
    let up_proj = slice_i8(&data, offset, UP_PROJ_BYTES); offset += UP_PROJ_BYTES;
    let down_proj = slice_i8(&data, offset, DOWN_PROJ_BYTES); offset += DOWN_PROJ_BYTES;
    let q_bias = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let k_bias = slice_i32(&data, offset, KV_DIM); offset += KV_DIM * 4;
    let v_bias = slice_i32(&data, offset, KV_DIM); offset += KV_DIM * 4;
    let input_ln = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let post_attn_ln = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;

    assert!(offset == data.len(),
        "Layer {}: parsed {} bytes but file has {} bytes", layer, offset, data.len());

    LayerWeights {
        q_proj, k_proj, v_proj, o_proj,
        gate_proj, up_proj, down_proj,
        q_bias, k_bias, v_bias,
        input_ln, post_attn_ln,
    }
}

// ============================================================
// Native forward pass math (identical to guest integer arithmetic)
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

/// Matrix-vector multiply returning pre-truncation i64 (for hints).
fn matmul_i64(weight: &[i8], cols: usize, input: &[i32], output: &mut [i64], rows: usize) {
    for i in 0..rows {
        let mut sum: i64 = 0;
        let base = i * cols;
        for j in 0..cols {
            sum += weight[base + j] as i64 * input[j] as i64;
        }
        output[i] = sum;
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
// Prefill hint generation (native forward pass → i64 hints)
// ============================================================

fn generate_prefill_hints(
    embed: &[i8],
    layers: &[LayerWeights],
    input_tokens: &[u32],
    max_positions: usize,
) -> (Vec<LayerHints>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let seq_len = input_tokens.len();

    // Embed all tokens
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

    // KV caches sized for total positions (prefill + decode)
    let mut k_cache = vec![0i32; NUM_LAYERS * max_positions * KV_DIM];
    let mut v_cache = vec![0i32; NUM_LAYERS * max_positions * KV_DIM];

    let mut all_hints: Vec<LayerHints> = Vec::with_capacity(NUM_LAYERS);

    for layer_idx in 0..NUM_LAYERS {
        let lw = &layers[layer_idx];

        // RMS norm all tokens
        let mut normed = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.input_ln,
                &mut normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

        // Q, K, V matmuls → store pre-truncation i64 hints
        let mut q_hint = vec![0i64; seq_len * HIDDEN_SIZE];
        let mut k_hint = vec![0i64; seq_len * KV_DIM];
        let mut v_hint = vec![0i64; seq_len * KV_DIM];

        for t in 0..seq_len {
            matmul_i64(
                &lw.q_proj, HIDDEN_SIZE,
                &normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut q_hint[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                HIDDEN_SIZE,
            );
            matmul_i64(
                &lw.k_proj, HIDDEN_SIZE,
                &normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut k_hint[t * KV_DIM..(t + 1) * KV_DIM],
                KV_DIM,
            );
            matmul_i64(
                &lw.v_proj, HIDDEN_SIZE,
                &normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut v_hint[t * KV_DIM..(t + 1) * KV_DIM],
                KV_DIM,
            );
        }

        // Truncate and add biases for continued forward pass
        let mut q_trunc = vec![0i32; seq_len * HIDDEN_SIZE];
        let mut k_trunc = vec![0i32; seq_len * KV_DIM];
        let mut v_trunc = vec![0i32; seq_len * KV_DIM];
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                q_trunc[t * HIDDEN_SIZE + i] = (q_hint[t * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32 + lw.q_bias[i];
            }
            for i in 0..KV_DIM {
                k_trunc[t * KV_DIM + i] = (k_hint[t * KV_DIM + i] >> WEIGHT_SHIFT) as i32 + lw.k_bias[i];
                v_trunc[t * KV_DIM + i] = (v_hint[t * KV_DIM + i] >> WEIGHT_SHIFT) as i32 + lw.v_bias[i];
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

        // Causal attention (per token)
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
                    let k_off = layer_idx * max_positions * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
                    let mut dot: i64 = 0;
                    for d in 0..HEAD_DIM {
                        dot += q_trunc[q_off + d] as i64 * k_cache[k_off + d] as i64;
                    }
                    scores[s] = (dot >> 11) as i32;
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

        // O projection hint
        let mut o_hint = vec![0i64; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            matmul_i64(
                &lw.o_proj, HIDDEN_SIZE,
                &attn_out[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut o_hint[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                HIDDEN_SIZE,
            );
        }

        // Residual
        let mut residual = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                residual[t * HIDDEN_SIZE + i] =
                    hidden[t * HIDDEN_SIZE + i] + (o_hint[t * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32;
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
            matmul_i64(
                &lw.gate_proj, HIDDEN_SIZE,
                &normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut gate_hint[t * INTERMEDIATE_SIZE..(t + 1) * INTERMEDIATE_SIZE],
                INTERMEDIATE_SIZE,
            );
            matmul_i64(
                &lw.up_proj, HIDDEN_SIZE,
                &normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &mut up_hint[t * INTERMEDIATE_SIZE..(t + 1) * INTERMEDIATE_SIZE],
                INTERMEDIATE_SIZE,
            );
        }

        // SiLU(gate) * up
        let mut down_input = vec![0i32; seq_len * INTERMEDIATE_SIZE];
        for t in 0..seq_len {
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_hint[t * INTERMEDIATE_SIZE + i] >> WEIGHT_SHIFT) as i32;
                let u = (up_hint[t * INTERMEDIATE_SIZE + i] >> WEIGHT_SHIFT) as i32;
                down_input[t * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
            }
        }

        // Down hint
        let mut down_hint = vec![0i64; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            matmul_i64(
                &lw.down_proj, INTERMEDIATE_SIZE,
                &down_input[t * INTERMEDIATE_SIZE..(t + 1) * INTERMEDIATE_SIZE],
                &mut down_hint[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                HIDDEN_SIZE,
            );
        }

        // Update hidden states
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                hidden[t * HIDDEN_SIZE + i] =
                    residual[t * HIDDEN_SIZE + i] + (down_hint[t * HIDDEN_SIZE + i] >> WEIGHT_SHIFT) as i32;
            }
        }

        all_hints.push(LayerHints {
            q_hint, k_hint, v_hint, o_hint,
            gate_hint, up_hint, down_hint,
        });

        if layer_idx % 4 == 0 || layer_idx == NUM_LAYERS - 1 {
            eprintln!("  Prefill hint: layer {}/{} complete", layer_idx + 1, NUM_LAYERS);
        }
    }

    // Return hints + final hidden state (last token) + KV caches
    let final_hidden = hidden[(seq_len - 1) * HIDDEN_SIZE..seq_len * HIDDEN_SIZE].to_vec();
    (all_hints, final_hidden, k_cache, v_cache)
}

// ============================================================
// Restricted argmax (must match guest exactly)
// ============================================================

fn argmax_like_guest(
    embed: &[i8], final_h: &[i32], valid_tokens: &[u32], generated: &[u32],
) -> u32 {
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

// ============================================================
// Decode hint generation (autoregressive with i64 hint collection)
// ============================================================

fn generate_decode_hints(
    embed: &[i8],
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
                hidden[i] = (embed[base + i] as i32) * (ACT_SCALE / 64);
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
                q[i] = (q_h[i] >> WEIGHT_SHIFT) as i32 + lw.q_bias[i];
            }
            for i in 0..KV_DIM {
                k[i] = (k_h[i] >> WEIGHT_SHIFT) as i32 + lw.k_bias[i];
                v[i] = (v_h[i] >> WEIGHT_SHIFT) as i32 + lw.v_bias[i];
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
                    scores[s] = (dot >> 11) as i32;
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
                residual[i] = hidden[i] + (o_h[i] >> WEIGHT_SHIFT) as i32;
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
                let g = (gate_h[i] >> WEIGHT_SHIFT) as i32;
                let u = (up_h[i] >> WEIGHT_SHIFT) as i32;
                down_input[i] = fmul(silu(g), u);
            }

            // Down → i64 hint
            let mut down_h = vec![0i64; HIDDEN_SIZE];
            matmul_i64(&lw.down_proj, INTERMEDIATE_SIZE, &down_input, &mut down_h, HIDDEN_SIZE);

            // Update hidden
            for i in 0..HIDDEN_SIZE {
                hidden[i] = residual[i] + (down_h[i] >> WEIGHT_SHIFT) as i32;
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

    let decode_count = output_tokens.len() - 1;
    eprintln!("Decode hints: {} output tokens, {} decode steps", output_tokens.len(), decode_count);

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

    println!("=== Verifiable LLM Inference (Freivalds-Optimized) ===");
    println!("Model: Qwen2.5-0.5B-Instruct (24 layers, 494M params)");
    println!("Quantization: W8A32 (i8 weights, i32 activations)");
    println!("Optimization: Freivalds verification (mod 2^31-1, 1 rep, ~2^-31 soundness)");
    println!("Input: {} tokens, Max output: {} tokens", num_input, max_output_tokens);

    // --- Load weights ---
    println!("\nLoading weights from {}...", weights_dir.display());
    let load_start = Instant::now();

    let embed_path = weights_dir.join("embed.bin");
    let embed_data = load_i8_from_file(&embed_path);
    assert!(embed_data.len() == VOCAB_SIZE * HIDDEN_SIZE);
    println!("  embed.bin: {} MB", embed_data.len() / 1024 / 1024);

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
    let eng_data = fs::read(&eng_path).expect("Failed to read english_tokens.bin");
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
        generate_prefill_hints(&embed_data, &layers, &input_tokens, total_positions);
    let hint_time = hint_start.elapsed();

    let total_hint_elements: usize = all_hints.iter().map(|h| {
        h.q_hint.len() + h.k_hint.len() + h.v_hint.len() +
        h.o_hint.len() + h.gate_hint.len() + h.up_hint.len() + h.down_hint.len()
    }).sum();
    println!("Prefill hints: {:?} ({:.1} MB hint data)",
             hint_time, (total_hint_elements * 8) as f64 / 1024.0 / 1024.0);

    // --- Generate decode hints ---
    println!("\n--- Generating Decode Hints (Native Forward Pass) ---");
    let decode_hint_start = Instant::now();
    let (decode_output_tokens, decode_hints) = generate_decode_hints(
        &embed_data, &layers, &final_norm, &valid_tokens,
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
        // 3. Embedding table (raw i8)
        env_builder.write_slice(&embed_data);
        // 4. Per-layer: weights + prefill hints
        for l in 0..NUM_LAYERS {
            let lw = &layers[l];
            let lh = &all_hints[l];
            // Weights
            env_builder.write_slice(&lw.q_proj);
            env_builder.write_slice(&lw.k_proj);
            env_builder.write_slice(&lw.v_proj);
            env_builder.write_slice(&lw.o_proj);
            env_builder.write_slice(&lw.gate_proj);
            env_builder.write_slice(&lw.up_proj);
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
    println!("Qwen2.5-0.5B: {} input → {} output tokens. Freivalds-verified (1 rep, ~2^-31 soundness).",
             num_input, out_toks.len());
}
