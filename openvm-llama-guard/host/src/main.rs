use openvm_sdk::{Sdk, StdIn};
use openvm_build::GuestOptions;
use std::fs;
use std::path::Path;
use std::time::Instant;

// Model constants (must match guest)
const HIDDEN_SIZE: usize = 2048;
const INTERMEDIATE_SIZE: usize = 8192;
const NUM_HEADS: usize = 32;
const NUM_KV_HEADS: usize = 8;
const HEAD_DIM: usize = 64;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 512
const NUM_LAYERS: usize = 16;
const VOCAB_SIZE: usize = 128256;
const ACT_SCALE: i32 = 65536;
const ACT_SHIFT: i32 = 16;

// EOS tokens
const EOS_EOT_ID: u32 = 128009;   // <|eot_id|>
const EOS_END_TEXT: u32 = 128001;  // <|end_of_text|>

// ============================================================
// Byte conversion helper
// ============================================================

fn as_bytes<T>(slice: &[T]) -> Vec<u8> {
    unsafe {
        std::slice::from_raw_parts(
            slice.as_ptr() as *const u8,
            slice.len() * std::mem::size_of::<T>(),
        )
    }.to_vec()
}

// ============================================================
// Weight loading (identical to RISC Zero version)
// ============================================================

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

struct LayerHints {
    q_hint: Vec<i64>,
    k_hint: Vec<i64>,
    v_hint: Vec<i64>,
    o_hint: Vec<i64>,
    gate_hint: Vec<i64>,
    up_hint: Vec<i64>,
    down_hint: Vec<i64>,
}

fn slice_i32(data: &[u8], offset: usize, count: usize) -> Vec<i32> {
    let byte_len = count * 4;
    data[offset..offset + byte_len]
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn slice_i8(data: &[u8], offset: usize, count: usize) -> Vec<i8> {
    data[offset..offset + count].iter().map(|&b| b as i8).collect()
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

fn load_i64_from_file(path: &Path) -> Vec<i64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    assert!(bytes.len() % 8 == 0);
    bytes.chunks_exact(8)
        .map(|chunk| i64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
            chunk[4], chunk[5], chunk[6], chunk[7],
        ]))
        .collect()
}

fn load_layer_weights(weights_dir: &Path, layer: usize) -> LayerWeights {
    let layer_path = weights_dir.join(format!("layer{}.bin", layer));
    let data = fs::read(&layer_path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", layer_path.display(), e));

    let mut offset = 0;
    let q_scale = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let q_proj = slice_i8(&data, offset, HIDDEN_SIZE * HIDDEN_SIZE); offset += HIDDEN_SIZE * HIDDEN_SIZE;
    let k_scale = slice_i32(&data, offset, KV_DIM); offset += KV_DIM * 4;
    let k_proj = slice_i8(&data, offset, KV_DIM * HIDDEN_SIZE); offset += KV_DIM * HIDDEN_SIZE;
    let v_scale = slice_i32(&data, offset, KV_DIM); offset += KV_DIM * 4;
    let v_proj = slice_i8(&data, offset, KV_DIM * HIDDEN_SIZE); offset += KV_DIM * HIDDEN_SIZE;
    let o_scale = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let o_proj = slice_i8(&data, offset, HIDDEN_SIZE * HIDDEN_SIZE); offset += HIDDEN_SIZE * HIDDEN_SIZE;
    let gate_scale = slice_i32(&data, offset, INTERMEDIATE_SIZE); offset += INTERMEDIATE_SIZE * 4;
    let gate_proj = slice_i8(&data, offset, INTERMEDIATE_SIZE * HIDDEN_SIZE); offset += INTERMEDIATE_SIZE * HIDDEN_SIZE;
    let up_scale = slice_i32(&data, offset, INTERMEDIATE_SIZE); offset += INTERMEDIATE_SIZE * 4;
    let up_proj = slice_i8(&data, offset, INTERMEDIATE_SIZE * HIDDEN_SIZE); offset += INTERMEDIATE_SIZE * HIDDEN_SIZE;
    let down_scale = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let down_proj = slice_i8(&data, offset, HIDDEN_SIZE * INTERMEDIATE_SIZE); offset += HIDDEN_SIZE * INTERMEDIATE_SIZE;
    let input_ln = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;
    let post_attn_ln = slice_i32(&data, offset, HIDDEN_SIZE); offset += HIDDEN_SIZE * 4;

    assert!(offset == data.len(),
        "Layer {}: parsed {} bytes but file has {} bytes", layer, offset, data.len());

    LayerWeights {
        q_scale, q_proj, k_scale, k_proj, v_scale, v_proj,
        o_scale, o_proj, gate_scale, gate_proj, up_scale, up_proj,
        down_scale, down_proj,
        input_ln, post_attn_ln,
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

#[allow(dead_code)]
fn matmul_w8(weight: &[i8], cols: usize, input: &[i32], output: &mut [i32], rows: usize, scales: &[i32]) {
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
// Native prefill forward pass: generates i64 hints (layer-first)
// ============================================================

fn generate_prefill_hints(
    embed: &[i16],
    layers: &[LayerWeights],
    rope_freqs: &[i64],
    input_tokens: &[u32],
    max_positions: usize,
) -> (Vec<LayerHints>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let seq_len = input_tokens.len();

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

    let mut k_cache = vec![0i32; NUM_LAYERS * max_positions * KV_DIM];
    let mut v_cache = vec![0i32; NUM_LAYERS * max_positions * KV_DIM];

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

        let mut normed = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.input_ln,
                &mut normed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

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

        let mut q_trunc = vec![0i32; seq_len * HIDDEN_SIZE];
        let mut k_trunc = vec![0i32; seq_len * KV_DIM];
        let mut v_trunc = vec![0i32; seq_len * KV_DIM];
        for t in 0..seq_len {
            for i in 0..HIDDEN_SIZE {
                q_trunc[t * HIDDEN_SIZE + i] = (q_hint[t * HIDDEN_SIZE + i] / lw.q_scale[i] as i64) as i32;
            }
            for i in 0..KV_DIM {
                k_trunc[t * KV_DIM + i] = (k_hint[t * KV_DIM + i] / lw.k_scale[i] as i64) as i32;
                v_trunc[t * KV_DIM + i] = (v_hint[t * KV_DIM + i] / lw.v_scale[i] as i64) as i32;
            }
        }

        for t in 0..seq_len {
            for h in 0..NUM_HEADS {
                apply_rope(
                    &mut q_trunc[t * HIDDEN_SIZE + h * HEAD_DIM..t * HIDDEN_SIZE + (h + 1) * HEAD_DIM],
                    t, rope_freqs,
                );
            }
            for h in 0..NUM_KV_HEADS {
                apply_rope(
                    &mut k_trunc[t * KV_DIM + h * HEAD_DIM..t * KV_DIM + (h + 1) * HEAD_DIM],
                    t, rope_freqs,
                );
            }
            let cache_base = layer_idx * max_positions * KV_DIM + t * KV_DIM;
            k_cache[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&k_trunc[t * KV_DIM..(t + 1) * KV_DIM]);
            v_cache[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&v_trunc[t * KV_DIM..(t + 1) * KV_DIM]);
        }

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

        let mut normed2 = vec![0i32; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            rms_norm(
                &residual[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
                &lw.post_attn_ln,
                &mut normed2[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE],
            );
        }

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

        let mut down_input = vec![0i32; seq_len * INTERMEDIATE_SIZE];
        for t in 0..seq_len {
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_hint[t * INTERMEDIATE_SIZE + i] / lw.gate_scale[i] as i64) as i32;
                let u = (up_hint[t * INTERMEDIATE_SIZE + i] / lw.up_scale[i] as i64) as i32;
                down_input[t * INTERMEDIATE_SIZE + i] = fmul(silu(g), u);
            }
        }

        let mut down_hint = vec![0i64; seq_len * HIDDEN_SIZE];
        for t in 0..seq_len {
            matmul_i64(&lw.down_proj, INTERMEDIATE_SIZE,
                &down_input[t * INTERMEDIATE_SIZE..(t + 1) * INTERMEDIATE_SIZE],
                &mut down_hint[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE], HIDDEN_SIZE);
        }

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

    let final_hidden = hidden[(seq_len - 1) * HIDDEN_SIZE..seq_len * HIDDEN_SIZE].to_vec();
    (all_hints, final_hidden, k_cache, v_cache)
}

// ============================================================
// Decode hint generation
// ============================================================

fn argmax_like_guest(
    lm_head: &[i16], final_h: &[i32], valid_tokens: &[u32],
) -> u32 {
    let mut best_tok = 0u32;
    let mut best_val = i64::MIN;
    for &v in valid_tokens {
        let v_usize = v as usize;
        if v_usize >= VOCAB_SIZE { continue; }
        let mut sum: i64 = 0;
        let base = v_usize * HIDDEN_SIZE;
        for j in 0..HIDDEN_SIZE {
            sum += lm_head[base + j] as i64 * final_h[j] as i64;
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
    lm_head: &[i16],
    layers: &[LayerWeights],
    rope_freqs: &[i64],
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

    let mut final_h = vec![0i32; HIDDEN_SIZE];
    rms_norm(prefill_final_hidden, final_norm, &mut final_h);
    let first_tok = argmax_like_guest(lm_head, &final_h, valid_tokens);

    let mut output_tokens: Vec<u32> = vec![first_tok];

    if first_tok == EOS_EOT_ID || first_tok == EOS_END_TEXT {
        return (output_tokens, vec![]);
    }

    let mut all_decode_hints: Vec<LayerHints> = (0..NUM_LAYERS).map(|_| LayerHints {
        q_hint: vec![], k_hint: vec![], v_hint: vec![],
        o_hint: vec![], gate_hint: vec![], up_hint: vec![], down_hint: vec![],
    }).collect();

    for step in 0..(max_output_tokens - 1) {
        let prev_tok = *output_tokens.last().unwrap();
        if prev_tok == EOS_EOT_ID || prev_tok == EOS_END_TEXT { break; }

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

            let mut normed = vec![0i32; HIDDEN_SIZE];
            rms_norm(&hidden, &lw.input_ln, &mut normed);

            let mut q_h = vec![0i64; HIDDEN_SIZE];
            let mut k_h = vec![0i64; KV_DIM];
            let mut v_h = vec![0i64; KV_DIM];
            matmul_i64(&lw.q_proj, HIDDEN_SIZE, &normed, &mut q_h, HIDDEN_SIZE);
            matmul_i64(&lw.k_proj, HIDDEN_SIZE, &normed, &mut k_h, KV_DIM);
            matmul_i64(&lw.v_proj, HIDDEN_SIZE, &normed, &mut v_h, KV_DIM);

            let mut q = vec![0i32; HIDDEN_SIZE];
            let mut k = vec![0i32; KV_DIM];
            let mut v = vec![0i32; KV_DIM];
            for i in 0..HIDDEN_SIZE {
                q[i] = (q_h[i] / lw.q_scale[i] as i64) as i32;
            }
            for i in 0..KV_DIM {
                k[i] = (k_h[i] / lw.k_scale[i] as i64) as i32;
                v[i] = (v_h[i] / lw.v_scale[i] as i64) as i32;
            }

            for h in 0..NUM_HEADS {
                apply_rope(&mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, rope_freqs);
            }
            for h in 0..NUM_KV_HEADS {
                apply_rope(&mut k[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, rope_freqs);
            }

            let cache_offset = l * max_positions * KV_DIM + pos * KV_DIM;
            k_cache[cache_offset..cache_offset + KV_DIM].copy_from_slice(&k);
            v_cache[cache_offset..cache_offset + KV_DIM].copy_from_slice(&v);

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

            let mut o_h = vec![0i64; HIDDEN_SIZE];
            matmul_i64(&lw.o_proj, HIDDEN_SIZE, &attn_out, &mut o_h, HIDDEN_SIZE);

            let mut residual = vec![0i32; HIDDEN_SIZE];
            for i in 0..HIDDEN_SIZE {
                residual[i] = hidden[i] + (o_h[i] / lw.o_scale[i] as i64) as i32;
            }

            let mut normed2 = vec![0i32; HIDDEN_SIZE];
            rms_norm(&residual, &lw.post_attn_ln, &mut normed2);

            let mut gate_h = vec![0i64; INTERMEDIATE_SIZE];
            let mut up_h = vec![0i64; INTERMEDIATE_SIZE];
            matmul_i64(&lw.gate_proj, HIDDEN_SIZE, &normed2, &mut gate_h, INTERMEDIATE_SIZE);
            matmul_i64(&lw.up_proj, HIDDEN_SIZE, &normed2, &mut up_h, INTERMEDIATE_SIZE);

            let mut down_input = vec![0i32; INTERMEDIATE_SIZE];
            for i in 0..INTERMEDIATE_SIZE {
                let g = (gate_h[i] / lw.gate_scale[i] as i64) as i32;
                let u = (up_h[i] / lw.up_scale[i] as i64) as i32;
                down_input[i] = fmul(silu(g), u);
            }

            let mut down_h = vec![0i64; HIDDEN_SIZE];
            matmul_i64(&lw.down_proj, INTERMEDIATE_SIZE, &down_input, &mut down_h, HIDDEN_SIZE);

            for i in 0..HIDDEN_SIZE {
                hidden[i] = residual[i] + (down_h[i] / lw.down_scale[i] as i64) as i32;
            }

            all_decode_hints[l].q_hint.extend_from_slice(&q_h);
            all_decode_hints[l].k_hint.extend_from_slice(&k_h);
            all_decode_hints[l].v_hint.extend_from_slice(&v_h);
            all_decode_hints[l].o_hint.extend_from_slice(&o_h);
            all_decode_hints[l].gate_hint.extend_from_slice(&gate_h);
            all_decode_hints[l].up_hint.extend_from_slice(&up_h);
            all_decode_hints[l].down_hint.extend_from_slice(&down_h);
        }

        rms_norm(&hidden, final_norm, &mut final_h);
        let tok = argmax_like_guest(lm_head, &final_h, valid_tokens);
        output_tokens.push(tok);
    }

    let decode_count = output_tokens.len() - 1;
    eprintln!("Decode hint generation: {} output tokens, {} decode steps", output_tokens.len(), decode_count);

    (output_tokens, all_decode_hints)
}

// ============================================================
// Main
// ============================================================

fn main() -> eyre::Result<()> {
    // Parse CLI args
    let args: Vec<String> = std::env::args().collect();
    let mut input_file: Option<String> = None;
    let mut max_output_tokens: u32 = 10;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input-file" => {
                i += 1;
                input_file = Some(args[i].clone());
            }
            "--output-tokens" => {
                i += 1;
                max_output_tokens = args[i].parse().expect("--output-tokens must be a number");
            }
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
        eprintln!("No --input-file provided. Use --input-file <path> with a JSON array of token IDs.");
        std::process::exit(1);
    };

    let weights_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("model-llama-guard")
        .join("weights");

    let num_input = input_tokens.len();
    let total_positions = num_input + max_output_tokens as usize;

    println!("=== Llama-Guard-3-1B Safety Classifier (OpenVM Port) ===");
    println!("Model: Llama-Guard-3-1B (16 layers, 1.0B params)");
    println!("Quantization: W8A32 (i8 weights, i32 activations)");
    println!("Optimization: Freivalds prefill + decode (mod 2^31-1, 1 rep)");
    println!("Input: {} tokens, Max output: {} tokens", num_input, max_output_tokens);

    // --- Load weights ---
    println!("\nLoading weights from {}...", weights_dir.display());
    let load_start = Instant::now();

    let embed_path = weights_dir.join("embed.bin");
    let embed_data = load_i16_from_file(&embed_path);
    assert!(embed_data.len() == VOCAB_SIZE * HIDDEN_SIZE,
        "embed.bin: expected {} elements, got {}", VOCAB_SIZE * HIDDEN_SIZE, embed_data.len());
    println!("  embed.bin: {} MB", embed_data.len() * 2 / 1024 / 1024);

    let lm_head_path = weights_dir.join("lm_head.bin");
    let lm_head_data = load_i16_from_file(&lm_head_path);
    assert!(lm_head_data.len() == VOCAB_SIZE * HIDDEN_SIZE,
        "lm_head.bin: expected {} elements, got {}", VOCAB_SIZE * HIDDEN_SIZE, lm_head_data.len());
    println!("  lm_head.bin: {} MB", lm_head_data.len() * 2 / 1024 / 1024);

    let rope_path = weights_dir.join("rope_freqs.bin");
    let rope_freqs = load_i64_from_file(&rope_path);
    assert!(rope_freqs.len() == HEAD_DIM / 2,
        "rope_freqs.bin: expected {} elements, got {}", HEAD_DIM / 2, rope_freqs.len());
    println!("  rope_freqs.bin: {} freqs (Llama3 scaling, theta=500000)", rope_freqs.len());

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

    let guard_path = weights_dir.join("guard_tokens.bin");
    let guard_data = fs::read(&guard_path)
        .unwrap_or_else(|e| panic!("Failed to read guard_tokens.bin: {}", e));
    let valid_token_count = u32::from_le_bytes(guard_data[0..4].try_into().unwrap());
    let valid_tokens: Vec<u32> = (0..valid_token_count as usize)
        .map(|i| u32::from_le_bytes(guard_data[4 + i * 4..8 + i * 4].try_into().unwrap()))
        .collect();
    println!("  guard_tokens.bin: {} valid tokens", valid_tokens.len());

    let load_time = load_start.elapsed();
    println!("Weight loading time: {:?}", load_time);

    // --- Generate prefill hints ---
    println!("\n--- Generating Prefill Hints (Native Forward Pass) ---");
    let hint_start = Instant::now();
    let (all_hints, final_hidden, mut k_cache, mut v_cache) =
        generate_prefill_hints(&embed_data, &layers, &rope_freqs, &input_tokens, total_positions);
    let hint_time = hint_start.elapsed();

    let total_hint_elements: usize = all_hints.iter().map(|h| {
        h.q_hint.len() + h.k_hint.len() + h.v_hint.len() +
        h.o_hint.len() + h.gate_hint.len() + h.up_hint.len() + h.down_hint.len()
    }).sum();
    println!("Hint generation: {:?} ({:.1} MB hint data)",
             hint_time, (total_hint_elements * 8) as f64 / 1024.0 / 1024.0);

    // --- Generate Decode Hints ---
    println!("\n--- Generating Decode Hints (Native Forward Pass) ---");
    let decode_hint_start = Instant::now();
    let (decode_output_tokens, decode_hints) = generate_decode_hints(
        &embed_data, &lm_head_data, &layers, &rope_freqs, &final_norm, &valid_tokens,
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

    // --- Pre-embed all tokens (OpenVM-specific: avoids 501 MB embed table in guest) ---
    let seq_len = input_tokens.len();
    let n_decode = if decode_output_tokens.len() > 1 { decode_output_tokens.len() - 1 } else { 0 };
    let batch_len = seq_len + n_decode;

    let mut pre_embedded = vec![0i32; batch_len * HIDDEN_SIZE];
    for t in 0..seq_len {
        let tok = input_tokens[t] as usize;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for j in 0..HIDDEN_SIZE {
                pre_embedded[t * HIDDEN_SIZE + j] = embed_data[base + j] as i32;
            }
        }
    }
    for s in 0..n_decode {
        let tok = decode_output_tokens[s] as usize;
        let t = seq_len + s;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN_SIZE;
            for j in 0..HIDDEN_SIZE {
                pre_embedded[t * HIDDEN_SIZE + j] = embed_data[base + j] as i32;
            }
        }
    }
    println!("\nPre-embedded {} tokens ({:.1} KB)",
        batch_len, (batch_len * HIDDEN_SIZE * 4) as f64 / 1024.0);

    // Concatenate prefill + decode hints into unified per-layer hints
    let unified_hints: Vec<LayerHints> = (0..NUM_LAYERS).map(|l| {
        let ph = &all_hints[l];
        if decode_step_count > 0 {
            let dh = &decode_hints[l];
            LayerHints {
                q_hint: [ph.q_hint.as_slice(), dh.q_hint.as_slice()].concat(),
                k_hint: [ph.k_hint.as_slice(), dh.k_hint.as_slice()].concat(),
                v_hint: [ph.v_hint.as_slice(), dh.v_hint.as_slice()].concat(),
                o_hint: [ph.o_hint.as_slice(), dh.o_hint.as_slice()].concat(),
                gate_hint: [ph.gate_hint.as_slice(), dh.gate_hint.as_slice()].concat(),
                up_hint: [ph.up_hint.as_slice(), dh.up_hint.as_slice()].concat(),
                down_hint: [ph.down_hint.as_slice(), dh.down_hint.as_slice()].concat(),
            }
        } else {
            LayerHints {
                q_hint: ph.q_hint.clone(),
                k_hint: ph.k_hint.clone(),
                v_hint: ph.v_hint.clone(),
                o_hint: ph.o_hint.clone(),
                gate_hint: ph.gate_hint.clone(),
                up_hint: ph.up_hint.clone(),
                down_hint: ph.down_hint.clone(),
            }
        }
    }).collect();

    // --- Build StdIn ---
    println!("\n--- Phase 1: Execution ---");
    println!("Building StdIn...");

    let mut stdin = StdIn::default();

    // 1. Input tokens (serde)
    stdin.write(&input_tokens);
    // 2. Output tokens (serde)
    stdin.write(&decode_output_tokens);
    // 3. Pre-embedded hidden states (raw i32 bytes)
    stdin.write_bytes(&as_bytes(&pre_embedded));
    // 4. RoPE frequencies (raw i64 bytes)
    stdin.write_bytes(&as_bytes(&rope_freqs));
    // 5. Per-layer: weights + unified hints
    for l in 0..NUM_LAYERS {
        let lw = &layers[l];
        let lh = &unified_hints[l];

        // Weights (per-row scales before each matrix, NO biases)
        stdin.write_bytes(&as_bytes(&lw.q_scale));
        stdin.write_bytes(&as_bytes(&lw.q_proj));
        stdin.write_bytes(&as_bytes(&lw.k_scale));
        stdin.write_bytes(&as_bytes(&lw.k_proj));
        stdin.write_bytes(&as_bytes(&lw.v_scale));
        stdin.write_bytes(&as_bytes(&lw.v_proj));
        stdin.write_bytes(&as_bytes(&lw.o_scale));
        stdin.write_bytes(&as_bytes(&lw.o_proj));
        stdin.write_bytes(&as_bytes(&lw.gate_scale));
        stdin.write_bytes(&as_bytes(&lw.gate_proj));
        stdin.write_bytes(&as_bytes(&lw.up_scale));
        stdin.write_bytes(&as_bytes(&lw.up_proj));
        stdin.write_bytes(&as_bytes(&lw.down_scale));
        stdin.write_bytes(&as_bytes(&lw.down_proj));
        stdin.write_bytes(&as_bytes(&lw.input_ln));
        stdin.write_bytes(&as_bytes(&lw.post_attn_ln));

        // Unified hints (i64)
        stdin.write_bytes(&as_bytes(&lh.q_hint));
        stdin.write_bytes(&as_bytes(&lh.k_hint));
        stdin.write_bytes(&as_bytes(&lh.v_hint));
        stdin.write_bytes(&as_bytes(&lh.o_hint));
        stdin.write_bytes(&as_bytes(&lh.gate_hint));
        stdin.write_bytes(&as_bytes(&lh.up_hint));
        stdin.write_bytes(&as_bytes(&lh.down_hint));
    }
    // 6. Final norm
    stdin.write_bytes(&as_bytes(&final_norm));
    // 7. Guard token list for restricted argmax
    stdin.write(&valid_token_count);
    stdin.write_bytes(&as_bytes(&valid_tokens));
    // 8. Restricted LM head rows
    let mut lm_head_restricted: Vec<i16> = Vec::with_capacity(valid_tokens.len() * HIDDEN_SIZE);
    for &tok_id in &valid_tokens {
        let base = tok_id as usize * HIDDEN_SIZE;
        lm_head_restricted.extend_from_slice(&lm_head_data[base..base + HIDDEN_SIZE]);
    }
    stdin.write_bytes(&as_bytes(&lm_head_restricted));

    // --- Build and Execute via OpenVM SDK ---
    println!("Building guest program...");
    let sdk = Sdk::riscv32();
    let guest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("guest");
    let guest_path_str = guest_path.to_str().unwrap();

    let elf = sdk.build(GuestOptions::default(), guest_path_str, &None, None)?;
    println!("Guest built successfully.");

    println!("Executing guest (metered)...");
    let start = Instant::now();
    let (output, segments) = sdk.execute_metered(elf, stdin)?;
    let exec_time = start.elapsed();

    // Compute metrics from segments
    let total_insns: u64 = segments.iter().map(|s| s.num_insns).sum();
    let total_cells: u64 = segments.iter().map(|s| {
        s.trace_heights.iter().map(|&h| h as u64).sum::<u64>()
    }).sum();
    let num_segments = segments.len();

    // Decode 32-byte public values: [input_len, n_out, fnv_lo, fnv_hi, out_tok_0..3]
    let revealed: Vec<u32> = output.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let proved_input_len = revealed.get(0).copied().unwrap_or(0);
    let proved_n_out     = revealed.get(1).copied().unwrap_or(0) as usize;
    let proved_hash_lo   = revealed.get(2).copied().unwrap_or(0);
    let proved_hash_hi   = revealed.get(3).copied().unwrap_or(0);
    let proved_out_toks: Vec<u32> = (0..proved_n_out.min(4))
        .filter_map(|i| revealed.get(4 + i).copied())
        .collect();

    // Verify input hash matches
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in &input_tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let hash_ok = proved_hash_lo == h as u32 && proved_hash_hi == (h >> 32) as u32;

    // Decode safety verdict from output tokens
    // Llama-Guard-3 outputs: "\n" (198), "safe" (19193) or "unsafe" (39257), "<|eot_id|>" (128009)
    let verdict = proved_out_toks.iter().find_map(|&t| match t {
        19193 => Some("safe"),
        39257 => Some("unsafe"),
        _     => None,
    }).unwrap_or("unknown");

    println!("\nExecution Complete:");
    println!("  Exec time:          {:?}", exec_time);
    println!("  Segments:           {}", num_segments);
    println!("  Total instructions: {:.2}B ({} total)", total_insns as f64 / 1e9, total_insns);
    println!("  Total trace cells:  {:.2}B ({} total)", total_cells as f64 / 1e9, total_cells);
    if num_segments > 0 {
        let avg_insns = total_insns / num_segments as u64;
        println!("  Avg insns/segment:  {:.2}M", avg_insns as f64 / 1e6);
    }
    println!("  Proved input len:   {} tokens (expected {})", proved_input_len, num_input);
    println!("  Input hash:         0x{:08x}{:08x} [{}]",
        proved_hash_hi, proved_hash_lo,
        if hash_ok { "verified ✓" } else { "MISMATCH ✗" });
    println!("  Proved output toks: {:?}", proved_out_toks);
    println!("  Safety verdict:     {}", verdict);

    println!("\n=== Summary ===");
    println!("Llama-Guard-3-1B (OpenVM): {} input tokens → verdict = {}. Freivalds-verified (1 rep).",
             num_input, verdict);

    Ok(())
}
