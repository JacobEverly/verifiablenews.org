use methods::{FREIVALDS_INFERENCE_ELF, FREIVALDS_INFERENCE_ID};
use risc0_zkvm::{default_executor, default_prover, ExecutorEnv};
use std::fs;
use std::time::Instant;

// Model constants (must match guest)
const HIDDEN: usize = 576;
const INTERMEDIATE: usize = 1536;
const NUM_HEADS: usize = 9;
const NUM_KV_HEADS: usize = 3;
const HEAD_DIM: usize = 64;
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 192
const VOCAB_SIZE: usize = 49152;
const NUM_LAYERS: usize = 30;
const WEIGHT_SHIFT: i32 = 6;
const ACT_SCALE: i32 = 256;
const ACT_SHIFT: i32 = 8;

// ============================================================
// Weight loading from binary .bin files
// ============================================================

struct LayerWeights {
    q_proj: Vec<i8>,      // [HIDDEN × HIDDEN]
    k_proj: Vec<i8>,      // [KV_DIM × HIDDEN]
    v_proj: Vec<i8>,      // [KV_DIM × HIDDEN]
    o_proj: Vec<i8>,      // [HIDDEN × HIDDEN]
    gate_proj: Vec<i8>,   // [INTERMEDIATE × HIDDEN]
    up_proj: Vec<i8>,     // [INTERMEDIATE × HIDDEN]
    down_proj: Vec<i8>,   // [HIDDEN × INTERMEDIATE]
    input_ln: Vec<i32>,   // [HIDDEN]
    post_attn_ln: Vec<i32>, // [HIDDEN]
}

fn load_i8_chunk(data: &[u8], offset: &mut usize, count: usize) -> Vec<i8> {
    let slice = &data[*offset..*offset + count];
    *offset += count;
    slice.iter().map(|&b| b as i8).collect()
}

fn load_i32_chunk(data: &[u8], offset: &mut usize, count: usize) -> Vec<i32> {
    let mut result = Vec::with_capacity(count);
    for _ in 0..count {
        let bytes = [
            data[*offset],
            data[*offset + 1],
            data[*offset + 2],
            data[*offset + 3],
        ];
        result.push(i32::from_le_bytes(bytes));
        *offset += 4;
    }
    result
}

fn load_layer_weights(bin_dir: &str, layer: usize) -> LayerWeights {
    let data = fs::read(format!("{}/layer{}.bin", bin_dir, layer))
        .unwrap_or_else(|e| panic!("Failed to read layer{}.bin: {}", layer, e));
    let mut off = 0;

    let q_proj = load_i8_chunk(&data, &mut off, HIDDEN * HIDDEN);
    let k_proj = load_i8_chunk(&data, &mut off, KV_DIM * HIDDEN);
    let v_proj = load_i8_chunk(&data, &mut off, KV_DIM * HIDDEN);
    let o_proj = load_i8_chunk(&data, &mut off, HIDDEN * HIDDEN);
    let gate_proj = load_i8_chunk(&data, &mut off, INTERMEDIATE * HIDDEN);
    let up_proj = load_i8_chunk(&data, &mut off, INTERMEDIATE * HIDDEN);
    let down_proj = load_i8_chunk(&data, &mut off, HIDDEN * INTERMEDIATE);
    let input_ln = load_i32_chunk(&data, &mut off, HIDDEN);
    let post_attn_ln = load_i32_chunk(&data, &mut off, HIDDEN);

    assert_eq!(off, data.len(), "layer{}.bin size mismatch", layer);

    LayerWeights {
        q_proj, k_proj, v_proj, o_proj,
        gate_proj, up_proj, down_proj,
        input_ln, post_attn_ln,
    }
}

fn load_embed(bin_dir: &str) -> Vec<i8> {
    let data = fs::read(format!("{}/embed.bin", bin_dir)).expect("Failed to read embed.bin");
    assert_eq!(data.len(), VOCAB_SIZE * HIDDEN);
    data.iter().map(|&b| b as i8).collect()
}

fn load_final_norm(bin_dir: &str) -> Vec<i32> {
    let data = fs::read(format!("{}/norm.bin", bin_dir)).expect("Failed to read norm.bin");
    assert_eq!(data.len(), HIDDEN * 4);
    let mut result = Vec::with_capacity(HIDDEN);
    for i in 0..HIDDEN {
        let bytes = [data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]];
        result.push(i32::from_le_bytes(bytes));
    }
    result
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
        output[i] = sum; // no truncation — guest will truncate after verification
    }
}

fn silu(x: i32) -> i32 {
    let threshold = 4 * ACT_SCALE;
    let sigmoid = if x < -threshold {
        0i32
    } else if x > threshold {
        ACT_SCALE
    } else {
        x / 8 + ACT_SCALE / 2
    };
    fmul(x, sigmoid)
}

fn int_cos_sin(theta_fixed: i64) -> (i32, i32) {
    const TWO_PI: i64 = 1608;
    const HALF_PI: i64 = 402;
    const PI: i64 = 804;
    const SCALE: i64 = ACT_SCALE as i64;

    let mut t = theta_fixed % TWO_PI;
    if t < 0 {
        t += TWO_PI;
    }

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
        1, 2, 3, 5, 8, 13, 21, 33, 54, 87, 141, 228, 368, 596, 963, 1557, 2517, 4069, 6579,
        10634, 17189, 27790, 44919, 72600, 117350, 189655, 306569, 495562, 801087, 1294879,
        2093024, 3383390,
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
    if x >= 0 {
        return ACT_SCALE;
    }
    if x < -1536 {
        return 0;
    }
    const EXP_TABLE: [i32; 7] = [256, 94, 35, 13, 5, 2, 1];
    let neg_x = (-x) as usize;
    let idx = neg_x / 256;
    let frac = (neg_x % 256) as i32;
    if idx >= 6 {
        return 0;
    }
    let y0 = EXP_TABLE[idx];
    let y1 = EXP_TABLE[idx + 1];
    y0 + ((y1 - y0) * frac) / 256
}

// ============================================================
// Native forward pass: generates pre-truncation i64 hints
// ============================================================

/// Run the full forward pass natively, returning per-layer hint arrays.
/// Each layer produces 7 hint arrays (i64, pre-truncation matmul results).
fn generate_hints(
    embed: &[i8],
    layers: &[LayerWeights],
    final_norm: &[i32],
    input_tokens: &[u32],
) -> (Vec<Vec<Vec<i64>>>, u32) {
    let seq_len = input_tokens.len();

    // Embed all tokens
    let mut hidden = vec![0i32; seq_len * HIDDEN];
    for t in 0..seq_len {
        let tok = input_tokens[t] as usize;
        if tok < VOCAB_SIZE {
            let base = tok * HIDDEN;
            for i in 0..HIDDEN {
                hidden[t * HIDDEN + i] = (embed[base + i] as i32) * (ACT_SCALE / 64);
            }
        }
    }

    // KV caches
    let mut k_cache = vec![0i32; NUM_LAYERS * seq_len * KV_DIM];
    let mut v_cache = vec![0i32; NUM_LAYERS * seq_len * KV_DIM];

    let mut all_hints: Vec<Vec<Vec<i64>>> = Vec::with_capacity(NUM_LAYERS);

    for layer_idx in 0..NUM_LAYERS {
        let lw = &layers[layer_idx];
        let mut layer_hints: Vec<Vec<i64>> = Vec::with_capacity(7);

        // RMS norm all tokens
        let mut normed = vec![0i32; seq_len * HIDDEN];
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * HIDDEN..(t + 1) * HIDDEN],
                &lw.input_ln,
                &mut normed[t * HIDDEN..(t + 1) * HIDDEN],
            );
        }

        // Q, K, V matmuls — store pre-truncation i64 hints
        let mut q_hint = vec![0i64; seq_len * HIDDEN];
        let mut k_hint = vec![0i64; seq_len * KV_DIM];
        let mut v_hint = vec![0i64; seq_len * KV_DIM];

        for t in 0..seq_len {
            matmul_i64(
                &lw.q_proj, HIDDEN,
                &normed[t * HIDDEN..(t + 1) * HIDDEN],
                &mut q_hint[t * HIDDEN..(t + 1) * HIDDEN],
                HIDDEN,
            );
            matmul_i64(
                &lw.k_proj, HIDDEN,
                &normed[t * HIDDEN..(t + 1) * HIDDEN],
                &mut k_hint[t * KV_DIM..(t + 1) * KV_DIM],
                KV_DIM,
            );
            matmul_i64(
                &lw.v_proj, HIDDEN,
                &normed[t * HIDDEN..(t + 1) * HIDDEN],
                &mut v_hint[t * KV_DIM..(t + 1) * KV_DIM],
                KV_DIM,
            );
        }

        layer_hints.push(q_hint.clone());
        layer_hints.push(k_hint.clone());
        layer_hints.push(v_hint.clone());

        // Truncate for continued forward pass
        let mut q_trunc = vec![0i32; seq_len * HIDDEN];
        let mut k_trunc = vec![0i32; seq_len * KV_DIM];
        let mut v_trunc = vec![0i32; seq_len * KV_DIM];
        for i in 0..q_hint.len() {
            q_trunc[i] = (q_hint[i] >> WEIGHT_SHIFT) as i32;
        }
        for i in 0..k_hint.len() {
            k_trunc[i] = (k_hint[i] >> WEIGHT_SHIFT) as i32;
        }
        for i in 0..v_hint.len() {
            v_trunc[i] = (v_hint[i] >> WEIGHT_SHIFT) as i32;
        }

        // RoPE + KV cache
        for t in 0..seq_len {
            for h in 0..NUM_HEADS {
                apply_rope(
                    &mut q_trunc[t * HIDDEN + h * HEAD_DIM..t * HIDDEN + (h + 1) * HEAD_DIM],
                    t,
                    HEAD_DIM,
                );
            }
            for h in 0..NUM_KV_HEADS {
                apply_rope(
                    &mut k_trunc[t * KV_DIM + h * HEAD_DIM..t * KV_DIM + (h + 1) * HEAD_DIM],
                    t,
                    HEAD_DIM,
                );
            }
            let cache_base = layer_idx * seq_len * KV_DIM + t * KV_DIM;
            k_cache[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&k_trunc[t * KV_DIM..(t + 1) * KV_DIM]);
            v_cache[cache_base..cache_base + KV_DIM]
                .copy_from_slice(&v_trunc[t * KV_DIM..(t + 1) * KV_DIM]);
        }

        // Causal attention (per token)
        let kv_group = NUM_HEADS / NUM_KV_HEADS;
        let mut attn_out = vec![0i32; seq_len * HIDDEN];

        for t in 0..seq_len {
            let attn_seq_len = t + 1;
            for h in 0..NUM_HEADS {
                let kv_h = h / kv_group;
                let q_off = t * HIDDEN + h * HEAD_DIM;

                let mut max_score = i32::MIN;
                let mut scores = vec![0i32; attn_seq_len];
                for s in 0..attn_seq_len {
                    let k_off = layer_idx * seq_len * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
                    let mut dot: i64 = 0;
                    for d in 0..HEAD_DIM {
                        dot += q_trunc[q_off + d] as i64 * k_cache[k_off + d] as i64;
                    }
                    scores[s] = (dot >> 11) as i32;
                    if scores[s] > max_score {
                        max_score = scores[s];
                    }
                }

                let mut sum_exp: i64 = 0;
                let mut weighted_v = vec![0i64; HEAD_DIM];
                for s in 0..attn_seq_len {
                    let w = int_exp(scores[s] - max_score) as i64;
                    sum_exp += w;
                    let v_off = layer_idx * seq_len * KV_DIM + s * KV_DIM + kv_h * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        weighted_v[d] += w * v_cache[v_off + d] as i64;
                    }
                }

                let sum_exp = if sum_exp == 0 { 1 } else { sum_exp };
                let ao_base = t * HIDDEN + h * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    attn_out[ao_base + d] = (weighted_v[d] / sum_exp) as i32;
                }
            }
        }

        // O projection hint
        let mut o_hint = vec![0i64; seq_len * HIDDEN];
        for t in 0..seq_len {
            matmul_i64(
                &lw.o_proj, HIDDEN,
                &attn_out[t * HIDDEN..(t + 1) * HIDDEN],
                &mut o_hint[t * HIDDEN..(t + 1) * HIDDEN],
                HIDDEN,
            );
        }
        layer_hints.push(o_hint.clone());

        // Residual
        let mut residual = vec![0i32; seq_len * HIDDEN];
        for t in 0..seq_len {
            for i in 0..HIDDEN {
                residual[t * HIDDEN + i] =
                    hidden[t * HIDDEN + i] + (o_hint[t * HIDDEN + i] >> WEIGHT_SHIFT) as i32;
            }
        }

        // Post-attention norm
        let mut normed2 = vec![0i32; seq_len * HIDDEN];
        for t in 0..seq_len {
            rms_norm(
                &residual[t * HIDDEN..(t + 1) * HIDDEN],
                &lw.post_attn_ln,
                &mut normed2[t * HIDDEN..(t + 1) * HIDDEN],
            );
        }

        // Gate, Up hints
        let mut gate_hint = vec![0i64; seq_len * INTERMEDIATE];
        let mut up_hint = vec![0i64; seq_len * INTERMEDIATE];
        for t in 0..seq_len {
            matmul_i64(
                &lw.gate_proj, HIDDEN,
                &normed2[t * HIDDEN..(t + 1) * HIDDEN],
                &mut gate_hint[t * INTERMEDIATE..(t + 1) * INTERMEDIATE],
                INTERMEDIATE,
            );
            matmul_i64(
                &lw.up_proj, HIDDEN,
                &normed2[t * HIDDEN..(t + 1) * HIDDEN],
                &mut up_hint[t * INTERMEDIATE..(t + 1) * INTERMEDIATE],
                INTERMEDIATE,
            );
        }
        layer_hints.push(gate_hint.clone());
        layer_hints.push(up_hint.clone());

        // SiLU(gate) * up
        let mut down_input = vec![0i32; seq_len * INTERMEDIATE];
        for t in 0..seq_len {
            for i in 0..INTERMEDIATE {
                let g = (gate_hint[t * INTERMEDIATE + i] >> WEIGHT_SHIFT) as i32;
                let u = (up_hint[t * INTERMEDIATE + i] >> WEIGHT_SHIFT) as i32;
                down_input[t * INTERMEDIATE + i] = fmul(silu(g), u);
            }
        }

        // Down hint
        let mut down_hint = vec![0i64; seq_len * HIDDEN];
        for t in 0..seq_len {
            matmul_i64(
                &lw.down_proj, INTERMEDIATE,
                &down_input[t * INTERMEDIATE..(t + 1) * INTERMEDIATE],
                &mut down_hint[t * HIDDEN..(t + 1) * HIDDEN],
                HIDDEN,
            );
        }
        layer_hints.push(down_hint.clone());

        // Update hidden states
        for t in 0..seq_len {
            for i in 0..HIDDEN {
                hidden[t * HIDDEN + i] =
                    residual[t * HIDDEN + i] + (down_hint[t * HIDDEN + i] >> WEIGHT_SHIFT) as i32;
            }
        }

        all_hints.push(layer_hints);

        if layer_idx % 5 == 0 || layer_idx == NUM_LAYERS - 1 {
            eprintln!("  Hint generation: layer {}/{} complete", layer_idx + 1, NUM_LAYERS);
        }
    }

    // Final norm + logits to get expected output token
    let mut final_h = vec![0i32; HIDDEN];
    rms_norm(
        &hidden[(seq_len - 1) * HIDDEN..seq_len * HIDDEN],
        final_norm,
        &mut final_h,
    );

    let mut best_tok = 0u32;
    let mut best_val = i64::MIN;
    for v in 0..VOCAB_SIZE {
        let mut sum: i64 = 0;
        let base = v * HIDDEN;
        for j in 0..HIDDEN {
            sum += embed[base + j] as i64 * final_h[j] as i64;
        }
        if sum > best_val {
            best_val = sum;
            best_tok = v as u32;
        }
    }

    (all_hints, best_tok)
}

// ============================================================
// Main
// ============================================================

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::filter::EnvFilter::from_default_env())
        .init();

    // 100-token input sequence (same as original host)
    let all_tokens: Vec<u32> = vec![
        504, 2365, 6354, 16438, 27003, 690, 260, 23790, 2767, 30, 4027, 1980, 253, 655, 281,
        253, 1666, 1869, 1869, 2025, 665, 4161, 253, 1805, 21353, 617, 25861, 2520, 282, 6903,
        30, 378, 2388, 436, 4054, 2893, 260, 8718, 645, 260, 17935, 6612, 418, 260, 1165, 6560,
        30, 1069, 761, 719, 6139, 327, 2009, 284, 480, 3282, 592, 14501, 564, 480, 12687, 5502,
        904, 30, 378, 30309, 1486, 601, 28, 253, 9357, 1573, 4166, 28, 9772, 28099, 28, 4976,
        28, 392, 1251, 2475, 653, 3444, 1092, 3163, 30, 378, 2050, 5976, 314, 986, 284, 2073,
        282, 7741, 28, 564, 1592, 392,
    ];

    let args: Vec<String> = std::env::args().collect();
    let mut num_tokens = all_tokens.len();
    for i in 0..args.len() {
        if args[i] == "--tokens" {
            if let Some(n) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                num_tokens = n;
            }
        }
    }
    let input_tokens: Vec<u32> = all_tokens[..num_tokens.min(all_tokens.len())].to_vec();
    let num_tokens = input_tokens.len();

    println!("=== Verifiable LLM Inference (Freivalds-Optimized) ===");
    println!("Model: SmolLM2-135M (LlamaForCausalLM, 30 layers, 135M params)");
    println!("Quantization: W8A32 (i8 weights, i32 activations)");
    println!("Optimization: Batched Freivalds verification (mod 2^31-1, 2 reps)");
    println!("Input: {} tokens", num_tokens);

    // --- Load binary weights ---
    let bin_dir = std::env::var("WEIGHTS_DIR")
        .unwrap_or_else(|_| "model-smollm2/weights-bin".to_string());
    println!("\n--- Loading Weights ---");
    println!("Weight directory: {}", bin_dir);
    let load_start = Instant::now();

    let embed = load_embed(&bin_dir);
    let layers: Vec<LayerWeights> = (0..NUM_LAYERS)
        .map(|i| load_layer_weights(&bin_dir, i))
        .collect();
    let final_norm = load_final_norm(&bin_dir);

    println!("Weights loaded in {:?}", load_start.elapsed());

    // --- Generate hints via native forward pass ---
    println!("\n--- Generating Hints (Native Forward Pass) ---");
    let hint_start = Instant::now();
    let (all_hints, expected_token) = generate_hints(&embed, &layers, &final_norm, &input_tokens);
    let hint_time = hint_start.elapsed();

    let total_hint_elements: usize = all_hints
        .iter()
        .flat_map(|layer| layer.iter())
        .map(|h| h.len())
        .sum();
    let total_hint_bytes = total_hint_elements * 8;

    println!("Hint generation: {:?}", hint_time);
    println!("Expected output token: {}", expected_token);
    println!(
        "Total hint data: {} elements ({:.1} MB)",
        total_hint_elements,
        total_hint_bytes as f64 / 1024.0 / 1024.0
    );

    // --- Build ExecutorEnv with tokens + hints ---
    println!("\n--- Phase 1: Execution (Freivalds-verified) ---");
    println!(
        "Running Freivalds-verified forward pass ({} tokens, {} layers) inside R0VM...",
        num_tokens, NUM_LAYERS
    );

    let mut builder = ExecutorEnv::builder();
    builder.write(&input_tokens).unwrap();

    // Write hints: 7 arrays per layer, in order the guest reads them
    for layer_hints in &all_hints {
        assert_eq!(layer_hints.len(), 7, "Expected 7 hint arrays per layer");
        for hint in layer_hints {
            builder.write(hint).unwrap();
        }
    }

    let env = builder.build().unwrap();

    let start = Instant::now();
    let executor = default_executor();
    let session = executor.execute(env, FREIVALDS_INFERENCE_ELF).unwrap();
    let exec_time = start.elapsed();

    let (in_toks, out_tok, profile): (Vec<u32>, u32, Vec<u64>) =
        session.journal.decode().unwrap();

    println!("\nExecution Trace Generated:");
    println!("  Input tokens:  {} tokens", in_toks.len());
    println!("  Output token:  {} (predicted next token)", out_tok);
    println!("  Expected:      {}", expected_token);
    println!(
        "  Match:         {}",
        if out_tok == expected_token {
            "YES"
        } else {
            "MISMATCH!"
        }
    );
    println!("  Segments:      {}", session.segments.len());
    let total_cycles: u64 = session.segments.iter().map(|s| s.cycles as u64).sum();
    println!("  Total cycles:  {:>12}", total_cycles);
    println!("  Exec time:     {:?}", exec_time);
    println!("  Journal size:  {} bytes", session.journal.bytes.len());

    // --- Profiling breakdown ---
    if profile.len() >= 34 {
        let profiled_total: u64 = profile[..33].iter().sum();
        let layer_total: u64 = profile[1..=30].iter().sum();
        let verify_total = profile[33];

        println!("\n--- Cycle-Count Profiling ---");
        println!(
            "  {:26} {:>14}  {:>6}",
            "Section", "Cycles", "% Tot"
        );
        println!(
            "  {:26} {:>14}  {:>6}",
            "--------------------------", "--------------", "------"
        );
        println!(
            "  {:26} {:>14}  {:>5.1}%",
            "Embedding",
            profile[0],
            profile[0] as f64 / profiled_total as f64 * 100.0
        );
        println!(
            "  {:26} {:>14}  {:>5.1}%",
            "Layers (total)",
            layer_total,
            layer_total as f64 / profiled_total as f64 * 100.0
        );
        for i in 0..30 {
            println!(
                "    {:24} {:>14}  {:>5.1}%",
                format!("Layer {}", i),
                profile[i + 1],
                profile[i + 1] as f64 / profiled_total as f64 * 100.0
            );
        }
        println!(
            "  {:26} {:>14}  {:>5.1}%",
            "Final Norm",
            profile[31],
            profile[31] as f64 / profiled_total as f64 * 100.0
        );
        println!(
            "  {:26} {:>14}  {:>5.1}%",
            "Logits (argmax)",
            profile[32],
            profile[32] as f64 / profiled_total as f64 * 100.0
        );
        println!(
            "  {:26} {:>14}",
            "--------------------------", "--------------"
        );
        println!("  {:26} {:>14}", "Profiled Total", profiled_total);
        println!("  {:26} {:>14}", "Segment Total", total_cycles);
        println!(
            "\n  {:26} {:>14}  (included in layer totals)",
            "Freivalds Verification", verify_total
        );

        if in_toks.len() > 0 {
            let tokens = in_toks.len() as u64;
            println!("\n  Per-token averages ({} tokens):", tokens);
            println!(
                "    Embedding:    {:>12} cycles/token",
                profile[0] / tokens
            );
            println!(
                "    All layers:   {:>12} cycles/token",
                layer_total / tokens
            );
            println!(
                "    Per layer:    {:>12} cycles/token",
                layer_total / tokens / 30
            );
            println!(
                "    Verification: {:>12} cycles/token",
                verify_total / tokens
            );
        }
    }

    // --- Phase 2: Prove ---
    let do_prove = std::env::args().any(|a| a == "--prove");
    if do_prove {
        println!("\n--- Phase 2: ZK Proof Generation ---");
        println!("Generating STARK proof of correct inference execution...");

        let mut builder2 = ExecutorEnv::builder();
        builder2.write(&input_tokens).unwrap();
        for layer_hints in &all_hints {
            for hint in layer_hints {
                builder2.write(hint).unwrap();
            }
        }
        let env2 = builder2.build().unwrap();

        let start = Instant::now();
        let prover = default_prover();
        let prove_info = prover.prove(env2, FREIVALDS_INFERENCE_ELF).unwrap();
        let prove_time = start.elapsed();

        let receipt = prove_info.receipt;
        receipt.verify(FREIVALDS_INFERENCE_ID).unwrap();

        let (proven_in, proven_out, _): (Vec<u32>, u32, Vec<u64>) =
            receipt.journal.decode().unwrap();

        println!("\nProof Generated and Verified:");
        println!("  Proven input:  {} tokens", proven_in.len());
        println!("  Proven output: {}", proven_out);
        println!("  Prove time:    {:?}", prove_time);
        println!(
            "  Receipt journal: {} bytes",
            receipt.journal.bytes.len()
        );
    } else {
        println!("\n(Run with --prove to generate a ZK proof. This will take longer.)");
    }

    println!("\n=== Summary ===");
    println!(
        "Successfully ran Freivalds-optimized SmolLM2-135M on {} tokens inside R0VM.",
        num_tokens
    );
    println!("Matmul verification: batched Freivalds (mod 2^31-1, 2 repetitions, ~2^-62 soundness).");
    println!(
        "Total cycles: {} ({:.1}x vs baseline ~121B)",
        total_cycles,
        121_000_000_000u64 as f64 / total_cycles as f64
    );
}
