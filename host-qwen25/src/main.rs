use methods::{QWEN25_INFERENCE_ELF, QWEN25_INFERENCE_ID};
use risc0_zkvm::{default_executor, default_prover, ExecutorEnv};
use std::fs;
use std::path::Path;
use std::time::Instant;

// Model constants (must match guest)
const HIDDEN_SIZE: usize = 1536;
const INTERMEDIATE_SIZE: usize = 8960;
const KV_DIM: usize = 256; // 2 * 128
const NUM_LAYERS: usize = 28;
const VOCAB_SIZE: usize = 151936;

// Layer binary layout sizes
const Q_PROJ_BYTES: usize = HIDDEN_SIZE * HIDDEN_SIZE;         // 2,359,296
const K_PROJ_BYTES: usize = KV_DIM * HIDDEN_SIZE;              // 393,216
const V_PROJ_BYTES: usize = KV_DIM * HIDDEN_SIZE;              // 393,216
const O_PROJ_BYTES: usize = HIDDEN_SIZE * HIDDEN_SIZE;         // 2,359,296
const GATE_PROJ_BYTES: usize = INTERMEDIATE_SIZE * HIDDEN_SIZE; // 13,762,560
const UP_PROJ_BYTES: usize = INTERMEDIATE_SIZE * HIDDEN_SIZE;   // 13,762,560
const DOWN_PROJ_BYTES: usize = HIDDEN_SIZE * INTERMEDIATE_SIZE; // 13,762,560

fn load_i8_from_file(path: &Path) -> Vec<i8> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    // Safety: i8 and u8 have the same representation
    bytes.into_iter().map(|b| b as i8).collect()
}

fn load_i32_from_file(path: &Path) -> Vec<i32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    assert!(bytes.len() % 4 == 0, "i32 file size must be multiple of 4");
    bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Extract a slice of bytes as Vec<i8>
fn slice_i8(data: &[u8], offset: usize, len: usize) -> Vec<i8> {
    data[offset..offset + len].iter().map(|&b| b as i8).collect()
}

/// Extract a slice of bytes as Vec<i32> (little-endian)
fn slice_i32(data: &[u8], offset: usize, count: usize) -> Vec<i32> {
    let byte_len = count * 4;
    data[offset..offset + byte_len]
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::filter::EnvFilter::from_default_env())
        .init();

    let weights_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("model-qwen25")
        .join("weights");

    // 500-token input sequence for Qwen2.5-1.5B
    // Tokenized with Qwen2.5 tokenizer (see tokenize_qwen25.py)
    // Text: "The history of computing has deeply influenced the modern landscape..."
    let input_tokens: Vec<u32> = vec![
        785, 3840, 315, 24231, 702, 17247, 27061, 279, 6481, 18414,
        315, 3738, 34917, 13, 5542, 279, 29658, 2849, 11, 12677,
        1483, 22148, 24231, 7611, 311, 2736, 6770, 34784, 13, 576,
        668, 95305, 11, 458, 13833, 25009, 5392, 11, 572, 1483,
        304, 279, 220, 17, 303, 9294, 18040, 311, 2736, 4285,
        7525, 304, 35654, 13, 11445, 23782, 24376, 572, 264, 3598,
        3019, 304, 279, 4401, 315, 14976, 24231, 13, 758, 220,
        16, 23, 18, 22, 11, 14927, 425, 56489, 6188, 806,
        37427, 34658, 8200, 11, 264, 4586, 7428, 22148, 6366, 429,
        1410, 2736, 894, 21937, 264, 3738, 1410, 653, 13, 576,
        6366, 572, 55486, 480, 323, 24367, 911, 220, 18, 15,
        20044, 315, 6422, 3550, 382, 2124, 3308, 11, 279, 220,
        17, 303, 9294, 18040, 1083, 5485, 264, 3019, 311, 23400,
        24231, 11, 438, 2441, 3598, 6366, 572, 279, 6755, 1579,
        88, 696, 64, 16953, 1730, 389, 279, 6422, 315, 279,
        220, 16, 24, 19, 15, 82, 13, 576, 6755, 1579,
        88, 696, 64, 16953, 1483, 264, 4013, 315, 220, 18,
        22, 946, 89482, 39807, 53160, 11, 3881, 438, 279, 39807,
        14448, 5426, 11, 311, 1614, 220, 16, 15, 24, 24484,
        304, 3040, 1635, 315, 12941, 92434, 288, 13, 576, 6366,
        572, 22399, 11, 911, 279, 1379, 315, 264, 3745, 279,
        1379, 315, 264, 2311, 382, 785, 6755, 1579, 88, 696,
        64, 16953, 572, 8110, 553, 279, 4124, 14346, 18495, 304,
        279, 220, 16, 24, 19, 15, 82, 323, 220, 16,
        24, 21, 15, 82, 13, 4220, 2989, 24961, 19590, 311,
        279, 4401, 315, 24231, 11, 714, 279, 63855, 6755, 1579,
        88, 696, 64, 16953, 572, 264, 3598, 41345, 13, 758,
        220, 16, 24, 19, 21, 11, 264, 2083, 315, 24198,
        518, 279, 3822, 315, 19771, 11, 6069, 553, 619, 13,
        4111, 712, 81640, 529, 323, 619, 13, 12375, 11331, 1387,
        398, 3240, 1743, 67, 11, 6069, 264, 6366, 2598, 279,
        5190, 40, 1706, 429, 572, 1753, 803, 7988, 382, 785,
        5190, 40, 1706, 572, 8110, 553, 279, 1156, 14346, 6366,
        311, 2525, 304, 2473, 11, 279, 6643, 3090, 1706, 13,
        576, 6643, 3090, 1706, 572, 279, 1156, 53353, 2500, 6366,
        323, 279, 1156, 6366, 429, 572, 3081, 480, 323, 53353,
        6849, 382, 641, 279, 220, 16, 24, 21, 15, 82,
        323, 220, 16, 24, 22, 15, 82, 11, 4345, 18495,
        304, 3953, 6116, 5411, 13, 21658, 279, 1429, 27190, 572,
        279, 4401, 315, 279, 1308, 53994, 11281, 323, 279, 6481,
        4345, 18495, 382, 785, 1308, 53994, 11281, 572, 7881, 553,
        619, 13, 28417, 55759, 518, 279, 3822, 315, 19771, 323,
        1156, 6116, 2500, 304, 220, 16, 24, 19, 18, 13,
        1084, 572, 264, 4586, 7428, 6366, 429, 1083, 1483, 28202,
        32983, 13, 576, 1308, 53994, 11281, 572, 1083, 264, 53353,
        2500, 6366, 714, 4751, 264, 3281, 7428, 6366, 429, 1083,
        1483, 1356, 380, 1087, 304, 2473, 382, 785, 6481, 4345,
        18495, 11, 7881, 553, 619, 13, 12375, 11331, 1387, 398,
        3240, 1743, 67, 323, 3757, 11331, 1387, 398, 24198, 11,
        572, 825, 315, 279, 1156, 18495, 304, 3953, 6116, 5411,
    ];

    let num_tokens = input_tokens.len();
    assert!(num_tokens == 500, "Expected 500 tokens, got {}", num_tokens);

    println!("=== Verifiable LLM Inference ===");
    println!("Model: Qwen2.5-1.5B (Qwen2ForCausalLM, 28 layers, 1.54B params)");
    println!("Quantization: W8A32 (i8 weights, i32 activations)");
    println!("Input: {} tokens", num_tokens);
    println!("Weight streaming: host → guest via env::read()");

    // Load weights from binary files
    println!("\nLoading weights from {}...", weights_dir.display());
    let load_start = Instant::now();

    // Embedding
    let embed_path = weights_dir.join("embed.bin");
    let embed_data = load_i8_from_file(&embed_path);
    assert!(embed_data.len() == VOCAB_SIZE * HIDDEN_SIZE,
        "embed.bin: expected {} bytes, got {}", VOCAB_SIZE * HIDDEN_SIZE, embed_data.len());
    println!("  embed.bin: {} MB", embed_data.len() / 1024 / 1024);

    // Per-layer weights
    struct LayerData {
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

    let mut layer_weights: Vec<LayerData> = Vec::with_capacity(NUM_LAYERS);
    for l in 0..NUM_LAYERS {
        let layer_path = weights_dir.join(format!("layer{}.bin", l));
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
            "Layer {}: parsed {} bytes but file has {} bytes", l, offset, data.len());

        layer_weights.push(LayerData {
            q_proj, k_proj, v_proj, o_proj,
            gate_proj, up_proj, down_proj,
            q_bias, k_bias, v_bias,
            input_ln, post_attn_ln,
        });

        if l < 2 || l >= NUM_LAYERS - 1 {
            println!("  layer{}.bin: {:.2} MB", l, data.len() as f64 / 1024.0 / 1024.0);
        } else if l == 2 {
            println!("  ... (layers 2-{} similar)", NUM_LAYERS - 2);
        }
    }

    // Final norm
    let norm_path = weights_dir.join("norm.bin");
    let final_norm = load_i32_from_file(&norm_path);
    assert!(final_norm.len() == HIDDEN_SIZE,
        "norm.bin: expected {} i32s, got {}", HIDDEN_SIZE, final_norm.len());
    println!("  norm.bin: {} bytes", final_norm.len() * 4);

    let load_time = load_start.elapsed();
    println!("Weight loading time: {:?}", load_time);

    // Build ExecutorEnv: write data in the exact order the guest reads
    println!("\n--- Phase 1: Execution ---");
    println!("Streaming weights to guest and running Qwen2.5-1.5B ({} tokens, {} layers) inside R0VM...",
             num_tokens, NUM_LAYERS);

    let mut env_builder = ExecutorEnv::builder();

    // 1. Input tokens
    env_builder.write(&input_tokens).unwrap();

    // 2. Embedding table
    env_builder.write(&embed_data).unwrap();

    // 3. Per-layer weights (12 tensors per layer, same order as guest reads)
    for l in 0..NUM_LAYERS {
        let lw = &layer_weights[l];
        env_builder.write(&lw.q_proj).unwrap();
        env_builder.write(&lw.k_proj).unwrap();
        env_builder.write(&lw.v_proj).unwrap();
        env_builder.write(&lw.o_proj).unwrap();
        env_builder.write(&lw.gate_proj).unwrap();
        env_builder.write(&lw.up_proj).unwrap();
        env_builder.write(&lw.down_proj).unwrap();
        env_builder.write(&lw.q_bias).unwrap();
        env_builder.write(&lw.k_bias).unwrap();
        env_builder.write(&lw.v_bias).unwrap();
        env_builder.write(&lw.input_ln).unwrap();
        env_builder.write(&lw.post_attn_ln).unwrap();
    }

    // 4. Final norm
    env_builder.write(&final_norm).unwrap();

    let env = env_builder.build().unwrap();

    let start = Instant::now();
    let executor = default_executor();
    let session = executor.execute(env, QWEN25_INFERENCE_ELF).unwrap();
    let exec_time = start.elapsed();

    let (in_toks, out_tok): (Vec<u32>, u32) = session.journal.decode().unwrap();

    println!("\nExecution Trace Generated:");
    println!("  Input tokens:  {} tokens", in_toks.len());
    println!("  Output token:  {} (predicted next token)", out_tok);
    println!("  Segments:      {}", session.segments.len());
    let total_cycles: u64 = session.segments.iter().map(|s| s.cycles as u64).sum();
    println!("  Total cycles:  {:>12}", total_cycles);
    println!("  Exec time:     {:?}", exec_time);
    println!("  Journal size:  {} bytes", session.journal.bytes.len());

    // Phase 2: Prove (optional)
    let do_prove = std::env::args().any(|a| a == "--prove");
    if do_prove {
        println!("\n--- Phase 2: ZK Proof Generation ---");
        println!("Generating STARK proof of correct inference execution...");

        let mut env_builder2 = ExecutorEnv::builder();
        env_builder2.write(&input_tokens).unwrap();
        env_builder2.write(&embed_data).unwrap();
        for l in 0..NUM_LAYERS {
            let lw = &layer_weights[l];
            env_builder2.write(&lw.q_proj).unwrap();
            env_builder2.write(&lw.k_proj).unwrap();
            env_builder2.write(&lw.v_proj).unwrap();
            env_builder2.write(&lw.o_proj).unwrap();
            env_builder2.write(&lw.gate_proj).unwrap();
            env_builder2.write(&lw.up_proj).unwrap();
            env_builder2.write(&lw.down_proj).unwrap();
            env_builder2.write(&lw.q_bias).unwrap();
            env_builder2.write(&lw.k_bias).unwrap();
            env_builder2.write(&lw.v_bias).unwrap();
            env_builder2.write(&lw.input_ln).unwrap();
            env_builder2.write(&lw.post_attn_ln).unwrap();
        }
        env_builder2.write(&final_norm).unwrap();
        let env2 = env_builder2.build().unwrap();

        let start = Instant::now();
        let prover = default_prover();
        let prove_info = prover.prove(env2, QWEN25_INFERENCE_ELF).unwrap();
        let prove_time = start.elapsed();

        let receipt = prove_info.receipt;
        receipt.verify(QWEN25_INFERENCE_ID).unwrap();

        let (proven_in, proven_out): (Vec<u32>, u32) = receipt.journal.decode().unwrap();

        println!("\nProof Generated and Verified:");
        println!("  Proven input:  {} tokens", proven_in.len());
        println!("  Proven output: {}", proven_out);
        println!("  Prove time:    {:?}", prove_time);
        println!("  Receipt journal: {} bytes", receipt.journal.bytes.len());
        println!("\n  The ZK proof cryptographically attests that:");
        println!("  - Qwen2.5-1.5B was executed correctly on {} input tokens", proven_in.len());
        println!("  - Predicted next token: {}", proven_out);
        println!("  - No computation was tampered with");
    } else {
        println!("\n(Run with --prove to generate a ZK proof. This will take longer.)");
    }

    println!("\n=== Summary ===");
    println!("Successfully ran Qwen2.5-1.5B (1.54B params, {} layers) on {} tokens inside R0VM.",
             NUM_LAYERS, num_tokens);
    println!("Architecture: Qwen2ForCausalLM with GQA (12 Q-heads, 2 KV-heads), W8A32 quantization.");
    println!("KV cache: {} positions x {} layers x {} dims x 4 bytes = {:.1} KB",
             num_tokens, NUM_LAYERS, KV_DIM,
             (num_tokens * NUM_LAYERS * KV_DIM * 4) as f64 / 1024.0);
}
