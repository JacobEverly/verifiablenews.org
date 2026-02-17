use methods::{INFERENCE_ELF, INFERENCE_ID};
use risc0_zkvm::{default_executor, default_prover, ExecutorEnv};
use std::time::Instant;

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::filter::EnvFilter::from_default_env())
        .init();

    // 100-token input sequence for SmolLM2-135M (GPT2 BPE tokenizer)
    // Text: "The quick brown fox jumps over the lazy dog. Once upon a time in a
    //        land far far away there lived a young prince who dreamed of adventure.
    //        The sun was setting behind the mountains when the travelers arrived at
    //        the small village. They had been walking for days and their feet were
    //        sore but their spirits remained high. The eldest among them, a wise old
    //        woman, spoke softly, saying, we must continue our journey before night.
    //        The path ahead is long and full of danger, but together we"
    let all_tokens: Vec<u32> = vec![
        504, 2365, 6354, 16438, 27003, 690, 260, 23790, 2767, 30,
        4027, 1980, 253, 655, 281, 253, 1666, 1869, 1869, 2025,
        665, 4161, 253, 1805, 21353, 617, 25861, 2520, 282, 6903,
        30, 378, 2388, 436, 4054, 2893, 260, 8718, 645, 260,
        17935, 6612, 418, 260, 1165, 6560, 30, 1069, 761, 719,
        6139, 327, 2009, 284, 480, 3282, 592, 14501, 564, 480,
        12687, 5502, 904, 30, 378, 30309, 1486, 601, 28, 253,
        9357, 1573, 4166, 28, 9772, 28099, 28, 4976, 28, 392,
        1251, 2475, 653, 3444, 1092, 3163, 30, 378, 2050, 5976,
        314, 986, 284, 2073, 282, 7741, 28, 564, 1592, 392,
    ];

    // Parse --tokens N to control how many tokens to process (default: all 100)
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

    println!("=== Verifiable LLM Inference ===");
    println!("Model: SmolLM2-135M (LlamaForCausalLM, 30 layers, 135M params)");
    println!("Quantization: W8A32 (i8 weights, i32 activations)");
    println!("Input: {} tokens", num_tokens);

    // --- Phase 1: Execute (generates trace) ---
    println!("\n--- Phase 1: Execution ---");
    println!("Running full Llama forward pass ({} tokens, 30 layers) inside R0VM...", num_tokens);

    let env = ExecutorEnv::builder()
        .write(&input_tokens)
        .unwrap()
        .build()
        .unwrap();

    let start = Instant::now();
    let executor = default_executor();
    let session = executor.execute(env, INFERENCE_ELF).unwrap();
    let exec_time = start.elapsed();

    let (in_toks, out_tok, profile): (Vec<u32>, u32, Vec<u64>) = session.journal.decode().unwrap();

    println!("\nExecution Trace Generated:");
    println!("  Input tokens:  {} tokens", in_toks.len());
    println!("  Output token:  {} (predicted next token)", out_tok);
    println!("  Segments:      {}", session.segments.len());
    let total_cycles: u64 = session.segments.iter().map(|s| s.cycles as u64).sum();
    println!("  Total cycles:  {:>12}", total_cycles);
    println!("  Exec time:     {:?}", exec_time);
    println!("  Journal size:  {} bytes", session.journal.bytes.len());

    // --- Cycle-Count Profiling Breakdown ---
    if profile.len() >= 33 {
        let profiled_total: u64 = profile.iter().sum();
        let layer_total: u64 = profile[1..=30].iter().sum();

        println!("\n--- Cycle-Count Profiling ---");
        println!("  {:22} {:>14}  {:>6}", "Section", "Cycles", "% Tot");
        println!("  {:22} {:>14}  {:>6}", "----------------------", "--------------", "------");
        println!("  {:22} {:>14}  {:>5.1}%", "Embedding",
                 profile[0], profile[0] as f64 / profiled_total as f64 * 100.0);
        println!("  {:22} {:>14}  {:>5.1}%", "Layers (total)",
                 layer_total, layer_total as f64 / profiled_total as f64 * 100.0);
        for i in 0..30 {
            println!("    {:20} {:>14}  {:>5.1}%",
                     format!("Layer {}", i), profile[i + 1],
                     profile[i + 1] as f64 / profiled_total as f64 * 100.0);
        }
        println!("  {:22} {:>14}  {:>5.1}%", "Final Norm",
                 profile[31], profile[31] as f64 / profiled_total as f64 * 100.0);
        println!("  {:22} {:>14}  {:>5.1}%", "Logits (argmax)",
                 profile[32], profile[32] as f64 / profiled_total as f64 * 100.0);
        println!("  {:22} {:>14}", "----------------------", "--------------");
        println!("  {:22} {:>14}", "Profiled Total", profiled_total);
        println!("  {:22} {:>14}", "Segment Total", total_cycles);

        // Per-token averages
        let tokens = in_toks.len() as u64;
        if tokens > 0 {
            println!("\n  Per-token averages ({} tokens):", tokens);
            println!("    Embedding:  {:>12} cycles/token", profile[0] / tokens);
            println!("    All layers: {:>12} cycles/token", layer_total / tokens);
            println!("    Per layer:  {:>12} cycles/token", layer_total / tokens / 30);
        }
    }

    // --- Phase 2: Prove (slow, generates ZK proof) ---
    let do_prove = std::env::args().any(|a| a == "--prove");
    if do_prove {
        println!("\n--- Phase 2: ZK Proof Generation ---");
        println!("Generating STARK proof of correct inference execution...");

        let env2 = ExecutorEnv::builder()
            .write(&input_tokens)
            .unwrap()
            .build()
            .unwrap();

        let start = Instant::now();
        let prover = default_prover();
        let prove_info = prover.prove(env2, INFERENCE_ELF).unwrap();
        let prove_time = start.elapsed();

        let receipt = prove_info.receipt;
        receipt.verify(INFERENCE_ID).unwrap();

        let (proven_in, proven_out, _): (Vec<u32>, u32, Vec<u64>) = receipt.journal.decode().unwrap();

        println!("\nProof Generated and Verified:");
        println!("  Proven input:  {} tokens", proven_in.len());
        println!("  Proven output: {}", proven_out);
        println!("  Prove time:    {:?}", prove_time);
        println!("  Receipt journal: {} bytes", receipt.journal.bytes.len());
        println!("\n  The ZK proof cryptographically attests that:");
        println!("  - SmolLM2-135M was executed correctly on {} input tokens", proven_in.len());
        println!("  - Predicted next token: {}", proven_out);
        println!("  - No computation was tampered with");
    } else {
        println!("\n(Run with --prove to generate a ZK proof. This will take longer.)");
    }

    println!("\n=== Summary ===");
    println!("Successfully ran SmolLM2-135M (135M params, 30 layers) on {} tokens inside R0VM.", num_tokens);
    println!("Architecture: LlamaForCausalLM with GQA (9 Q-heads, 3 KV-heads), W8A32 quantization.");
    println!("KV cache: {} positions x 30 layers x 192 dims x 4 bytes = {:.1} KB",
             num_tokens, (num_tokens * 30 * 192 * 4) as f64 / 1024.0);
    println!("\nFor pprof flame graph (use small token count):");
    println!("  RISC0_PPROF_OUT=./profile.pb RISC0_DEV_MODE=1 cargo run --release --bin host -- --tokens 3");
    println!("  go tool pprof -http=:8080 profile.pb");
}
