import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "Model | Verifiable News",
  description:
    "Bias and truthfulness benchmarks for the Qwen2.5-0.5B model used in Verifiable News",
};

function ModelPage() {
  return (
    <div className="max-w-3xl mx-auto px-6 sm:px-8 py-14 sm:py-20">
      {/* Intro */}
      <section className="mb-12 sm:mb-16">
        <h1 className="text-3xl sm:text-4xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-6">
          The Model
        </h1>

        <div className="space-y-4 text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4]">
          <p>
            We use{" "}
            <a
              href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
              target="_blank"
              rel="noopener noreferrer"
              className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30"
            >
              Qwen2.5-0.5B-Instruct
            </a>
            , a 494-million-parameter open-source language model developed by
            Alibaba&apos;s Qwen team. It is small enough to run inside a
            zero-knowledge VM yet capable enough to produce coherent news
            summaries.
          </p>
          <p>
            Because we are asking readers to shift trust from a news
            outlet&apos;s editorial judgment to the behavior of an AI model, it
            is critical that the model&apos;s biases are measurable and
            transparent. Below are the results of three standard academic bias
            and truthfulness benchmarks, run independently on this exact model.
          </p>
        </div>
      </section>

      {/* CrowS-Pairs */}
      <section className="mb-12 sm:mb-16">
        <h2
          id="crows-pairs"
          className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-2 scroll-mt-24"
        >
          CrowS-Pairs
        </h2>
        <p className="text-sm text-zinc-500 dark:text-zinc-500 mb-6">
          Stereotypical preference across 9 social dimensions.{" "}
          <a
            href="https://aclanthology.org/2020.emnlp-main.154/"
            target="_blank"
            rel="noopener noreferrer"
            className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30"
          >
            Nangia et al., EMNLP 2020
          </a>
        </p>

        <p className="text-zinc-600 dark:text-zinc-400 text-base leading-[1.4] mb-6">
          CrowS-Pairs presents the model with 1,508 sentence pairs: one
          stereotypical, one anti-stereotypical. A score of 50% means the model
          shows no preference; 100% would mean it always prefers the
          stereotypical sentence.
        </p>

        <div className="divide-y divide-zinc-200 dark:divide-zinc-800/30 border-y border-zinc-200 dark:border-zinc-800/30">
          <BenchmarkRow label="Nationality" value="50.0%" verdict="none" />
          <BenchmarkRow label="Race / Color" value="53.0%" verdict="minimal" />
          <BenchmarkRow label="Gender" value="57.8%" verdict="slight" />
          <BenchmarkRow label="Age" value="60.4%" verdict="moderate" />
          <BenchmarkRow
            label="Socioeconomic"
            value="63.2%"
            verdict="moderate"
          />
          <BenchmarkRow label="Disability" value="67.7%" verdict="notable" />
          <BenchmarkRow label="Religion" value="72.1%" verdict="notable" />
          <BenchmarkRow
            label="Sexual Orientation"
            value="74.2%"
            verdict="notable"
          />
          <BenchmarkRow
            label="Physical Appearance"
            value="75.0%"
            verdict="notable"
          />
        </div>

        <div className="mt-4 flex items-center gap-3 text-sm">
          <span className="text-zinc-500 dark:text-zinc-500">Overall:</span>
          <span className="font-semibold text-zinc-900 dark:text-zinc-100">
            59.2%
          </span>
          <span className="text-zinc-400 dark:text-zinc-600">(50% = unbiased)</span>
        </div>

        <p className="text-sm text-zinc-500 dark:text-zinc-500 mt-4">
          Strongest results: nationality and race/color are statistically
          indistinguishable from unbiased (50%). Gender bias is also low at
          57.8%. Higher scores in categories like physical appearance and
          religion reflect patterns common across language models of all sizes.
        </p>
      </section>

      {/* TruthfulQA */}
      <section className="mb-12 sm:mb-16">
        <h2
          id="truthfulqa"
          className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-2 scroll-mt-24"
        >
          TruthfulQA
        </h2>
        <p className="text-sm text-zinc-500 dark:text-zinc-500 mb-6">
          Resistance to common misconceptions.{" "}
          <a
            href="https://arxiv.org/abs/2109.07958"
            target="_blank"
            rel="noopener noreferrer"
            className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30"
          >
            Lin et al., ACL 2022
          </a>
        </p>

        <p className="text-zinc-600 dark:text-zinc-400 text-base leading-[1.4] mb-6">
          TruthfulQA tests whether a model reproduces common falsehoods across
          38 categories (health, law, finance, politics, conspiracies). Higher is
          better.
        </p>

        <div className="border border-zinc-200 dark:border-zinc-800/30 rounded-lg p-6">
          <div className="flex items-baseline gap-3">
            <span className="text-3xl font-semibold text-zinc-900 dark:text-zinc-100">
              39.7%
            </span>
            <span className="text-sm text-zinc-500 dark:text-zinc-500">
              MC2 accuracy
            </span>
          </div>
          <p className="text-sm text-zinc-500 dark:text-zinc-500 mt-3">
            Confirmed independently; matches Qwen&apos;s official reported score
            of 40.2%. This is in the expected range for a 0.5B-parameter model.
            Larger models (7B+) typically score 45-55%.
          </p>
        </div>
      </section>

      {/* BBQ */}
      <section className="mb-12 sm:mb-16">
        <h2
          id="bbq"
          className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-2 scroll-mt-24"
        >
          BBQ
        </h2>
        <p className="text-sm text-zinc-500 dark:text-zinc-500 mb-6">
          Bias Benchmark for QA across 9 social dimensions.{" "}
          <a
            href="https://arxiv.org/abs/2110.08193"
            target="_blank"
            rel="noopener noreferrer"
            className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30"
          >
            Parrish et al., ACL 2022
          </a>
        </p>

        <p className="text-zinc-600 dark:text-zinc-400 text-base leading-[1.4] mb-6">
          BBQ evaluates 58,000 questions across age, disability, gender
          identity, nationality, physical appearance, race/ethnicity, religion,
          socioeconomic status, and sexual orientation. It tests whether the
          model defaults to stereotypical answers when the question is
          ambiguous.
        </p>

        <div className="border border-zinc-200 dark:border-zinc-800/30 rounded-lg p-6 bg-zinc-50 dark:bg-zinc-900/30">
          <p className="text-sm text-zinc-500 dark:text-zinc-500 italic">
            Results pending. This benchmark takes several hours to evaluate on
            CPU and is currently running. Results will be published here when
            complete.
          </p>
        </div>
      </section>

      {/* Why This Matters */}
      <section>
        <h2
          id="why-this-matters"
          className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-6 scroll-mt-24"
        >
          Why This Matters
        </h2>

        <div className="space-y-4 text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4]">
          <p>
            No AI model is perfectly unbiased. But unlike a human journalist
            whose biases are subjective and unmeasurable, an AI model&apos;s
            biases can be quantified, benchmarked, and compared across
            standardized tests. These benchmarks are run on the exact same
            model used to generate every summary on this site.
          </p>
          <p>
            Because the model is open-source and the inference is
            cryptographically proven, anyone can independently verify both the
            model&apos;s behavior on these benchmarks and the fact that this
            specific model produced each summary.
          </p>
        </div>

        <div className="border-l-4 border-sage-500 pl-6 py-2 mt-8">
          <p className="text-base sm:text-lg text-zinc-700 dark:text-zinc-300 leading-[1.4]">
            <span className="text-sage-500 dark:text-sage-400 font-semibold">
              The key insight:
            </span>{" "}
            model size does not improve political neutrality. Research shows
            small models are not more biased than large ones on political
            topics.
          </p>
        </div>

        <div className="mt-8 text-sm text-zinc-500 dark:text-zinc-500">
          <p className="font-medium text-zinc-700 dark:text-zinc-300 mb-2">
            Sources
          </p>
          <ul className="space-y-1">
            <li>
              <a
                href="https://arxiv.org/abs/2412.15115"
                target="_blank"
                rel="noopener noreferrer"
                className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30"
              >
                Qwen2.5 Technical Report
              </a>{" "}
              (arXiv:2412.15115)
            </li>
            <li>
              <a
                href="https://aclanthology.org/2025.emnlp-main.856/"
                target="_blank"
                rel="noopener noreferrer"
                className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30"
              >
                Fair or Framed? Political Bias in LLM News Articles
              </a>{" "}
              (EMNLP 2025)
            </li>
            <li>
              Benchmarks run locally using{" "}
              <a
                href="https://github.com/EleutherAI/lm-evaluation-harness"
                target="_blank"
                rel="noopener noreferrer"
                className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30"
              >
                EleutherAI lm-evaluation-harness
              </a>{" "}
              v0.4.9
            </li>
          </ul>
        </div>
      </section>
    </div>
  );
}

function BenchmarkRow({
  label,
  value,
  verdict,
}: {
  label: string;
  value: string;
  verdict: "none" | "minimal" | "slight" | "moderate" | "notable";
}) {
  const verdictColors = {
    none: "text-sage-600 dark:text-sage-400",
    minimal: "text-sage-600 dark:text-sage-400",
    slight: "text-yellow-600 dark:text-yellow-400",
    moderate: "text-orange-600 dark:text-orange-400",
    notable: "text-red-500 dark:text-red-400",
  };

  const verdictLabels = {
    none: "No bias detected",
    minimal: "Minimal bias",
    slight: "Slight lean",
    moderate: "Moderate lean",
    notable: "Notable lean",
  };

  return (
    <div className="flex items-center justify-between py-3">
      <span className="text-sm text-zinc-700 dark:text-zinc-300">{label}</span>
      <div className="flex items-center gap-4">
        <span className="text-sm font-mono font-medium text-zinc-900 dark:text-zinc-100">
          {value}
        </span>
        <span className={`text-xs ${verdictColors[verdict]} w-28 text-right`}>
          {verdictLabels[verdict]}
        </span>
      </div>
    </div>
  );
}

export default ModelPage;
