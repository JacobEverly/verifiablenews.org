import type { Metadata } from "next";
import type { ReactNode } from "react";
export const metadata: Metadata = {
  title: "Why? | Verifiable News",
};

function WhyPage() {
  return (
    <div className="max-w-3xl mx-auto px-6 sm:px-8 py-14 sm:py-20">
      {/* The Problem */}
      <section className="mb-12 sm:mb-16">
        <h2 id="the-problem" className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-6 scroll-mt-24">
          The Problem
        </h2>

        <div className="space-y-8">
          <div>
            <h3 className="text-lg sm:text-xl font-semibold text-zinc-900 dark:text-zinc-100 mb-3">
              Every news outlet has a perspective
            </h3>
            <p className="text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4]">
              Media bias is pervasive and hard to detect. Every outlet has
              editorial perspective baked into its framing, word choice, story
              selection, and emphasis. Readers either don&#x2019;t notice the bias
              or have no systematic way to strip it out. Existing
              &ldquo;bias checkers&rdquo; are themselves opinionated &#x2013; who
              checks the checker?
            </p>
          </div>

          <div>
            <h3 className="text-lg sm:text-xl font-semibold text-zinc-900 dark:text-zinc-100 mb-3">
              AI summaries are just another black box
            </h3>
            <p className="text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4]">
              When an AI tool claims to summarize or &ldquo;de-bias&rdquo; an
              article, there&#x2019;s no way to verify what actually happened. Was
              the claimed model actually used? Were the inputs tampered with?
              Did the operator quietly edit the output before showing it to you?
              You&#x2019;re just trusting a different black box.
            </p>
          </div>

          <div className="border-l-4 border-sage-500 pl-6 py-2">
            <p className="text-lg sm:text-xl font-medium text-zinc-900 dark:text-zinc-100 leading-[1.4]">
              There is no mechanism for a reader to verify that a specific AI
              model processed a specific article and produced a specific output
              &#x2013; without trusting the operator.
            </p>
          </div>
        </div>
      </section>

      {/* How We Solve It */}
      <section className="mb-12 sm:mb-16">
        <h2 id="how-we-solve-it" className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-6 scroll-mt-24">
          How We Solve It
        </h2>

        <div className="space-y-6">
          <p className="text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4]">
            We run a real AI model &#x2013; <a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct" target="_blank" rel="noopener noreferrer" className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30">Qwen2.5-0.5B</a>, a 494-million-parameter
            language model &#x2013; inside a special kind of virtual machine that
            records every computation it performs. Think of it like a security
            camera for math: the VM watches every single step the model takes,
            billions of operations in total, and produces a compact
            cryptographic proof of the entire run.
          </p>

          <p className="text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4]">
            That proof locks in three things. The article text that went in is
            fingerprinted with a cryptographic hash &#x2013; change even one
            character, and the proof won&#x2019;t match. The model&#x2019;s identity
            is baked into the proof itself, so you can confirm exactly which
            model was used. And the summary you see on screen is committed as
            the proof&#x2019;s output, byte for byte.
          </p>

          <p className="text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4]">
            The result: nobody &#x2013; not even us &#x2013; can change the output after the
            fact without invalidating the proof. Anyone can verify it
            independently, in milliseconds.
          </p>

          <div className="border-l-4 border-sage-500 pl-6 py-2 mt-8">
            <p className="text-base sm:text-lg text-zinc-700 dark:text-zinc-300 leading-[1.4]">
              <span className="text-sage-500 dark:text-sage-400 font-semibold">The shift:</span>{" "}
              instead of asking you to trust this website, we give you a
              mathematical proof you can check yourself. Trust moves from
              &ldquo;believe us&rdquo; to &ldquo;verify it.&rdquo;
            </p>
          </div>
        </div>
      </section>

      {/* What the Proof Means */}
      <section className="mb-12 sm:mb-16">
        <h2 id="what-the-proof-means" className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-6 scroll-mt-24">
          What the Proof Means
        </h2>

        <p className="text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4] mb-6">
          Cryptographic proofs are powerful, but they aren&#x2019;t magic. Here is
          exactly what this proof does and does not guarantee.
        </p>

        <div className="border-t border-zinc-200 dark:border-zinc-800/30 pt-6 grid grid-cols-1 sm:grid-cols-2 gap-x-12 gap-y-8">
          {/* Guaranteed */}
          <div>
            <h3 className="text-base font-semibold text-sage-600 dark:text-sage-400 mb-5 flex items-center gap-2">
              <svg
                className="size-5" aria-hidden="true"
                fill="none"
                viewBox="0 0 24 24"
                strokeWidth={2}
                stroke="currentColor"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
                />
              </svg>
              Guaranteed
            </h3>
            <ul className="space-y-4 text-sm text-zinc-700 dark:text-zinc-300 leading-[1.4]">
              <li className="flex items-start gap-2.5">
                <span className="mt-1.5 size-1.5 rounded-full bg-sage-500 shrink-0" />
                <span>
                  <span className="font-medium text-zinc-900 dark:text-zinc-100">
                    Model identity
                  </span>{" "}
                  -- the claimed model was the model that actually ran
                </span>
              </li>
              <li className="flex items-start gap-2.5">
                <span className="mt-1.5 size-1.5 rounded-full bg-sage-500 shrink-0" />
                <span>
                  <span className="font-medium text-zinc-900 dark:text-zinc-100">
                    Input integrity
                  </span>{" "}
                  -- the article text fed in matches the hash committed in the
                  proof
                </span>
              </li>
              <li className="flex items-start gap-2.5">
                <span className="mt-1.5 size-1.5 rounded-full bg-sage-500 shrink-0" />
                <span>
                  <span className="font-medium text-zinc-900 dark:text-zinc-100">
                    Output integrity
                  </span>{" "}
                  -- the summary displayed is exactly what the model produced
                </span>
              </li>
              <li className="flex items-start gap-2.5">
                <span className="mt-1.5 size-1.5 rounded-full bg-sage-500 shrink-0" />
                <span>
                  <span className="font-medium text-zinc-900 dark:text-zinc-100">
                    No tampering
                  </span>{" "}
                  -- no one edited the output between model and display
                </span>
              </li>
            </ul>
          </div>

          {/* Not Guaranteed */}
          <div>
            <h3 className="text-base font-semibold text-zinc-500 dark:text-zinc-400 mb-5 flex items-center gap-2">
              <svg
                className="size-5" aria-hidden="true"
                fill="none"
                viewBox="0 0 24 24"
                strokeWidth={2}
                stroke="currentColor"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z"
                />
              </svg>
              Not guaranteed
            </h3>
            <ul className="space-y-4 text-sm text-zinc-600 dark:text-zinc-400 leading-[1.4]">
              <li className="flex items-start gap-2.5">
                <span className="mt-1.5 size-1.5 rounded-full bg-zinc-400 dark:bg-zinc-600 shrink-0" />
                <span>
                  <span className="font-medium text-zinc-700 dark:text-zinc-300">
                    Factual accuracy
                  </span>{" "}
                  -- the model can still hallucinate or make mistakes
                </span>
              </li>
              <li className="flex items-start gap-2.5">
                <span className="mt-1.5 size-1.5 rounded-full bg-zinc-400 dark:bg-zinc-600 shrink-0" />
                <span>
                  <span className="font-medium text-zinc-700 dark:text-zinc-300">
                    True objectivity
                  </span>{" "}
                  -- bias is subjective; the model&#x2019;s bias reduction is
                  best-effort
                </span>
              </li>
              <li className="flex items-start gap-2.5">
                <span className="mt-1.5 size-1.5 rounded-full bg-zinc-400 dark:bg-zinc-600 shrink-0" />
                <span>
                  <span className="font-medium text-zinc-700 dark:text-zinc-300">
                    Source authenticity
                  </span>{" "}
                  -- we hash the article we fetched, not necessarily what the
                  outlet originally published
                </span>
              </li>
            </ul>
          </div>
        </div>
      </section>

      {/* Technical Details */}
      <section>
        <h2 id="technical-details" className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-6 scroll-mt-24">
          Technical Details
        </h2>

        <p className="text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4] mb-8">
          Verified inference is computationally expensive &#x2013; this is the cost of
          cryptographic guarantees.
        </p>

        <div className="divide-y divide-zinc-200 dark:divide-zinc-800/30">
          <DetailRow label="Model" value={<><a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct" target="_blank" rel="noopener noreferrer" className="text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-2 decoration-sage-500/30">Qwen2.5-0.5B-Instruct</a> (494M params)</>} />
          <DetailRow label="VM" value="Boundless (RISC-V based zero-knowledge VM)" />
          <DetailRow
            label="Optimization"
            value="Freivalds algorithm (~3.8x speedup)"
          />
          <DetailRow
            label="Cost"
            value="~147B cycles per summary (240 in + 100 out tokens)"
          />
          <DetailRow label="Execution" value="~22 minutes per summary" />
          <DetailRow
            label="Verification"
            value="STARK proof, verifiable in milliseconds"
          />
        </div>
      </section>
    </div>
  );
}

function DetailRow({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex flex-col sm:flex-row sm:items-center gap-1 sm:gap-0 py-3.5">
      <span className="text-sm font-medium text-sage-500 dark:text-sage-400 sm:w-36 shrink-0">
        {label}
      </span>
      <span className="text-sm text-zinc-700 dark:text-zinc-300">{value}</span>
    </div>
  );
}

export default WhyPage;
