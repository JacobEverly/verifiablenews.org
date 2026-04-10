import { getPredictionMarketDemo } from "@/lib/prediction-markets-data";
import {
  SectionHeading,
  ClaimBlock,
  StatCard,
  NarrativeCard,
  MetricPanel,
  MarketCaseCard,
  WorkflowCard,
  AnimatedSection,
  StaggerContainer,
  StaggerItem,
} from "@/components/prediction-markets";

export default function PredictionMarketsPage() {
  const demo = getPredictionMarketDemo();

  return (
    <div className="min-h-screen bg-surface-50 dark:bg-surface-950">
      <div className="max-w-5xl mx-auto px-6 sm:px-8 py-10 sm:py-14">
        {/* ── Hero ── */}
        <section className="grid gap-8 lg:grid-cols-[minmax(0,1.4fr)_minmax(320px,0.9fr)] lg:items-start">
          <StaggerContainer animateOnMount>
            <StaggerItem>
              <div className="inline-flex items-center gap-2 rounded-full border border-sage-200 dark:border-sage-800/40 px-3 py-1 text-[11px] font-medium uppercase tracking-[0.16em] text-sage-700 dark:text-sage-300">
                <span className="size-1.5 rounded-full bg-sage-500" />
                {demo.hero.eyebrow}
              </div>
            </StaggerItem>
            <StaggerItem>
              <h1 className="mt-4 text-4xl sm:text-5xl lg:text-6xl font-semibold tracking-tight leading-[1.05] text-zinc-900 dark:text-zinc-100 text-balance">
                {demo.hero.title}
              </h1>
            </StaggerItem>
            <StaggerItem>
              <p className="mt-5 max-w-3xl text-lg sm:text-xl leading-[1.45] text-zinc-600 dark:text-zinc-400">
                {demo.hero.subtitle}
              </p>
            </StaggerItem>
            <StaggerItem>
              <div className="mt-8 grid gap-4 sm:grid-cols-2">
                <ClaimBlock title="What this demo proves" items={demo.claims.proves} positive />
                <ClaimBlock title="What this demo does not prove" items={demo.claims.doesNotProve} />
              </div>
            </StaggerItem>
          </StaggerContainer>

          <StaggerContainer className="grid gap-3 sm:grid-cols-2 lg:grid-cols-1" animateOnMount>
            {demo.stats.map((stat) => (
              <StaggerItem key={stat.label}>
                <StatCard stat={stat} />
              </StaggerItem>
            ))}
          </StaggerContainer>
        </section>

        {/* ── Why operators should care ── */}
        <AnimatedSection id="why-now" className="mt-16">
          <SectionHeading
            eyebrow="Why operators should care"
            title="Current settlement systems still break where trust matters most"
            description="The point is not to replace every existing oracle immediately. The point is to give operators a stronger and more auditable path for the markets that already depend on explicit rules and named evidence."
          />
          <StaggerContainer className="mt-6 grid gap-4 lg:grid-cols-3">
            {demo.whyNow.map((card) => (
              <StaggerItem key={card.title}>
                <NarrativeCard card={card} />
              </StaggerItem>
            ))}
          </StaggerContainer>
        </AnimatedSection>

        {/* ── Benchmark ── */}
        <AnimatedSection id="benchmark" className="mt-16">
          <SectionHeading
            eyebrow="Benchmark-backed credibility"
            title="The current wedge is evidence-grounded reading, not open-ended oracle magic"
            description="The same model looks weak when it has to guess from market text alone and much stronger when it reads the same local settlement resources we recorded for the market."
          />

          <div className="mt-6 grid gap-4 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1.15fr)]">
            <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5">
              <p className="text-sm font-medium text-zinc-500 dark:text-zinc-500">
                {demo.benchmarks.evidenceLift.title}
              </p>
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                <MetricPanel
                  label={demo.benchmarks.evidenceLift.trackALabel}
                  value={demo.benchmarks.evidenceLift.trackAValue}
                  tone="muted"
                />
                <MetricPanel
                  label={demo.benchmarks.evidenceLift.trackBLabel}
                  value={demo.benchmarks.evidenceLift.trackBValue}
                  tone="positive"
                />
              </div>
              <p className="mt-4 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
                {demo.benchmarks.evidenceLift.body}
              </p>
              <div className="mt-5 rounded-xl border border-sage-200 dark:border-sage-800/40 bg-sage-50/70 dark:bg-sage-900/15 px-4 py-3">
                <p className="text-[11px] uppercase tracking-[0.16em] text-sage-700 dark:text-sage-300">
                  Current V1 lead model
                </p>
                <div className="mt-1 flex items-end justify-between gap-3">
                  <div>
                    <p className="text-xl font-semibold text-zinc-900 dark:text-zinc-100">
                      {demo.benchmarks.leadModel.name}
                    </p>
                    <p className="text-sm text-zinc-600 dark:text-zinc-400">
                      {demo.benchmarks.leadModel.verdict}
                    </p>
                  </div>
                  <div className="text-right text-sm text-zinc-600 dark:text-zinc-400">
                    <p>{demo.benchmarks.leadModel.proofCost} / proof</p>
                    <p>{demo.benchmarks.leadModel.stdin} StdIn</p>
                  </div>
                </div>
              </div>
            </div>

            <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5">
              <div className="overflow-x-auto">
                <table className="w-full min-w-[560px] text-left">
                  <thead>
                    <tr className="border-b border-zinc-200 dark:border-zinc-800/50 text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
                      <th className="pb-3 pr-4 font-medium">Model</th>
                      <th className="pb-3 pr-4 font-medium">Proof Cost</th>
                      <th className="pb-3 pr-4 font-medium">StdIn</th>
                      <th className="pb-3 pr-4 font-medium">Track B</th>
                      <th className="pb-3 pr-4 font-medium">False-YES</th>
                      <th className="pb-3 font-medium">Positioning</th>
                    </tr>
                  </thead>
                  <tbody>
                    {demo.benchmarks.leaderboard.map((row) => (
                      <tr
                        key={row.name}
                        className="border-b border-zinc-100 dark:border-zinc-800/30 text-sm last:border-b-0"
                      >
                        <td className="py-3 pr-4 font-medium text-zinc-900 dark:text-zinc-100">
                          {row.name}
                        </td>
                        <td className="py-3 pr-4 text-zinc-600 dark:text-zinc-400">
                          {row.proofCost}
                        </td>
                        <td className="py-3 pr-4 text-zinc-600 dark:text-zinc-400">
                          {row.stdin}
                        </td>
                        <td className="py-3 pr-4 text-zinc-600 dark:text-zinc-400">
                          {row.trackBBalancedAccuracy}
                        </td>
                        <td className="py-3 pr-4 text-zinc-600 dark:text-zinc-400">
                          {row.falseYesRate}
                        </td>
                        <td className="py-3 text-zinc-700 dark:text-zinc-300">
                          {row.positioning}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-5 rounded-xl border border-zinc-200 dark:border-zinc-800/50 bg-surface-50 dark:bg-surface-950 px-4 py-3">
                <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
                  Methodology caveats
                </p>
                <ul className="mt-3 space-y-2 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
                  {demo.benchmarks.methodology.map((item) => (
                    <li key={item} className="flex gap-2">
                      <span className="mt-2 size-1.5 shrink-0 rounded-full bg-sage-500" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </AnimatedSection>

        {/* ── Data provenance ── */}
        <AnimatedSection id="evidence" className="mt-16">
          <SectionHeading
            eyebrow="Data provenance"
            title="How evidence works in V1"
            description="The model is only as good as its inputs. V1 is explicit about where evidence comes from and what is not yet cryptographically proven."
          />
          <StaggerContainer className="mt-6 grid gap-4 lg:grid-cols-3">
            <StaggerItem>
              <div className="rounded-2xl border border-sage-200 dark:border-sage-800/40 bg-sage-50/70 dark:bg-sage-900/15 p-5 h-full">
                <p className="text-[11px] uppercase tracking-[0.16em] text-sage-700 dark:text-sage-300">
                  What V1 proves
                </p>
                <h3 className="mt-2 text-lg font-semibold text-zinc-900 dark:text-zinc-100">
                  Model execution integrity
                </h3>
                <p className="mt-3 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
                  The committed model processed the exact evidence packet supplied. The computation is deterministic, reproducible, and verified by ZK proof. No one can swap the model or tamper with the inference.
                </p>
              </div>
            </StaggerItem>
            <StaggerItem>
              <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5 h-full">
                <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
                  V1 trust assumption
                </p>
                <h3 className="mt-2 text-lg font-semibold text-zinc-900 dark:text-zinc-100">
                  Operator-assembled evidence
                </h3>
                <p className="mt-3 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
                  The operator assembles evidence packets from approved sources defined at market creation. V1 trusts the operator to provide honest source material — the same trust model that exists today, but now the inference step is verifiable.
                </p>
              </div>
            </StaggerItem>
            <StaggerItem>
              <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5 h-full">
                <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
                  On the roadmap
                </p>
                <h3 className="mt-2 text-lg font-semibold text-zinc-900 dark:text-zinc-100">
                  Cryptographic data provenance
                </h3>
                <p className="mt-3 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
                  Web proofs (zkTLS, Opacity, Reclaim) will attest that evidence was fetched from the claimed URL at the claimed time. This removes the operator trust assumption for data collection. Pure-ZK TLS is not yet production-ready, but economic-security alternatives exist today.
                </p>
              </div>
            </StaggerItem>
          </StaggerContainer>
        </AnimatedSection>

        {/* ── Market explorer ── */}
        <AnimatedSection id="markets" className="mt-16">
          <SectionHeading
            eyebrow="Market explorer"
            title="Real markets, real evidence, and honest misses"
            description="This path is credible because it works on many concrete markets, while still being explicit about where the current model misses and why escalation remains part of V1."
          />
          <StaggerContainer className="mt-6 grid gap-4 lg:grid-cols-2">
            {demo.cases.map((market) => (
              <StaggerItem key={market.question}>
                <MarketCaseCard market={market} />
              </StaggerItem>
            ))}
          </StaggerContainer>
        </AnimatedSection>

        {/* ── V1 product shape ── */}
        <AnimatedSection id="how-v1-works" className="mt-16">
          <SectionHeading
            eyebrow="V1 product shape"
            title="Constrain the problem before you automate it"
            description="The operator keeps control of the market definition and escalation policy. Boundless supplies the model-execution proof and the benchmark-backed confidence that this narrow workflow is worth integrating."
          />
          <StaggerContainer className="mt-6 grid gap-4 lg:grid-cols-5">
            {demo.workflow.map((step, index) => (
              <StaggerItem key={step.title}>
                <WorkflowCard index={index + 1} step={step} />
              </StaggerItem>
            ))}
          </StaggerContainer>
        </AnimatedSection>

        {/* ── Pilot shape ── */}
        <AnimatedSection id="pilot" className="mt-16">
          <SectionHeading
            eyebrow="Pilot shape"
            title="The first rollout should help the review team before it replaces them"
            description={demo.pilot.summary}
          />
          <div className="mt-6 grid gap-4 lg:grid-cols-[minmax(0,0.95fr)_minmax(0,1.05fr)]">
            <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5">
              <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
                Where to start
              </p>
              <ul className="mt-3 space-y-3 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
                {demo.pilot.scope.map((item) => (
                  <li key={item} className="flex gap-2">
                    <span className="mt-2 size-1.5 shrink-0 rounded-full bg-sage-500" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
            <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5">
              <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
                Integration shape
              </p>
              <ul className="mt-3 space-y-3 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
                {demo.pilot.integrationPoints.map((item) => (
                  <li key={item} className="flex gap-2">
                    <span className="mt-2 size-1.5 shrink-0 rounded-full bg-sage-500" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
              <div className="mt-5 rounded-xl border border-zinc-200 dark:border-zinc-800/50 bg-surface-50 dark:bg-surface-950 p-4">
                <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
                  Example settlement packet
                </p>
                <pre className="mt-3 overflow-x-auto text-[12px] leading-relaxed text-zinc-700 dark:text-zinc-300">
                  <code>{demo.pilot.samplePayload}</code>
                </pre>
              </div>
            </div>
          </div>
        </AnimatedSection>

        {/* ── Operator FAQ ── */}
        <AnimatedSection id="faq" className="mt-16">
          <SectionHeading
            eyebrow="Frequently asked"
            title="What operators want to know"
            description="Practical answers to the questions that come up first when evaluating settlement infrastructure."
          />
          <StaggerContainer className="mt-6 grid gap-4 lg:grid-cols-2">
            <StaggerItem>
              <FaqItem
                question="Which market families should we start with?"
                answer="Binary markets with named authoritative sources: election calls (AP, Fox, NBC), official data releases (BLS, BEA), rate decisions, and event confirmations. These have clear resolution criteria and bounded evidence sets — the strongest V1 fit."
              />
            </StaggerItem>
            <StaggerItem>
              <FaqItem
                question="What happens when the model is wrong?"
                answer="Low-confidence verdicts and policy-sensitive markets escalate to the operator's existing review path. V1 is designed as reviewer tooling first — it flags a recommended verdict with proof, not a final auto-settlement. The operator defines the confidence threshold and escalation policy per market family."
              />
            </StaggerItem>
            <StaggerItem>
              <FaqItem
                question="How does integration work?"
                answer="The settlement packet (verdict, proof receipt, evidence bundle hash) attaches to your existing review flow via API. No replacement of your current stack — Boundless sits alongside it. Start in reviewer-recommended mode, then gate auto-settlement behind operator-defined thresholds."
              />
            </StaggerItem>
            <StaggerItem>
              <FaqItem
                question="What is the resolution latency?"
                answer="Model inference takes seconds. ZK proof generation currently takes minutes, not hours. The settlement packet is available as soon as the proof completes. For markets with multi-hour or multi-day resolution windows, proof latency is not the bottleneck."
              />
            </StaggerItem>
            <StaggerItem>
              <FaqItem
                question="How does cost scale?"
                answer="Cost is per-resolution, not per-trade or per-market-day. A market that trades $500M in volume costs the same to settle as one that trades $5K. At platform scale, ZK settlement is cheaper than a dedicated operations team and eliminates the economic attack vectors that bond-based systems leave open."
              />
            </StaggerItem>
            <StaggerItem>
              <FaqItem
                question="What about source provenance?"
                answer="V1 trusts operator-assembled evidence packets — the same trust model you use today. The difference is that inference over that evidence is now verifiable. Cryptographic data provenance (web proofs via zkTLS) is on the roadmap and will remove this trust assumption for data collection."
              />
            </StaggerItem>
          </StaggerContainer>
        </AnimatedSection>

        {/* ── Methodology honesty ── */}
        <AnimatedSection id="methodology" className="mt-16">
          <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-6">
            <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
              Read this honestly
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              This page is a credibility artifact, not a proof that the full oracle problem is solved
            </h2>
            <p className="mt-3 max-w-3xl text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
              The strongest evidence on this page is the retrospective, evidence-backed benchmark
              on real resolved markets. The weakest part is still source provenance and broader
              hard-case coverage. That is why V1 should be framed as operator tooling plus
              constrained auto-settlement with escalation, not as universal autonomous resolution.
            </p>
          </div>
        </AnimatedSection>

        {/* ── CTA ── */}
        <AnimatedSection id="contact" className="mt-16">
          <div className="rounded-2xl border border-sage-200 dark:border-sage-800/40 bg-sage-50/70 dark:bg-sage-900/15 p-8 text-center">
            <p className="text-[11px] uppercase tracking-[0.16em] text-sage-700 dark:text-sage-300">
              Interested in a pilot?
            </p>
            <h2 className="mt-3 text-3xl sm:text-4xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
              Talk to us about verifiable settlement
            </h2>
            <p className="mx-auto mt-4 max-w-2xl text-base leading-relaxed text-zinc-600 dark:text-zinc-400">
              We are looking for prediction-market operators who want to pilot verifiable settlement
              on a constrained set of binary markets. Start in reviewer-recommended mode with your
              existing resolution workflow.
            </p>
            <div className="mt-8 flex flex-col sm:flex-row items-center justify-center gap-4">
              <a
                href="mailto:team@boundless.xyz?subject=Prediction%20Market%20Settlement%20Pilot"
                className="inline-flex items-center justify-center whitespace-nowrap rounded-full bg-zinc-900 px-6 py-3 text-sm font-medium text-white transition-colors hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-200"
              >
                Get in touch
              </a>
              <a
                href="#benchmark"
                className="inline-flex items-center justify-center whitespace-nowrap rounded-full border border-zinc-300 dark:border-zinc-700 px-6 py-3 text-sm font-medium text-zinc-700 dark:text-zinc-300 transition-colors hover:bg-zinc-100 dark:hover:bg-zinc-800"
              >
                Review the benchmark
              </a>
            </div>
          </div>
        </AnimatedSection>
      </div>
    </div>
  );
}

function FaqItem({ question, answer }: { question: string; answer: string }) {
  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5 h-full">
      <h3 className="text-base font-semibold text-zinc-900 dark:text-zinc-100">
        {question}
      </h3>
      <p className="mt-3 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
        {answer}
      </p>
    </div>
  );
}
