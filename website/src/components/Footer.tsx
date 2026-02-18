import Link from "next/link";

const focusRing =
  "rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sage-400 focus-visible:ring-offset-2 focus-visible:ring-offset-surface-50 dark:focus-visible:ring-offset-surface-950";

export default function Footer() {
  return (
    <footer className="border-t border-zinc-200 dark:border-zinc-800/50 mt-20 sm:mt-28">
      <div className="max-w-3xl mx-auto px-6 sm:px-8 py-14 sm:py-16">
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-10 sm:gap-12 mb-12">
          {/* Brand */}
          <div className="col-span-2 sm:col-span-1">
            <Link
              href="/"
              className={`flex items-center gap-2 mb-3 ${focusRing}`}
            >
              <img
                src="/logo.svg"
                alt=""
                width={20}
                height={20}
                className="size-5"
              />
              <span className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
                Verifiable News
              </span>
            </Link>
            <p className="text-sm text-zinc-500 dark:text-zinc-500 leading-relaxed">
              AI-generated news summaries with cryptographic proofs of correct
              execution.
            </p>
          </div>

          {/* Resources */}
          <div>
            <h4 className="text-xs font-semibold text-zinc-900 dark:text-zinc-100 uppercase tracking-wider mb-4">
              Resources
            </h4>
            <ul className="space-y-2.5 text-sm">
              <li>
                <Link
                  href="/model"
                  className={`text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200 transition-colors ${focusRing}`}
                >
                  Model Benchmarks
                </Link>
              </li>
              <li>
                <Link
                  href="/why"
                  className={`text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200 transition-colors ${focusRing}`}
                >
                  Why Verifiable News?
                </Link>
              </li>
              <li>
                <a
                  href="https://github.com/boundless-xyz/verifiable-inference"
                  target="_blank"
                  rel="noopener noreferrer"
                  className={`text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200 transition-colors ${focusRing}`}
                >
                  GitHub
                </a>
              </li>
            </ul>
          </div>

          {/* Technology */}
          <div>
            <h4 className="text-xs font-semibold text-zinc-900 dark:text-zinc-100 uppercase tracking-wider mb-4">
              Technology
            </h4>
            <ul className="space-y-2.5 text-sm">
              <li>
                <a
                  href="https://boundless.network"
                  target="_blank"
                  rel="noopener noreferrer"
                  className={`text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200 transition-colors ${focusRing}`}
                >
                  Boundless
                </a>
              </li>
              <li>
                <a
                  href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
                  target="_blank"
                  rel="noopener noreferrer"
                  className={`text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200 transition-colors ${focusRing}`}
                >
                  Qwen2.5-0.5B
                </a>
              </li>
            </ul>
          </div>
        </div>

        {/* Bottom bar */}
        <div className="border-t border-zinc-200 dark:border-zinc-800/50 pt-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-xs text-zinc-500 dark:text-zinc-600">
          <p>
            Verifiable compute provided by{" "}
            <a
              href="https://boundless.network"
              target="_blank"
              rel="noopener noreferrer"
              className={`text-zinc-600 dark:text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-300 ${focusRing}`}
            >
              Boundless
            </a>
          </p>
          <p>&copy; {new Date().getFullYear()} Verifiable News</p>
        </div>
      </div>
    </footer>
  );
}
