import Link from "next/link";

export default function Footer() {
  return (
    <footer className="border-t border-zinc-800 bg-zinc-950 mt-16">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="text-sm text-zinc-500">
            Verifiable AI News — Powered by{" "}
            <a
              href="https://boundless.xyz"
              target="_blank"
              rel="noopener noreferrer"
              className="text-zinc-400 hover:text-zinc-200 transition-colors"
            >
              Boundless
            </a>
          </div>
          <div className="flex items-center gap-6">
            <Link
              href="/about"
              className="text-sm text-zinc-500 hover:text-zinc-300 transition-colors"
            >
              About
            </Link>
            <a
              href="https://github.com/boundless-xyz/verifiable-inference"
              target="_blank"
              rel="noopener noreferrer"
              className="text-sm text-zinc-500 hover:text-zinc-300 transition-colors"
            >
              GitHub
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
}
