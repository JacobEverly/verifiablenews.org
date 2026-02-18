import Link from "next/link";

export default function NotFound() {
  return (
    <div className="max-w-3xl mx-auto px-6 sm:px-8 py-32 text-center">
      <p className="text-7xl sm:text-8xl font-semibold text-sage-500/20 dark:text-sage-400/10 mb-6">
        404
      </p>
      <h1 className="text-2xl sm:text-3xl font-semibold text-zinc-900 dark:text-zinc-100 tracking-tight mb-3">
        Page not found
      </h1>
      <p className="text-base text-zinc-500 dark:text-zinc-500 mb-8 max-w-md mx-auto">
        The page you&apos;re looking for doesn&apos;t exist or has been moved.
      </p>
      <Link
        href="/"
        className="inline-flex items-center gap-2 text-sm text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500 underline underline-offset-3 decoration-sage-500/30 transition-colors"
      >
        Return to homepage
      </Link>
    </div>
  );
}
