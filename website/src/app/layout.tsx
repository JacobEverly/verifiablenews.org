import type { Metadata, Viewport } from "next";
import { Source_Serif_4, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import Header from "@/components/Header";
import Footer from "@/components/Footer";
import ThemeProvider from "@/components/ThemeProvider";

const serif = Source_Serif_4({
  subsets: ["latin"],
  variable: "--font-serif",
  display: "swap",
});

const mono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Verifiable News",
  description:
    "AI-generated news summaries with cryptographic proofs of correct execution",
  metadataBase: new URL("https://verifiablenews.org"),
  openGraph: {
    title: "Verifiable News",
    description:
      "News you can verify, not just trust. AI summaries with cryptographic proofs.",
    url: "https://verifiablenews.org",
    type: "website",
    siteName: "Verifiable News",
  },
  twitter: {
    card: "summary",
    title: "Verifiable News",
    description:
      "News you can verify, not just trust. AI summaries with cryptographic proofs.",
  },
  icons: {
    icon: [
      { url: "/favicon.ico", sizes: "any" },
      { url: "/favicon-32.png", sizes: "32x32", type: "image/png" },
    ],
    apple: "/apple-touch-icon.png",
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`scroll-smooth ${serif.variable} ${mono.variable}`}
      suppressHydrationWarning
    >
      <body className="font-serif">
        <ThemeProvider>
          <a
            href="#main"
            className="sr-only focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-[100] focus:px-4 focus:py-2 focus:bg-surface-900 focus:text-zinc-100 focus:rounded-lg focus:ring-2 focus:ring-sage-400"
          >
            Skip to content
          </a>
          <div className="min-h-screen flex flex-col">
            <Header />
            <main id="main" className="flex-1">
              {children}
            </main>
            <Footer />
          </div>
        </ThemeProvider>
      </body>
    </html>
  );
}
