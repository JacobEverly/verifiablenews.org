import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        serif: ["var(--font-serif)", "Georgia", "serif"],
        mono: ["var(--font-mono)", "monospace"],
      },
      colors: {
        // Everforest-inspired warm palette
        surface: {
          50: "#faf8f5",
          100: "#f0ece6",
          200: "#e0d9cf",
          800: "#2b2d2e",
          850: "#232526",
          900: "#1d1f21",
          950: "#161819",
        },
        sage: {
          400: "#a7c080",
          500: "#8da86e",
          600: "#7a9461",
        },
      },
    },
  },
  plugins: [],
};
export default config;
