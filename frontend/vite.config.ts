import { defineConfig } from "vite";
import preact from "@preact/preset-vite";

export default defineConfig({
  plugins: [preact()],
  server: { port: 5173, proxy: { "/api": { target: "http://127.0.0.1:8600", changeOrigin: true } } },
  preview: { proxy: { "/api": { target: "http://127.0.0.1:8600", changeOrigin: true } } },
  build: { target: "es2022", outDir: "dist", assetsInlineLimit: 0, modulePreload: { polyfill: false }, cssCodeSplit: true },
});
