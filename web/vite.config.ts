import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { port: 5180, proxy: { "/api": "http://127.0.0.1:8080" } },
});
