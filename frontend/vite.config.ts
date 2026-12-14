import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Local development: the gateway runs on :8000 (docker compose up, AUTH_MODE=off).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": "http://localhost:8000" },
  },
});
