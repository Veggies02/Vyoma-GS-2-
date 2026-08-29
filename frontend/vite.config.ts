import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API and the WebSocket are proxied so the dashboard talks to a same-origin
// path in development. Without the proxy the browser would need CORS for every
// request and a hard-coded backend host in the client, which then has to be
// changed again for the demo machine.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
      "/ws": {
        target: "ws://127.0.0.1:8000",
        ws: true,
      },
    },
  },
});
