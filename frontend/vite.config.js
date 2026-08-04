import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': { target: 'http://localhost:8000', changeOrigin: true } },
  },
  preview: {
    port: 4173,
    // Fail rather than drift. A busy port silently moves the dev server to
    // 5174, which is harmless while developing and not while demonstrating:
    // `make demo` prints a URL, and a URL that is quietly wrong is worse than
    // a server that refuses to start.
    strictPort: true,
    // Vite defaults preview.proxy to server.proxy, so this is the same rule
    // stated explicitly -- the demo path should not depend on a default that
    // is easy to change without noticing.
    proxy: { '/api': { target: 'http://localhost:8000', changeOrigin: true } },
  },
})
