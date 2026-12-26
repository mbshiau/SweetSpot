import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      // The FastAPI backend (see backend/README.md) runs on port 8000.
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
})
