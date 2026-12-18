import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the dashboard runs on :5173 and forwards API calls to FastAPI on :8000.
// In production FastAPI serves the built files from frontend/dist on the same origin.
const API = process.env.VITE_API_TARGET || 'http://localhost:8000'
const paths = ['/health', '/predict', '/feedback', '/models', '/monitoring', '/retraining', '/evaluation', '/docs', '/openapi.json']

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: Object.fromEntries(paths.map((p) => [p, { target: API, changeOrigin: true }])) },
})
