import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: '127.0.0.1',
    port: 5173,
  },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: 'vendor-react',
              test: /[\\/]node_modules[\\/](react|react-dom|react-router|react-router-dom|scheduler)[\\/]/,
              priority: 20,
            },
            {
              name: 'vendor-recharts',
              test: /[\\/]node_modules[\\/](recharts|d3-|victory-vendor|es-toolkit|decimal\.js-light|internmap|@reduxjs|redux|reselect|immer)[\\/]/,
              priority: 15,
            },
            {
              name: 'vendor-utils',
              test: /[\\/]node_modules[\\/](axios|lucide-react)[\\/]/,
              priority: 10,
            },
          ],
        },
      },
    },
  },
});
