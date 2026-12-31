import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tsconfigPaths from "vite-tsconfig-paths";
// The development server serves the interface only; the review service owns the API,
// the socket and both screenshot directories, so all four are forwarded to it.
const apiTarget = process.env.VITE_API_TARGET || 'http://127.0.0.1:8001';
const wsTarget = apiTarget.replace(/^http/, 'ws');
export default defineConfig(({ command }) => ({
    build: {
        sourcemap: 'hidden',
    },
    plugins: [
        react({
            babel: {
                plugins: command === 'serve' ? ['react-dev-locator'] : [],
            },
        }),
        tsconfigPaths()
    ],
    server: {
        proxy: {
            '/api': apiTarget,
            '/ws': { target: wsTarget, ws: true },
            '/screenshots': apiTarget,
            '/annotated-screenshots': apiTarget,
        }
    }
}));
