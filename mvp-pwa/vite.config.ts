import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import basicSsl from '@vitejs/plugin-basic-ssl';
import { viteStaticCopy } from 'vite-plugin-static-copy';
import { VitePWA } from 'vite-plugin-pwa';

export default defineConfig(({ mode }) => {
  const useHttps = mode === 'mobile' || process.env.VITE_HTTPS === 'true';

  return {
    plugins: [
      react(),
      tailwindcss(),
      viteStaticCopy({
        targets: [
          {
            src: 'node_modules/onnxruntime-web/dist/*.wasm',
            dest: 'ort',
            rename: { stripBase: true },
          },
          {
            src: 'node_modules/onnxruntime-web/dist/*.mjs',
            dest: 'ort',
            rename: { stripBase: true },
          },
        ],
      }),
      VitePWA({
        registerType: 'autoUpdate',
        includeAssets: ['icon.svg'],
        manifest: {
          name: 'EPI Edge Guard',
          short_name: 'EPI Guard',
          description:
            'On-device construction PPE compliance monitoring with temporal hysteresis and LGPD facial anonymization',
          theme_color: '#0f172a',
          background_color: '#0f172a',
          display: 'standalone',
          icons: [
            {
              src: 'icon.svg',
              sizes: 'any',
              type: 'image/svg+xml',
              purpose: 'any',
            },
          ],
        },
        workbox: {
          globPatterns: ['**/*.{js,css,html,svg,png}'],
          runtimeCaching: [
            {
              urlPattern: ({ url }) =>
                url.pathname.startsWith('/ort/') || url.pathname.startsWith('/models/'),
              handler: 'CacheFirst',
              options: {
                cacheName: 'ort-and-models-cache',
                expiration: {
                  maxEntries: 30,
                  maxAgeSeconds: 60 * 60 * 24 * 30,
                },
              },
            },
          ],
        },
      }),
      ...(useHttps ? [basicSsl()] : []),
    ],
    optimizeDeps: {
      exclude: ['onnxruntime-web', 'onnxruntime-web/webgpu'],
    },
    server: {
      headers: {
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'require-corp',
      },
    },
    preview: {
      headers: {
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'require-corp',
      },
    },
  };
});
