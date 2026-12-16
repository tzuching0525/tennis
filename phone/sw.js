// Offline support. The app's own files: network first (so an update shows up
// as soon as there is a connection), the saved copy when offline. The pose
// model and MediaPipe's code from the CDN: saved on first use, then served
// from the phone (they are large and their URLs are versioned).

const VERSION = 'tennis-phone-v12';
const APP_FILES = [
  './', 'index.html', 'app.css', 'app.js', 'manifest.webmanifest',
  'core/analysis.js', 'core/learned-model.js', 'core/live.js', 'core/pose-engine.js', 'core/scoring.js',
  'core/sound.js', 'core/ball.js', 'core/ball-net.js', 'core/github.js',
  'icons/icon-180.png', 'icons/icon-192.png', 'icons/icon-512.png',
];
const CDN_HOSTS = ['cdn.jsdelivr.net', 'storage.googleapis.com'];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(VERSION).then((c) => c.addAll(APP_FILES)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== VERSION).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET' || req.headers.has('range')) return;
  const url = new URL(req.url);
  if (CDN_HOSTS.includes(url.hostname)) {
    event.respondWith(
      caches.match(req).then((hit) => hit || fetch(req).then((res) => {
        if (res.ok) {
          const copy = res.clone();
          caches.open(VERSION).then((c) => c.put(req, copy));
        }
        return res;
      })),
    );
  } else if (url.origin === self.location.origin) {
    event.respondWith(
      fetch(req).then((res) => {
        if (res.ok && !url.search) {
          const copy = res.clone();
          caches.open(VERSION).then((c) => c.put(req, copy));
        }
        return res;
      }).catch(() => caches.match(req, { ignoreSearch: true })),
    );
  }
});
