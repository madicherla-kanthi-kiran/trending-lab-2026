# Deployment config examples

These are **examples**, not active configuration. Copy one to the repository
root (dropping the `.example` suffix) only when that host is actually chosen,
and adjust names/paths first. This is a stdlib-only library with no HTTP
server: static-host examples only fit a future frontend/docs site, and a
web-service config only fits once a real server entrypoint exists.

| File | Host | Copy to |
| --- | --- | --- |
| `vercel.json.example` | Vercel (static) | `vercel.json` |
| `netlify.toml.example` | Netlify (static) | `netlify.toml` |
| `cloudflare-pages.wrangler.toml.example` | Cloudflare Pages | `wrangler.toml` |
| `render.yaml.example` | Render | `render.yaml` |
| `github-actions-deploy.yml.example` | GitHub Actions | `.github/workflows/deploy.yml` |

See `docs/DEPLOY.md` for which of these actually fits this project.
No file here contains a secret; provider tokens belong in the host's
environment settings or GitHub Actions secrets, never in the repo.
