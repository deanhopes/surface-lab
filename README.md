# surface-lab

An open-source, browser-based physical wheatpaste poster studio built with pure ES modules and WebGL2 (zero bundler, zero external JS libraries). Licensed under MIT for personal or commercial use, modification, and remixing.

- **Live demo:** https://surface-lab-seven.vercel.app
- **Source:** https://github.com/deanhopes/surface-lab

## What it does

- **5-layer 3D poster stack:** Stack up to 5 solid-colour sheets or upload/drag-and-drop your own artwork, reorder, hide, scale, rotate, and position each layer independently.
- **Live GPU brushes:** Paint tears, heals, air blisters, wet starch paste, and tension creases directly onto 1024px WebGL2 FBO textures (`RG8`/`RGBA8`).
- **Physical shading:** Tessellated 3D displacement mesh with ortho-to-perspective orbit, heightfield wrinkle self-shadowing, raking light gimbal, 4 lighting moods, 4 weathering presets (`Fresh`, `Settled`, `Blistered`, `Dirty`), and 3 realistic wall backdrops.
- **Exports:** Export 4K PNG composites, layered PSDs, or recorded video clips directly from the browser.
- **Optional Python backend:** `src/surface_lab/` provides headless PBR map extraction (Albedo, 16-bit Height, RGB X/Y Photoshop Displace `.psd`, Normal, Roughness) plus optional local `gemini-api` studio routes. On static hosting (e.g. Vercel), backend-only AI controls hide automatically.

## Run locally

### Static browser studio (zero dependencies)

```bash
python3 -m http.server 8765 -d effects/wheatpaste/web
```

Open `http://localhost:8765`. Click the upload icon on any layer row (or drag an image onto the canvas) to paste your own posters.

### Full Python CLI + tests (optional)

```bash
uv sync
uv run pytest
uv run ruff check .
uv run surface-lab studio --effect wheatpaste --port 8765
```

## Deploy for free (Vercel)

1. Import this repository in Vercel.
2. Vercel reads `vercel.json` automatically (`outputDirectory: effects/wheatpaste/web`, no build command, no environment variables or API keys required).
3. Click Deploy.

## Remix with an AI coding agent

This repo is stripped down so you can clone it, point Claude Code, Codex, or Antigravity at it, and change whatever you want:

```bash
git clone https://github.com/deanhopes/surface-lab.git
cd surface-lab
```

Start your agent in the repo root and ask it to read `AGENTS.md` first. Example prompts:

- *"Read AGENTS.md and add a new solid-colour paper stock preset."*
- *"Replace the tear brush stamp in `gpu_state.js` with a directional grain-aligned split."*
- *"Add a halftone screen toggle back to the Layers tab."*

## Status

Archived prototype shared as-is under the MIT License. Built by [Dean Hope](https://deanhopes.com) ([@deanxhope](https://x.com/deanxhope)).
