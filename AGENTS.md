# AGENTS.md

Technical map for coding agents working in `surface-lab` (MIT, zero-bundler WebGL2 + optional Python core).

## Run & Verify

- **Static studio (primary):** `python3 -m http.server 8765 -d effects/wheatpaste/web`
- **Python CLI + studio:** `uv run surface-lab studio --effect wheatpaste --port 8765`
- **Tests & lint:** `uv run pytest && uv run ruff check .`

## Web Studio (`effects/wheatpaste/web/`)

Pure ES modules + WebGL2. Bump `?v=` cache-busters in `index.html` and JS imports when changing modules.

- `index.html`: App shell, top bar, bottom tool dock, floating 3-tab inspector (`Layers`, `Paper`, `Stage`). `#aiStudioSection` stays hidden unless `/api/ai-status` responds on localhost.
- `styles.css`: Warm darkroom stage (`#0b0b0a`) and paper-cream (`#f1eee8`) active states. Note: `tests/test_surface_lab.py` bans `inset <n>px 0 0` and `border-left >= 2px` accent bars.
- `app.js`: State, layer stack (1 to 5), pointer/brush routing, camera orbit, Undo/Redo snapshots, exports, optional AI hooks.
- `presets.js`: In-browser solid-colour default paper sheets (`POSTER_LIBRARY`), aspect ratios, backdrops, and weathering presets.
- `gpu_state.js`: GPU-resident FBO brush engine (`u_tearArray` `TEXTURE_2D_ARRAY` RG8 x 5 slices, `pasteTex` RGBA8, `creaseTex` RG8, `tideTex` RG8, `blisterTex` RGBA8) with replayable stroke log.
- `mesh3d.js`: Tessellated 3D sheet mesh renderer, ortho/perspective camera, displacement, and GLSL fragment shader.
- `shaders/compose.js`: 2D orthographic / split / Z-layers / export shader pipeline.
- `shaders/surface_micro.js`: Shared GLSL surface functions (ink uptake, seams, lighting moods, torn deckle, ACES/Portra grading).
- `exporter.js`: 4K PNG and layered PSD browser exporters.
- `ui.js`: Sliders, tooltips, brush cursor ring, toasts.
- `state.js`: 2D sheet camera & physical doc dimensions (`420 × 560 mm`).

## Texture Units

| Unit | Uniform | Content |
| --- | --- | --- |
| 0 | `u_artArray` | 5 layer artwork slices |
| 1 | `u_backdropTex` | Concrete / brick / wood wall |
| 3 / 9 | `u_normalTex` / `u_heightTex` | Paper surface PBR maps |
| 4 | `u_tearArray` | 5 tear masks (`R`=tear, `G`=bevel/grain) |
| 5 / 6 / 7 / 11 | `u_pasteTex` / `u_creaseTex` / `u_tideTex` / `u_blisterTex` | Live brush FBOs |
| 8 / 10 | `u_noiseTex` / `u_fibreStripTex` | Tileable noise & torn paper strip |
| 12 / 13 | `u_glazeNormalTex` / `u_glazeHeightTex` | Brushed starch maps |

## Python Core (`src/surface_lab/`)

- `cli.py`: Local HTTP studio server + headless CLI (`gate1`, `ingest`, `apply`, `studio`).
- `surface_ingest.py` / `compositor.py` / `psd_writer.py`: Seamless PBR map extraction, linear-light compositor, RGB X/Y Displace `.psd` writer.
- `studio_ai.py`: Optional local `gemini-api` routes (not used on static hosting; reads `FAL_KEY` from env or `./.env` only).
- `mcp_server.py`: Optional stdio MCP server.
