# Theta Aesthetic Explorer

**Same prompt (`"a flower"`). Same noise. Zero backpropagation. Only the model's weights move.**

👉 **[Try the live interactive 2D explorer](https://taruntomar122.github.io/theta-aesthetic-explorer/)** *(real `SD-Turbo` + `Theta-200M` weights evolved on 1× RTX A6000)*

---

## What is this?

Normally, to change an AI's art style, you change the prompt. Here we lock the prompt to `"a flower"` and lock the starting noise, then steer **only the model's weights**—with **zero backpropagation**.

Using [WeightSpace Labs' Theta](https://weightspacelabs.ai/theta/), we compress a small rank-4 LoRA (235k params) on `stabilityai/sd-turbo` into Theta's smooth latent space and evolve two contrasting aesthetics using Evolution Strategies + a CLIP ViT-L/14 judge:

- **Indian Kalamkari Block-Print** — CLIP score **`10.13 → 34.44`** (200 rounds, ~17 min on 1× A6000)
- **Japanese Anime · Studio Ghibli** — CLIP score **`13.20 → 35.16`** (200 rounds, ~17 min on 1× A6000)

The generator never sees the name of any country, artist, or style in its prompt.

### Evolution on `"a flower"` (Round 0 → Round 200)

![Indian Kalamkari evolution](docs/assets/indian_evolution.png)

![Japanese Anime Studio Ghibli evolution](docs/assets/anime_evolution.png)

### Zero-Shot Transfer to Unseen Subjects (Bird, House, Mountain, Teapot)

Both weight deltas were evolved **exclusively on `"a flower"`**. Applying those exact deltas with zero extra training to `"a bird"`, `"a house"`, `"a mountain landscape"`, and `"a teapot"` transfers each aesthetic cleanly across every subject:

![Zero-shot OOD transfer grid](docs/assets/ood_grid.png)

---

## How it works

1. **Compress a LoRA with Theta** — Attach a rank-4 LoRA (235k weights across UNet decoder cross-attention) to `stabilityai/sd-turbo` and map it through Theta's latent space (`w = w₀ + dec(z) − dec(z₀)`).
2. **Elitist Evolution Strategies (no backprop)** — Each round (~5s on an A6000) spawns 16 nudged weight candidates in latent space, decodes them in one pass, and renders 16 paintings of `"a flower"` from the exact same noise.
3. **Score & step** — `openai/clip-vit-large-patch14` scores each image against the target aesthetic; top-2 elite pull and rollback keep evolution climbing cleanly.
4. **Explore the 2D plane** — Sweep `z(α, β) = z₀ + α·Δz_indian + β·Δz_anime` across a 6×6 grid (23s on an A6000) and package everything into one standalone interactive HTML page.

---

## Quick start

```bash
# Install
uv sync

# Local CPU preview (~30s with tiny random models)
uv run python sd_sweep_2d.py --dry-run --out runs/dry-sd-explorer

# Run tests (80 tests)
uv run pytest
```

## Run on a single GPU (A6000 / H100, ~3.7 GiB VRAM)

```bash
# 1. Evolve two aesthetics on "a flower" (200 rounds, ~17 min each)
uv run python sd_theta_ttt.py --style indian --space theta --rounds 200 --run-dir runs/sd1-indian-theta
uv run python sd_theta_ttt.py --style anime  --space theta --rounds 200 --run-dir runs/sd3-anime-theta

# 2. Build the 2D explorer + zero-shot OOD grid (~25s)
uv run python sd_sweep_2d.py \
  --runs indian=runs/sd1-indian-theta anime=runs/sd3-anime-theta \
  --out runs/sd-final-explorer \
  --repo-url https://github.com/TarunTomar122/theta-aesthetic-explorer
```
