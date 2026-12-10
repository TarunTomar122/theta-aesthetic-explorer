# Theta Aesthetic Explorer

**Same prompt every time. Zero backpropagation. Only the model's weights move.**

👉 **[Try the live 7B multi-culture explorer](https://taruntomar122.github.io/theta-aesthetic-explorer/)** *(real `Qwen2.5-Coder-7B-Instruct` + `Theta-200M` weights evolved overnight on 1× RTX A6000)*

---

## What is this?

Normally, to change an AI's art style, you change the prompt. Here we lock the prompt to a neutral flower description and steer the **model's weights** instead—with **zero backpropagation**.

Using [WeightSpace Labs' Theta](https://weightspacelabs.ai/theta/), we compress a small rank-4 LoRA on `Qwen2.5-Coder-7B-Instruct` into Theta's smooth latent space and evolve four distinct cultural design aesthetics—**Indian Block-Print / Kalamkari**, **Japanese Sumi-e Ink Wash**, **Moroccan Zellige Mosaic**, and **Dutch Delft Blue Porcelain**—using only a local VLM judge (`Qwen2.5-VL-7B-Instruct`). The code model never sees the name of any country or style.

## Real 7B Results (1× RTX A6000, 30 rounds, matched KL `0.03`)

| Cultural Aesthetic | Theta Best (0–10) | Theta Peak Centre | Raw LoRA Control Best | Notes |
|---|---:|---:|---:|---|
| **Indian Block-Print / Kalamkari** | **6.90** | 2.92 | 4.65 | Bold crimson spiral lotus with ink outlines & framed border |
| **Japanese Sumi-e Ink Wash** | **5.36** | 2.73 | 4.11 | Theta kept JS fail rate at 6–22% vs. Raw LoRA's 50–72% collapse |
| **Moroccan Zellige Mosaic** | **6.42** | 4.11 | — | Emergent 8-pointed geometric star tessellations |
| **Dutch Delft Blue Porcelain** | **6.25** | 4.76 | — | Highest centre score; cobalt crosshatch & framed brushwork |

### Zero-Shot Out-of-Distribution Transfer (Flowers → Bird, House, Mountain, Teapot)

We took the four cultural deltas evolved **only on flowers** and ran greedy generation on four unseen subjects (**bird, house, mountain, teapot**) with zero extra training:

![Zero-shot OOD non-flower transfer grid](docs/assets/ood_grid.png)

## How it works

1. **Compress a LoRA with Theta** — Attach a rank-4 LoRA (~917k weights) to `Qwen2.5-Coder-7B-Instruct` and encode it into Theta's latent space (`w = w₀ + dec(z) − dec(z₀)`).
2. **Elitist Evolution Strategies (no backprop)** — Spawn 16 nudged copies per round in latent space, decode them in one pass (`~2.9s`), and generate 16 p5.js sketches for the *exact same neutral prompt*.
3. **Render & judge** — Headless Chromium renders every sketch; `Qwen2.5-VL-7B-Instruct` scores each image against the target cultural rubric. Top-2 elite pull + centre rollback keep evolution climbing cleanly.
4. **Explore the 2D plane** — Sweep `z(α, β) = z₀ + α·Δz_A + β·Δz_B` across four culture pairs (`Indian × Japanese` with Theta vs. Raw LoRA side-by-side, `Moroccan × Dutch`, `Indian × Moroccan`, `Japanese × Dutch`) into one standalone HTML page.

## Quick start

```bash
# Install
uv sync
uv run playwright install chromium

# Run local CPU preview (~45s)
uv run python sweep_2d.py --dry-run --out runs/dryrun-explorer

# Run tests (65 tests)
uv run pytest
```

## Run on a single 48 GB GPU (A6000 / H100)

```bash
# 1. Evolve two cultural styles on the neutral prompt
uv run python run_ttt.py --space theta --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --lape-backend local --prompt-preset rich --lora-r 4 --lora-alpha 8 \
  --elitist --lr 0.15 --target-kl 0.03 --rounds 30 --aesthetic indian --run-dir runs/indian-theta

uv run python run_ttt.py --space theta --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --lape-backend local --prompt-preset rich --lora-r 4 --lora-alpha 8 \
  --elitist --lr 0.15 --target-kl 0.03 --rounds 30 --aesthetic japanese --run-dir runs/japanese-theta

# 2. Sweep the 2D plane + build explorer.html
uv run python sweep_2d.py --delta-a runs/indian-theta --delta-b runs/japanese-theta --out runs/explorer

# 3. Zero-shot OOD non-flower transfer
uv run python ood_transfer.py --runs indian=runs/indian-theta japanese=runs/japanese-theta --out runs/ood
```

## SD-Turbo variant (diffusion paintings instead of p5.js)

Same idea, but the generator is one-step `stabilityai/sd-turbo` and the judge is CLIP ViT-L/14. Every candidate paints `"a flower"` from the **same fixed noise**, so all differences come from a rank-4 UNet LoRA that Theta encodes (`w = w₀ + dec(z) − dec(z₀)`). The default `--lora-scope up-cross` (decoder cross-attention, 235k params, ~13 Theta windows) keeps a round at roughly 4 s on an A6000. `--lora-scope all` covers every attention projection (830k params) but is ~50 windows, so about 3× slower.

```bash
uv run python sd_theta_ttt.py --style indian --space theta --run-dir runs/sd-indian-theta      # 200 rounds
uv run python sd_sweep_2d.py --runs indian=runs/sd-indian-theta japanese=runs/sd-japanese-theta --out runs/sd-explorer
uv run python sd_sweep_2d.py --dry-run          # CPU preview with tiny random models (~30 s)

# cluster: prefetch once, then theta + raw for two styles -> runs/sd-explorer/{explorer.html, ood_grid.png}
PREFETCH_ARGS="--sd --with-embedder" ./deploy.sh setup
./deploy.sh sd STYLES="indian japanese"
```
