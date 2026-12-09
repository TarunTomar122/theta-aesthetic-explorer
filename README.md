# Theta Aesthetic Explorer

**Same prompt every time: *"Draw a flower in p5.js."* The only thing moving is the model's weights.**

👉 **[Try the interactive demo](https://taruntomar122.github.io/theta-aesthetic-explorer/)** *(preview UI while full A6000 runs finish)*

---

## What is this?

Normally, if you want an LLM to draw in a different style, you change the prompt. Here we lock the prompt to `"Draw a flower in p5.js."` and steer the **model's weights** instead—with **zero backpropagation**.

Using [WeightSpace Labs' Theta](https://weightspacelabs.ai/theta/), we compress a small LoRA on a code LLM into Theta's smooth latent space, evolve two unmistakable styles (**Japanese Sumi-e Ink Wash** and **Retro Neon CRT Wireframe**) using a local VLM judge, and let you drag across the 2D plane between them to watch both the flower and the JavaScript rewrite themselves live.

## How it works

1. **Compress a LoRA with Theta** — Attach a small LoRA (~2.6M weights) to `Qwen2.5-Coder-3B` (or `LFM2`) and encode it into Theta's latent space.
2. **Guess-and-check in parallel (no backprop)** — Each round, spawn 16 slightly nudged copies in latent space, decode them, and have all 16 write a p5.js flower for the *exact same neutral prompt*.
3. **Render & judge** — Headless Chromium renders all 16 sketches. A local VLM (`Qwen2.5-VL-7B`) scores each image on the target aesthetic. *(The code model never sees the style name—only the judge does.)*
4. **Step & explore** — Nudge the latents toward the winners for ~12 rounds, repeat for a second style, and sweep the 2D grid between them against a raw LoRA weight-blending control.

## Quick start

```bash
# Install
uv sync
uv run playwright install chromium

# Run the local preview demo (CPU, ~45s)
uv run python sweep_2d.py --dry-run --out runs/dryrun-explorer
open runs/dryrun-explorer/explorer.html

# Run tests
uv run pytest
```

## Run on a single 48 GB GPU (A6000 / H100)

```bash
# 1. Evolve two styles on the neutral prompt
uv run python run_ttt.py --space theta --prompt-preset neutral --aesthetic sumie --run-dir runs/sumie-theta
uv run python run_ttt.py --space theta --prompt-preset neutral --aesthetic crt   --run-dir runs/crt-theta

# 2. Sweep the 2D plane and build the interactive explorer
uv run python sweep_2d.py \
  --delta-a runs/sumie-theta --delta-b runs/crt-theta \
  --out runs/explorer
```

*(Built-in style presets: `sumie`, `crt`, `stained_glass`, `risograph`, `botanical`. Pass `--space raw` to run the raw LoRA control alongside Theta.)*

## Files

- `theta_codec.py` — WeightSpace Labs Theta encoder/decoder + residual LoRA decoding (`w = w₀ + dec(z) − dec(z₀)`)
- `lora_bank.py` — Runs all candidate LoRAs in one batched forward pass
- `run_ttt.py` & `es.py` — Zero-backprop Evolution Strategies loop
- `renderer.py` & `judge.py` — Headless Chromium p5.js renderer + local Qwen2.5-VL judge
- `sweep_2d.py` & `explorer.py` — 2D latent plane sweeper + standalone interactive HTML explorer
