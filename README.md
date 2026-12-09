# theta-p5-ttt: zero-backprop test-time latent evolution for p5.js art

A Qwen2.5-Coder-3B LoRA is evolved at test time, **with no gradients anywhere**, to write p5.js
sketches that a local VLM judge (Qwen2.5-VL-7B) rates highly. Search runs in one of three
spaces:

| `--space` | what is perturbed | update |
|---|---|---|
| `theta` | Theta latents `z` of the LoRA; weights `w = w0 + dec(z) − dec(z0)` | antithetic ES, rank-shaped |
| `raw` | the raw LoRA vector, noise matched to the same functional KL (default) or per-tensor RMS | identical ES |
| `best_of_n` | nothing (frozen base model), same judged samples per round | — |

Each round: 2P perturbed adapters plus the current centre are generated in **one batched
`generate`**, with per-row LoRA routing and common-random-number sampling. Every sketch is
rendered in one persistent headless Chromium page with offline p5.js, and the judge scores the
images. The run journals every round and resumes when restarted.

## Files

| file | role |
|---|---|
| `theta_codec.py` | Theta adapter: tokenise/encode the LoRA, cached `dec(z0)`, batched residual decode into flat LoRA vectors, constraint projection, Δz save/load and α-dial |
| `lora_bank.py` | a population of LoRA slots inside the HF model (one `(slots, n_params)` buffer, `bmm` routing per batch row), PEFT-exact key layout, PEFT adapter save/load |
| `es.py` | antithetic ES (centred ranks, normalised step, cosine lr, deterministic noise for exact resume) |
| `generator.py`, `prompts.py` | SLM wrapper: chat template, CRN Gumbel-max sampling, closing-fence early stop, functional-KL probe; CPU procedural stand-in for dry runs |
| `renderer.py` | Playwright renderer: code extraction, seeded `Math.random`, frame-count capture, hard-timeout recovery, blank/monochrome/broken detection |
| `judge.py` | Qwen2.5-VL rubric judge (JSON criteria + expected-digit calibration pass), aesthetic presets, heuristic proxy judge |
| `run_ttt.py` | main loop, auto-σ calibration, matched raw scale, journaling/resume, time budget (exit code 3) |
| `report.py`, `compare_runs.py`, `dial.py` | `evolution_grid.png`, `scores.png`, `report.html`, comparison across spaces, α-sweep strip |
| `sweep_2d.py`, `explorer.py`, `dry_styles.py` | 2D latent plane z(α, β) = z0 + α·Δz_A + β·Δz_B (+ raw twin) → `latent_grid.json` → standalone `explorer.html`; procedural sketch family for the dry run |
| `lape_embed.py` | Qwen3-Embedding-8B fallback for LAPE keys not in Theta's store, and for `--theta-description` |
| `prefetch.py`, `theta-p5-ttt.sbatch`, `theta-p5-sweep.sbatch`, `deploy.sh` | cluster packaging |

## How Theta is wired (`wsl-theta` 1.0.2 = github.com/weightspacelabs/theta)

- `WeightSpacePipeline.from_pretrained("weightspacelabs/theta-{200M,1B,3B}")` loads the model and the bundled LAPE store. The store is the same file in all three checkpoints (about 1.59M `name: <key>, shape: <shape>` strings). The model is moved to the GPU in bf16, which is fine on sm86.
- The LoRA is a PEFT *saved-adapter* state dict: `base_model.model.model.layers.{i}.self_attn.k_proj.lora_A.weight` with shape (r, in), and `lora_B` with shape (out, r). Theta's LAPE store contains these exact strings for Qwen2.5-3B at r ∈ {8, 16, 32}, all 36 layers. The default adapter resolves **144/144 tensors from the store**, with no embedding call (LFM2-1.2B/2.6B `k_proj,v_proj`: 100% too).
- `pipeline.prepare_state(sd, lape, description)` gives 2048-token windows (256 values per token) with `lape` and `description` signals. `pipeline.model.encode(...)` gives `z0`, 128 dimensions per token. `pipeline.model.decode(...)` gives weight tokens.
- The codec builds a gather index by tokenising an index-valued state dict through the same `ThetaTokenizer`. A whole population is then one decoder pass followed by one `index_select` into flat LoRA vectors. Tests check it against Theta's own `pipeline.decode → to_state_dict` path: the maximum difference is 0.0.
- Residual decoding: `w_i = w0 + dec(z_i) − dec(z0)`, so the centre decodes back to exactly `w0`. Latents on padding tokens are never perturbed.
- Constraints: `--latent-constraint clip` (the default) clips each token's latent norm at 1.5·√128. `shell` is the train.ipynb recipe, re-anchored so that `base = w0 − dec(shell(z0))`.

Measured with the real **theta-200M** on the default 3B layout (CPU, fp32):

- 2,654,208 LoRA params → 14 windows, 27,648 tokens, 3.54M latent dims.
- The per-token norm of `z0` is 6.6 ± 3.8 (maximum 12.0, below the √128 = 11.3 shell scale × 1.5).
- Functional KL is strongly nonlinear in σ. On real Qwen2.5-Coder-0.5B + theta-200M it went from 0.0027 nats/token at σ = 0.7 to 0.26 at σ = 1.5. For that reason **`--sigma auto`** (the default) bisects σ to `--target-kl 0.05`, and the raw control is KL-matched to the same value.

## Local checks (CPU, no GPU needed)

```bash
uv sync && uv run playwright install chromium
uv run pytest                                   # 50 tests
uv run python run_ttt.py --dry-run --space theta  # real tiny Theta + LoRA bank + Chromium + report
uv run python dial.py --run runs/dry-theta-...  --alphas=-1,0,1,2
uv run python sweep_2d.py --dry-run              # ~35 s -> runs/dryrun-explorer/explorer.html (or ./deploy.sh demo)
```

A `--dry-run` uses a real randomly-initialised Theta through the real pipeline code, a real
tiny Qwen2 for the batched LoRA + CRN path, a procedural sketch generator whose parameters
are a smooth function of each slot's LoRA weights, real Chromium rendering, and an
image-statistics proxy judge.

## Cluster (mlp → landonia11, 1× A6000)

```bash
./deploy.sh setup      # rsync, uv sync (torch cu130), Chromium, prefetch ~25 GB into ~/theta-p5/hf on the login node
./deploy.sh submit SPACES="theta raw best_of_n" RUN_TAG=wildflower1
./deploy.sh status wildflower1
./deploy.sh fetch wildflower1   # → runs/wildflower1-{theta,raw,best_of_n}/report.html, runs/wildflower1-compare/
```

- The job runs offline (`HF_HUB_OFFLINE=1`) and stages the HF cache to `/disk/scratch/$USER` once per node, because `/home` reads at about 30 MB/s.
- It uses `-c 2 --mem 40G -t 04:00:00` and per-job Inductor/Triton caches.
- Exit code 3 means the time budget was reached with state saved; resubmitting the same command resumes, and finished spaces are skipped.
- Each `deploy.sh` call opens at most two ssh sessions, and a local guard enforces 3 per 5 minutes.

GPU memory is about 6 GB (generator) + 16 GB (judge) + 0.4 GB (Theta-200M), plus KV cache.
With the defaults (12 rounds × 16 candidates + 2 centre samples), one space should take
roughly 40–60 minutes. That is an estimate, not yet measured on the A6000.

Useful flags:

- `--aesthetic sumie|crt|stained_glass|risograph` together with `--prompt-preset neutral`: the target style lives only in the judge, so any style shift is in the weights.
- `--theta-model theta-1B|theta-3B`
- `--lora-targets`, `--lora-r`, `--lora-layers 18-35`
- `--base-model LiquidAI/LFM2-1.2B` (prefetch it with `PREFETCH_ARGS="--extra LiquidAI/LFM2-1.2B"`)
- `--temperature 0` for greedy decoding
- `--target-kl`, `--pairs`, `--samples`, `--rounds`

## 2D Latent Aesthetic Explorer

Two prompt-blind runs (`--prompt-preset neutral`, style only in the judge) give Δz_A and Δz_B.
`sweep_2d.py` residual-decodes every point of z(α, β) = z0 + α·Δz_A + β·Δz_B, puts one point per
LoRA-bank slot, and generates the whole grid in one batched **greedy** `generate` on
"Write a p5.js sketch that draws a flower.", so every visual change comes from the weights. With
`--raw-a/--raw-b` the same coordinates are also swept in raw LoRA space
(w0 + α·Δw_A + β·Δw_B). Every point is rendered (PNG + JPEG thumbnail + JS). Each point also records
the nonlinearity of the effective adapter, ‖B·A − linear blend‖, which shows the bilinear cross
terms that raw blending introduces.

```bash
./deploy.sh sweep RUN_TAG=plane1 AESTHETICS="sumie crt"          # 4 runs (theta+raw × 2 styles) + sweep
./deploy.sh fetch plane1                                          # -> runs/plane1-explorer/explorer.html
uv run python sweep_2d.py --delta-a runs/plane1-sumie-theta --delta-b runs/plane1-crt-theta \
    --raw-a runs/plane1-sumie-raw --raw-b runs/plane1-crt-raw --alphas 0:1.25:6 --betas 0:1.25:6
```

`explorer.html` is one self-contained file that opens from `file://`. It embeds the manifest, the
thumbnails and p5.js, and offers:

- a draggable α/β pad with anchors, the extrapolation zone, keyboard steps and a `Walk Latent Space` loop
- a live p5 canvas in a sandboxed iframe, with `Replay` and a `PNG` mode that bilinearly cross-fades renders
- the generated JS for each point, with `Diff vs. Base`
- a Theta ↔ Raw toggle at the same coordinates, with an inset of the other space
- preset pills
- a clickable contact matrix of the whole grid

`--dry-run` uses a real tiny Theta and a real LoRA bank on CPU. The sketch is a procedural
Base / Sumi-e / Neon-CRT family, and the raw track's glitch is synthetic.

The sbatch evolves theta for both styles first and then raw. It rebuilds the explorer from whichever
style pairs are complete, and exit 3 means you should resubmit.

## Outputs per run

- `journal.jsonl`: one line per round with centre/population scores, ES stats and timings.
- `rounds/rNNN/`: raw text, `.js`, `.png` and `records.json` for every sample.
- `state.pt`: resume state.
- `delta_z.pt` (theta) or `delta_w.pt` (raw).
- `adapter_final/`: a PEFT adapter that loads with `PeftModel.from_pretrained`.
- `calibration.json`, `evolution_grid.png`, `scores.png`, `report.html`.
