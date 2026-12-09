"""Generator prompts (kept import-light so CLIs can read them without loading transformers)."""

SYSTEM_PROMPT = (
    "You are an expert creative coder who writes p5.js generative art. Always answer with exactly one complete, "
    "self-contained p5.js sketch in global mode inside a single ```javascript code block, and nothing else. "
    "Requirements: call createCanvas(512, 512) in setup(); use only p5.js built-ins (no external images, fonts, "
    "libraries or network); the artwork must be fully drawn within 60 frames (call noLoop() for static pieces)."
)

PROMPTS = {
    "botanical": (
        "Create an ambitious botanical study of a wildflower meadow: several species (poppies, cornflowers, "
        "chamomile, grasses) with layered translucent petals, curving stems, leaf venation, seed heads and fine "
        "texture, a sophisticated muted palette and a deliberate composition."
    ),
    "neutral": "Write a p5.js sketch that draws a flower.",
    "rich": (
        "Create a detailed, gallery-grade 512x512 p5.js generative art composition of a flower with intricate "
        "layered petals, curving stems, foliage, rich background texture, fine linework, and decorative framing."
    ),
}
