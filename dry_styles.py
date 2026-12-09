"""Procedural p5.js flower family for the 2D explorer dry run.

``flower_sketch(StyleMix(ink, neon, glitch))`` writes a complete, animated p5.js sketch whose
*source code* (constants, palettes and whole blocks) changes with the mix, so both the
canvas and the code morph across the latent plane:

* ink = 0, neon = 0  -> Base: a simple colourful ellipse flower on a soft sky
* ink = 1            -> Sumi-e: calligraphic black dry-brush petals on warm rice paper,
                        ink splatter, an ensō and a vermilion seal
* neon = 1           -> Neon CRT: glowing cyan/magenta wireframe oscilloscope bloom on
                        pitch black, graticule, synthwave floor, scanlines and HUD
* both = 1           -> Hybrid: glowing neon brush calligraphy on the CRT void
* > 1                -> Extrapolation: overdriven petal counts, bleed, ripple and chroma
* glitch > 0         -> brittle raw-space artefacts (dropped petals, slice tearing, RGB blocks)
"""

from __future__ import annotations

from dataclasses import dataclass

SKY = (214, 236, 246)
PAPER = (242, 232, 212)
VOID = (5, 6, 12)
INK = (24, 21, 19)
CYAN = (70, 255, 236)
MAGENTA = (255, 54, 200)
VERMILION = (201, 48, 34)
BASE_PALETTE = [(255, 122, 162), (255, 170, 92), (186, 132, 255), (255, 214, 92), (120, 200, 255), (255, 140, 120),
                (170, 230, 140), (255, 120, 210)]


@dataclass(frozen=True)
class StyleMix:
    ink: float  # Style A amount (sumi-e)
    neon: float  # Style B amount (neon CRT)
    glitch: float = 0.0  # raw-space brittleness, 0..1
    seed: int = 7
    label: str = ""


def _mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


def _f(x: float, nd: int = 2) -> str:
    s = f"{x:.{nd}f}"
    return "0" if float(s) == 0 else s.rstrip("0").rstrip(".")


def _rgb(c) -> str:
    return f"[{c[0]}, {c[1]}, {c[2]}]"


def flower_sketch(m: StyleMix) -> str:
    S, C = max(0.0, m.ink), max(0.0, m.neon)
    s, c = min(S, 1.0), min(C, 1.0)
    over = max(S, C, 1.0) - 1.0
    vivid = (1 - s) * (1 - c)
    g = min(1.0, max(0.0, m.glitch))
    bg = _mix(_mix(SKY, PAPER, s), VOID, c ** 0.75)
    petals = int(round(6 - s + 2 * c + 8 * over))
    R = 118 + 26 * over + 8 * c
    ink_col = _mix(INK, CYAN, c)
    seal_col = _mix(VERMILION, MAGENTA, c)
    splat_col = _mix(INK, MAGENTA, c)
    glow = 0.9 * c + 1.6 * over * c
    bristles = int(round(10 + 6 * s + 14 * over))
    dryness = 0.16 + 0.1 * s + 0.12 * over
    ripple = 2.5 * c + 34 * over * c
    chroma = 1.5 + 3 * c + 18 * over
    drop = [i for i in range(petals) if g > 0.45 and (i * 7 + 3) % 5 == 0]
    pal = [_mix(BASE_PALETTE[i % len(BASE_PALETTE)], ink_col, 1 - vivid) for i in range(petals)]

    L: list[str] = []
    w = L.append
    title = m.label or "Theta latent flower"
    w(f"// {title}")
    w(f"// style mix: base {_f(vivid)} · sumi-e {_f(S)} · neon-crt {_f(C)}" + (f" · glitch {_f(g)}" if g > 0.005 else ""))
    w("const SEED = %d;" % m.seed)
    w(f"const PETALS = {petals};")
    w(f"const R = {_f(R, 1)};              // petal length (px)")
    w(f"const BG = {_rgb(bg)};")
    if vivid > 0.02:
        w(f"const PALETTE = [{', '.join(_rgb(p) for p in pal)}];")
    if s > 0.02:
        w(f"const INK = {_rgb(ink_col)};")
        w(f"const BRISTLES = {bristles};")
        w(f"const DRYNESS = {_f(dryness)};       // dry-brush gaps")
    if c > 0.02:
        w(f"const NEON = {_rgb(CYAN)};")
        w(f"const NEON2 = {_rgb(MAGENTA)};")
        w(f"const GLOW = {_f(glow)};          // phosphor bloom strength")
        w(f"const RIPPLE = {_f(ripple)};        // oscilloscope ripple")
        w(f"const CHROMA = {_f(chroma)};        // chromatic offset (px)")
    if g > 0.005:
        w(f"const GLITCH = {_f(g)};")
        w(f"const DROPPED = [{', '.join(map(str, drop))}];")
    if over > 0.02:
        w(f"const ECHO = {_f(over)};          // extrapolated echo bloom")
    if s * (1 - c) > 0.03:
        w("let paper;")
    if c > 0.02:
        w("let glowBuf;")
    w("")
    w("function setup() {")
    w("  createCanvas(512, 512);")
    w("  pixelDensity(1);")
    w("  randomSeed(SEED);")
    w("  noiseSeed(SEED);")
    if c > 0.02:
        w("  glowBuf = document.createElement('canvas');")
        w("  glowBuf.width = glowBuf.height = 128;")
    if s * (1 - c) > 0.03:
        w("  // rice-paper fibres, painted once")
        w("  paper = createGraphics(512, 512);")
        w("  paper.noFill();")
        w(f"  for (let i = 0; i < {int(900 * s)}; i++) {{")
        w(f"    paper.stroke(120, 98, 64, random(6, {_f(22 * s, 1)}));")
        w("    paper.strokeWeight(random(0.3, 1.1));")
        w("    const x = random(512), y = random(512), a = random(TWO_PI), l = random(4, 26);")
        w("    paper.bezier(x, y, x + cos(a) * l * 0.3, y + sin(a) * l, x + cos(a) * l, y - sin(a) * l * 0.2, x + cos(a) * l, y + sin(a) * l);")
        w("  }")
        w("  paper.noStroke();")
        w("  for (let i = 0; i < 40; i++) {")
        w(f"    paper.fill(150, 120, 80, {_f(5 * s, 1)});")
        w("    paper.circle(random(512), random(512), random(60, 220));")
        w("  }")
    w("}")
    w("")
    w("function draw() {")
    w("  randomSeed(SEED);")
    w("  const f = frameCount;")
    w("  const t = f / 60;")
    w("  background(BG[0], BG[1], BG[2]);")
    if s * (1 - c) > 0.03:
        w(f"  drawingContext.globalAlpha = {_f(1 - c)};")
        w("  image(paper, 0, 0);")
        w("  drawingContext.globalAlpha = 1;")
    if c > 0.02:
        w(f"  graticule({_f(c)});")
        w(f"  synthFloor(t, {_f(c)});")
    if s > 0.55:
        w(f"  enso({_f(0.4 * s)});")
    w("  const cx = 256, cy = 214;")
    w("")
    w("  // stem and leaves")
    if vivid > 0.02:
        w(f"  stroke(86, 168, 92, {int(255 * vivid)});")
        w("  strokeWeight(7);")
        w("  noFill();")
        w("  bezier(cx, cy, cx + 6, cy + 110, cx - 18, cy + 200, cx - 6, 512);")
        w("  noStroke();")
        w(f"  fill(110, 190, 110, {int(255 * vivid)});")
        w("  push(); translate(cx - 6, cy + 190); rotate(-0.6 + 0.05 * sin(t * 1.5)); ellipse(-40, 0, 90, 30); pop();")
        w("  push(); translate(cx - 2, cy + 150); rotate(0.5 - 0.05 * sin(t * 1.3)); ellipse(40, 0, 80, 26); pop();")
    if s > 0.02:
        w(f"  brushCurve([[cx, cy + 20], [cx + 14, cy + 120], [cx - 26, cy + 210], [cx - 4, 520]], 9, 2, {_f(220 * s, 0)}, f, 0);")
        w(f"  brushCurve([[cx - 8, cy + 230], [cx - 80, cy + 170], [cx - 150, cy + 190], [cx - 200, cy + 140]], 7, 0.5, {_f(200 * s, 0)}, f, 10);")
        w(f"  brushCurve([[cx - 4, cy + 260], [cx + 60, cy + 210], [cx + 150, cy + 240], [cx + 190, cy + 200]], 6, 0.5, {_f(180 * s, 0)}, f, 18);")
    if c > 0.02:
        w(f"  neonStem(cx, cy, t, {_f(c)});")
    w("")
    if vivid > 0.02:
        w("  // simple colourful petals")
        w("  push();")
        w("  translate(cx, cy);")
        w("  rotate(t * 0.12);")
        w("  noStroke();")
        w("  for (let i = 0; i < PETALS; i++) {")
        if g > 0.005:
            w("    if (DROPPED.includes(i)) continue;")
        w("    const breathe = 1 + 0.06 * sin(t * 2 + i);")
        w(f"    fill(PALETTE[i][0], PALETTE[i][1], PALETTE[i][2], {int(235 * vivid)});")
        w("    push();")
        w("    rotate(TWO_PI * i / PETALS);")
        w("    ellipse(R * 0.52, 0, R * 1.04 * breathe, R * 0.5);")
        w("    pop();")
        w("  }")
        w("  pop();")
    if s > 0.02:
        w("  // calligraphic ink petals, painted stroke by stroke")
        w("  for (let i = 0; i < PETALS; i++) {")
        if g > 0.005:
            w("    if (DROPPED.includes(i)) continue;")
        w("    const reveal = constrain((f - i * 4) / 24, 0, 1);")
        w("    const a = TWO_PI * i / PETALS - HALF_PI + 0.04 * sin(t * 0.7 + i);")
        jit = f" * (1 + {_f(0.45 * g)} * (noise(i * 3.1, t) - 0.5))" if g > 0.005 else ""
        w(f"    inkPetal(cx, cy, a, R * (0.86 + 0.28 * noise(i * 1.7)){jit}, R * {_f(0.42 - 0.08 * s + 0.1 * over)}, reveal, {_f(235 * s, 0)});")
        if over > 0.02:
            w("    inkPetal(cx, cy, a + PI / PETALS, R * 0.64, R * 0.3, reveal, 255 * min(1, ECHO * 3));")
        w("  }")
    if c > 0.02:
        w("  // phosphor wireframe bloom (vector CRT)")
        w(f"  neonBloom(cx, cy, t, {_f(c)});")
    w("")
    w("  // flower heart")
    if vivid > 0.02:
        w("  noStroke();")
        w(f"  fill(255, 206, 64, {int(255 * vivid)});")
        w("  circle(cx, cy, 34 + 3 * sin(t * 3));")
    if s > 0.02:
        w("  noStroke();")
        w("  for (let k = 0; k < 9; k++) {")
        w(f"    fill(INK[0], INK[1], INK[2], {_f(200 * s, 0)});")
        w("    const a = k * 2.4, d = 4 + k * 1.6;")
        w("    circle(cx + cos(a) * d, cy + sin(a) * d, 4 + random(5));")
        w("  }")
    if c > 0.02:
        w("  noFill();")
        w(f"  stroke(NEON[0], NEON[1], NEON[2], {int(230 * c)});")
        w("  strokeWeight(1.2);")
        w("  for (let k = 1; k <= 3; k++) circle(cx, cy, k * 12 + 4 * sin(t * 4 + k));")
        w("  line(cx - 30, cy, cx + 30, cy);")
        w("  line(cx, cy - 30, cx, cy + 30);")
    if s > 0.25:
        w("")
        w("  // ink splatter")
        w("  noStroke();")
        w(f"  for (let i = 0; i < {int(26 * s + 70 * over)}; i++) {{")
        w("    const a = random(TWO_PI), d = random(R * 0.6, R * 2.1);")
        w("    const sz = random() < 0.85 ? random(1.5, 5) : random(7, 16);")
        w(f"    fill({splat_col[0]}, {splat_col[1]}, {splat_col[2]}, {_f(190 * s, 0)} * constrain((f - 30) / 20, 0, 1));")
        w("    circle(cx + cos(a) * d, cy + sin(a) * d * 0.8, sz);")
        w("  }")
    if s > 0.45:
        w(f"  seal(404, 408, {_f(min(1.0, (s - 0.45) / 0.4))}, f);")
    if c > 0.02:
        w("  bloom(GLOW);")
    if c > 0.1:
        w(f"  scanlines(t, {_f(c)});")
        w(f"  hud(t, {_f(c)});")
    if g > 0.005:
        w("  glitch(t);")
    w("}")

    # ------------------------------------------------------------------ helpers
    if s > 0.02:
        w("")
        w("// one petal = a teardrop loop of dry-brush bristles")
        w("function inkPetal(cx, cy, a, len, wid, reveal, alpha) {")
        w("  const steps = 46, ca = cos(a), sa = sin(a);")
        w("  // translucent ink wash inside the petal")
        w("  noStroke();")
        w(f"  fill(INK[0], INK[1], INK[2], alpha * {_f(0.16 + 0.06 * over)} * reveal);")
        w("  beginShape();")
        w("  for (let k = 0; k <= steps; k++) {")
        w("    const th = k / steps * TWO_PI, px = len * (1 - cos(th)) / 2, py = wid * sin(th) * (1 - cos(th)) / 2;")
        w("    vertex(cx + px * ca - py * sa, cy + px * sa + py * ca);")
        w("  }")
        w("  endShape(CLOSE);")
        w("  noFill();")
        w("  for (let b = 0; b < BRISTLES; b++) {")
        w("    const off = map(b, 0, BRISTLES - 1, -1, 1);")
        w("    const wet = noise(b * 0.37, a * 3);")
        w("    stroke(INK[0], INK[1], INK[2], alpha * (0.3 + 0.7 * wet));")
        w("    strokeWeight(0.8 + 2.4 * (1 - abs(off)));")
        w("    beginShape();")
        w("    for (let k = 0; k <= steps * reveal; k++) {")
        w("      const u = k / steps, th = u * TWO_PI;")
        w("      const px = len * (1 - cos(th)) / 2;")
        w("      const py = wid * sin(th) * (1 - cos(th)) / 2 + off * (2.5 + 5 * sin(u * PI));")
        w("      if (noise(b * 0.9, k * 0.18, a) < DRYNESS) { endShape(); beginShape(); continue; }")
        w("      vertex(cx + px * ca - py * sa, cy + px * sa + py * ca);")
        w("    }")
        w("    endShape();")
        w("  }")
        w("}")
        w("")
        w("// tapered brush stroke along a bezier, revealed over time")
        w("function brushCurve(p, w0, w1, alpha, f, delay) {")
        w("  const n = 60, upto = n * constrain((f - delay) / 30, 0, 1);")
        w("  stroke(INK[0], INK[1], INK[2], alpha);")
        w("  for (let i = 0; i < upto; i++) {")
        w("    const u = i / n, v = (i + 1) / n;")
        w("    strokeWeight(lerp(w0, w1, u) * (0.75 + 0.5 * noise(i * 0.2)));")
        w("    line(bezierPoint(p[0][0], p[1][0], p[2][0], p[3][0], u), bezierPoint(p[0][1], p[1][1], p[2][1], p[3][1], u),")
        w("         bezierPoint(p[0][0], p[1][0], p[2][0], p[3][0], v), bezierPoint(p[0][1], p[1][1], p[2][1], p[3][1], v));")
        w("  }")
        w("}")
    if s > 0.45:
        w("")
        w("// vermilion seal stamp with carved strokes")
        w("function seal(x, y, k, f) {")
        w("  const a = k * constrain((f - 40) / 10, 0, 1);")
        w("  push();")
        w("  translate(x, y);")
        w("  rotate(-0.05);")
        w("  noStroke();")
        w(f"  fill({seal_col[0]}, {seal_col[1]}, {seal_col[2]}, 235 * a);")
        w("  rect(0, 0, 58, 58, 4);")
        w(f"  stroke({bg[0]}, {bg[1]}, {bg[2]}, 230 * a);")
        w("  strokeWeight(3.2);")
        w("  line(12, 14, 46, 14); line(29, 8, 29, 50); line(12, 30, 46, 30);")
        w("  line(15, 44, 24, 36); line(34, 36, 45, 46);")
        w("  pop();")
        w("}")
    if s > 0.55:
        w("")
        w("// ensō: a single open brush circle")
        w("function enso(k) {")
        w("  noFill();")
        w("  for (let i = 0; i < 220; i++) {")
        w("    const a0 = -2.2 + i * 0.026;")
        w("    stroke(INK[0], INK[1], INK[2], 90 * k * (1 - i / 260));")
        w("    strokeWeight(14 * (1 - i / 240) * (0.7 + 0.6 * noise(i * 0.08)));")
        w("    const r = 196 + 6 * noise(i * 0.05);")
        w("    point(256 + cos(a0) * r, 230 + sin(a0) * r);")
        w("  }")
        w("}")
    if c > 0.02:
        w("")
        w("// oscilloscope rose: nested teardrop loops traced by a moving beam")
        w("function neonBloom(cx, cy, t, k) {")
        w("  noFill();")
        w("  for (const pass of [[NEON2, CHROMA], [NEON, 0]]) {")
        w("    const col = pass[0], dx = pass[1];")
        w("    stroke(col[0], col[1], col[2], 255 * k * (dx ? 0.55 : 1));")
        w("    strokeWeight(dx ? 1 : 1.4);")
        w(f"    for (let ring = 0; ring < {3 + (1 if over > 0.02 else 0)}; ring++) {{")
        w("      const sc = 1 - ring * 0.26;")
        w("      for (let i = 0; i < PETALS; i++) {")
        if g > 0.005:
            w("        if (DROPPED.includes(i)) continue;")
        w("        const a = TWO_PI * i / PETALS - HALF_PI + t * 0.15;")
        w("        beginShape();")
        w("        for (let th = 0; th <= TWO_PI + 0.01; th += 0.09) {")
        w("          const len = R * sc + RIPPLE * sin(th * 14 + t * 9);")
        w(f"          const px = len * (1 - cos(th)) / 2, py = R * sc * {_f(0.38 + 0.06 * over)} * sin(th) * (1 - cos(th)) / 2;")
        w("          vertex(cx + dx + px * cos(a) - py * sin(a), cy + px * sin(a) + py * cos(a));")
        w("        }")
        w("        endShape();")
        w("      }")
        w("    }")
        w("  }")
        w("  // the beam")
        w("  const bt = t * 1.3, a = TWO_PI * floor(bt % PETALS) / PETALS - HALF_PI + t * 0.15, th = (bt % 1) * TWO_PI;")
        w("  const px = R * (1 - cos(th)) / 2, py = R * 0.38 * sin(th) * (1 - cos(th)) / 2;")
        w("  noStroke();")
        w("  fill(255, 255, 255, 255 * k);")
        w("  circle(cx + px * cos(a) - py * sin(a), cy + px * sin(a) + py * cos(a), 6);")
        w("}")
        w("")
        w("// cheap phosphor bloom: blur a 128px copy of the frame and screen it back on top")
        w("function bloom(k) {")
        w("  const g = glowBuf.getContext('2d');")
        w("  g.clearRect(0, 0, 128, 128);")
        w("  g.filter = 'blur(2px)';")
        w("  g.drawImage(drawingContext.canvas, 0, 0, 128, 128);")
        w("  drawingContext.save();")
        w("  drawingContext.globalCompositeOperation = 'screen';")
        w("  for (let p = k; p > 0; p -= 1) {")
        w("    drawingContext.globalAlpha = min(1, p);")
        w("    drawingContext.drawImage(glowBuf, 0, 0, 512, 512);")
        w("  }")
        w("  drawingContext.restore();")
        w("}")
        w("")
        w("function neonStem(cx, cy, t, k) {")
        w("  drawingContext.setLineDash([6, 5]);")
        w("  drawingContext.lineDashOffset = -t * 30;")
        w("  stroke(NEON[0], NEON[1], NEON[2], 200 * k);")
        w("  strokeWeight(1.5);")
        w("  noFill();")
        w("  bezier(cx, cy, cx + 6, cy + 110, cx - 18, cy + 200, cx - 6, 512);")
        w("  drawingContext.setLineDash([]);")
        w("}")
        w("")
        w("function graticule(k) {")
        w("  stroke(NEON[0], NEON[1], NEON[2], 26 * k);")
        w("  strokeWeight(1);")
        w("  for (let i = 0; i <= 512; i += 51.2) { line(i, 0, i, 512); line(0, i, 512, i); }")
        w("  stroke(NEON[0], NEON[1], NEON[2], 60 * k);")
        w("  for (let i = 0; i <= 512; i += 10.24) { line(i, 252, i, 260); line(252, i, 260, i); }")
        w("}")
        w("")
        w("function synthFloor(t, k) {")
        w("  const hz = 392;")
        w("  stroke(NEON2[0], NEON2[1], NEON2[2], 150 * k);")
        w("  strokeWeight(1);")
        w("  for (let i = -12; i <= 12; i++) line(256 + i * 12, hz, 256 + i * 90, 512);")
        w("  for (let j = 0; j < 9; j++) {")
        w("    const u = ((j + (t * 0.8) % 1) / 9);")
        w("    const y = hz + (512 - hz) * u * u;")
        w("    line(0, y, 512, y);")
        w("  }")
        w("}")
    if c > 0.1:
        w("")
        w("function scanlines(t, k) {")
        w("  noStroke();")
        w("  fill(0, 0, 0, 70 * k);")
        w("  for (let y = 0; y < 512; y += 3) rect(0, y, 512, 1);")
        w("  fill(NEON[0], NEON[1], NEON[2], 10 * k);")
        w("  rect(0, (t * 140) % 600 - 60, 512, 40);")
        w("  const g = drawingContext.createRadialGradient(256, 256, 180, 256, 256, 380);")
        w("  g.addColorStop(0, 'rgba(0,0,0,0)');")
        w("  g.addColorStop(1, 'rgba(0,0,0,' + 0.75 * k + ')');")
        w("  drawingContext.fillStyle = g;")
        w("  drawingContext.fillRect(0, 0, 512, 512);")
        w("}")
        w("")
        w("function hud(t, k) {")
        w("  noStroke();")
        w("  fill(NEON[0], NEON[1], NEON[2], 200 * k);")
        w("  textFont('monospace');")
        w("  textSize(11);")
        w(f"  text('CH1 {_f(0.5 + 1.5 * C)}V/div   TB 2ms   TRIG ^', 16, 24);")
        w("  text('PETALS ' + PETALS + '   PHASE ' + nf((t * 57.3) % 360, 3, 1), 16, 40);")
        w("  if (frameCount % 60 < 40) { fill(255, 60, 60, 220 * k); circle(490, 20, 7); }")
        w("}")
    if g > 0.005:
        w("")
        w("// raw-weight brittleness: slice tearing + RGB blocks")
        w("function glitch(t) {")
        w("  randomSeed(SEED + floor(t * 5));")
        w("  for (let i = 0; i < floor(GLITCH * 16); i++) {")
        w("    const y = random(512), h = random(2, 6 + 22 * GLITCH);")
        w("    copy(0, y, 512, h, random(-36, 36) * GLITCH, y, 512, h);")
        w("  }")
        w("  noStroke();")
        w("  for (let i = 0; i < floor(GLITCH * 12); i++) {")
        w("    fill(random(255), random(80), random(255), 110 * GLITCH);")
        w("    rect(random(512), random(512), random(6, 60), random(2, 7));")
        w("  }")
        w("}")
    return "\n".join(L) + "\n"


def as_model_output(code: str) -> str:
    """Wrap a sketch the way the generator answers (one fenced block)."""
    return f"```javascript\n{code}```"
