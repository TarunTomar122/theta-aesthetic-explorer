import os

import pytest
from PIL import Image

from renderer import build_html, degenerate_reason, extract_code, image_stats


def test_extract_fenced_prefers_sketch():
    text = "Intro\n```bash\nnpm i p5\n```\nCode:\n```javascript\nfunction setup(){createCanvas(512,512)}\nfunction draw(){}\n```\nbye"
    ex = extract_code(text)
    assert ex.ok and ex.code.startswith("function setup") and ex.method == "fenced:javascript"


def test_extract_html_and_modules():
    text = "```html\n<html><body><script src='p5.js'></script><script>\nimport x from 'y';\nfunction setup(){createCanvas(10,10)}\n</script></body></html>\n```"
    ex = extract_code(text)
    assert ex.ok and "import" not in ex.code and "function setup" in ex.code and "+html" in ex.method


def test_extract_unterminated_and_wrapping():
    assert extract_code("```js\nfunction setup(){createCanvas(5,5)}\nfunction draw(){").ok
    ex = extract_code("background(0); fill(255); circle(10,10,5);")
    assert ex.ok and ex.code.startswith("function setup()") and ex.method.endswith("+wrapped")
    assert not extract_code("Sorry, I cannot help with that.").ok


def test_html_escapes_code():
    html = build_html("let s = '</script><script>alert(1)</script>';", seed=3)
    assert html.count("</script>") == 4  # only the harness's own tags; user code is an escaped JSON literal
    assert "alert(1)<\\/script>" in html


def test_degenerate_detection():
    assert degenerate_reason(image_stats(Image.new("RGB", (64, 64), (255, 255, 255)))) == "blank"
    im = Image.effect_noise((64, 64), 60).convert("RGB")
    assert degenerate_reason(image_stats(im)) is None


def _chromium_available() -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            return os.path.exists(p.chromium.executable_path)
    except Exception:
        return False


@pytest.mark.skipif(not _chromium_available(), reason="playwright chromium not installed")
def test_render_end_to_end(tmp_path):
    from renderer import P5Renderer

    good = "function setup(){createCanvas(512,512);noLoop()}\nfunction draw(){background(250,240,220);noStroke();for(let i=0;i<60;i++){fill(random(255),90,120,160);circle(random(width),random(height),random(10,60))}}"
    with P5Renderer(frames=10, timeout_s=4, soft_timeout_s=2) as r:
        a = r.render(good, tmp_path / "a.png", seed=7)
        b = r.render(good, tmp_path / "b.png", seed=7)
        c = r.render(good, tmp_path / "c.png", seed=8)
        hang = r.render("function setup(){createCanvas(64,64); while(true){}}", tmp_path / "h.png")
        after = r.render(good, tmp_path / "d.png", seed=7)
        err = r.render("function setup( {", tmp_path / "e.png")
    assert a.ok and Image.open(a.png).size == (512, 512)
    assert open(a.png, "rb").read() == open(b.png, "rb").read()  # seeded Math.random -> reproducible
    assert open(a.png, "rb").read() != open(c.png, "rb").read()
    assert hang.failure == "timeout" and after.ok  # page rebuilt after a hard hang
    assert err.failure == "js_error" and err.errors
