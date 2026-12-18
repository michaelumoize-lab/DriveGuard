"""Export driveguard-poster.html to an A3 vector PDF plus 300 dpi PNG and JPEG (3508 x 4961 px),
and driveguard-poster-notes.html to an A4 presenter-notes PDF.

Run:  .\\.venv311\\Scripts\\python.exe docs\\poster\\export_poster.py
"""
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
URL = (HERE / "driveguard-poster.html").as_uri()
COMMON = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
          f"--user-data-dir={HERE / '.chrome-tmp'}"]

def run_chrome(args, out: Path):
    """Headless Chrome sometimes writes its output but never exits on Windows: wait for the file, then stop it."""
    out.unlink(missing_ok=True)
    proc = subprocess.Popen(COMMON + args)
    last = -1
    for _ in range(240):
        time.sleep(0.5)
        if out.exists() and out.stat().st_size == last and last > 0:
            break
        last = out.stat().st_size if out.exists() else -1
        if proc.poll() is not None and out.exists():
            break
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    if not out.exists():
        raise SystemExit(f"Chrome did not produce {out}")


pdf = HERE / "DriveGuard_Poster_A3.pdf"
run_chrome(["--no-pdf-header-footer", f"--print-to-pdf={pdf}", URL], pdf)

raw = HERE / "raw.png"
# A3 = 297 x 420 mm = 1122.5 x 1587.4 CSS px; x3.125 -> 3508 x 4961 device px (300 dpi)
run_chrome(["--hide-scrollbars", "--force-device-scale-factor=3.125",
            "--window-size=1123,1588", f"--screenshot={raw}", URL], raw)
im = Image.open(raw).convert("RGB")
print("raw size", im.size)
im = im.crop((0, 0, 3508, 4961)) if im.width >= 3508 and im.height >= 4961 \
    else im.resize((3508, 4961), Image.LANCZOS)
im.save(HERE / "DriveGuard_Poster_A3_300dpi.png", dpi=(300, 300))
im.save(HERE / "DriveGuard_Poster_A3_300dpi.jpg", quality=95, subsampling=0, dpi=(300, 300))
raw.unlink()

notes = HERE / "DriveGuard_Poster_Presenter_Notes.pdf"
run_chrome(["--no-pdf-header-footer", f"--print-to-pdf={notes}",
            (HERE / "driveguard-poster-notes.html").as_uri()], notes)
shutil.rmtree(HERE / ".chrome-tmp", ignore_errors=True)
print("done")
