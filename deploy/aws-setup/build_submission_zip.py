"""One-off script to build the capstone submission zip.

Combines every git-tracked file (so secrets, .venv, chroma_db, and other
gitignored build artifacts are excluded automatically) with the locally
recorded demo video under .demo_videos/, which git itself never tracks.
"""
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(
    r"C:\Users\Anjum\AppData\Local\Temp\claude\s\385558750508\scratchpad"
    r"\smartdesk-ai-submission.zip"
)

tracked_files = subprocess.run(
    ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
).stdout.splitlines()

with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as zf:
    for rel_path in tracked_files:
        zf.write(ROOT / rel_path, rel_path)
    demo_videos_dir = ROOT / ".demo_videos"
    for video_path in demo_videos_dir.glob("*"):
        if video_path.is_file():
            # Stored, not deflated: an .mp4 is already compressed, so
            # deflating it would just burn CPU for no size reduction.
            zf.write(
                video_path,
                f".demo_videos/{video_path.name}",
                compress_type=zipfile.ZIP_STORED,
            )

print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / 1_000_000:.1f} MB)")
