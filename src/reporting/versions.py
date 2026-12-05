"""Version identifiers logged with every event and heartbeat: software, model, settings, reference."""
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def software_version():
    """`git describe --always --dirty` of this checkout (e.g. 701f2e1-dirty), or 'unknown' outside Git."""
    try:
        out = subprocess.run(['git', 'describe', '--always', '--dirty'], cwd=ROOT, capture_output=True, text=True,
                             timeout=5)
        return out.stdout.strip() or 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def file_version(path, name=None):
    """'<name>-<first 12 hex of SHA256>' of a file (model, rule file), or None."""
    if path is None:
        return None
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return f'{name or path.stem}-{digest}'
