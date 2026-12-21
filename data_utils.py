"""Shared safeguards for append-only/versioned training artifacts."""
from pathlib import Path

def versioned_path(path):
    """Return the requested path or next unused .vNNN sibling without replacing it."""
    path=Path(path)
    if not path.exists():return path
    for version in range(1,100_000):
        candidate=path.with_name(f'{path.stem}.v{version:03d}{path.suffix}')
        if not candidate.exists():return candidate
    raise RuntimeError(f'could not find unused version for {path}')
