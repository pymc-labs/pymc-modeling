#!/usr/bin/env python3
"""Sync shared/pymc_hooks into self-contained plugin directories.

Run without flags to sync vendored copies; run with --check in CI to verify zero drift.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHARED_HOOKS = REPO_ROOT / "shared" / "pymc_hooks"
HOOK_PLUGINS = ("pymc-core", "pymc-marketing")

WRAPPER_CONTENT = '''#!/usr/bin/env python3
"""Self-contained CLI wrapper for vendored pymc_hooks."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pymc_hooks.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
'''


def _iter_source_files() -> list[Path]:
    return sorted(
        p for p in SHARED_HOOKS.rglob("*.py") if "__pycache__" not in p.parts
    )


def sync_plugin(plugin_name: str, check: bool) -> list[str]:
    issues: list[str] = []
    scripts_dir = REPO_ROOT / "plugins" / plugin_name / "hooks" / "scripts"
    vendor_dir = scripts_dir / "pymc_hooks"
    wrapper_path = scripts_dir / "pymc_hook_cli.py"

    source_files = _iter_source_files()
    expected_rel = {p.relative_to(SHARED_HOOKS) for p in source_files}

    if not check:
        vendor_dir.mkdir(parents=True, exist_ok=True)

    # Check/write wrapper
    if wrapper_path.exists():
        current_wrapper = wrapper_path.read_text(encoding="utf-8")
    else:
        current_wrapper = None

    if current_wrapper != WRAPPER_CONTENT:
        if check:
            issues.append(f"Drift in {wrapper_path.relative_to(REPO_ROOT)}")
        else:
            wrapper_path.write_text(WRAPPER_CONTENT, encoding="utf-8")
            wrapper_path.chmod(0o755)

    # Check/write vendored python files
    for src in source_files:
        rel = src.relative_to(SHARED_HOOKS)
        dst = vendor_dir / rel
        src_bytes = src.read_bytes()
        dst_bytes = dst.read_bytes() if dst.exists() else None
        if dst_bytes != src_bytes:
            if check:
                issues.append(f"Drift in {dst.relative_to(REPO_ROOT)}")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src_bytes)

    # Detect stale extra files in vendor_dir
    if vendor_dir.exists():
        for existing in sorted(vendor_dir.rglob("*.py")):
            if "__pycache__" in existing.parts:
                continue
            rel = existing.relative_to(vendor_dir)
            if rel not in expected_rel:
                if check:
                    issues.append(f"Stale file {existing.relative_to(REPO_ROOT)}")
                else:
                    existing.unlink()

    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify vendored hook files match shared/pymc_hooks without modifying disk.",
    )
    args = parser.parse_args(argv)

    all_issues: list[str] = []
    for plugin_name in HOOK_PLUGINS:
        all_issues.extend(sync_plugin(plugin_name, check=args.check))

    if args.check:
        if all_issues:
            for issue in all_issues:
                print(issue, file=sys.stderr)
            print(
                "Run `python3 scripts/sync_plugins.py` to refresh vendored plugin hooks.",
                file=sys.stderr,
            )
            return 1
        print("All vendored plugin hook scripts are in sync.")
        return 0

    print(f"Synced shared/pymc_hooks into: {', '.join(HOOK_PLUGINS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
