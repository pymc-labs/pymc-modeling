"""Manifest, skill frontmatter, link integrity, and vendoring sync tests."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGINS_DIR = REPO_ROOT / "plugins"
MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}

    meta: dict[str, str] = {}
    current_key: str | None = None
    for line in lines[1:end_idx]:
        if re.match(r"^[A-Za-z0-9_-]+\s*:", line):
            key, val = line.split(":", 1)
            current_key = key.strip()
            val = val.strip()
            meta[current_key] = "" if val in (">", ">-", "|", "|-") else val
        elif current_key and line.startswith((" ", "\t")):
            existing = meta[current_key]
            addition = line.strip()
            meta[current_key] = f"{existing} {addition}".strip()
    return meta


def _strip_fenced_code(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


class TestPluginEcosystem(unittest.TestCase):
    def test_marketplace_manifest_valid(self) -> None:
        mp_path = REPO_ROOT / ".claude-plugin" / "marketplace.json"
        self.assertTrue(mp_path.is_file(), "Missing .claude-plugin/marketplace.json")
        data = json.loads(mp_path.read_text(encoding="utf-8"))
        self.assertEqual(data["name"], "pymc-modeling")
        self.assertTrue(data["plugins"])

        plugin_names = set()
        for entry in data["plugins"]:
            name = entry["name"]
            self.assertNotIn(name, plugin_names, f"Duplicate plugin name {name}")
            plugin_names.add(name)
            source = (REPO_ROOT / entry["source"]).resolve()
            self.assertTrue(
                source.is_dir(), f"Missing plugin source: {entry['source']}"
            )
            plugin_manifest = source / ".claude-plugin" / "plugin.json"
            if plugin_manifest.is_file():
                plugin_data = json.loads(plugin_manifest.read_text(encoding="utf-8"))
                self.assertEqual(
                    entry.get("version"),
                    plugin_data.get("version"),
                    f"Version mismatch between marketplace.json and {plugin_manifest}",
                )
            for skill_rel in entry.get("skills", []):
                skill_dir = (REPO_ROOT / skill_rel).resolve()
                self.assertTrue(
                    (skill_dir / "SKILL.md").is_file(),
                    f"Missing SKILL.md referenced in marketplace: {skill_rel}",
                )

        for expected in (
            "pymc-core",
            "pymc-marketing",
            "causalpy",
            "pymc-mlops",
            "pymc-modeling",
            "pymc-all",
        ):
            self.assertIn(expected, plugin_names)

    def test_antigravity_plugins_json_valid(self) -> None:
        ag_path = REPO_ROOT / ".agents" / "plugins.json"
        self.assertTrue(ag_path.is_file(), "Missing .agents/plugins.json")
        data = json.loads(ag_path.read_text(encoding="utf-8"))
        entries = data.get("entries", [])
        self.assertTrue(entries)
        for entry in entries:
            target = (REPO_ROOT / entry["path"]).resolve()
            self.assertTrue(
                target.is_dir(), f"Missing Antigravity plugins dir: {target}"
            )

    def test_each_plugin_has_dual_manifests_and_valid_hooks(self) -> None:
        plugin_dirs = sorted(p for p in PLUGINS_DIR.iterdir() if p.is_dir())
        self.assertEqual(
            [p.name for p in plugin_dirs],
            ["causalpy", "pymc-core", "pymc-marketing", "pymc-mlops"],
        )

        for plugin_dir in plugin_dirs:
            ag_manifest = plugin_dir / "plugin.json"
            cc_manifest = plugin_dir / ".claude-plugin" / "plugin.json"
            self.assertTrue(ag_manifest.is_file(), f"Missing {ag_manifest}")
            self.assertTrue(cc_manifest.is_file(), f"Missing {cc_manifest}")

            ag_data = json.loads(ag_manifest.read_text(encoding="utf-8"))
            cc_data = json.loads(cc_manifest.read_text(encoding="utf-8"))
            self.assertEqual(ag_data["name"], plugin_dir.name)
            self.assertEqual(cc_data["name"], plugin_dir.name)
            self.assertTrue(cc_data.get("version"))
            self.assertTrue(cc_data.get("description"))

            rules_file = plugin_dir / "rules" / "AGENTS.md"
            self.assertTrue(rules_file.is_file(), f"Missing {rules_file}")
            self.assertLessEqual(
                len(rules_file.read_text(encoding="utf-8").splitlines()),
                40,
                f"Keep {rules_file} concise (progressive disclosure)",
            )

            ag_hooks = plugin_dir / "hooks.json"
            cc_hooks = plugin_dir / "hooks" / "hooks.json"
            self.assertEqual(
                ag_hooks.is_file(),
                cc_hooks.is_file(),
                f"Dual hook manifests must both exist or both be absent in {plugin_dir.name}",
            )
            if ag_hooks.is_file():
                ag_h = json.loads(ag_hooks.read_text(encoding="utf-8"))
                cc_h = json.loads(cc_hooks.read_text(encoding="utf-8"))
                self.assertIsInstance(ag_h, dict)
                self.assertIn("hooks", cc_h)
                cli_script = plugin_dir / "hooks" / "scripts" / "pymc_hook_cli.py"
                self.assertTrue(cli_script.is_file(), f"Missing {cli_script}")

    def test_all_skills_have_valid_frontmatter_and_license(self) -> None:
        skill_files = sorted(PLUGINS_DIR.glob("*/skills/*/SKILL.md"))
        self.assertEqual(len(skill_files), 13)

        seen_names: set[str] = set()
        for skill_md in skill_files:
            skill_dir = skill_md.parent
            meta = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            self.assertEqual(
                meta.get("name"),
                skill_dir.name,
                f"Frontmatter name mismatch in {skill_md}",
            )
            self.assertTrue(
                meta.get("description"),
                f"Missing description in {skill_md}",
            )
            self.assertNotIn(skill_dir.name, seen_names)
            seen_names.add(skill_dir.name)
            self.assertTrue(
                (skill_dir / "LICENSE").is_file(),
                f"Missing standalone LICENSE in {skill_dir}",
            )

    def test_no_broken_relative_markdown_links(self) -> None:
        md_files = [REPO_ROOT / "README.md", *sorted(PLUGINS_DIR.rglob("*.md"))]
        broken: list[str] = []

        for md_file in md_files:
            content = _strip_fenced_code(md_file.read_text(encoding="utf-8"))
            for match in MARKDOWN_LINK_RE.finditer(content):
                raw_target = match.group(1).strip()
                if not raw_target or raw_target.startswith(
                    ("http://", "https://", "mailto:", "#", "file://")
                ):
                    continue
                target_path_str = raw_target.split("#", 1)[0].strip()
                if not target_path_str:
                    continue
                resolved = (md_file.parent / target_path_str).resolve()
                if not resolved.exists():
                    broken.append(f"{md_file.relative_to(REPO_ROOT)} -> {raw_target}")

        self.assertEqual(broken, [], "Broken markdown links:\n" + "\n".join(broken))

    def test_vendored_hook_scripts_in_sync(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "sync_plugins.py"), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"sync_plugins.py --check failed:\n{proc.stdout}\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
