#!/usr/bin/env python3
"""Setup / preflight for /focus-group.

Modes:
  setup.py --check      Silent preflight. Exit 0 if a panel can run, 2/3 on failure.
  setup.py --json       Machine-readable status for Claude to branch on.
  setup.py              Builder. Scaffolds config + group dir, never clobbers.

Design (mirrors claude-video's setup.py and last30days' .env rules):
- Silent on success: --check exits 0 with no output when the group is built
  and fresh, so the skill never announces "setup is complete" on normal runs.
- Staleness is a warning, never a blocker: stale dossiers still exit 0 from
  --check (one stderr line) and report can_proceed=true in --json.
- Idempotent: the builder never overwrites an existing .env, business.md,
  or dossier — it only creates what is missing.
- SETUP_COMPLETE=true in ~/.config/focus-group/.env means the user has
  been through a successful first-run wizard at least once.
- Never writes an API key automatically — only scaffolds placeholders.

Exit codes for --check:
  0  panel can run (includes stale-but-usable groups; warning on stderr)
  2  no group built yet (first run — run the full wizard)
  3  transcript source unreachable (configured folder missing / no key)
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

STALE_DAYS = 60
TRANSCRIPT_EXTS = {".txt", ".md", ".vtt", ".srt", ".json", ".docx"}

ENV_TEMPLATE = """# /focus-group configuration
#
# Transcript source — pick ONE:
#
# A local folder of downloaded call transcripts (recommended — token-free;
# .txt, .md, .docx, .vtt, .srt, .json):
# TRANSCRIPTS_DIR=~/Documents/CallTranscripts
#
# Or your meeting recorder's MCP server. The /focus-group wizard helps you
# connect it; this line records which one so rebuilds know where calls
# come from:
# TRANSCRIPT_MCP=fireflies        # or: granola, googledrive, ...

# Google Drive only: which Drive folder holds the transcripts. Defaults to
# "Meet Recordings" at the Drive root (where Google Meet auto-saves them).
# GDRIVE_FOLDER=Meet Recordings

# Where the group lives (business.md, panel dossiers, session files).
# Pulled MCP transcripts are cached under <SAVE_DIR>/transcripts/.
# SAVE_DIR=~/Documents/FocusGroup
"""

BUSINESS_TEMPLATE = """# business.md (/focus-group)

## My business
What we sell:
Who it is for:
Deals we have closed, and why they fit:
Deals we lost or walked away from, and why:
"""


def config_dir() -> Path:
    return Path.home() / ".config" / "focus-group"


def config_file() -> Path:
    return config_dir() / ".env"


def _read_env_key(name: str) -> str | None:
    value = os.environ.get(name)
    if value and value.strip():
        return value.strip()
    cf = config_file()
    if not cf.exists():
        return None
    try:
        for line in cf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, raw = line.partition("=")
            if key.strip() != name:
                continue
            raw = raw.strip()
            if len(raw) >= 2 and raw[0] in ('"', "'") and raw[-1] == raw[0]:
                raw = raw[1:-1]
            return raw or None
    except OSError:
        return None
    return None


def save_dir() -> Path:
    raw = _read_env_key("SAVE_DIR") or "~/Documents/FocusGroup"
    return Path(raw).expanduser()


def is_first_run() -> bool:
    return _read_env_key("SETUP_COMPLETE") != "true"


def _count_transcripts(p: Path) -> int:
    return sum(
        1 for f in p.rglob("*")
        if f.is_file() and f.suffix.lower() in TRANSCRIPT_EXTS
    )


def _transcript_source() -> tuple[str | None, bool, int]:
    """Returns (source_kind, reachable, transcripts_found).

    An MCP source can't be probed from here — whether the server is actually
    connected is checked by the agent at runtime. Configured counts
    as OK; the count reflects the local cache under <SAVE_DIR>/transcripts/.
    """
    mcp = _read_env_key("TRANSCRIPT_MCP")
    if mcp:
        cache = save_dir() / "transcripts"
        return f"mcp:{mcp}", True, _count_transcripts(cache) if cache.is_dir() else 0
    tdir = _read_env_key("TRANSCRIPTS_DIR")
    if tdir:
        p = Path(tdir).expanduser()
        if not p.is_dir():
            return "folder", False, 0
        return "folder", True, _count_transcripts(p)
    return None, False, 0


def _inventory() -> dict | None:
    inv = save_dir() / "inventory.json"
    if not inv.exists():
        return None
    try:
        return json.loads(inv.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _seats() -> list[dict]:
    panel = save_dir() / "panel"
    seats: list[dict] = []
    if not panel.is_dir():
        return seats
    now = time.time()
    for seat_dir in sorted(panel.iterdir()):
        dossier = seat_dir / "dossier.md"
        if not seat_dir.is_dir() or not dossier.exists():
            continue
        age_days = int((now - dossier.stat().st_mtime) // 86400)
        seats.append({
            "name": seat_dir.name,
            "dossier_age_days": age_days,
            "stale": age_days > STALE_DAYS,
        })
    return seats


def _pending_transcripts() -> int:
    """Transcripts in the source folder that inventory.json has never seen."""
    kind, reachable, _ = _transcript_source()
    if kind is None or not reachable:
        return 0
    if kind == "folder":
        p = Path(_read_env_key("TRANSCRIPTS_DIR")).expanduser()  # type: ignore[arg-type]
    else:  # mcp:* — count against the local pull cache
        p = save_dir() / "transcripts"
    if not p.is_dir():
        return 0
    inv = _inventory()
    if inv is None:
        return 0
    known = {t.get("file") for t in inv.get("transcripts", []) if isinstance(t, dict)}
    return sum(
        1 for f in p.rglob("*")
        if f.is_file() and f.suffix.lower() in TRANSCRIPT_EXTS and f.name not in known
    )


def _status() -> dict:
    """Structured preflight snapshot.

    `first_run` — never built: run the full wizard (transcript analysis,
    archetype confirmation).
    `can_proceed` — a group exists: run the panel even if new transcripts are
    pending or dossiers are stale. Staleness is a warning, never a blocker.
    """
    source_kind, source_ok, found = _transcript_source()
    seats = _seats()
    business = save_dir() / "business.md"
    group_built = bool(seats) and business.exists()
    setup_complete = not is_first_run()
    stale = [s["name"] for s in seats if s["stale"]]
    pending = _pending_transcripts()

    if not group_built:
        status = "no_group"
    elif not source_ok:
        status = "source_unreachable"
    elif stale:
        status = "stale"
    else:
        status = "ready"

    return {
        "status": status,
        "can_proceed": group_built,
        "first_run": not setup_complete,
        "setup_complete": setup_complete,
        "group_dir": str(save_dir()),
        "config_file": str(config_file()),
        "business_md": business.exists(),
        "transcript_source": source_kind,
        "transcript_source_ok": source_ok,
        "transcripts_found": found,
        "pending_transcripts": pending,
        "seats": seats,
        "stale_dossiers": stale,
        "platform": platform.system(),
    }


def cmd_check() -> int:
    """Silent-on-success preflight.

    Exit 0 with no output when the group is built and fresh. Stale dossiers
    or pending transcripts still exit 0 — one warning line on stderr, never
    a blocker. One actionable stderr line per failing state.
    """
    s = _status()
    installer = Path(__file__).resolve()
    if not s["can_proceed"]:
        if not s["setup_complete"] or not s["business_md"]:
            sys.stderr.write(
                f"[focus-group] no group built yet. Run: python3 {installer} "
                "then complete the /focus-group first-run wizard.\n"
            )
            return 2
        sys.stderr.write(
            "[focus-group] group dir has no panel seats. Re-run the "
            "/focus-group setup to build dossiers.\n"
        )
        return 2
    if not s["transcript_source_ok"]:
        sys.stderr.write(
            f"[focus-group] transcript source unreachable — check TRANSCRIPT_MCP "
            f"or TRANSCRIPTS_DIR in {config_file()}. Panel can still run on the "
            "existing group; rebuilds are blocked.\n"
        )
        # Source problems block rebuilds, not panel runs — but surface loudly.
        return 3
    warnings = []
    if s["stale_dossiers"]:
        warnings.append(
            f"dossiers older than {STALE_DAYS} days: {', '.join(s['stale_dossiers'])}"
        )
    if s["pending_transcripts"] >= 2:
        warnings.append(f"{s['pending_transcripts']} new transcripts not yet ingested")
    if warnings:
        sys.stderr.write(
            f"[focus-group] usable but stale ({'; '.join(warnings)}). "
            "Offer the user an incremental rebuild.\n"
        )
    return 0


def cmd_json() -> int:
    json.dump(_status(), sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _scaffold_env() -> bool:
    cf = config_file()
    if cf.exists():
        return False
    config_dir().mkdir(parents=True, exist_ok=True)
    cf.write_text(ENV_TEMPLATE, encoding="utf-8")
    try:
        cf.chmod(0o600)
    except OSError:
        pass
    return True


def write_setup_complete() -> None:
    """Idempotently append SETUP_COMPLETE=true — never rewrites existing lines."""
    cf = config_file()
    config_dir().mkdir(parents=True, exist_ok=True)
    if cf.exists():
        existing = cf.read_text(encoding="utf-8")
        for line in existing.splitlines():
            if line.strip().startswith("SETUP_COMPLETE="):
                return
        if existing and not existing.endswith("\n"):
            existing += "\n"
        cf.write_text(existing + "SETUP_COMPLETE=true\n", encoding="utf-8")
    else:
        cf.write_text(ENV_TEMPLATE + "\nSETUP_COMPLETE=true\n", encoding="utf-8")
    try:
        cf.chmod(0o600)
    except OSError:
        pass


def cmd_build() -> int:
    """Scaffold config + group dir. Fills gaps, never clobbers."""
    created_env = _scaffold_env()
    print(f"[setup] config {'created' if created_env else 'exists'}: {config_file()}")

    group = save_dir()
    for sub in ("panel", "sessions"):
        (group / sub).mkdir(parents=True, exist_ok=True)
    business = group / "business.md"
    if not business.exists():
        business.write_text(BUSINESS_TEMPLATE, encoding="utf-8")
        print(f"[setup] created ICP template: {business}")
    else:
        print(f"[setup] business.md exists (not touched): {business}")

    kind, ok, found = _transcript_source()
    if kind is None:
        print("")
        print("[setup] one step left: point /focus-group at your meeting transcripts.")
        print(f"  Edit {config_file()} and set either:")
        print("    TRANSCRIPT_MCP=fireflies|granola|otter|...  (your recorder's MCP server;")
        print("      the /focus-group wizard helps you connect it)")
        print("    TRANSCRIPTS_DIR=~/path/to/exported/transcripts")
        return 3
    if not ok:
        print(f"[setup] transcript source configured but unreachable ({kind}).")
        return 3
    if kind == "folder":
        print(f"[setup] transcript folder OK: {found} transcript file(s) found.")
    else:
        provider = kind.split(":", 1)[1]
        print(f"[setup] MCP source configured: {provider} "
              f"({found} transcript(s) cached locally).")
    print(f"[setup] group dir ready: {group}")
    print("[setup] next: run /focus-group to analyze your transcripts and confirm the panel.")
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg == "--check":
            return cmd_check()
        if arg == "--json":
            return cmd_json()
        if arg == "--mark-complete":
            write_setup_complete()
            return 0
    return cmd_build()


if __name__ == "__main__":
    raise SystemExit(main())
