"""Public-release hygiene audit (no book prose printed)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Source-tag / catalog markers only (no verbatim book prose stored here).
BOOK_MARKERS = [
    "zero-to-one-authorized-excerpt",
    "excerpts_catalog",
]

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".cursor"}
SKIP_SUFFIX = {
    ".safetensors",
    ".bin",
    ".pt",
    ".png",
    ".jpg",
    ".pdf",
    ".pyc",
    ".woff",
    ".ttf",
    ".zip",
}


def should_skip(path: Path) -> bool:
    if any(part in SKIP_DIRS for part in path.parts):
        return True
    if path.suffix.lower() in SKIP_SUFFIX:
        return True
    return False


def find_markers(text: str, markers: list[str]) -> list[tuple[int, str]]:
    hits = []
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        for m in markers:
            if m in line:
                hits.append((i, m))
                break
    return hits


def looks_like_secret_line(line: str) -> list[str]:
    low = line.lower()
    flags = []
    if "hf_" in line and "hf_token" not in low:
        # crude: hf_ followed by long alnum
        idx = line.find("hf_")
        if idx >= 0:
            token = "".join(ch for ch in line[idx:] if ch.isalnum() or ch == "_")
            if len(token) > 20:
                flags.append("hf_token_like")
    if "sk-" in line:
        idx = line.find("sk-")
        token = "".join(ch for ch in line[idx:] if ch.isalnum() or ch in "-_")
        if len(token) > 20:
            flags.append("sk_token_like")
    if "akia" in low:
        flags.append("aws_key_like")
    for key in ("api_key", "access_token", "secret_key", "openai_api_key", "hf_token"):
        if key in low and ("=" in line or ":" in line):
            # skip comments / placeholders
            if "your_" in low or "example" in low or "changeme" in low or "${" in line:
                continue
            flags.append("key_assignment:" + key)
    if "bearer " in low:
        flags.append("bearer")
    # private IPs
    for part in line.replace(",", " ").split():
        if part.count(".") == 3:
            bits = part.split(".")
            if all(b.isdigit() for b in bits):
                a, b = int(bits[0]), int(bits[1])
                if a == 10 or (a == 192 and b == 168) or (a == 172 and 16 <= b <= 31):
                    flags.append("private_ip:" + part)
    if "users\\nikhi" in low or "users/nikhi" in low or "/home/nikhi" in low:
        flags.append("username_path")
    return flags


def main() -> None:
    book_hits = []
    secret_hits = []
    env_files = []
    for f in ROOT.rglob("*"):
        if not f.is_file() or should_skip(f):
            continue
        rel = str(f.relative_to(ROOT))
        if f.name.startswith(".env"):
            env_files.append(rel)
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for i, m in find_markers(text, BOOK_MARKERS):
            book_hits.append((rel, i, m))
        for i, line in enumerate(text.splitlines(), 1):
            for flag in looks_like_secret_line(line):
                secret_hits.append((rel, i, flag, line.strip()[:100]))

    print("=== ENV FILES ===")
    for e in env_files:
        print(e)
    print("=== BOOK / EXCERPT MARKERS ===")
    print("count", len(book_hits))
    for rel, i, m in book_hits:
        tracked_note = ""
        print(f"{rel}:{i}  marker={m}")
    print("=== SECRET / PRIVATE META ===")
    print("count", len(secret_hits))
    for rel, i, flag, preview in secret_hits:
        print(f"{rel}:{i} [{flag}] {preview}")


if __name__ == "__main__":
    main()
