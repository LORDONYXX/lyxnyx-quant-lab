"""LYXNYX secret guard - สแกนหาคีย์/รหัสที่หลุดเข้าไฟล์ก่อน commit
แนวคิดจาก betterleaks/gitleaks: จับ pattern ที่รู้จัก + ปิดบังค่าในรายงาน
เขียนเองแบบเบา ไม่ต้องลง binary Go

ใช้:
    python tools/secret_guard.py                 # สแกนทั้ง repo
    python tools/secret_guard.py website         # สแกนเฉพาะโฟลเดอร์
    python tools/secret_guard.py --staged        # สแกนเฉพาะไฟล์ที่ git add แล้ว

ทางออก: พบ = exit code 1 (ใช้เป็น pre-commit hook ได้)
คีย์จริงไม่เคยถูกพิมพ์เต็ม มีแค่ 6 ตัวแรก + ความยาว
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ไฟล์ที่ไม่ต้องสแกน (ไบนารี ภาพ ฟอนต์ ฯลฯ)
SKIP_EXT = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".woff",
    ".woff2", ".ttf", ".otf", ".mp4", ".webm", ".pyc", ".pkl", ".npy", ".parquet",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}

# (ชื่อกฎ, regex) เรียงจากเฉพาะ -> กว้าง
RULES: list[tuple[str, re.Pattern[str]]] = [
    ("private-key-block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("github-pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,255}\b")),
    ("github-fine-pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{50,255}\b")),
    ("binance-key", re.compile(r"\b[A-Za-z0-9]{64}\b")),  # จับกว้าง จะกรองด้วยบริบทต่อ
    ("openai-key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("twelvedata-key", re.compile(r"\b[0-9a-f]{32}\b")),  # ต้องมีบริบท apikey ใกล้ๆ
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("generic-assignment", re.compile(
        r"(?i)\b(?:api[_-]?key|apikey|secret|token|passwd|password)\b\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{16,})"
    )),
]

# คำที่บอกว่าเป็นตัวอย่าง ไม่ใช่คีย์จริง
PLACEHOLDER = re.compile(
    r"(?i)(example|sample|placeholder|your[_-]?key|changeme|xxxx|test|dummy|redacted|\[redacted\])"
)
# บริบทที่ทำให้ 64-hex / 32-hex น่าเป็นคีย์จริง
CTX = re.compile(r"(?i)(binance|api[_-]?key|apikey|tda|twelve|secret|apiKey)")


def mask(s: str) -> str:
    if len(s) <= 8:
        return "*" * len(s)
    return s[:6] + "*" * (len(s) - 6) + f" ({len(s)} chars)"


def iter_files(target: Path):
    if target.is_file():
        yield target
        return
    for p in target.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in SKIP_EXT:
            continue
        yield p


def staged_files() -> list[Path]:
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    return [ROOT / line.strip() for line in out.stdout.splitlines() if line.strip()]


def scan_file(path: Path) -> list[tuple[int, str, str]]:
    hits: list[tuple[int, str, str]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return hits
    for lineno, line in enumerate(text.splitlines(), 1):
        for rule, pat in RULES:
            for m in pat.finditer(line):
                secret = m.group(1) if m.groups() else m.group(0)
                if PLACEHOLDER.search(secret) or PLACEHOLDER.search(line):
                    continue
                # กฎกว้างต้องมีบริบทกำกับ กัน false positive เช่น hash หรือ id ยาว
                if rule in {"binance-key", "twelvedata-key"} and not CTX.search(line):
                    continue
                hits.append((lineno, rule, mask(secret)))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description="สแกนหาคีย์หลุดใน repo LYXNYX")
    ap.add_argument("target", nargs="?", default=str(ROOT))
    ap.add_argument("--staged", action="store_true", help="สแกนเฉพาะไฟล์ที่ git add แล้ว")
    args = ap.parse_args()

    files = staged_files() if args.staged else list(iter_files(Path(args.target)))
    files = [f for f in files if f.exists() and f.suffix.lower() not in SKIP_EXT]

    total = 0
    for f in files:
        for lineno, rule, masked in scan_file(f):
            rel = f.relative_to(ROOT) if ROOT in f.parents or f == ROOT else f
            print(f"  [!] {rel}:{lineno}  [{rule}]  {masked}")
            total += 1

    print(f"\nสแกน {len(files)} ไฟล์  |  พบ {total} จุด")
    if total:
        print("อย่า commit ไฟล์นี้ ให้ย้ายคีย์ไป OpenBot Vault หรือ .env (ถูก gitignore อยู่)")
        return 1
    print("ไม่พบคีย์หลุด ปลอดภัยที่จะ commit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
