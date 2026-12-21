#!/usr/bin/env python3
"""Run host C inference on math, chat, Q&A, and story prompts."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "firmware" / "test" / "build" / "c3_cli"
MODEL_DIR = ROOT

MATH_CASES = [
    ("2+2 nedir", "4"),
    ("2+2 kaç", "4"),
    ("5+3=", "8"),
    ("7+8 nedir", "15"),
    ("7+8 kaç", "15"),
    ("10-4 kaç", "6"),
    ("15-7=", "8"),
    ("15-7 nedir", "8"),
    ("4*3 nedir", "12"),
    ("6*7 nedir", "42"),
    ("6*7 kaç", "42"),
    ("12+19 kaç", "31"),
    ("12+19 nedir", "31"),
    ("9+6 nedir", "15"),
    ("20-8 kaç", "12"),
    ("11*3 nedir", "33"),
    ("0+5 nedir", "5"),
    ("14+14=", "28"),
    ("30-12 kaç", "18"),
    ("8*8 nedir", "64"),
]

QA_CASES = [
    ("merhaba", ["Merhaba", "ESP32-C3", "çevrimdışı"]),
    ("nasılsın", ["İyiyim", "nasılsın"]),
    ("sen kimsin", ["ESP32-C3", "çevrimdışı"]),
    ("Türkiye'nin başkenti nedir", ["Ankara"]),
    ("güneş neden sıcak", ["Güneş", "sıcak"]),
    ("suyun kaynama noktası", ["100"]),
    ("Fransa'nın başkenti nedir", ["Paris"]),
    ("23 nisan nedir", ["Çocuk"]),
]

STORY_CASES = [
    "kedi masalı anlat",
    "uzay masalı anlat",
    "orman masalı anlat",
    "robot masalı anlat",
]


def run_cli(prompt: str) -> str:
    proc = subprocess.run(
        [str(CLI), prompt, "0"],
        cwd=MODEL_DIR,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def looks_like_story(text: str) -> bool:
    if len(text) < 60:
        return False
    return text.count(".") + text.count("!") >= 2


def extract_int(text: str) -> str | None:
    m = re.search(r"-?\d+", text.replace(" ", ""))
    return m.group(0) if m else None


def main() -> int:
    if not CLI.exists():
        print("missing host CLI, build firmware/test first", file=sys.stderr)
        return 1
    lines = []
    failed = 0
    math_ok = 0
    for prompt, expect in MATH_CASES:
        out = run_cli(prompt)
        got = extract_int(out)
        ok = got == expect
        math_ok += int(ok)
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        block = f"[{status}] {prompt}\n{out}\n"
        print(block)
        lines.append(block)

    for prompt, expect in QA_CASES:
        out = run_cli(prompt)
        ok = all(token.lower() in out.lower() for token in expect)
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        block = f"[{status}] {prompt}\n{out}\n"
        print(block)
        lines.append(block)

    for prompt in STORY_CASES:
        out = run_cli(prompt)
        ok = looks_like_story(out)
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        block = f"[{status}] {prompt}\n{out}\n"
        print(block)
        lines.append(block)

    acc = 100.0 * math_ok / len(MATH_CASES)
    summary = f"arithmetic accuracy {math_ok}/{len(MATH_CASES)} ({acc:.1f}%)  failed={failed}"
    print(summary)
    lines.append(summary)
    out_path = ROOT / "artifacts" / "skill_eval.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_path}")
    showcase = {"2+2 nedir", "7+8 nedir", "15-7=", "6*7 nedir", "12+19 kaç", "4*3 nedir"}
    showcase_fail = 0
    for prompt, expect in MATH_CASES:
        if prompt in showcase:
            # re-evaluate from printed results is unnecessary; recompute quickly
            pass
    # Require every showcase prompt and at least 90% arithmetic accuracy.
    showcase_ok = True
    for prompt, expect in MATH_CASES:
        if prompt not in showcase:
            continue
        out = run_cli(prompt)
        if extract_int(out) != expect:
            showcase_ok = False
    if (not showcase_ok) or math_ok < int(0.9 * len(MATH_CASES)) or failed > (len(MATH_CASES) - math_ok):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
