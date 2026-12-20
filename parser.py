#!/usr/bin/env python3
"""Парсер textbook_b.md: главы -> абзацы с идентификаторами chNN_pMM."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Поддерживаем оба формата:
#   "# Глава 02. Название"
#   "# 02_bigdata_types"
HEADER_RE = re.compile(r"^#\s+(?:Глава\s+)?(\d+)\s*[._]?\s*(.*?)\s*$")
THESIS_RE = re.compile(r"ТЕЗИС\s*:")


@dataclass
class Paragraph:
    id: str
    text: str


@dataclass
class Chapter:
    number: int
    title: str
    heading: str
    paragraphs: list[Paragraph] = field(default_factory=list)


def _clean_title(rest: str) -> str:
    rest = rest.strip()
    if rest.startswith("_") or rest.startswith("."):
        rest = rest[1:].strip()
    return rest


def parse_textbook(path: str | Path) -> tuple[list[Chapter], list[str]]:
    """Возвращает (главы, артефакты). Всё до первой главы игнорируется."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()

    chapters: list[Chapter] = []
    artifacts: list[str] = []
    current: Chapter | None = None
    body: list[str] = []

    def flush_paragraphs() -> None:
        if current is None:
            return
        raw = "\n".join(body)
        for block in re.split(r"\n\s*\n", raw):
            block = block.strip()
            if not block:
                continue
            pid = f"ch{current.number:02d}_p{len(current.paragraphs) + 1:02d}"
            current.paragraphs.append(Paragraph(id=pid, text=block))
        body.clear()

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            match = HEADER_RE.match(stripped)
            if match:
                flush_paragraphs()
                number = int(match.group(1))
                current = Chapter(
                    number=number,
                    title=_clean_title(match.group(2)),
                    heading=stripped,
                )
                chapters.append(current)
                continue
        if current is not None:
            body.append(line)

        for _ in THESIS_RE.finditer(line):
            artifacts.append(f"строка {lineno}: {stripped}")

    flush_paragraphs()
    return chapters, artifacts


def print_check(chapters: list[Chapter], artifacts: list[str]) -> None:
    print("=== ПРОВЕРКА СТРУКТУРЫ textbook_b.md ===")
    print(f"Глав найдено: {len(chapters)}")
    print(f"Абзацев всего: {sum(len(c.paragraphs) for c in chapters)}")
    print()
    print("Абзацев по главам:")
    for chapter in chapters:
        first = chapter.paragraphs[0].id if chapter.paragraphs else "-"
        last = chapter.paragraphs[-1].id if chapter.paragraphs else "-"
        print(
            f"  {chapter.number:02d}  {chapter.title:<24} "
            f"абзацев: {len(chapter.paragraphs):>2}  "
            f"({first}..{last})   [{chapter.heading}]"
        )

    numbers = [c.number for c in chapters]
    missing = [n for n in range(min(numbers), max(numbers) + 1) if n not in numbers] if numbers else []
    duplicates = sorted({n for n in numbers if numbers.count(n) > 1})
    print()
    print(f"Пропущенные номера глав: {missing or 'нет'}")
    print(f"Дублирующиеся номера глав: {duplicates or 'нет'}")
    print()
    print(f"Артефакты «ТЕЗИС:»: {len(artifacts)}")
    for item in artifacts:
        print(f"  - {item}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Парсер учебника")
    parser.add_argument("path", nargs="?", default="textbook_b.md")
    parser.add_argument("--check", action="store_true", help="только проверить структуру")
    args = parser.parse_args(argv)

    chapters, artifacts = parse_textbook(args.path)
    if args.check:
        print_check(chapters, artifacts)
        return 0

    for chapter in chapters:
        for paragraph in chapter.paragraphs:
            print(f"{paragraph.id}\t{paragraph.text[:80]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
