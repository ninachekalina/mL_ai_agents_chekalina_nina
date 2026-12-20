#!/usr/bin/env python3
"""Генератор банка контрольных вопросов по textbook_b.md.

Модель берётся из окружения : OPENAI_API_KEY / OPENAI_BASE_URL /
OPENAI_MODEL. Имя модели в коде не задаётся.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from parser import Chapter, Paragraph, parse_textbook

PROMPT_TEMPLATE = """Ты — методист по разработке контрольных вопросов к учебному материалу.

Ниже дан учебный абзац. Твоя задача — составить 2–3 контрольных вопроса по нему.

ПРАВИЛА:
1. Вопрос, эталонный ответ и ключевые токены строятся ТОЛЬКО из фактов и терминов
   этого абзаца. Запрещено вводить какие-либо сведения, которых нет в абзаце.
2. Вопрос должен быть полностью решаем из содержания данного абзаца. Сценарий
   не должен требовать знаний сверх абзаца: ситуация задаётся так, чтобы ответ
   целиком опирался на факты абзаца.
3. Запрещены обороты-ссылки на абзац в тексте вопроса: «согласно абзацу»,
   «допускает абзац», «как указано в тексте» и подобные. Вопрос формулируется
   как самостоятельная задача.
4. Типы вопросов: fact (прямой факт), comparison (сравнение понятий из абзаца),
   scenario (практическая ситуация на основе факта абзаца).
5. Уровни: 1 — воспроизвести формулировку; 2 — объяснить связь; 3 — применить к ситуации.
   Выдай смесь типов и уровней, не повторяй один и тот же тип.
6. Эталонный ответ — 1–3 предложения. Он должен быть полным ответом на вопрос.
   Эталон самодостаточен: перечисления в нём не заменяются местоимениями
   («все они», «они»).
7. key_tokens — 3–6 ключевых слов или чисел эталона. Каждый токен из key_tokens
   обязан присутствовать в reference_answer дословно и в абзаце. Термин считается
   покрытым, если студент употребил его (или его прямой синоним из абзаца).

АБЗАЦ:
{paragraph}

Верни ответ строго в формате JSON без пояснений:
{{
  "questions": [
    {{
      "type": "fact | comparison | scenario",
      "level": 1 | 2 | 3,
      "question": "текст вопроса",
      "reference_answer": "эталонный ответ",
      "key_tokens": ["токен1", "токен2", ...]
    }}
  ]
}}"""

# Абзацы, из которых нельзя строить вопросы (оборваны в исходнике).
# id -> метка-причина, попадающая в review_report.md.
EXCLUDED_PARAGRAPHS = {
    "ch02_p07": "excluded_fragment",
}

# Обороты-ссылки на абзац, запрещённые в тексте вопроса.
BANNED_TURNOVERS = (
    "согласно абзацу",
    "допускает абзац",
    "как указано в тексте",
)

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
WORD_RE = re.compile(r"\w+", re.UNICODE)
CAP_WORD_RE = re.compile(r"[A-ZА-ЯЁ][\w\-]*", re.UNICODE)


def normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


# Окончания, которые снимаются при грубом стемминге. Сначала длинные.
RU_ENDINGS = tuple(sorted(
    (
        "иями", "ями", "ами", "ыми", "ими",
        "ого", "его", "ому", "ему", "ени", "ень",
        "ой", "ый", "ий", "ых", "ая", "яя", "ое", "ее", "ые", "ие",
        "ую", "юю", "ов", "ев", "ей", "ом", "ем", "ём", "ах", "ях", "ам", "ям",
        "ся", "сь", "ть",
        "а", "я", "ы", "и", "е", "о", "у", "ю", "й", "ь",
    ),
    key=len,
    reverse=True,
))
RU_VOWELS = set("аеёиоуыэюя")


def _strip_ending(word: str) -> str:
    for suffix in RU_ENDINGS:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def stem(word: str) -> str:
    """Минимальная основа (не короче 3 букв) после снятия окончания."""
    return _strip_ending(normalize(word).strip())


def _stem_variants(word: str) -> set[str]:
    """Основа и её вариант без беглой внутренней гласной (узел -> узл)."""
    base = stem(word)
    variants = {base}
    for index, char in enumerate(base):
        if index > 0 and char in RU_VOWELS:
            shortened = base[:index] + base[index + 1:]
            if len(shortened) >= 3:
                variants.add(shortened)
    return variants


def _stems_match(left: str, right: str) -> bool:
    """Равные основы или одна — префикс другой с хвостом не длиннее 3."""
    if left == right:
        return True
    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    return longer.startswith(shorter) and len(longer) - len(shorter) <= 3


def extract_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start : end + 1])


def paragraph_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ModelClient:
    def __init__(self) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")
        self.model = os.environ.get("OPENAI_MODEL")
        if not api_key or not self.model:
            raise RuntimeError("OPENAI_API_KEY / OPENAI_MODEL не заданы в окружении")
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=180)

    def generate(self, paragraph: str) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(paragraph=paragraph)}],
            temperature=0.2,
        )
        return extract_json(response.choices[0].message.content or "")


def token_covered(token: str, text: str) -> bool:
    token_norm = normalize(token).strip()
    if not token_norm:
        return False
    if token_norm in normalize(text):
        return True
    words = [w for w in WORD_RE.findall(token_norm) if len(w) >= 3]
    if not words:
        return False
    text_stems: set[str] = set()
    for word in WORD_RE.findall(text):
        text_stems |= _stem_variants(word)
    return all(
        any(_stems_match(variant, text_stem)
            for variant in _stem_variants(word)
            for text_stem in text_stems)
        for word in words
    )


def check_question(question: dict, paragraph: str) -> list[str]:
    flags: list[str] = []
    q_text = f"{question.get('question', '')} {question.get('reference_answer', '')}"

    # 1. Числа из вопроса и эталона должны дословно встречаться в абзаце.
    for number in NUMBER_RE.findall(q_text):
        if number not in paragraph:
            flags.append("number_mismatch")
            break

    # 2. Каждый key_token должен быть в эталоне и в абзаце.
    reference = question.get("reference_answer", "")
    tokens = question.get("key_tokens") or []
    if not tokens or not all(
        token_covered(t, reference) and token_covered(t, paragraph) for t in tokens
    ):
        flags.append("token_mismatch")

    # 3. Имена сущностей с заглавной буквы внутри предложения, которых нет в абзаце.
    paragraph_stems = {stem(w) for w in WORD_RE.findall(paragraph)}
    for source in (question.get("question", ""), reference):
        for sentence in re.split(r"[.!?…]+", source):
            words = WORD_RE.findall(sentence)
            for index, word in enumerate(words):
                if index == 0 or not word[:1].isupper():
                    continue
                if stem(word) not in paragraph_stems:
                    flags.append("unknown_entity")
                    break
            else:
                continue
            break

    # 4. Запрещённые обороты-ссылки на абзац в тексте вопроса.
    question_text = normalize(question.get("question", ""))
    if any(turnover in question_text for turnover in BANNED_TURNOVERS):
        flags.append("banned_turnover")

    return flags


def build_questions(
    chapters: list[Chapter],
    selected: list[int] | None,
    client: ModelClient,
    cache_path: Path,
) -> tuple[list[dict], list[dict]]:
    cache: dict[str, list[dict]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    result: list[dict] = []
    review_entries: list[dict] = []
    for chapter in chapters:
        if selected is not None and chapter.number not in selected:
            continue
        for paragraph in chapter.paragraphs:
            if paragraph.id in EXCLUDED_PARAGRAPHS:
                review_entries.append(
                    {
                        "paragraph_id": paragraph.id,
                        "q_id": None,
                        "flags": [EXCLUDED_PARAGRAPHS[paragraph.id]],
                        "question": None,
                    }
                )
                continue
            key = paragraph_hash(paragraph.text)
            raw_questions = cache.get(key)
            if raw_questions is None:
                raw_questions = fetch_questions(client, paragraph, review_entries)
                if raw_questions is None:
                    continue
                cache[key] = raw_questions

            questions = []
            for index, raw in enumerate(raw_questions, start=1):
                flags = check_question(raw, paragraph.text)
                questions.append(
                    {
                        "q_id": f"{paragraph.id}_q{index}",
                        "type": raw.get("type"),
                        "level": raw.get("level"),
                        "question": raw.get("question", ""),
                        "reference_answer": raw.get("reference_answer", ""),
                        "key_tokens": raw.get("key_tokens", []),
                        "review": f"REVIEW: {', '.join(flags)}" if flags else None,
                    }
                )
                if flags:
                    review_entries.append(
                        {
                            "paragraph_id": paragraph.id,
                            "q_id": f"{paragraph.id}_q{index}",
                            "flags": flags,
                            "question": raw.get("question", ""),
                        }
                    )

            result.append(
                {
                    "id": paragraph.id,
                    "chapter": chapter.number,
                    "paragraph_id": paragraph.id,
                    "questions": questions,
                }
            )

    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return result, review_entries


def fetch_questions(
    client: ModelClient, paragraph: Paragraph, review_entries: list[dict]
) -> list[dict] | None:
    for attempt in (1, 2):
        try:
            payload = client.generate(paragraph.text)
            questions = payload.get("questions")
            if not isinstance(questions, list) or not questions:
                raise ValueError("empty questions list")
            return questions
        except Exception as exc:  # noqa: BLE001 - одна повторная попытка, затем пропуск
            print(
                f"  [{paragraph.id}] попытка {attempt}/2 не удалась: {exc}",
                file=sys.stderr,
            )
    review_entries.append(
        {
            "paragraph_id": paragraph.id,
            "q_id": None,
            "flags": ["json_error"],
            "question": None,
        }
    )
    return None


def write_review_report(review_entries: list[dict], path: Path) -> None:
    lines = ["# REVIEW-отчёт", ""]
    if not review_entries:
        lines.append("Пометок REVIEW нет.")
    else:
        for item in review_entries:
            q_id = item["q_id"] or item["paragraph_id"]
            lines.append(f"- `{q_id}` — {', '.join(item['flags'])}")
            if item.get("question"):
                lines.append(f"  - вопрос: {item['question']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_chapter_selection(value: str | None) -> list[int] | None:
    if not value:
        return None
    numbers: list[int] = []
    for part in value.split(","):
        part = part.strip().lower().replace("ch", "")
        if part:
            numbers.append(int(part))
    return numbers


def print_check(chapters: list[Chapter], selected: list[int] | None) -> None:
    chosen = [c for c in chapters if selected is None or c.number in selected]

    def active(chapter: Chapter) -> int:
        return sum(1 for p in chapter.paragraphs if p.id not in EXCLUDED_PARAGRAPHS)

    paragraphs = sum(active(c) for c in chosen)
    excluded = sum(len(c.paragraphs) - active(c) for c in chosen)
    print("=== QUESTION BUILDER — CHECK (без вызова модели) ===")
    print(f"Глав к обработке: {len(chosen)}")
    print(f"Абзацев к обработке: {paragraphs}")
    print(f"Вызовов модели (по одному на абзац): {paragraphs}")
    print("Ожидаемый объём: 2–3 вопроса на абзац "
          f"({paragraphs * 2}–{paragraphs * 3} вопросов)")
    if excluded:
        print(f"Исключено абзацев: {excluded}")
        for c in chosen:
            for p in c.paragraphs:
                if p.id in EXCLUDED_PARAGRAPHS:
                    print(f"  - {p.id}: {EXCLUDED_PARAGRAPHS[p.id]}")
    print()
    for chapter in chosen:
        print(f"  {chapter.number:02d}  {chapter.title:<24} абзацев: {active(chapter):>2}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser_arg = argparse.ArgumentParser(description="Генератор контрольных вопросов")
    parser_arg.add_argument("--textbook", default="textbook_b.md")
    parser_arg.add_argument("--chapter", help="номер(а) глав: 02 или 02,03")
    parser_arg.add_argument("--check", action="store_true", help="только план без модели")
    parser_arg.add_argument("--out", default="questions.json")
    parser_arg.add_argument("--cache", default="questions_cache.json")
    parser_arg.add_argument("--review", default="review_report.md")
    args = parser_arg.parse_args(argv)

    chapters, _ = parse_textbook(args.textbook)
    selected = parse_chapter_selection(args.chapter)

    if args.check:
        print_check(chapters, selected)
        return 0

    client = ModelClient()
    result, review_entries = build_questions(
        chapters, selected, client, Path(args.cache)
    )
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_review_report(review_entries, Path(args.review))

    total_questions = sum(len(entry["questions"]) for entry in result)
    print(f"Готово: абзацев {len(result)}, вопросов {total_questions}, "
          f"пометок REVIEW {len(review_entries)}")
    print(f"Файлы: {args.out}, {args.cache}, {args.review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
