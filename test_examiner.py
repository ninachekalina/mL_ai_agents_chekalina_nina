import copy
import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.parse import urlencode

import examiner


def llm_config(**overrides):
    config = {
        "llm_grading_enabled": True,
        "llm_grading_threshold": 0.5,
        "llm_max_retries": 2,
        "llm_retry_backoff_seconds": 0,
        "llm_temperature": 0,
    }
    config.update(overrides)
    return config


def choice_question(q_type="single_choice", correct=None):
    return {
        "q_id": "choice1",
        "type": q_type,
        "level": 2,
        "question": "Выберите верные варианты",
        "options": [
            {"id": "a", "text": "Альфа"},
            {"id": "b", "text": "Бета"},
            {"id": "c", "text": "Гамма"},
            {"id": "d", "text": "Дельта"},
        ],
        "correct_options": correct if correct is not None else ["b"],
        "reference_answer": "Эталон",
    }


def open_question(key_tokens=None):
    return {
        "q_id": "open1",
        "type": "fact",
        "level": 1,
        "question": "Открытый вопрос",
        "key_tokens": key_tokens or ["альфа", "бета", "гамма"],
        "reference_answer": "Альфа, бета, гамма",
    }


class FakeLLMClient:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0
        self.prompts = []

    def complete(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        if not self.results:
            raise AssertionError("Unexpected real or extra LLM call")
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def llm_json(score=0.8, passed=True, feedback="Хороший ответ"):
    return json.dumps(
        {"score": score, "passed": passed, "feedback": feedback},
        ensure_ascii=False,
    )


class IsolatedExaminerTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = TemporaryDirectory()
        self.old_globals = {
            "CONFIG": examiner.CONFIG,
            "SESSIONS": examiner.SESSIONS,
            "LLM_CACHE": examiner.LLM_CACHE,
            "LLM_CACHE_FILE": examiner.LLM_CACHE_FILE,
            "LLM_CLIENT": examiner.LLM_CLIENT,
        }
        examiner.CONFIG = llm_config(llm_grading_enabled=False)
        examiner.SESSIONS = {}
        examiner.LLM_CACHE = {}
        examiner.LLM_CACHE_FILE = Path(self.tempdir.name) / "llm_cache.json"
        examiner.LLM_CLIENT = None

    def tearDown(self):
        for name, value in self.old_globals.items():
            setattr(examiner, name, value)
        self.tempdir.cleanup()


class ChoiceGradingTests(IsolatedExaminerTest):
    def test_single_choice_correct_and_wrong(self):
        q = choice_question()
        correct = examiner.grade_answer("b", q)
        self.assertTrue(correct["pass"])
        self.assertEqual(correct["score"], 1.0)
        self.assertEqual(correct["selected_options"], ["Бета"])
        self.assertEqual(correct["correct_options"], ["Бета"])

        wrong = examiner.grade_answer("a", q)
        self.assertFalse(wrong["pass"])
        self.assertEqual(wrong["score"], 0.0)
        self.assertEqual(wrong["selected_options"], ["Альфа"])

    def test_single_choice_rejects_malformed_answers(self):
        q = choice_question()
        for answer in (None, "", ["b"], 1, "unknown"):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                examiner.grade_answer(answer, q)

    def test_multi_choice_exact_partial_and_extra(self):
        q = choice_question("multi_choice", ["a", "c"])
        exact = examiner.grade_answer(["c", "a"], q)
        self.assertTrue(exact["pass"])
        self.assertEqual(exact["score"], 1.0)

        partial = examiner.grade_answer(["a"], q)
        self.assertFalse(partial["pass"])
        self.assertEqual(partial["score"], 0.75)

        extra = examiner.grade_answer(["a", "b", "c"], q)
        self.assertFalse(extra["pass"])
        self.assertEqual(extra["score"], 0.75)

        wrong = examiner.grade_answer(["b"], q)
        self.assertFalse(wrong["pass"])
        self.assertEqual(wrong["score"], 0.25)

    def test_multi_choice_rejects_malformed_answers(self):
        q = choice_question("multi_choice", ["a", "c"])
        for answer in (None, "", [], "a", ["a", "a"], ["a", 1], ["a", "unknown"]):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                examiner.grade_answer(answer, q)

    def test_public_question_hides_answers_and_preserves_option_text(self):
        q = choice_question("multi_choice", ["a", "c"])
        q["key_tokens"] = ["secret"]
        public = examiner.public_question(q)
        self.assertEqual(
            public["options"],
            [{"id": o["id"], "text": o["text"]} for o in q["options"]],
        )
        for hidden in ("correct_options", "reference_answer", "key_tokens"):
            self.assertNotIn(hidden, public)
        self.assertNotIn("correct_options", json.dumps(public, ensure_ascii=False))


class DeterministicRegressionTests(IsolatedExaminerTest):
    def test_normalization_and_substring_grading_are_unchanged(self):
        q = open_question(["ёлка", "два слова"])
        result = examiner.grade("Ёлка, ДВА   слова!", q)
        self.assertTrue(result["pass"])
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["missing"], [])

        partial = examiner.grade("только ёлка", q)
        self.assertFalse(partial["pass"])
        self.assertEqual(partial["score"], 0.5)
        self.assertEqual(partial["found"], ["ёлка"])
        self.assertEqual(partial["missing"], ["два слова"])

        empty = examiner.grade("", q)
        self.assertFalse(empty["pass"])
        self.assertEqual(empty["score"], 0.0)


class LLMGradingTests(IsolatedExaminerTest):
    def test_full_and_below_threshold_scores_skip_llm(self):
        q = open_question()
        full_client = FakeLLMClient()
        full = examiner.grade_open(
            "альфа бета гамма", q, config=llm_config(), client=full_client
        )
        self.assertEqual(full["graded_by"], "deterministic")
        self.assertEqual(full["score"], 1.0)
        self.assertEqual(full_client.calls, 0)

        low_client = FakeLLMClient()
        low = examiner.grade_open(
            "альфа", q, config=llm_config(), client=low_client
        )
        self.assertEqual(low["graded_by"], "deterministic")
        self.assertAlmostEqual(low["score"], 1 / 3)
        self.assertFalse(low["pass"])
        self.assertEqual(low_client.calls, 0)

    def test_threshold_score_uses_llm_and_preserves_deterministic_details(self):
        q = open_question(["альфа", "бета"])
        client = FakeLLMClient(llm_json(score=0.8, passed=True, feedback="Почти полно"))
        result = examiner.grade_open(
            "альфа", q, config=llm_config(), client=client
        )
        self.assertEqual(client.calls, 1)
        self.assertEqual(result["graded_by"], "llm")
        self.assertEqual(result["score"], 0.8)
        self.assertTrue(result["pass"])
        self.assertEqual(result["llm_feedback"], "Почти полно")
        self.assertEqual(result["found"], ["альфа"])
        self.assertEqual(result["missing"], ["бета"])
        self.assertIn("Ответ студента: альфа", client.prompts[0])
        self.assertTrue(examiner.LLM_CACHE_FILE.exists())

    def test_normalized_cache_hit_does_not_call_llm_again(self):
        q = open_question()
        client = FakeLLMClient(llm_json())
        config = llm_config()
        first = examiner.grade_open("Альфа, бета", q, config=config, client=client)
        second = examiner.grade_open("  альфа   БЕТА ", q, config=config, client=client)
        self.assertEqual(first["graded_by"], "llm")
        self.assertEqual(second["graded_by"], "llm")
        self.assertEqual(second["llm_feedback"], "Хороший ответ")
        self.assertEqual(client.calls, 1)
        self.assertEqual(len(examiner.LLM_CACHE), 1)

    def test_malformed_llm_output_falls_back_after_two_retries(self):
        q = open_question(["альфа", "бета"])
        client = FakeLLMClient("not json", "still not json", "no json either")
        with mock.patch.object(examiner.time, "sleep") as sleep:
            result = examiner.grade_open(
                "альфа",
                q,
                config=llm_config(llm_retry_backoff_seconds=0.25),
                client=client,
            )
        self.assertEqual(client.calls, 3)
        self.assertEqual(sleep.call_args_list, [mock.call(0.25), mock.call(0.5)])
        self.assertEqual(result["graded_by"], "deterministic")
        self.assertEqual(result["score"], 0.5)
        self.assertFalse(result["pass"])
        self.assertEqual(result["llm_error"], "ValueError")
        self.assertEqual(examiner.LLM_CACHE, {})

    def test_transient_error_is_retried_then_success_is_cached(self):
        q = open_question(["альфа", "бета"])
        client = FakeLLMClient(ValueError("temporary"), llm_json(score=0.7))
        result = examiner.grade_open(
            "альфа", q, config=llm_config(), client=client
        )
        self.assertEqual(client.calls, 2)
        self.assertEqual(result["graded_by"], "llm")
        self.assertEqual(result["score"], 0.7)
        self.assertNotIn("llm_error", result)

    def test_configuration_runtime_error_does_not_retry(self):
        q = open_question(["альфа", "бета"])
        client = FakeLLMClient(RuntimeError("missing credentials"))
        result = examiner.grade_open(
            "альфа", q, config=llm_config(), client=client
        )
        self.assertEqual(client.calls, 1)
        self.assertEqual(result["graded_by"], "deterministic")
        self.assertEqual(result["llm_error"], "RuntimeError")

    def test_llm_result_schema_is_validated(self):
        invalid = [
            {"score": True, "passed": True, "feedback": "x"},
            {"score": 1.1, "passed": True, "feedback": "x"},
            {"score": 0.5, "passed": "yes", "feedback": "x"},
            {"score": 0.5, "passed": True, "feedback": 1},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                examiner._parse_llm_result(json.dumps(value))


HTTP_BANK = [
    {
        "chapter": 2,
        "paragraph_id": "test",
        "questions": [
            {
                **open_question(["кластер", "узел"]),
                "q_id": "open1",
                "question": "Что составляет кластер?",
                "reference_answer": "Кластер состоит из узлов",
            },
            {
                **choice_question("single_choice", ["c"]),
                "q_id": "single1",
                "question": "Одиночный выбор",
            },
            {
                **choice_question("multi_choice", ["a", "c"]),
                "q_id": "multi1",
                "question": "Множественный выбор",
                "options": [
                    {"id": "a", "text": "Альфа"},
                    {"id": "b", "text": "Бета"},
                    {"id": "c", "text": "Гамма"},
                    {"id": "d", "text": "Дельта"},
                    {"id": "e", "text": "Эпсилон"},
                ],
            },
        ],
    }
]


class HTTPTests(IsolatedExaminerTest):
    def setUp(self):
        super().setUp()
        self.bank_patcher = mock.patch.object(
            examiner, "load_bank", return_value=copy.deepcopy(HTTP_BANK)
        )
        self.bank_patcher.start()
        self.server = examiner.ThreadingHTTPServer(("127.0.0.1", 0), examiner.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.bank_patcher.stop()
        super().tearDown()

    def request(self, path, payload=None, raw=None, method=None):
        data = raw if raw is not None else (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if payload is not None else None
        )
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method=method or ("POST" if data is not None else "GET"),
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def start_session(self):
        status, body = self.request("/api/start?" + urlencode({"chapter": 2, "n": 3}))
        self.assertEqual(status, 200)
        self.assertEqual(len(body["questions"]), 3)
        return body

    def answer(self, session_id, q_id, answer):
        return self.request(
            "/api/answer",
            {"session_id": session_id, "q_id": q_id, "answer": answer},
        )

    def test_mixed_session_public_projection_answers_and_reports(self):
        started = self.start_session()
        sid = started["session_id"]
        by_id = {q["q_id"]: q for q in started["questions"]}
        self.assertEqual(set(by_id), {"open1", "single1", "multi1"})
        for q in started["questions"]:
            for hidden in ("correct_options", "reference_answer", "key_tokens"):
                self.assertNotIn(hidden, q)
            if q["q_id"] != "open1":
                self.assertTrue(all(set(o) == {"id", "text"} for o in q["options"]))

        status, unanswered = self.request("/api/report?" + urlencode({"sid": sid}))
        self.assertEqual(status, 200)
        self.assertEqual((unanswered["total"], unanswered["passed"]), (3, 0))
        unanswered_by_id = {x["q_id"]: x for x in unanswered["results"]}
        self.assertEqual(unanswered_by_id["single1"]["selected_options"], [])
        self.assertEqual(unanswered_by_id["single1"]["correct_options"], ["Гамма"])
        self.assertEqual(unanswered_by_id["open1"]["missing"], ["кластер", "узел"])
        self.assertEqual(unanswered_by_id["open1"]["graded_by"], "deterministic")

        self.assertEqual(self.answer(sid, "open1", "Кластер и узел")[0], 200)
        self.assertEqual(self.answer(sid, "single1", "c")[0], 200)
        self.assertEqual(self.answer(sid, "multi1", ["a", "c"])[0], 200)

        status, report = self.request("/api/report?" + urlencode({"sid": sid}))
        self.assertEqual(status, 200)
        self.assertEqual((report["total"], report["passed"], report["score"]), (3, 3, 1.0))
        results = {x["q_id"]: x for x in report["results"]}
        self.assertEqual(results["open1"]["reference_answer"], "Кластер состоит из узлов")
        self.assertEqual(results["open1"]["graded_by"], "deterministic")
        self.assertEqual(results["single1"]["selected_options"], ["Гамма"])
        self.assertEqual(results["single1"]["correct_options"], ["Гамма"])
        self.assertEqual(results["multi1"]["selected_options"], ["Альфа", "Гамма"])
        self.assertEqual(results["multi1"]["correct_options"], ["Альфа", "Гамма"])
        self.assertEqual(results["multi1"]["type"], "multi_choice")

    def test_invalid_answers_return_json_400_and_server_survives(self):
        sid = self.start_session()["session_id"]
        cases = [
            ("single1", "unknown"),
            ("single1", ""),
            ("multi1", []),
            ("multi1", ["a", "a"]),
            ("multi1", ["a", "unknown"]),
            ("open1", 123),
            ("open1", None),
        ]
        for q_id, answer in cases:
            with self.subTest(q_id=q_id, answer=answer):
                status, body = self.answer(sid, q_id, answer)
                self.assertEqual(status, 400)
                self.assertIn("error", body)

        status, body = self.request("/api/answer", raw=b"[]")
        self.assertEqual(status, 400)
        self.assertIn("error", body)
        status, body = self.request("/api/answer", raw=b"{")
        self.assertEqual(status, 400)
        self.assertIn("error", body)

        status, body = self.answer(sid, "open1", "кластер узел")
        self.assertEqual((status, body), (200, {"ok": True}))

    def test_unknown_session_and_question_return_404(self):
        status, body = self.answer("missing", "open1", "ответ")
        self.assertEqual(status, 404)
        self.assertIn("error", body)
        sid = self.start_session()["session_id"]
        status, body = self.answer(sid, "missing", "ответ")
        self.assertEqual(status, 404)
        self.assertIn("error", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
