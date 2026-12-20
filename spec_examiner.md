# Спецификация: ИИ-агент экзаменатора (Этап 3)

Задача: веб-агент «Экзаменатор», который открывается по ссылке
(http://127.0.0.1:8000) и проводит экзамен по банку questions.json.
Реализуется строго по этой спеке. Допускается рефакторинг кода,
НО неизменяемый контракт — см. раздел «Неизменяемые требования».

## Контекст проекта

- Банк вопросов: questions.json — список блоков; у каждого блока есть
  chapter (int), paragraph_id (строка вида ch07_p05), questions (список).
  У каждого вопроса: q_id (вида ch07_p05_q2), type (fact|comparison|scenario),
  level (1|2|3), question, reference_answer, key_tokens (3-6 строк).
  Всего 97 блоков / 291 вопрос, главы 02-10, отсортировано по
  (chapter, paragraph_id).
- Только стандартная библиотека Python. Никаких pip-зависимостей.
- Файлы банка, кэша и question_builder.py НЕ трогать: экзаменатор —
  чистый потребитель банка.

## Неизменяемые требования

1. Три эндпоинта (контракт API стабилен — на него будет опираться
   будущий отдельный фронтенд):
   - GET  /api/start?chapter=<N|пусто>&n=<1..60>
       -> {"session_id": "...", "questions": [{"q_id", "type", "level", "question"}]}
   - POST /api/answer {session_id, q_id, answer}
       -> {"ok": true}
   - GET  /api/report?sid=<session_id>
       -> {"total", "passed", "score", "results": [{"q_id", "question",
           "pass", "score", "found", "missing", "reference_answer"}]}
2. Оценка детерминированная, в функции grade(answer, q):
   - нормализация: нижний регистр, ё->е, удаление пунктуации,
     схлопывание пробелов;
   - "зачёт" (pass=true) только если ВСЕ key_tokens найдены в ответе
     (как подстроки после нормализации);
   - score = доля найденных key_tokens;
   - found / missing — списки найденных и неназванных токенов.
3. Эталон (reference_answer) студенту во время экзамена НЕ отдаётся —
   только в отчёте после завершения.
4. SKIP_QIDS — единственный настраиваемый фильтр вопросов (список q_id;
   пока пуст; туда можно вписать 16 флагов banned_turnover главы 02).
5. Состояние сессий в памяти процесса; сервер на 127.0.0.1:8000.
6. Точка будущего расширения: grade() — после этапа 2 сюда добавится
   LLM-проверка свободных формулировок; не зашивать логику оценки
   в другие места кода.

## Референс-реализация

Два файла: examiner.py (сервер) и examiner_page.html (фронтенд одной
страницей). Код ниже — рабочий эталон: можно рефакторить (структура,
имена, стили), НЕ меняя контракт API, логику grade() и правила 3-5.

"""Экзаменатор TechnoN: веб-агент по банку questions.json.
Только стандартная библиотека. Запуск: python examiner.py → http://127.0.0.1:8000
"""
import json, random, re, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent
BANK_FILE = ROOT / "questions.json"
PAGE = ROOT / "examiner_page.html"
SESSIONS = {}  # session_id -> состояние экзамена (в памяти)

# Пока в главе 02 живут 16 флагов banned_turnover, можно их не давать:
SKIP_QIDS = set()  # например: {"ch02_p01_q1", ...}

def load_bank():
    return json.loads(BANK_FILE.read_text(encoding="utf-8"))

def normalize(s):
    s = (s or "").lower().replace("ё", "е")
    s = re.sub(r"[^\w\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def grade(answer, q):
    a = normalize(answer)
    found, missing = [], []
    for tok in q.get("key_tokens") or []:
        (found if normalize(tok) in a else missing).append(tok)
    n = len(found) + len(missing)
    return {"pass": bool(a) and not missing,
            "score": (len(found) / n) if n else 0.0,
            "found": found, "missing": missing}

class Handler(BaseHTTPRequestHandler):
    def _send(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u, q = urlparse(self.path), parse_qs(urlparse(self.path).query)
        if u.path == "/":
            self._send_html(PAGE.read_text(encoding="utf-8"))
        elif u.path == "/api/start":
            chapter = q.get("chapter", [""])[0]
            n = max(1, min(60, int(q.get("n", ["10"])[0])))
            qs = [qq for b in load_bank()
                  if (not chapter or str(b["chapter"]) == chapter)
                  for qq in b["questions"] if qq["q_id"] not in SKIP_QIDS]
            random.shuffle(qs)
            qs = qs[:n]
            sid = uuid.uuid4().hex
            SESSIONS[sid] = {"questions": qs, "grades": {}}
            self._send({"session_id": sid,
                        "questions": [{"q_id": x["q_id"], "type": x.get("type"),
                                       "level": x.get("level"),
                                       "question": x["question"]} for x in qs]})
        elif u.path == "/api/report":
            s = SESSIONS.get(q.get("sid", [""])[0])
            if not s:
                return self._send({"error": "session not found"}, 404)
            res = []
            for qq in s["questions"]:
                g = s["grades"].get(qq["q_id"]) or {
                    "pass": False, "score": 0.0,
                    "found": [], "missing": list(qq.get("key_tokens") or [])}
                res.append({**g, "q_id": qq["q_id"], "question": qq["question"],
                            "reference_answer": qq.get("reference_answer", "")})
            passed = sum(1 for x in res if x["pass"])
            self._send({"total": len(res), "passed": passed,
                        "score": (passed / len(res)) if res else 0.0,
                        "results": res})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if urlparse(self.path).path == "/api/answer":
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            s = SESSIONS.get(data.get("session_id"))
            if not s:
                return self._send({"error": "session not found"}, 404)
            qq = next((x for x in s["questions"] if x["q_id"] == data.get("q_id")), None)
            if not qq:
                return self._send({"error": "q_id not in session"}, 404)
            s["grades"][qq["q_id"]] = grade(data.get("answer", ""), qq)
            self._send({"ok": True})
        else:
            self._send({"error": "not found"}, 404)

    def log_message(self, *a):
        pass

if __name__ == "__main__":
    print("Экзаменатор: http://127.0.0.1:8000  (Ctrl+C — останов)")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()


<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Экзаменатор TechnoN</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:720px;margin:24px auto;padding:0 16px;background:#fafafa;color:#222}
 select,input,textarea,button{font-size:16px;padding:8px;margin:4px 0}
 textarea{width:100%;box-sizing:border-box;min-height:120px}
 .tag{color:#888;font-size:14px}
 table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px;text-align:left;font-size:14px}
 .ok{color:#1a7f37}.bad{color:#c0392b}
 button{cursor:pointer;background:#2b6cb0;color:#fff;border:0;border-radius:6px;padding:10px 16px}
 button:disabled{background:#999}
</style>
</head>
<body>
<div id="app"></div>
<script>
let sid=null, queue=[], idx=0;
const app=document.getElementById("app");
function esc(s){return (s||"").replace(/&/g,"&amp;").replace(/</g,"&lt;")}

function renderSetup(){
 app.innerHTML=`<h1>Экзаменатор TechnoN</h1>
 <p>Выберите главу и количество вопросов. Оценка — по ключевым элементам эталона.</p>
 <div>Глава: <select id="ch"><option value="">все главы</option>
 ${[2,3,4,5,6,7,8,9,10].map(c=>`<option value="${c}">глава ${c}</option>`).join("")}</select></div>
 <div>Вопросов: <input id="n" type="number" min="1" max="60" value="10"></div>
 <button onclick="start()">Начать экзамен</button>`;
}

async function start(){
 const ch=document.getElementById("ch").value, n=document.getElementById("n").value||10;
 const d=await (await fetch(`/api/start?chapter=${ch}&n=${n}`)).json();
 sid=d.session_id; queue=d.questions; idx=0; renderQuestion();
}

function renderQuestion(){
 if(idx>=queue.length) return renderReport();
 const q=queue[idx];
 app.innerHTML=`<p class="tag">Вопрос ${idx+1} из ${queue.length} · тип: ${esc(q.type)} · уровень: ${q.level}</p>
 <div style="margin:12px 0"><b>${esc(q.question)}</b></div>
 <textarea id="ans" placeholder="Ваш ответ..."></textarea><br>
 <button onclick="answer()">Ответить</button>`;
 document.getElementById("ans").focus();
}

async function answer(){
 document.querySelector("button").disabled=true;
 const text=document.getElementById("ans").value;
 await fetch("/api/answer",{method:"POST",headers:{"Content-Type":"application/json"},
   body:JSON.stringify({session_id:sid,q_id:queue[idx].q_id,answer:text})});
 idx++; renderQuestion();
}

async function renderReport(){
 const d=await (await fetch(`/api/report?sid=${sid}`)).json();
 const rows=d.results.map(x=>`<tr><td>${esc(x.q_id)}</td>
  <td class="${x.pass?"ok":"bad"}">${x.pass?"зачёт":"не зачёт"} (${Math.round(x.score*100)}%)</td>
  <td>${x.missing.length?"не названо: "+esc(x.missing.join(", ")):"—"}</td>
  <td>${esc(x.reference_answer)}</td></tr>`).join("");
 app.innerHTML=`<h2>Результат</h2>
 <p>Зачётных: ${d.passed} из ${d.total}. Общий балл: ${Math.round(d.score*100)}%.</p>
 <table><tr><th>Вопрос</th><th>Вердикт</th><th>Пробелы</th><th>Эталон</th></tr>${rows}</table>
 <br><button onclick="sid=null;renderSetup()">Новый экзамен</button>`;
}

renderSetup();
</script>
</body>
</html>


## Критерии приёмки (проверяет агент, пользователь подтверждает)

1. Read-only smoke-тест: старт сессии на 3 вопроса, один ответ, отчёт.
2. Отчёт содержит эталоны; поток экзамена (GET /api/start) — нет.
3. Граничные кейсы grade():
   - пустой ответ -> pass=false, score=0;
   - UPPERCASE и «Ё» -> нормализуются, токены находятся;
   - обороты из эталона не влияют на оценку ответа.
4. Банк и кэш после всех проверок неизменны (сравнить до/после).
5. Локальный запуск: python examiner.py -> страница открывается,
   экзамен проходит от старта до отчёта.
