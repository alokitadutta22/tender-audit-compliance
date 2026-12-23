"""One small client for the three places a model can run: Groq, Gemini, or Ollama on the user's own computer.

It asks for JSON, waits when a rate limit says so, and records every request in the run log.
It never moves to another provider by itself: a tender sent to a local model must not end up in the cloud.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from run_log import RunLog

GROQ, GEMINI, OLLAMA = "Groq (cloud)", "Gemini (cloud)", "Ollama (this computer)"
LONGEST_WAIT = 150  # seconds; a longer wait means that the limit for the day is used up


class AIError(Exception):
    """The model could not be reached or gave no usable answer. The message is meant for the user."""


class AnswerCutOff(Exception):
    """The answer was too long or not usable. Ask for less at once."""


# Each entry is replaced before text leaves this computer.
PERSONAL_NUMBERS = [
    (re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]\b"), "[GSTIN]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), "[IFSC]"),
    (re.compile(r"(?<![\d/.,-])\d{9,18}(?![\d/.,]|\s*-\s)"), "[NUMBER]"),
    (re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"), "[PHONE]"),
]


def hide_personal_numbers(text: str) -> str:
    for pattern, label in PERSONAL_NUMBERS:
        text = pattern.sub(label, text)
    return text


def read_json(text: str) -> Dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON in the answer")
    answer = json.loads(re.sub(r",\s*([}\]])", r"\1", text[start:end + 1]), strict=False)
    if not isinstance(answer, dict):
        raise ValueError("the answer is not a JSON object")
    return answer


def ollama_models(base_url: str, timeout: float = 1.5) -> Optional[List[str]]:
    """Models installed in Ollama, or None if Ollama is not running at this address."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout) as r:
            return sorted(m["name"] for m in json.load(r).get("models", []))
    except Exception:
        return None


class AIClient:
    def __init__(self, provider: str, model: str, api_key: str = "", base_url: str = "http://localhost:11434",
                 log: Optional[RunLog] = None, answers: Optional[Dict[str, Dict[str, Any]]] = None):
        self.provider, self.model, self.api_key = provider, model, api_key
        self.base_url = base_url.rstrip("/")
        self.log = log or RunLog()
        self.answers = answers if answers is not None else {}  # lets a stopped run go on where it was
        # Groq's free tier allows 8,000 tokens a minute, question and answer together. Local models are
        # given the same amount, because more would not fit in the memory of most computers.
        self.page_chars, self.answer_tokens = (30000, 16000) if provider == GEMINI else (10000, 3000)

    @property
    def is_cloud(self) -> bool:
        return self.provider != OLLAMA

    def ask(self, step: str, system: str, question: str) -> Dict[str, Any]:
        if self.is_cloud:
            question = hide_personal_numbers(question)
        key = hashlib.sha256("\0".join([self.provider, self.model, system, question]).encode()).hexdigest()
        if key in self.answers:
            self.log.add("ai", step=step, provider=self.provider, model=self.model, seconds=0, reused=True)
            return self.answers[key]

        self.log.progress(f"{step}: waiting for {self.provider} {self.model}")
        entry: Dict[str, Any] = {"step": step, "provider": self.provider, "model": self.model, "waited": 0.0, "tries": 0}
        started = time.time()
        try:
            answer = self._ask_until_answered(system, question, entry)
        except (AIError, AnswerCutOff) as e:
            entry["error"] = str(e)
            raise
        finally:
            self.log.add("ai", seconds=time.time() - started, **entry)
        self.answers[key] = answer
        return answer

    def _ask_until_answered(self, system: str, question: str, entry: Dict[str, Any]) -> Dict[str, Any]:
        problem = ""
        attempt = -1
        while attempt < 5:
            attempt += 1
            entry["tries"] += 1
            try:
                text, cut_off = self._send(system, question, entry)
                if cut_off:
                    raise AnswerCutOff("The answer was too long; asking in smaller parts")
                return read_json(text)
            except ValueError as e:  # not JSON
                problem = f"{self.model} did not answer in the expected format ({str(e)[:80]})"
                if attempt >= 1:
                    raise AnswerCutOff(problem)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "ignore")
                if "Request too large" in body:  # waiting does not help
                    raise AnswerCutOff(f"Too much at once for {self.model}; asking in smaller parts")
                if "json_validate_failed" in body:  # Groq checks the format itself, and the same question fails again
                    raise AnswerCutOff("The answer was not in the expected format; asking in smaller parts")
                problem = f"{self.provider} answered HTTP {e.code}: {self._reason(body)}"
                wait = self._seconds_to_wait(e, attempt)
                if wait is None:
                    break
                if wait > LONGEST_WAIT:
                    raise AIError(f"The free limit of {self.model} is used up for now. Try again in "
                                  f"{self._duration(wait)}, or choose another model. What is done so far is kept.")
                self.log.progress(f"{entry['step']}: rate limit, waiting {wait:.0f}s")
                time.sleep(wait)
                entry["waited"] += wait
                if e.code == 429 and entry["waited"] < 900:
                    attempt -= 1  # waiting for one's turn is not a failure
            except OSError as e:  # no connection, or no answer in time
                problem = f"Could not reach {self.provider}: {getattr(e, 'reason', e)}"
                if not self.is_cloud or attempt >= 2:
                    break
                time.sleep(2 ** attempt)
        raise AIError(problem)

    @staticmethod
    def _reason(body: str) -> str:
        try:
            error = json.loads(body)["error"]
            return str(error.get("message", error) if isinstance(error, dict) else error)[:200]
        except Exception:
            return body[:200]

    @staticmethod
    def _duration(seconds: float) -> str:
        return f"{seconds / 3600:.0f} hours" if seconds > 5400 else f"{max(seconds / 60, 1):.0f} minutes"

    @staticmethod
    def _seconds_to_wait(error: urllib.error.HTTPError, attempt: int) -> Optional[float]:
        """None means that trying again will not help."""
        if error.code == 429:
            try:
                return float(error.headers.get("Retry-After", "")) + 0.5
            except (TypeError, ValueError):
                return 5.0 * 2 ** max(attempt, 1)
        return 3.0 * 2 ** attempt if error.code in (500, 502, 503, 504) else None

    def _post(self, url: str, body: Dict[str, Any], headers: Dict[str, str], timeout: int) -> Dict[str, Any]:
        request = urllib.request.Request(url, json.dumps(body).encode(), {
            "Content-Type": "application/json", "User-Agent": "argus-bid-ai", **headers})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def _send(self, system: str, question: str, entry: Dict[str, Any]) -> tuple[str, bool]:
        """Returns the answer's text and whether it was cut off."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        if self.provider == GROQ:
            body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.answer_tokens,
                    "response_format": {"type": "json_object"}}
            if "gpt-oss" in self.model:
                body["reasoning_effort"] = "low"  # reasoning uses up the room for the answer
            elif "qwen" in self.model:
                body["reasoning_effort"] = "none"
            r = self._post("https://api.groq.com/openai/v1/chat/completions", body,
                           {"Authorization": f"Bearer {self.api_key}"}, 120)
            entry.update(tokens_in=r["usage"]["prompt_tokens"], tokens_out=r["usage"]["completion_tokens"])
            choice = r["choices"][0]
            return choice["message"]["content"] or "", choice["finish_reason"] == "length"
        if self.provider == GEMINI:
            r = self._post(f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent", {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": question}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": self.answer_tokens,
                                     "responseMimeType": "application/json"},
            }, {"x-goog-api-key": self.api_key}, 180)
            usage = r.get("usageMetadata", {})
            entry.update(tokens_in=usage.get("promptTokenCount", 0), tokens_out=usage.get("candidatesTokenCount", 0))
            candidate = (r.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in candidate.get("content", {}).get("parts", []))
            return text, candidate.get("finishReason") == "MAX_TOKENS"
        # Without num_ctx, Ollama silently drops the start of a long question.
        r = self._post(f"{self.base_url}/api/chat", {
            "model": self.model, "messages": messages, "stream": False, "format": "json",
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": self.answer_tokens},
        }, {}, 1800)
        entry.update(tokens_in=r.get("prompt_eval_count", 0), tokens_out=r.get("eval_count", 0))
        return r["message"]["content"], r.get("done_reason") == "length"
