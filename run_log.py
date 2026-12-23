"""Record of what a run did: how each file was read, and every request to an AI model.

It holds file names, times, sizes and errors. It never holds document text, prompts, answers or keys.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional


class RunLog:
    def __init__(self, events: Optional[List[Dict[str, Any]]] = None):
        self.events: List[Dict[str, Any]] = events if events is not None else []
        self.on_event: Optional[Callable[[str], None]] = None  # shows progress while a run is going

    def add(self, kind: str, **details: Any) -> None:
        """kind is "file" (one file read), "ai" (one request to a model) or "note"."""
        self.events.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **details})
        self.progress(describe(self.events[-1]))

    def progress(self, text: str) -> None:
        if self.on_event:
            self.on_event(text)

    def of_kind(self, kind: str) -> List[Dict[str, Any]]:
        return [e for e in self.events if e["kind"] == kind]


def ocr_pages(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The pages of a file that had no text of their own and went to OCR, without the blank ones."""
    return [p for p in event.get("ocr", []) if p["engine"] != "blank"]


def ocr_seconds(event: Dict[str, Any]) -> float:
    return sum(p["seconds"] for p in event.get("ocr", []))


def describe(event: Dict[str, Any]) -> str:
    if event["kind"] == "file":
        scanned = ocr_pages(event)
        text = f"Read {event['name']} ({event['owner']}): {event.get('pages', 0)} pages in {event['seconds']:.1f}s"
        if scanned:
            read = sum(1 for p in scanned if p["chars"])
            text += f", OCR read {read} of {len(scanned)} scanned pages in {ocr_seconds(event):.1f}s"
        return text + (f". Error: {event['error']}" if event.get("error") else "")
    if event["kind"] == "ai":
        if event.get("reused"):
            return f"{event['step']}: same question as before, answer reused"
        text = f"{event['step']}: {event['provider']} {event['model']}, {event['seconds']:.1f}s"
        if event.get("waited"):
            text += f" (of which {event['waited']:.0f}s waiting for the rate limit)"
        return text + (f". Failed: {event['error']}" if event.get("error") else "")
    return str(event.get("text", ""))


def as_text(events: List[Dict[str, Any]]) -> str:
    return "\n".join(f"[{e['time']}] {describe(e)}" for e in events)


def file_rows(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for e in events:
        if e["kind"] != "file":
            continue
        scanned = ocr_pages(e)
        rows.append({
            "Belongs to": e["owner"], "File": e["name"], "Read with": e.get("reader", ""), "Pages": e.get("pages", 0),
            "Scanned pages": len(scanned), "OCR could read": sum(1 for p in scanned if p["chars"]),
            "Check by eye": ", ".join(str(p["page"]) for p in scanned if not p["chars"] or p.get("sure", 1) < 0.5),
            "OCR engine": ", ".join(sorted({p["engine"] for p in scanned})),
            "OCR seconds": round(ocr_seconds(e), 1), "Total seconds": round(e["seconds"], 1),
            "Characters": e.get("chars", 0), "Problem": e.get("error") or "",
        })
    return rows


def ai_rows(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{
        "Time": e["time"][11:], "Step": e["step"], "Runs on": e["provider"], "Model": e["model"],
        "Seconds": round(e.get("seconds", 0), 1), "Waited for limit": round(e.get("waited", 0), 1),
        "Tokens in": e.get("tokens_in", 0), "Tokens out": e.get("tokens_out", 0), "Tries": e.get("tries", 0),
        "Result": "Answer reused" if e.get("reused") else e.get("error") or "OK",
    } for e in events if e["kind"] == "ai"]


def as_csv(rows: List[Dict[str, Any]]) -> str:
    out = io.StringIO()
    if rows:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            # A file name that starts like a formula must not run when the file is opened in Excel.
            writer.writerow({k: "'" + v if isinstance(v, str) and v[:1] in "=+-@" and v else v for k, v in row.items()})
    return out.getvalue()
