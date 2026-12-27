"""Audits any tender with no built-in rules: the AI reads the rules from the tender, then checks each vendor.

Code never decides what a tender should ask for. It only controls the evidence:
  * Every line sent to the AI has a number. The AI answers with line numbers, so quotes and page numbers are
    copied from the document and cannot be made up.
  * Lines in a vendor's file that are word for word from the tender are marked. They prove nothing by themselves,
    because vendors send back signed copies of the tender.
  * A vendor is disqualified only by a rule that the tender itself makes a reason for rejection, and only when
    nothing about the finding is in doubt. Everything else that is not met goes to a person.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ai_client import AIClient, AnswerCutOff
from audit_engine import (READ_CORRUPT, STATUS_DISQUALIFIED, AuditEngine, InventoryItem, PQCResult, SpecResult,
                          VendorResult, Violation)

ELIGIBILITY, DOCUMENT, SPECIFICATION, INFORMATION = "Eligibility", "Document", "Specification", "Information"
RULE_TYPES = [ELIGIBILITY, DOCUMENT, SPECIFICATION]
MEETS, FAILS, NOT_FOUND, UNSURE = "meets", "fails", "not found", "unsure"

RULES_PROMPT = """You read part of a tender (a call for bids) for any kind of goods, works or services. List every requirement that a bidder's submitted papers are checked against before the contract is awarded. Use only what this text says. Never add a requirement because tenders usually have it.

Each line starts with its number. Answer with one JSON object:
{"tender_number": {"value": "", "line": 0},
 "rules": [{"name": "short name", "type": "eligibility|document|specification", "asks": "what exactly must be met, with every number and unit", "lines": [12, 13], "due": "with the bid|later", "must": true, "reject_line": 0, "only_if": "", "compare": "at least|at most|", "number": null, "unit": "", "find": ["words"]}],
 "tables": [{"name": "the item, in the words of the text", "first_line": 30, "last_line": 61, "must": true, "reject_line": 0}],
 "notes": [{"name": "", "value": "", "lines": [20]}]}

type: "eligibility" is what the bidder must be or have done. "document" is a paper that must be submitted. "specification" is a property of what is offered.
tables: every table or numbered list with more than 5 entries that describes the goods, works or services to be supplied. Never a form that the bidder fills in with its own details, a list of banks, or the contents of an invoice or guarantee. Give only its first and last line here, and do not list its entries as rules. Each one is read separately, row by row.
List each requirement once. A certificate that proves an eligibility requirement belongs in that rule's "asks", not in a second rule.
due: "later" for whatever the winner does or sends after the award, such as a performance guarantee, invoices, delivery or warranty service.
must: false when the text calls it preferred, desirable or optional. List those too.
reject_line: the number of the line which says in words that a bid without this is rejected or disqualified, or that this is a prerequisite for qualifying. That something is mandatory is not enough. 0 if no line says so.
only_if: the condition, when the rule applies to some bidders only, or who is exempt from it. Otherwise "". An exemption is never a rule of its own.
compare, number, unit: only for a limit on one number. What the goods must be able to reach or withstand, as in "works in heat of up to 50 degrees", is "at least 50". Write the number out in full in the unit you give.
find: 2 to 5 words or phrases, including synonyms and the full form of abbreviations, that a bidder's proof would contain.
notes: facts of the tender that decide how bids are judged, such as the evaluation method, relaxations that do or do not apply, or a general statement on which bids are rejected.
Leave out what a bidder merely may do, how the buyer will act or calculate, general duties such as honesty, instructions on using the website, and the wording of empty forms. If the text has no such requirements, return empty lists. Write names in plain words and keep every text short."""

TABLE_PROMPT = """These lines of a tender list the specifications of what is to be supplied or done. Turn every entry into one rule, in the same order, without leaving any out. Answer with one JSON object:
{"rows": [[31, "Flow rate", "At least 40 litres per minute", "at least", 40, "litres per minute", true]]}
Each row: the number of its line, a short name, what is asked with every number and unit, then "at least", "at most" or "" for a limit on one number (what the goods must be able to reach or withstand, as in "works in heat of up to 50 degrees", is "at least"), that number or null, its unit, and false if the entry itself is optional or preferred, otherwise true.
Entries without a number, such as "Seal: mechanical" or "Test certificate: with each unit", count too.
When the text covers several items, say in the name which one is meant. Skip headings and lines that ask for nothing.
If the lines do not describe what is to be supplied, such as a form for the bidder's details or a list of banks, answer {"rows": []}."""

MERGE_PROMPT = """These rules were read from different parts of one tender, so some are listed twice and some do not belong here. Answer with one JSON object:
{"same": [[3, 17]], "drop": [9], "reject": [{"rule": 5, "note": 2}]}
same: groups of rules that ask for the same thing, also when one asks for the fact and the other for its proof. Put the most complete one first. Rules with different numbers or for different items are not the same.
drop: rules that a buyer cannot check in the papers sent with a bid. That is anything done or sent after the award (performance or bank guarantee, surety bond, invoices, delivery), general duties such as honesty, instructions on how to send the bid, and rules that a note says do not apply.
reject: rules without "(rejects)" for which a note says that such a bid is rejected.
Use only what is written here."""

WHERE_PROMPT = """These rules of a tender point to another place in the same tender for the exact limit. Find that limit in the lines given. Each line starts with its number. Answer with one JSON object:
{"found": [{"rule": 4, "asks": "Work finished within 6 weeks", "lines": [57], "compare": "at most", "number": 6, "unit": "weeks"}]}
compare: "at least", "at most" or "".
Leave a rule out if the lines do not state its limit. Never guess."""

FILES_PROMPT = """These are the files of one bidder. Say what each file is. Answer with one JSON object:
{"files": [{"file": 1, "is": "2 to 6 words, such as: Filled-in technical bid"}]}
Judge by the text, not by the file name. If the text does not tell, write "Unclear"."""

CHECK_PROMPT = """You check one bidder's papers against the rules of a tender. Use only the pages given here.

Each line starts with its number. Lines marked T are word for word from the tender. They show what was asked, not what this bidder answered, so they prove nothing by themselves.
Answer with one JSON object, with one answer for every rule:
{"answers": [{"rule": 3, "result": "meets|fails|not_found|not_applicable", "value": "what the bidder states, copied from the lines", "number": null, "lines": [41], "why": "one short sentence"}]}

meets: the lines show that this bidder satisfies the rule. A clear Yes or Complied next to the requirement counts.
fails: the lines show that this bidder does not satisfy it.
not_found: these pages do not settle it. Use this whenever you are not sure.
not_applicable: only if the rule has a condition and the lines show that this bidder falls outside it.
number: for a rule with a limit, the bidder's number in the unit of the rule.
lines: the lines that prove your answer, always including the bidder's own words."""

INFORMATION_RULES = [
    {"name": "What is offered", "asks": "Make and model, brand or service that this bidder offers",
     "find": ["make", "model", "brand", "offered product", "part number"]},
    {"name": "Price and commercial terms", "asks": "Price, taxes, delivery time and validity stated by this bidder",
     "find": ["price", "total", "GST", "delivery", "validity"]},
]


@dataclass
class Line:
    number: int
    text: str
    file: str
    page: int
    from_tender: bool = False


@dataclass
class Page:
    file: str
    page: int
    lines: List[Line]
    words: Counter = field(default_factory=Counter)

    @property
    def size(self) -> int:
        return sum(len(l.text) + 8 for l in self.lines) + 60

    @property
    def own_lines(self) -> List[Line]:
        return [l for l in self.lines if not l.from_tender and len(plain(l.text)) > 2]


@dataclass
class Finding:
    rule: Dict[str, Any]
    result: str
    value: str = ""
    why: str = ""
    file: str = ""
    page: int = 1
    answered: bool = True
    below_limit: bool = False  # the bidder's number was compared with the tender's limit, and misses it


# A bid is only disqualified by a rule if the line that the AI names for it speaks of rejection. In any other
# case the rule is listed for a person to double-check. This is about wording, not about what a tender asks for.
REJECTION = re.compile(r"reject|disqualif|ineligib|not (?:be )?(?:eligible|considered|entertained|accepted|evaluated)|"
                       r"non-?responsive|pre-?requisite|cancell?ed|debarred|ignored|निरस्त|अस्वीकार|अयोग्य", re.I)


# Wording that leaves the decision to the buyer. A person decides then, not the app.
MAY_REJECT = re.compile(r"\bliable\b|\bmay\b|\bcan be\b|\brights? to\b", re.I)
# A rule whose limit is written in another place: "not less than the validity stated in the tender document"
ELSEWHERE = re.compile(r"(?:stated|specified|prescribed|mentioned|given|required|defined|indicated)\s+(?:\w+\s+){0,3}"
                       r"(?:tender|nit|bid document|rfp|rfq|enquiry)", re.I)
CLAUSE = re.compile(r"\s*(\d{1,2}(?:\.\d{1,2})+)[.)]?\s+(\S.{3,})")  # "5.2 Operating Temperature: ..."
# "must operate up to 60 degC" is a limit that the goods have to reach, although it sounds like a maximum
REACH = r"\b(?:operat|work|function|withstand|support|perform|run|rated|handl|carr)\w*\b[^.;]{{0,40}}\bup\s?to\s+{0}\b"
AT_LEAST = r"\b(?:minimum(?: of)?|at least|not less than|no less than|not below)\b[^.;\d]{0,40}"
AT_MOST = r"\b(?:maximum(?: of)?|at most|not more than|no more than|not exceed(?:ing)?|not above|within)\b[^.;\d]{0,40}"
FORM_WORDS = {"submission", "submit", "submitted", "signed", "signing", "stamped", "format", "form", "document", "copy",
              "declaration", "certificate", "undertaking", "proforma", "required", "requirement"}
NOT_APPLICABLE = re.compile(r"not\s*applicable", re.I)
CONDITION = re.compile(r"\b(?:where|when|if|in cases?|unless)\b", re.I)  # "in case the Code is not applicable"
TABLE_ROW = re.compile(r"\s*(\d{1,3})[.)]?\s+(\S.*\S)\s*$")  # "13 Video Rate 50/60 Hz"
EXAMPLE_NAME = "the item, in the words of the text"  # as in RULES_PROMPT


def buyer_decides(text: str, start: int = 0) -> bool:
    """Whether the first word about rejection follows "liable to be", "may be" or the like."""
    match = REJECTION.search(text, start)
    return bool(match and MAY_REJECT.search(text[max(match.start() - 45, 0):match.start()]))


def plain(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def words_of(text: str) -> List[str]:
    # A plain cut of plural endings is enough to match "certificates" with "certificate".
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in re.findall(r"[^\W_]{2,}", text.lower())]


def limit_in(text: str) -> Tuple[Optional[str], Optional[float]]:
    """The limit that a sentence with a single number states in words, for when the AI does not name it."""
    found = numbers_in(text)
    if len(found) != 1:
        return None, None
    number = found.pop()
    printed = r"(?<![\d.,])\d[\d,.]*"
    if re.search(REACH.format(printed), text, re.I) or re.search(AT_LEAST + printed, text, re.I):
        return "gte", float(number)
    return ("lte", float(number)) if re.search(AT_MOST + printed, text, re.I) else (None, None)


def numbers_in(text: str) -> set[str]:
    return {n.replace(",", "").rstrip("0").rstrip(".") if "." in n else n.replace(",", "")
            for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def pairs_in(text: str) -> List[Tuple[str, str]]:
    words = words_of(text)
    return list(zip(words, words[1:]))


class TenderText:
    """Recognises the tender's own sentences in a bidder's papers, also when a scan has misread letters or broken lines."""

    def __init__(self, text: str = ""):
        self.lines = {plain(l) for l in re.split(r"[\n\f]", text) if len(plain(l)) >= 12}
        self.pairs, self.numbers = set(pairs_in(text)), numbers_in(text)

    def __contains__(self, line: str) -> bool:
        if plain(line) in self.lines:
            return True
        pairs = pairs_in(line)
        known = sum(pair in self.pairs for pair in pairs)
        # A short line, one with a number that is not in the tender, or one made up largely of values
        # ("Ports: 48 x 1G plus 4 x 40G") can be the bidder's answer.
        words = words_of(line)
        values = sum(any(c.isdigit() for c in w) for w in words)
        return len(pairs) >= 6 and known >= 0.7 * len(pairs) and values * 4 < len(words) and numbers_in(line) <= self.numbers


def headed(page: Page, name: str) -> bool:
    """Whether the name of a paper is at the top of this page, as on a form or declaration."""
    wanted = {w for w in words_of(name) if w not in ("of", "and", "the", "for")}
    top = [l.text for l in page.lines[:10] if len(l.text) < 160]
    words, joined = {w for text in top for w in words_of(text)}, " ".join(plain(text) for text in top)
    found = sum(w in words or len(w) > 6 and w in joined for w in wanted)  # "blacklisting" is also "BLACK LISTING"
    return len(wanted) > 1 and found * 3 >= len(wanted) * 2


def pages_of(name: str, text: str, first_number: int = 1, tender: Optional[TenderText] = None,
             longest: int = 4000) -> List[Page]:
    """Splits the text of one file into pages of numbered lines. A very long page becomes several entries."""
    parts = re.split(r"--- PAGE (\d+) ---", text)
    pages, number = [], first_number
    for page_number, content in [(1, parts[0])] + [(int(n), c) for n, c in zip(parts[1::2], parts[2::2])]:
        page, seen = Page(name, page_number, []), set()
        for raw in content.splitlines():
            line, key = re.sub(r"[ \t|]{3,}", " | ", raw.strip(" |\t\f")), plain(raw)
            if not key or key in seen and len(key) > 12 or key == "extractedtables":
                continue  # tables are in the text twice: as printed, and as a table
            seen.add(key)
            for start in range(0, len(line), 1000):
                if page.lines and page.size + len(line[start:start + 1000]) > longest:
                    pages.append(page)
                    page = Page(name, page_number, [])
                page.lines.append(Line(number, line[start:start + 1000], name, page_number,
                                       tender is not None and line in tender))
                number += 1
        if page.lines:
            pages.append(page)
    for page in pages:
        page.words = Counter(w for l in page.lines for w in words_of(l.text))
    return pages


def split_files(text: str, default_name: str) -> Dict[str, str]:
    parts = re.split(r"--- FILE (.+?) ---", text)
    files = {default_name: parts[0]} if parts[0].strip() else {}
    files.update(zip(parts[1::2], parts[2::2]))
    return files


def show(pages: List[Page]) -> str:
    return "\n".join(f"\n== {p.file}, page {p.page} ==\n" + "\n".join(
        f"{l.number}{' T' if l.from_tender else ''}: {l.text}" for l in p.lines) for p in pages)


def best_pages(rule: Dict[str, Any], pages: List[Page], count: int) -> List[Page]:
    """Pages that share the most telling words with the rule (BM25), with the bidder's own pages first."""
    query = set(words_of(" ".join([rule["name"], rule["asks"], rule.get("group", ""), *rule.get("find", [])])))
    average = sum(sum(p.words.values()) for p in pages) / max(len(pages), 1) or 1
    seen_in = {w: sum(1 for p in pages if w in p.words) for w in query}
    scored = []
    for i, p in enumerate(pages):
        length = 0.25 + 0.75 * sum(p.words.values()) / average
        score = sum(math.log(1 + (len(pages) - seen_in[w] + 0.5) / (seen_in[w] + 0.5))
                    * p.words[w] * 2.5 / (p.words[w] + 1.5 * length) for w in query if w in p.words)
        own = len(p.own_lines) / len(p.lines)
        if score or len(pages) <= count:  # a short offer is read whole, whatever words it uses
            scored.append((-score * (0.3 + 0.7 * own), i))
    return [pages[i] for _, i in sorted(scored)[:count]]


def text_of(value: Any, limit: int = 400) -> str:
    return "" if value is None else str(value).strip()[:limit]


def number_of(value: Any) -> Optional[float]:
    try:
        return None if value in (None, "") or isinstance(value, bool) else float(str(value).replace(",", ""))
    except ValueError:
        return None


def items_of(answer: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    found = answer.get(key)
    return [x for x in found if isinstance(x, dict)] if isinstance(found, list) else []


class TenderAI(AuditEngine):
    """Same interface as the engine with fixed rules, so that the pages of the app work with both."""

    PREFERRED_NOTE = ""  # here every rule counts the same

    def __init__(self, client: AIClient):
        super().__init__()
        self.client = client
        self.bid_source = "Tender"

    # ------------------------------------------------------------------ rules

    def parse_master_bid(self, text: str) -> Dict[str, Any]:
        self.bid_text = text
        pages: List[Page] = []
        for name, content in split_files(text, self.bid_source).items():
            pages += pages_of(name, content, pages[-1].lines[-1].number + 1 if pages else 1)
        lines = {l.number: l for p in pages for l in p.lines}

        rules: List[Dict[str, Any]] = []
        notes: List[Dict[str, str]] = []
        tender_id = ""
        used: set[Tuple[str, int]] = set()  # pages on which the AI found anything
        parts = self._in_parts(pages)
        for i, part in enumerate(parts, start=1):
            for answer in self._read_rules(f"Read the rules, part {i} of {len(parts)}", part):
                for table in items_of(answer, "tables"):
                    ends = self._cited({"lines": [table.get("first_line"), table.get("last_line")]}, lines)
                    used |= {(l.file, l.page) for l in ends}
                used |= {(l.file, l.page) for key in ("rules", "notes") for raw in items_of(answer, key)
                         for l in self._cited(raw, lines)}
                for raw in items_of(answer, "rules"):
                    if text_of(raw.get("due")).lower() == "later" and text_of(raw.get("type")).lower() != "specification":
                        # Not for the verdict, but the person who confirms the rules should see it.
                        notes.append(self._after_award(raw, lines))
                    rule = self._make_rule(raw, lines)
                    if rule:
                        rules.append(rule)
                tables = items_of(answer, "tables")
                starts = [number_of(t.get("first_line")) for t in tables]
                for table in tables:
                    first = number_of(table.get("first_line")) or 0
                    rows = self._read_table(table, part, lines, min((n for n in starts if n and n > first), default=None))
                    read = {row["line"] for row in rows}  # the AI may have listed these entries as rules too
                    rules = [r for r in rules if r["type"] != SPECIFICATION or r["line"] not in read] + rows
                for raw in items_of(answer, "notes"):
                    cited = self._cited(raw, lines)
                    if text_of(raw.get("name")) and cited:
                        notes.append({"label": text_of(raw["name"], 80), "required_value": text_of(raw.get("value")),
                                      "quote": " ".join(l.text for l in cited)[:300], "page": cited[0].page})
                number = answer.get("tender_number")
                if not tender_id and isinstance(number, dict):
                    value = text_of(number.get("value"), 80)
                    if len(plain(value)) > 3 and plain(value) in plain(text):
                        tender_id = value
        notes = [n for n in notes if n]
        rules = self._missed_rows(rules, pages, lines)
        rules = self._missed_clauses(rules, pages, lines)
        rules = self._merge(rules, notes)
        self._look_up_limits(rules, pages, lines)
        self._mark_not_applicable(rules, lines)
        self.client.log.add("note", text=f"Found {len(rules)} rules in {len(lines)} lines of the tender, "
                                         f"{sum(1 for r in rules if r['unsure'])} of them to double-check")
        bid = bid_from_rules(rules, tender_id, notes, text, self.client.model)
        bid["pages_without_rules"] = [n for f, n in dict.fromkeys((p.file, p.page) for p in pages) if (f, n) not in used]
        return bid

    def _after_award(self, raw: Dict[str, Any], lines: Dict[int, Line]) -> Dict[str, Any]:
        cited = self._cited(raw, lines)
        if not cited or not text_of(raw.get("name")):
            return {}
        return {"label": f"After the award: {text_of(raw['name'], 80)}", "required_value": text_of(raw.get("asks")),
                "quote": " ".join(l.text for l in cited)[:300], "page": cited[0].page}

    def _look_up_limits(self, rules: List[Dict[str, Any]], pages: List[Page], lines: Dict[int, Line]) -> None:
        """Fills in a limit that the rule only points to, such as "the validity stated in the tender"."""
        open_rules = {i: r for i, r in enumerate(rules, start=1)
                      if r["type"] != SPECIFICATION and not numbers_in(r["asks"]) and ELSEWHERE.search(r["asks"])}
        batches: List[Tuple[Dict[int, Dict[str, Any]], List[Page]]] = []
        for i, rule in open_rules.items():
            by_name = {**rule, "asks": "", "find": []}  # the other words of the rule are about the rejection
            wanted = [p for p in best_pages(by_name, pages, 4) if p.page != rule["page"] or p.file != rule["file"]][:3]
            for batch_rules, batch_pages in batches:
                new = [p for p in wanted if p not in batch_pages]
                if sum(p.size for p in batch_pages + new) <= self.client.page_chars:
                    batch_rules[i] = rule
                    batch_pages += new
                    break
            else:
                batches.append(({i: rule}, list(wanted)))
        for n, (batch_rules, batch_pages) in enumerate(batches, start=1):
            question = "Rules:\n" + "\n".join(f"Rule {i}: {r['name']}. {r['asks']}" for i, r in batch_rules.items())
            try:
                answer = self.client.ask(f"Look up limits stated elsewhere, {n} of {len(batches)}", WHERE_PROMPT,
                                         f"{question}\n\nLines of the tender:\n{show(batch_pages)}")
            except AnswerCutOff:
                continue
            shown = {l.number for p in batch_pages for l in p.lines}
            for item in items_of(answer, "found"):
                rule, asks = batch_rules.get(number_of(item.get("rule"))), text_of(item.get("asks"))
                cited = [l for l in self._cited(item, lines) if l.number in shown]
                limit = number_of(item.get("number"))
                if not numbers_in(asks) and limit is not None:
                    asks = f"{text_of(item.get('compare'))} {limit:g} {text_of(item.get('unit'), 30)}".strip()
                numbers = numbers_in(asks)
                if not rule or not cited or not numbers or not numbers <= numbers_in(" ".join(l.text for l in cited)):
                    continue
                compare = {"at least": "gte", "at most": "lte"}.get(text_of(item.get("compare")).lower())
                rule["asks"] = f"{rule['asks']}: {asks} (page {cited[0].page})"
                rule["quote"] = f"{rule['quote']} / Page {cited[0].page}: {' '.join(l.text for l in cited)}"[:600]
                if compare and limit is not None and f"{limit:g}" in numbers:
                    rule.update(op=compare, number=limit, unit=text_of(item.get("unit"), 30))

    def _missed_rows(self, rules: List[Dict[str, Any]], pages: List[Page], lines: Dict[int, Line]) -> List[Dict[str, Any]]:
        """Adds the numbered rows of a specification table that the AI passed over, word for word from the tender."""
        # A rule can point to a row that it is not about, so its name has to be in that row too.
        known = {r["line"] for r in rules if set(words_of(r["name"])) & set(words_of(lines[r["line"]].text))}
        added = []
        for page in pages:
            found = {l.number: int(m.group(1)) for l in page.lines if (m := TABLE_ROW.match(l.text))}
            read = [r for r in rules if r["type"] == SPECIFICATION and r["line"] in found
                    and any(l.number == r["line"] for l in page.lines)]
            if len(read) < 5:
                continue  # not a table of specifications
            run, last = [], 0
            for number, row in found.items():  # the rows of one table count up, clauses with other numbers do not fit in
                if last < row <= last + 10:
                    run.append(number)
                    last = row
            if sum(r["line"] in run for r in read) < 5:
                continue
            for number in run:
                if number not in known:
                    text = TABLE_ROW.match(lines[number].text).group(2)
                    name, _, value = text.strip("| ").partition(" | ")  # the columns, where the PDF still shows them
                    rule = self._make_rule({"lines": [number], "name": name, "asks": value or text, "type": SPECIFICATION,
                                            "must": read[0]["must"], "group": read[0]["group"]}, lines)
                    if rule:
                        added.append(rule)
        if added:
            self.client.log.add("note", text=f"Added {len(added)} table rows that the AI passed over: "
                                             + "; ".join(r["name"][:40] for r in added))
        return rules + added

    def _mark_not_applicable(self, rules: List[Dict[str, Any]], lines: Dict[int, Line]) -> None:
        """A form for something can be in the tender although another page says that it does not apply."""
        says = []
        for number, line in lines.items():
            if NOT_APPLICABLE.search(line.text) and not CONDITION.search(line.text):
                before = lines.get(number - 1)
                says.append((line, set(words_of(line.text + " " + (before.text if before else "")))))
        for rule in rules:
            wanted = {w for w in words_of(rule["name"]) if len(w) > 3 and w not in FORM_WORDS}
            line = next((l for l, words in says if len(wanted) > 1 and wanted <= words), None)
            if line and rule["type"] != SPECIFICATION:
                rule.update(reject=False, reject_quote="", unsure=True)
                self.client.log.add("note", text=f"{rule['name']}: page {line.page} says that this is not applicable, please check")

    def _missed_clauses(self, rules: List[Dict[str, Any]], pages: List[Page], lines: Dict[int, Line]) -> List[Dict[str, Any]]:
        """Adds a numbered clause that the AI passed over, when it read most of the others: 5.1, 5.3 and 5.4 but not 5.2."""
        added = []
        for page in pages:
            starts = [(l.number, m) for l in page.lines if (m := CLAUSE.match(l.text))]
            ends = [n for n, _ in starts[1:]] + [page.lines[-1].number + 1]
            series: Dict[str, List[Tuple[int, int, str]]] = {}
            for (first, match), end in zip(starts, ends):
                series.setdefault(match.group(1).rsplit(".", 1)[0], []).append((first, end, match.group(2)))
            for clauses in series.values():
                read = {first: r for first, end, _ in clauses for r in rules
                        if r["file"] == page.file and any(first <= n < end for n in r.get("lines", [r["line"]]))}
                if len(clauses) < 3 or len(read) * 2 < len(clauses):
                    continue
                like = next(iter(read.values()))
                for first, end, text in clauses:
                    name = text.split(":")[0] if ":" in text[:60] else " ".join(text.split()[:7])
                    if first in read or any(r["page"] == page.page and set(words_of(name)) <= set(words_of(r["name"])) for r in rules):
                        continue  # the AI can have read it and named the line beside it
                    whole = list(range(first, min(end, first + 3)))
                    rule = self._make_rule({"lines": whole, "name": name, "type": like["type"], "must": like["must"],
                                            "asks": " ".join([text] + [lines[n].text for n in whole[1:]])}, lines)
                    if rule:
                        added.append({**rule, "unsure": True})
        if added:
            self.client.log.add("note", text=f"Added {len(added)} numbered clauses that the AI passed over: " + "; ".join(r["name"] for r in added))
        return rules + added

    def _in_parts(self, pages: List[Page]) -> List[List[Page]]:
        parts: List[List[Page]] = []
        size = 0
        for page in pages:
            if not parts or size + page.size > self.client.page_chars:
                parts.append([])
                size = 0
            parts[-1].append(page)
            size += page.size
        return parts

    def _read_rules(self, step: str, pages: List[Page]) -> List[Dict[str, Any]]:
        try:
            return [self.client.ask(step, RULES_PROMPT, show(pages))]
        except AnswerCutOff:
            if len(pages) == 1 and len(pages[0].lines) < 6:
                line = pages[0].lines[0]
                self.client.log.add("note", text=f"The AI could not read these lines of the tender: page {line.page}, from \"{line.text[:60]}\"")
                return [{"notes": [{"name": "Not read by the AI, check by hand", "value": f"Page {line.page}, from: {line.text[:150]}",
                                    "lines": [line.number]}]}]
            first, second = self._halve(pages)
            return self._read_rules(step + "a", first) + self._read_rules(step + "b", second)

    def _read_table(self, table: Dict[str, Any], part: List[Page], lines: Dict[int, Line],
                    next_table: Optional[float] = None) -> List[Dict[str, Any]]:
        first, last = number_of(table.get("first_line")), number_of(table.get("last_line"))
        if first is None or last is None:
            return []
        # The AI often ends a table too early, at a heading inside it, so its last page is read to the end.
        last = max([last] + [p.lines[-1].number for p in part if p.lines and p.lines[0].number <= last <= p.lines[-1].number])
        if next_table and next_table <= last:
            last = max(next_table - 1, number_of(table.get("last_line")))
        pages = [Page(p.file, p.page, [l for l in p.lines if first <= l.number <= last]) for p in part]
        # Small models can copy a name from the prompt, so a name has to be made of words of the tender.
        known = {w for p in part for l in p.lines for w in words_of(l.text)} | {"specification", "table", "item"}
        name = text_of(table.get("name"), 80)
        if not name or plain(name) == plain(EXAMPLE_NAME) or any(w not in known for w in words_of(name) if len(w) > 3):
            name = next((f"Table on page {p.page}" for p in pages if p.lines), "Table")
        table = {**table, "name": name, "lines": [l.number for p in part for l in p.lines],
                 "printed": self._printed_numbers(pages)}
        rules: List[Dict[str, Any]] = []
        step = f"Read the table: {name}"
        for _ in range(2):  # the second time only for the lines that the first answer passed over
            read = {r["line"] for r in rules}
            left = [Page(p.file, p.page, [l for l in p.lines if l.number not in read]) for p in pages]
            for answer in self._read_rows(step, [p for p in left if p.lines]):
                rows = answer.get("rows") if isinstance(answer.get("rows"), list) else []
                rows = [row for row in rows if isinstance(row, list) and len(row) >= 3]
                printed, shown = table["printed"], {l.number for p in pages for l in p.lines}
                if rows and not any(number_of(row[0]) in shown for row in rows):
                    # Some models give the number printed in the table instead of the number of the line.
                    rows = [[printed.get(number_of(row[0]), row[0]), *row[1:]] for row in rows]
                for row in rows:
                    rule = self._table_rule(row + [None] * (7 - len(row)), table, lines)
                    if rule and rule["line"] not in read:
                        rules.append(rule)
            step = f"Look again for missed rows: {name}"
        return sorted(rules, key=lambda r: r["line"])

    @staticmethod
    def _printed_numbers(pages: List[Page]) -> Dict[int, int]:
        """The line of each number printed in the table, leaving out numbers that are printed twice."""
        found: Dict[int, List[int]] = {}
        for line in (l for p in pages for l in p.lines):
            if match := TABLE_ROW.match(line.text):
                found.setdefault(int(match.group(1)), []).append(line.number)
        return {printed: numbers[0] for printed, numbers in found.items() if len(numbers) == 1}

    def _table_rule(self, row: List[Any], table: Dict[str, Any], lines: Dict[int, Line]) -> Optional[Dict[str, Any]]:
        # Models can give the number of another line. The row is where its name is, and nowhere else.
        wanted = set(words_of(text_of(row[1], 90)))
        named = self._cited({"lines": row[0]}, lines)
        if wanted and named and not wanted & set(words_of(self._around(named[0], lines))):
            places = [n for n in table.get("lines", []) if wanted <= set(words_of(lines[n].text))]
            if not places:
                return None
            row = [places[0], *row[1:]]
        # A value with a number that is not in this row was taken from another one.
        at = self._cited({"lines": row[0]}, lines)
        printed = TABLE_ROW.match(at[0].text) if at else None
        if printed and wanted & set(words_of(at[0].text)) and not numbers_in(text_of(row[2])) <= numbers_in(at[0].text):
            row = [row[0], row[1], printed.group(2).replace(" | ", ": "), "", None, "", *row[6:]]
        return self._make_rule({
            "group": table.get("name"), "lines": row[0], "name": row[1], "asks": row[2], "compare": row[3], "number": row[4], "unit": row[5],
            "type": SPECIFICATION, "must": table.get("must") is not False and row[6] is not False,
            "reject_line": table.get("reject_line")}, lines)

    def _read_rows(self, step: str, pages: List[Page]) -> List[Dict[str, Any]]:
        if not pages:
            return []
        try:
            return [self.client.ask(step, TABLE_PROMPT, show(pages))]
        except AnswerCutOff:
            if len(pages) == 1 and len(pages[0].lines) < 2:
                return []
            first, second = self._halve(pages)
            return self._read_rows(step + ", first half", first) + self._read_rows(step + ", second half", second)

    @staticmethod
    def _halve(pages: List[Page]) -> Tuple[List[Page], List[Page]]:
        if len(pages) > 1:
            return pages[:len(pages) // 2], pages[len(pages) // 2:]
        page, = pages
        middle = len(page.lines) // 2
        return [Page(page.file, page.page, page.lines[:middle])], [Page(page.file, page.page, page.lines[middle:])]

    @staticmethod
    def _cited(raw: Dict[str, Any], lines: Dict[int, Line]) -> List[Line]:
        wanted = raw.get("lines")
        wanted = wanted if isinstance(wanted, list) else [wanted]
        numbers = [int(n) for w in wanted for n in re.findall(r"\d+", str(w))[:1]]
        return [lines[n] for n in dict.fromkeys(numbers) if n in lines][:12]

    @staticmethod
    def _around(line: Line, lines: Dict[int, Line]) -> str:
        return " ".join(lines[n].text for n in range(line.number - 2, line.number + 3) if n in lines)

    @staticmethod
    def _rejection(line: Line, lines: Dict[int, Line]) -> Tuple[str, bool]:
        """What the tender says about rejection at this line, or in the heading of the list that the line is in,
        and whether that leaves the decision to the buyer."""
        heading = next((lines[n] for n in range(line.number - 1, line.number - 40, -1) if n in lines
                        and lines[n].text.rstrip().endswith(":")), None)  # "A bid is rejected in these cases:"
        near = [lines[n] for n in (line.number, line.number + 1, line.number - 1, line.number + 2, line.number - 2) if n in lines]
        for at in near + ([heading] if heading and (heading.file, heading.page) == (line.file, line.page) else []):
            before = lines[at.number - 1].text + " " if at.number - 1 in lines else ""
            if REJECTION.search(at.text):
                return f"{before}{at.text}", buyer_decides(before + at.text, len(before))
        return "", False

    @staticmethod
    def _nearer(cited: List[Line], said: str, lines: Dict[int, Line]) -> List[Line]:
        """Models can miscount and name a line close to the one they read. The numbers of the rule show which one it was."""
        def text_at(number: int) -> str:
            return " ".join(lines[n].text for n in (number, number + 1) if n in lines and lines[n].page == cited[0].page)

        numbers, words = numbers_in(said), {w for w in words_of(said) if len(w) > 3}
        if not numbers or numbers <= numbers_in(" ".join(lines[n].text for l in cited for n in range(l.number - 1, l.number + 2) if n in lines)):
            return cited
        close = [n for n in range(cited[0].number - 8, cited[-1].number + 9)
                 if n in lines and lines[n].file == cited[0].file and numbers <= numbers_in(text_at(n))]
        best = max(close, key=lambda n: len(words & set(words_of(lines[n].text))), default=None)
        if best is None or len(words & set(words_of(text_at(best)))) < 2:
            return cited
        return [lines[n] for n in (best, best + 1) if n in lines and (n == best or not numbers <= numbers_in(lines[best].text))]

    def _make_rule(self, raw: Dict[str, Any], lines: Dict[int, Line]) -> Optional[Dict[str, Any]]:
        cited = self._cited(raw, lines)
        name, asks = text_of(raw.get("name"), 90), text_of(raw.get("asks"))
        name = name[:1].upper() + name[1:]
        if not cited or not name or text_of(raw.get("due")).lower() == "later":
            return None  # no line of the tender behind it, or nothing that a bid can show
        cited = self._nearer(cited, f"{name} {asks}", lines)
        rejects = self._cited({"lines": raw.get("reject_line")}, lines)
        wording, may = next((found for l in rejects if (found := self._rejection(l, lines))[0]), ("", False))
        says_so = bool(wording) and not may
        kind = text_of(raw.get("type")).capitalize()
        limit = number_of(raw.get("number"))
        compare = {"at least": "gte", "at most": "lte"}.get(text_of(raw.get("compare")).lower())
        quote = " ".join(l.text for l in cited)
        near = " ".join(lines[n].text for l in cited for n in range(l.number - 1, l.number + 2) if n in lines)
        find = raw.get("find") if isinstance(raw.get("find"), list) else []
        if compare == "lte" and limit is not None and kind == SPECIFICATION and re.search(REACH.format(f"{limit:g}"), f"{asks} {quote}", re.I):
            compare = "gte"
        if not compare or limit is None:
            compare, limit = limit_in(asks)
        return {
            "name": name, "type": kind if kind in RULE_TYPES else ELIGIBILITY, "asks": asks or text_of(quote, 200) or name,
            "must": raw.get("must") is not False, "reject": says_so,
            "reject_quote": f"{wording} (page {rejects[0].page})" if says_so else "",
            "only_if": text_of(raw.get("only_if")), "op": compare if limit is not None else None,
            "number": limit if compare else None, "unit": text_of(raw.get("unit"), 30),
            "group": text_of(raw.get("group"), 60), "find": [text_of(f, 40) for f in find[:6]], "quote": quote[:600],
            "file": cited[0].file, "page": cited[0].page, "line": cited[0].number, "lines": [l.number for l in cited],
            # A number that is not in the tender's lines, or a rejection that the named line does not speak of.
            "unsure": not numbers_in(asks) <= numbers_in(near) or bool(rejects and not says_so),
        }

    @staticmethod
    def _alike(one: Dict[str, Any], other: Dict[str, Any]) -> bool:
        a, b = ({w for w in words_of(rule["name"]) if len(w) > 2} for rule in (one, other))
        return len(a & b) * 2 >= min(len(a), len(b))

    @staticmethod
    def _join(kept: Dict[str, Any], other: Dict[str, Any]) -> None:
        """Keeps what matters for the verdict when two rules are the same."""
        if other["reject"] and not kept["reject"]:
            kept.update(reject=True, reject_quote=other["reject_quote"])
        kept["only_if"] = kept["only_if"] or other["only_if"]

    @staticmethod
    def _similar_together(listed: Dict[int, Dict[str, Any]]) -> List[int]:
        words = {i: {w for w in words_of(r["name"]) if len(w) > 3 and w not in FORM_WORDS} for i, r in listed.items()}
        left, order = list(listed), []
        while left:
            group = [left.pop(0)]
            for i in group:  # grows while it is read, so that a whole chain of similar names is found
                alike = [j for j in left if len(words[i] & words[j]) * 2 > min(len(words[i]), len(words[j])) > 0]
                group += alike
                left = [j for j in left if j not in alike]
            order += group
        return order

    def _merge(self, rules: List[Dict[str, Any]], notes: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        unique: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for rule in rules:
            # Two items of a tender can have the same specification, so for those the line counts too.
            line = rule["line"] if rule["type"] == SPECIFICATION else None
            first = unique.setdefault((plain(rule["name"]), plain(rule["asks"]), line), rule)
            self._join(first, rule)
        rules = list(unique.values())
        # Specifications stay as they are: rows of a table look alike but are different rules.
        listed = {i: r for i, r in enumerate(rules, start=1) if r["type"] != SPECIFICATION}
        if len(listed) < 2:
            return rules
        said = "\n\nNotes:\n" + "\n".join(
            f"{i}. {n['label']}: {n['required_value'][:120]}" for i, n in enumerate(notes, start=1))
        said = said[:self.client.page_chars // 2]
        # A long list is asked in parts, with rules of similar names in the same part.
        parts: List[List[str]] = [[]]
        for i in self._similar_together(listed):
            r = listed[i]
            line = f"{i}. [{r['type']}] {r['name']}: {r['asks'][:160]}" + (" (rejects)" if r["reject"] else "")
            if sum(len(l) + 1 for l in parts[-1]) + len(line) + len(said) > self.client.page_chars:
                parts.append([])
            parts[-1].append(line)
        answer: Dict[str, List[Any]] = {"same": [], "drop": [], "reject": []}
        for n, part in enumerate(parts, start=1):
            step = "Remove rules listed twice" + (f", part {n} of {len(parts)}" if len(parts) > 1 else "")
            try:
                given = self.client.ask(step, MERGE_PROMPT, "Rules:\n" + "\n".join(part) + said)
            except AnswerCutOff:
                continue
            for key, values in answer.items():
                values += given[key] if isinstance(given.get(key), list) else []

        def ids(value: Any) -> List[int]:
            return [i for i in value if isinstance(i, int) and i in listed] if isinstance(value, list) else []

        for item in items_of(answer, "reject"):
            i, n = number_of(item.get("rule")), number_of(item.get("note"))
            if i in listed and n and 1 <= n <= len(notes) and not listed[i]["reject"] and REJECTION.search(
                    notes[int(n) - 1]["quote"] + " " + notes[int(n) - 1]["required_value"]):
                note = notes[int(n) - 1]
                if buyer_decides(note["quote"] + " " + note["required_value"]):
                    listed[i]["unsure"] = True
                    continue
                listed[i].update(reject=True, reject_quote=f"{note['quote']} (page {note['page']})")
        drop: set[int] = set()
        for group in answer.get("same") if isinstance(answer.get("same"), list) else []:
            keep, *others = [i for i in ids(group) if i not in drop] or [0]
            for i in others:
                if i != keep and not self._alike(listed[keep], listed[i]):
                    listed[i]["unsure"] = True
                elif i != keep:
                    self._join(listed[keep], listed[i])
                    drop.add(i)
        # Small models want to drop real rules too. A rule too many is seen by the person who confirms the list,
        # a missing one is not, so only repeats are taken out here.
        doubtful = [i for i in ids(answer.get("drop")) if i not in drop]
        doubtful = [i for i in doubtful if not listed[i]["reject"]]
        for i in doubtful:
            listed[i]["unsure"] = True
        if drop:
            self.client.log.add("note", text=f"Left out {len(drop)} rules as repeats: " + "; ".join(listed[i]["name"] for i in sorted(drop)))
        if doubtful:
            self.client.log.add("note", text=f"{len(doubtful)} rules to double-check, the AI thinks a bid cannot show them: "
                                             + "; ".join(listed[i]["name"] for i in doubtful))
        return [r for i, r in enumerate(rules, start=1) if i not in drop]

    # ---------------------------------------------------------------- vendors

    def analyze_vendor(self, name: str, files: Dict[str, str], errors: Dict[str, Optional[str]],
                       bid: Dict[str, Any]) -> VendorResult:
        tender = TenderText(bid.get("raw", ""))
        pages: List[Page] = []
        for file, text in files.items():
            pages += pages_of(file, text or "", pages[-1].lines[-1].number + 1 if pages else 1, tender)
        kinds = self._name_files(name, files, pages)
        result = VendorResult(name=name, inventory=[
            InventoryItem(f, kinds.get(f, "Unclear"), self.assess_readability(t, errors.get(f))) for f, t in files.items()])
        unread = [i.filename for i in result.inventory if i.readability == READ_CORRUPT]
        unread += [f"{f}, page {n}" for f, t in files.items() if f not in unread
                   for n in re.findall(r"--- PAGE (\d+) ---\s*\[Page could not be read\]", t or "")]

        rules = [dict(r, id=i) for i, r in enumerate(bid["rules"], start=1)]
        extra = [dict(r, id=len(rules) + i, type=INFORMATION, must=False, reject=False, only_if="", op=None)
                 for i, r in enumerate(INFORMATION_RULES, start=1)]
        findings = self._check(f"Check {name}", rules + extra, pages, per_rule=3, at_once=15)
        # Papers and eligibility that were not found get a second look: fewer rules at once, on more pages.
        again = [f.rule for f in findings.values() if f.result == NOT_FOUND and f.rule["must"] and f.rule["type"] != SPECIFICATION]
        for i, finding in self._check(f"Second look, {name}", again, pages, per_rule=5, at_once=4).items():
            if finding.result != NOT_FOUND:
                findings[i] = finding

        for f in findings.values():
            forms = [p for p in pages if headed(p, f.rule["name"])] if f.rule["type"] == DOCUMENT and f.result == NOT_FOUND else []
            if forms:
                # Signatures, stamps and handwriting are not in the text, so this paper cannot be called missing.
                places = ", ".join(dict.fromkeys(f"{p.file} page {p.page}" for p in forms[:4]))
                f.result, f.file, f.page = UNSURE, forms[0].file, forms[0].page
                f.why = f"Pages with this title are in the papers ({places}), please check that it is filled in and signed. The AI said: {f.why}"

        self._fill(result, [findings[r["id"]] for r in rules], unread)
        result.make_model, result.commercial_details = (
            f"{f.value} ({f.file}, page {f.page})" if f.result == MEETS else "Not found"
            for f in (findings[r["id"]] for r in extra))
        self._score(result)
        result.summary = self._summarize(result)
        return result

    def _name_files(self, vendor: str, files: Dict[str, str], pages: List[Page]) -> Dict[str, str]:
        names = list(files)
        kinds: Dict[str, str] = {}
        for start in range(0, len(names), 20):
            group = names[start:start + 20]
            samples = []
            for i, file in enumerate(group, start=1):
                own = [l.text for p in pages if p.file == file for l in p.own_lines]
                any_text = own or [l.text for p in pages if p.file == file for l in p.lines]
                samples.append(f"File {i}: {file}\n{' / '.join(any_text)[:350] or '(no text)'}")
            try:
                answer = self.client.ask(f"Name the files of {vendor}", FILES_PROMPT, "\n\n".join(samples))
            except AnswerCutOff:
                continue
            for item in items_of(answer, "files"):
                i = number_of(item.get("file"))
                if i and 1 <= i <= len(group):
                    kinds[group[int(i) - 1]] = text_of(item.get("is"), 60)
        return kinds

    def _check(self, step: str, rules: List[Dict[str, Any]], pages: List[Page], per_rule: int,
               at_once: int) -> Dict[int, Finding]:
        batches: List[Tuple[List[Dict[str, Any]], List[Page]]] = []
        findings: Dict[int, Finding] = {}
        for rule in rules:
            wanted = best_pages(rule, pages, per_rule)
            if not wanted:
                findings[rule["id"]] = Finding(rule, NOT_FOUND, why="No page mentions it")
                continue
            for batch_rules, batch_pages in batches:
                new = [p for p in wanted if p not in batch_pages]
                if len(batch_rules) < at_once and sum(p.size for p in batch_pages + new) <= self.client.page_chars:
                    batch_rules.append(rule)
                    batch_pages += new
                    break
            else:
                batches.append(([rule], list(wanted)))
        for i, (batch_rules, batch_pages) in enumerate(batches, start=1):
            findings.update(self._check_batch(f"{step}, {i} of {len(batches)}", batch_rules, batch_pages))
        return findings

    def _check_batch(self, step: str, rules: List[Dict[str, Any]], pages: List[Page]) -> Dict[int, Finding]:
        limit = {"gte": "at least", "lte": "at most"}
        asked = "\n".join(
            f"Rule {r['id']}: {r['name']}. {r['asks']}" + (f" [part of: {r['group']}]" if r.get("group") else "")
            + (f" [limit: {limit[r['op']]} {r['number']:g} {r['unit']}]" if r.get("op") in limit and r.get("number") is not None else "")
            + (f" [condition: {r['only_if']}]" if r.get("only_if") else "") for r in rules)
        try:
            answer = self.client.ask(step, CHECK_PROMPT, f"Rules:\n{asked}\n\nPages of this bidder:\n{show(pages)}")
        except AnswerCutOff:
            if len(rules) == 1:
                return {rules[0]["id"]: Finding(rules[0], NOT_FOUND, why="The AI gave no usable answer", answered=False)}
            half = len(rules) // 2
            return {**self._check_batch(step + "a", rules[:half], pages), **self._check_batch(step + "b", rules[half:], pages)}
        lines = {l.number: l for p in pages for l in p.lines}
        answers = {number_of(a.get("rule")): a for a in items_of(answer, "answers")}
        return {r["id"]: self._judge(r, answers.get(r["id"]), lines, pages) for r in rules}

    def _judge(self, rule: Dict[str, Any], raw: Optional[Dict[str, Any]], lines: Dict[int, Line],
               pages: List[Page]) -> Finding:
        """Accepts the AI's answer only as far as the lines it names support it."""
        if raw is None:
            return Finding(rule, NOT_FOUND, why="The AI gave no answer", answered=False)
        said, why = text_of(raw.get("result")).lower().replace(" ", "_"), text_of(raw.get("why"))
        cited = self._cited(raw, lines)
        if said not in (MEETS, FAILS, "not_applicable") or not cited:
            return Finding(rule, NOT_FOUND, why=why if said == "not_found" else "The AI named no line as proof")
        own = [l for l in cited if not l.from_tender]
        place = (own or cited)[0]
        value = text_of(raw.get("value"), 200) or " ".join(l.text for l in own)[:200]
        found = Finding(rule, said, value, why, place.file, place.page)
        if not own:
            page = next(p for p in pages if place in p.lines)
            if rule["type"] == DOCUMENT and said == MEETS and len(page.own_lines) >= 3 and headed(page, rule["name"]):
                return found  # the tender's form, filled in
            found.result, found.value = NOT_FOUND, ""
            found.why = "Only the tender's own words are on the page, with no answer from the bidder"
            return found
        if said == "not_applicable":
            found.result = UNSURE
            found.why = f"May not apply to this bidder: {why}" if rule["only_if"] else f"The tender gives no exception. The AI said: {why}"
            return found
        near = " ".join(lines[n].text for l in cited for n in range(l.number - 1, l.number + 2) if n in lines)
        if not numbers_in(value) <= numbers_in(near):
            found.result, found.why = UNSURE, f"The number is not on the page that the AI named. The AI said: {why}"
            return found
        number, limit = number_of(raw.get("number")), rule.get("number")
        stated, unit = numbers_in(value), plain(rule.get("unit") or "")
        if number is None and len(stated) == 1 and unit and unit in plain(value):
            number = float(next(iter(stated)))
        if rule.get("op") in ("gte", "lte") and number is not None and limit is not None:
            enough = number >= limit if rule["op"] == "gte" else number <= limit
            found.below_limit = not enough and said == FAILS
            if enough != (said == MEETS):
                found.result = UNSURE
                found.why = f"The AI said it {said} the rule, but {number:g} against {limit:g} {rule['unit']} says otherwise"
        return found

    @staticmethod
    def _fill(result: VendorResult, findings: List[Finding], unread: List[str]) -> None:
        unanswered = []
        for f in findings:
            rule, met = f.rule, f.result == MEETS
            shown = f.value or {NOT_FOUND: "Not found", UNSURE: "Needs a person"}.get(f.result, f.result.capitalize())
            source = dict(file=f.file, page=f.page, bid_file=rule["file"], bid_page=rule["page"])
            if rule["type"] == DOCUMENT and rule["must"]:
                result.document_checklist[rule["name"]] = {
                    "status": {MEETS: "Compliant", FAILS: "Non-Compliant", UNSURE: "Needs Review"}.get(f.result, "Missing"),
                    "file": f.file, "page": f.page, "finding": f.why}
            elif rule["type"] == ELIGIBILITY and rule["must"]:
                result.pqc.append(PQCResult(rule["name"], rule["asks"], shown, met, **source))
            else:
                status = {MEETS: "match", FAILS: "fail"}.get(f.result, "lacking")
                specs = result.mandatory_specs if rule["must"] else result.preferred_specs
                specs.append(SpecResult(rule["name"], rule["asks"], shown, status, rule["must"], **source))
            if met or not rule["must"]:
                continue
            where = f" ({f.file}, page {f.page})" if f.file else ""
            finding = f"{shown.rstrip('.')}. {f.why.rstrip('.')}{where}"
            # Only a paper can be missing. That nothing speaks of insolvency does not mean that the bidder is insolvent.
            missing = f.result == NOT_FOUND and rule["type"] == DOCUMENT and f.answered
            # Models take clauses of forms and of other tenders for the bidder's own statement. So when the AI says
            # that a rule without a number is broken, a person decides.
            if rule["reject"] and (f.result == FAILS and f.below_limit or missing and not unread):
                result.violations.append(Violation(rule["name"], f"{rule['asks']} (tender, page {rule['page']})", finding))
            elif rule["type"] == SPECIFICATION and f.result == NOT_FOUND:
                unanswered.append(rule["name"])
            else:
                # Bids seldom say that the bidder is not insolvent or sent one bid only, so silence on it is no finding.
                silent = rule["reject"] and f.result == NOT_FOUND and f.answered and not missing and not re.search(r"\d", rule["asks"])
                if rule["reject"] and f.result == FAILS:
                    finding += ". The tender rejects such a bid. Please read the page and decide"
                elif rule["reject"] and f.result == NOT_FOUND and not f.answered:
                    finding += ". Not disqualified, because this was not checked"
                elif rule["reject"] and f.result == NOT_FOUND and not missing:
                    finding += ". Not disqualified, because the papers do not show that the bidder breaks this rule"
                elif rule["reject"] and missing:
                    finding += f". Not disqualified, because these could not be read: {', '.join(unread[:5])}"
                result.review_flags.append(Violation(rule["name"], f"{rule['asks']} (tender, page {rule['page']})", finding,
                                                     routine=silent))
        if unanswered:
            result.review_flags.append(Violation(
                f"{len(unanswered)} specifications have no readable answer", "Each specification needs the bidder's answer",
                "Check these in the papers: " + ", ".join(unanswered[:60])))
        if result.violations:
            result.disqualified, result.status = True, STATUS_DISQUALIFIED

    def _score(self, r: VendorResult) -> None:
        """The share of the tender's rules that are met. Every rule counts the same, because the weights are the buyer's to set."""
        must = [d["status"] == "Compliant" for d in r.document_checklist.values()] + [p.passed for p in r.pqc]
        must += [s.status == "match" for s in r.mandatory_specs]
        wish = [s.status == "match" for s in r.preferred_specs]
        total = len(must) + len(wish)
        r.mandatory_score = 100.0 * sum(must) / total if total else 0.0
        r.preferred_score = 100.0 * sum(wish) / total if total else 0.0
        r.score = round(r.mandatory_score + r.preferred_score, 1)

    def _summarize_verdict(self, r: VendorResult) -> str:
        if r.disqualified:
            return "Disqualified:\n" + "\n".join(f"• {v.title}" for v in r.violations)
        docs = list(r.document_checklist.values())
        counts = [("documents", sum(d["status"] == "Compliant" for d in docs), len(docs)),
                  ("eligibility rules", sum(p.passed for p in r.pqc), len(r.pqc)),
                  ("specifications", sum(s.status == "match" for s in r.mandatory_specs), len(r.mandatory_specs))]
        return f"{r.status}:\n" + "\n".join(f"• {met}/{total} {label}" for label, met, total in counts if total)


def bid_from_rules(rules: List[Dict[str, Any]], tender_id: str, notes: List[Dict[str, str]], text: str,
                   read_by: str) -> Dict[str, Any]:
    """The form in which the app's pages show a tender. "rules" is what the audit uses."""
    names = Counter(rule["name"] for rule in rules)
    for rule in rules:
        if names[rule["name"]] > 1 and rule.get("group"):
            rule["name"] = f"{rule['name']} ({rule['group']})"
    names = Counter()
    for rule in rules:  # results are looked up by name, so every name has to be different
        names[rule["name"]] += 1
        if names[rule["name"]] > 1:
            rule["name"] = f"{rule['name']} ({names[rule['name']]})"

    def shown(kind: str, must: bool) -> List[Dict[str, Any]]:
        return [{"key": r["name"], "label": r["name"], "required_value": r["asks"], "threshold": None, "unit": "",
                 "op": "bool", "section": f"page {r['page']}", "evidence": r["quote"]}
                for r in rules if r["must"] == must and (r["type"] == kind or not must)]

    documents = [r for r in rules if r["type"] == DOCUMENT and r["must"]]
    return {
        "tender_id": tender_id or "Not found", "read_by": read_by, "rules": rules, "raw": text, "general_info": notes,
        "pqc": shown(ELIGIBILITY, True), "mandatory_specs": shown(SPECIFICATION, True),
        "preferred_specs": shown("", False), "mandatory_docs": [r["name"] for r in documents],
        "mandatory_docs_evidence": {r["name"]: r["quote"] for r in documents},
    }


def edited_rules(rows: List[Dict[str, Any]], rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rules as a person left them in the table on the rules page. "#" is the place of the rule in the old list."""
    result = []
    for row in rows:
        name = text_of(row.get("Rule"), 90)
        if not name:
            continue
        old = rules[int(row["#"]) - 1] if number_of(row.get("#")) and number_of(row["#"]) <= len(rules) else {}
        asks = text_of(row.get("What the tender asks")) or name
        rule = {"op": None, "number": None, "unit": "", "find": [], "quote": "Added by hand", "file": "", "page": 1,
                "only_if": "", "reject_quote": "", **old, "name": name, "asks": asks, "unsure": False,
                "type": row.get("Type") if row.get("Type") in RULE_TYPES else ELIGIBILITY,
                "must": row.get("Must have") is not False, "reject": row.get("Rejects the bid") is True}
        if old and old["asks"] != asks:
            rule.update(op=None, number=None, unit="")  # the limit was read from the old wording
        result.append(rule)
    return result
