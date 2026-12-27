"""Reads the parts of a real tender that a fixed keyword list gets wrong.

Real tenders list their specifications in numbered tables, and vendors send the
buyer's own forms back filled in. So the same words appear in the tender and in
every vendor's files, and only what the vendor added to them says anything
about the vendor.
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

PAGE_MARKER = re.compile(r"--- PAGE (\d+) ---")
FILE_MARKER = re.compile(r"--- FILE (.*?) ---")
GEM_BID_NUMBER = re.compile(r"\bGEM\s*/\s*20\d\d\s*/\s*B\s*/\s*\d{5,}", re.I)
ORDER_VALUE_LABEL = "Past Order Value"


# ---------------------------------------------------------------------------
# Tender number
# ---------------------------------------------------------------------------
def find_tender_id(text: str) -> str:
    """The tender number: the first value after a "Tender No." style label that contains a digit."""
    label = r"(?:tender|enquiry|nit|bid)\s*(?:reference\s*)?(?:no|number|id)\b\.?"
    for m in re.finditer(label + r"\s*[:\-.]*\s*(?:\d{1,2}\.\s+)?([A-Z0-9][A-Z0-9/_\-]{4,})", text, re.I):
        value = m.group(1).rstrip("-/_.")
        if re.search(r"\d", value) and re.search(r"[A-Z]", value):
            return re.split(r"/(?=\d{6,}$)", value)[0] if not value.upper().startswith("GEM/") else value
    m = GEM_BID_NUMBER.search(text)
    return re.sub(r"\s", "", m.group(0)) if m else ""


# ---------------------------------------------------------------------------
# Specification tables
# ---------------------------------------------------------------------------
def is_spec_table_page(text: str) -> bool:
    return bool(re.search(r"\bparameters?\b.{0,80}\bvalue\b.{0,80}\bcompliance\b", text, re.I))


def parse_spec_tables(text: str) -> List[Dict[str, Any]]:
    """The rows of every numbered PARAMETER / VALUE / COMPLIANCE table in a tender."""
    rows: List[Dict[str, Any]] = []
    table, in_table = "", False
    title = re.compile(r"specifications?\s+of\s+(.+?)(?:\s+annexure\b.*)?\s*$", re.I)
    for line in text.replace("\f", "\n").split("\n"):
        m = title.search(line)
        if m:
            table, in_table = re.sub(r"\s+", " ", m.group(1)), False
        elif is_spec_table_page(line):
            in_table = True
        elif re.search(r"signature|--- FILE", line, re.I):
            in_table = False
        elif in_table:
            m = re.match(r"\s*(\d{1,2})\s+(\S.*?)\s*$", line)
            if not m:
                continue
            label, value = _split_row(m.group(2))
            if not value or re.search(r"bidder to mention", value, re.I):
                continue
            rows.append({"table": table, "label": label, "value": value})
    return rows


def _split_row(row: str) -> Tuple[str, str]:
    parts = re.split(r"\s{2,}", row, maxsplit=1)
    if len(parts) == 2:
        return parts[0], re.sub(r"\s+", " ", parts[1])
    # The columns were lost in extraction: the value starts at the first number or Yes/No.
    m = re.search(r"\s(?=[±≥≤]?\d|(?:yes|no)\b)", row, re.I)
    return (row[:m.start()], row[m.end():]) if m else (row, "")


def spec_table_requirements(text: str) -> List[Dict[str, Any]]:
    rows = parse_spec_tables(text)
    tables = {r["table"] for r in rows}
    return [{
        "key": f"row_{i}",
        "label": f"{r['label']} ({_short_title(r['table'])})" if len(tables) > 1 and r["table"] else r["label"],
        "op": "bool",
        "required_value": r["value"],
        "unit": "",
        "bid_kw": [r["label"].lower()],
        "vendor_kw": [r["label"].lower()],
        "row": r,
    } for i, r in enumerate(rows, start=1)]


def _short_title(title: str) -> str:
    m = re.search(r"\d+(?:\.\d+)?\s*(?:inch(?:es)?|\")", title, re.I)
    return m.group(0).lower() if m else title[:30]


def _row_pattern(*parts: str, between: str = r"[\W_]*") -> str:
    """Matches a row whatever the spacing and punctuation, and forgives the end of long words."""
    tokens = re.findall(r"[^\W_]+", " ".join(parts))
    return between.join(re.escape(t[:9]) + r"\w*" if len(t) > 9 and t.isalpha() else re.escape(t) for t in tokens)


def find_row(text: str, row: Dict[str, Any]) -> Optional[int]:
    m = re.search(r"(?<![^\W_])" + _row_pattern(row["label"], row["value"]), text, re.I)
    return m.start() if m else None


def find_table_pages(files: Dict[str, str], rows: List[Dict[str, Any]],
                     limit: int = 3) -> Dict[str, List[Tuple[str, int, str]]]:
    """For each table, the (file, page, text) of the vendor's pages that hold it.

    Tables share rows such as "Warranty", so a page belongs to the table it covers best.
    """
    labels: Dict[str, set] = {}
    for r in rows:
        labels.setdefault(r["table"], set()).add(_row_pattern(r["label"]))
    found: Dict[str, List[Tuple[float, Tuple[str, int, str]]]] = {table: [] for table in labels}
    seen = set()
    for filename, text in files.items():
        for page, content in split_pages(text):
            covered = {table: sum(bool(re.search(p, content, re.I)) for p in patterns) / len(patterns)
                       for table, patterns in labels.items()}
            best = max(covered.values(), default=0)
            if best < 0.3 or _letters(content) in seen:
                continue
            seen.add(_letters(content))
            for table, share in covered.items():
                if share > 0.8 * best:
                    found[table].append((share, (filename, page, content)))
    return {table: [entry for _, entry in sorted(pages, key=lambda p: -p[0])[:limit]] for table, pages in found.items()}


def is_only_the_requirement(row: Dict[str, Any], answer: str, bid_text: str = "") -> bool:
    """Whether a quoted "answer" is just what the buyer printed, give or take scanning errors."""
    answer = re.sub(r"\(Pg \d+\)", "", answer).lower()
    printed = f"{row['label']} {row['value']}".lower()
    verdict = r"\b(?:yes|no|not|complied|comply|complies|compliant|accepted|agreed)\b|[✓✔]"
    if len(re.findall(verdict, answer)) > len(re.findall(verdict, printed)):
        return False
    squash = lambda text: re.sub(r"[\W_]+", "", text)
    given = squash(answer)
    if given in squash(printed) or (len(given) >= 8 and given in squash(bid_text.lower())):
        return True
    return any(SequenceMatcher(None, given, squash(text)).ratio() >= 0.8
               for text in (printed, row["value"].lower(), row["label"].lower()))


class RowAnswer(NamedTuple):
    status: str     # "match", "fail" or "lacking"
    text: str
    position: int


class SpecTableReader:
    """Finds what a vendor wrote beside each row of the tender's specification tables."""

    def __init__(self, bid_rows: List[Dict[str, Any]], vendor_text: str):
        self.text = vendor_text
        self.tables_of: Dict[str, set] = {}
        self.hits: List[Tuple[str, int]] = []
        for r in bid_rows:
            pattern = _row_pattern(r["label"], r["value"])
            self.tables_of.setdefault(pattern.lower(), set()).add(r["table"])
            self.hits += [(r["table"], m.start()) for m in self._find(pattern)]
        self.smallest_group = min(3, len(bid_rows))
        self.datasheets = self._datasheets()

    def _find(self, pattern: str) -> List["re.Match[str]"]:
        return list(re.finditer(r"(?<![^\W_])" + pattern, self.text, re.I | re.S))

    def answer(self, row: Dict[str, Any]) -> RowAnswer:
        best = RowAnswer("lacking", "", -1)
        pattern = _row_pattern(row["label"], row["value"])
        # A value of several lines can have its first line above the row in the tender.
        loose = _row_pattern(row["label"]) + r"\b.{1,70}?" + _row_pattern(row["value"])
        # A parameter of two lines can have the row's number at the start of the second line.
        wrapped = _row_pattern(row["label"], row["value"], between=r"[\W_]*(?:\n[ \t]*\d{1,2}[ \t]+)?")
        for way in (pattern, loose, wrapped):
            for m in self._find(way):
                in_datasheet = any(start <= m.start() < start + len(page) for start, page in self.datasheets)
                if in_datasheet or not self._in_table(row["table"], pattern, m.start()):
                    continue
                found = RowAnswer(*self._read_answer(row, m.end()), m.start())
                if found.status == "match":
                    return found
                if best.position < 0 or (best.status == "lacking" and (found.status == "fail" or not best.text)):
                    best = found
            if best.status == "fail":
                return best
        return best if best.text else self._in_datasheet(row) or best

    def _in_datasheet(self, row: Dict[str, Any]) -> Optional[RowAnswer]:
        """The tender's value on one line of the product's own datasheet. A numbered line is a row of the tender's table."""
        line = re.compile(r"^(?!\s*\|?\s*\d{1,2}[\s|.])[^\n]{0,40}?(?<![^\W_])" + _row_pattern(row["label"])
                          + r"\b[^\n]{0,70}?" + _row_pattern(row["value"]) + r"(?![^\W_])", re.I | re.M)
        for start, page in self.datasheets:
            m = line.search(page)
            if m:
                return RowAnswer("match", "on the datasheet", start + m.start())
        return None

    def _datasheets(self) -> List[Tuple[int, str]]:
        """Pages that have "Specifications" as a heading and have no column for the bidder's answer."""
        starts = [m.end() for m in PAGE_MARKER.finditer(self.text)] or [0]
        pages = [(start, re.split(r"--- (?:PAGE|FILE)", self.text[start:end])[0])
                 for start, end in zip(starts, starts[1:] + [len(self.text)])]
        return [(start, page) for start, page in pages if re.search(r"^\W*(?:\w+\W+){0,3}specifications?\W*$", page[:400], re.I | re.M)
                and not re.search(r"complian|tender|\bbid", page, re.I)]

    def _in_table(self, table: str, pattern: str, pos: int) -> bool:
        """Whether this is a filled-in copy of the table, judged by the rows around it."""
        near = Counter(t for t, start in self.hits if abs(start - pos) < 900)
        if near[table] < self.smallest_group:
            return False
        # Rows such as "Warranty" are in several tables, so the nearest table has to win.
        return len(self.tables_of[pattern.lower()]) == 1 or near[table] == max(near.values())

    def _read_answer(self, row: Dict[str, Any], end: int) -> Tuple[str, str]:
        rest = self.text[end:end + 200]
        rest = re.split(r"\f|--- PAGE|--- FILE", rest)[0]
        lines = rest.split("\n")
        first = re.sub(r"^[\s).,:;|/\]]+", "", lines[0]).strip()
        if not first:
            for line in lines[1:]:
                line = line.strip()
                if line:
                    # Another numbered row or a heading means that this row was left empty.
                    if re.match(r"\d{1,2}\s+\D", line) or (
                            not re.match(r"(yes|no|y|n|complied)\b", line, re.I) and not re.search(r"\d|:", line)):
                        line = ""
                    first = line
                    break
        first = re.sub(r"\s+", " ", first)[:80]
        if re.match(r"\W*(yes|y|complied|comply|complies|compliant|accepted|agreed|ok)\b", first, re.I):
            return "match", first
        if re.match(r"\W*(no|n|not complied|non.?compliant)\b", first, re.I):
            return "fail", first
        if re.search(r"\bna\b|\bnot\b|\bno\b", first, re.I):
            return "lacking", first
        if re.search(r"\b(better|higher|more)\b", first, re.I):
            return "match", first
        wanted, given = re.search(r"\d[\d.,]*", row["value"]), re.search(r"\d[\d.,]*", first)
        if wanted and given and wanted.group(0).rstrip(".,") == given.group(0).rstrip(".,"):
            return "match", first
        return "lacking", first


# ---------------------------------------------------------------------------
# Words the vendor only copied from the tender
# ---------------------------------------------------------------------------
def _letters(text: str) -> str:
    return re.sub(r"[\W\d_]+", "", text).lower()


def vendor_own_text(vendor_text: str, bid_text: str) -> str:
    """The vendor's text without the lines that are also in the tender. Page and file markers stay."""
    bid = _letters(bid_text)
    kept = []
    for line in vendor_text.split("\n"):
        letters = _letters(line)
        if len(letters) < 12 or "--- " in line or letters not in bid:
            kept.append(line)
    return "\n".join(kept)


def is_partnership(name: str, vendor_text: str) -> bool:
    """Whether the bidder is a partnership firm, from its name, its PAN or its deed."""
    if re.search(r"\b(private limited|pvt|limited|ltd|llp)\b", name, re.I):
        return False
    # The fourth letter of a PAN gives the kind of holder: F is a firm.
    pans = Counter(m.group(1).upper() for m in re.finditer(
        r"(?:\bPAN\b|permanent account number|proprietor\s+firm)[^\n]{0,40}?\b([A-Z]{5}\d{4}[A-Z])\b", vendor_text, re.I))
    if pans:
        return pans.most_common(1)[0][0][3] == "F"
    return bool(re.search(r"deed of partnership is made|registered as a\s+(?:registered\s+)?partnership"
                          r"|\bwe are a (?:registered )?partnership", vendor_text, re.I))


def is_consortium_bid(own_text: str) -> bool:
    return bool(re.search(
        r"\b(?:we|bidder|bid|submitted|participating|bidding|quoting)\b(?:(?!\b(?:not|if|whether|case|any)\b)[^.\n]){0,60}"
        r"\b(?:as|in)\s+(?:an?\s+|the\s+)?(?:consortium|joint venture|jv)\b", own_text, re.I))


def claims_emd_exemption(own_text: str) -> bool:
    return bool(re.search(
        r"\b(?:we|our|request\w*|seek\w*)\b[^.\n]{0,80}\bexempt\w*[^.\n]{0,40}\b(?:emd|earnest money|bid security)\b"
        r"|\b(?:we|our|request\w*|seek\w*)\b[^.\n]{0,80}\b(?:emd|earnest money|bid security)\b[^.\n]{0,20}\bexempt\w*",
        own_text, re.I))


# ---------------------------------------------------------------------------
# Manufacturer's authorisation
# ---------------------------------------------------------------------------
class MafPage(NamedTuple):
    file: str
    page: int
    text: str


def find_maf_page(files: Dict[str, str], tender_id: str, bid_text: str = "") -> Optional[MafPage]:
    """The page that is the authorisation itself, not one that only asks for it or lists it."""
    best, best_score = None, 0
    for filename, text in files.items():
        for page, full_page in split_pages(text):
            if not re.search(r"manufactur|authori[sz]|\boem\b", full_page, re.I):
                continue
            content = vendor_own_text(full_page, bid_text)
            heading = re.search(r"manufacturer.{0,4}s?\s+authori[sz]ation\s*(?:form|letter|certificate)?", content[:700], re.I)
            grants = re.search(r"\bwe\b.{0,400}?\bauthori[sz]e\s+(?:that\s+)?(?:m/?s|our\s?sel(?:f|ves)|the bidder)", content, re.I | re.S) \
                or re.search(r"\bas the oem\b|\bwe\b.{0,250}\b(?:original equipment )?manufacturers? of\b", content, re.I | re.S)
            if not (heading or grants):
                continue
            # These phrases are in tenders and contracts that ask for an authorisation.
            if re.search(r"bidder (?:shall|must|to) submit|documents? required|upload manufacturer|wherever authori[sz]ed", full_page, re.I):
                continue
            quotes_tender = quotes_number(content, tender_id) or bool(GEM_BID_NUMBER.search(content))
            score = 3 * bool(heading) + 3 * bool(grants) + 2 * quotes_tender
            if score >= 3 and score > best_score:
                best, best_score = MafPage(filename, page, full_page), score
    return best


def quotes_number(text: str, tender_id: str) -> bool:
    squash = lambda s: re.sub(r"[\s/_\-.]", "", s).lower()
    return bool(tender_id) and squash(tender_id) in squash(text)


def confirms_warranty_elsewhere(files: Dict[str, str], maf: MafPage) -> Optional[Tuple[str, int]]:
    """A separate letter from the manufacturer about this bid that confirms the warranty."""
    bid_numbers = {re.sub(r"\s", "", n.group(0)).lower() for n in GEM_BID_NUMBER.finditer(maf.text)}
    for filename, text in files.items():
        for page, content in split_pages(text):
            numbers = {re.sub(r"\s", "", n.group(0)).lower() for n in GEM_BID_NUMBER.finditer(content)}
            if numbers & bid_numbers and re.search(r"\bwe\b[^.]{0,80}\bprovide\b[^.]{0,60}\bwarranty\b", content, re.I):
                return filename, page
    return None


def split_pages(text: str) -> List[Tuple[int, str]]:
    marks = list(PAGE_MARKER.finditer(text))
    if not marks:
        return [(1, text)]
    return [(int(m.group(1)), text[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(text)])
            for i, m in enumerate(marks)]


# ---------------------------------------------------------------------------
# Past orders
# ---------------------------------------------------------------------------
_COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def parse_order_criterion(text: str) -> List[Tuple[int, float]]:
    """Choices such as "three orders of at least INR 21.74 Lakhs each", as (orders, rupees)."""
    pattern = (r"\b(one|two|three|four|five)\s+(?:similar\s+)?orders?\b.{0,160}?not\s+less\s+than\s+(?:INR|Rs\.?|₹)\s*"
               r"([\d.,]+)\s*(lakhs?|lacs?|crores?)")
    choices = []
    for m in re.finditer(pattern, text, re.I | re.S):
        scale = 1e7 if m.group(3).lower().startswith("cr") else 1e5
        choice = (_COUNT_WORDS[m.group(1).lower()], round(float(m.group(2).replace(",", "")) * scale, 2))
        if choice not in choices:
            choices.append(choice)
    return choices


def rules_out_relaxation(bid_text: str) -> bool:
    """Whether the tender says that small firms and startups get no relaxation of the experience criterion."""
    return bool(re.search(r"relaxation\s+of\s+norms\s+for\s+start-?ups[^:\n]{0,80}:\s*not\s+applicable"
                          r"|(?:mse|start-?up)\s+relaxation\s+for\s+years\s+of\s+experience\s+and\s+turnover\s+no\b", bid_text, re.I))


def describe_order_criterion(choices: List[Tuple[int, float]]) -> str:
    return " or ".join(f"{n} order{'s' if n > 1 else ''} ≥ INR {v / 1e5:.2f} Lakh" for n, v in choices)


def find_orders(vendor_text: str) -> List[Tuple[float, int]]:
    """The value and position of each different order, highest first."""
    orders: Dict[str, Tuple[float, int]] = {}
    contract = ""
    pattern = (r"(GEMC-\d{10,})|(?:total order value|total basic order value|total po value)[^\d\n]{0,60}([\d,]+(?:\.\d+)?)")
    for m in re.finditer(pattern, vendor_text, re.I):
        if m.group(1):
            contract = m.group(1)
            continue
        number = m.group(2)
        half = len(number) // 2
        if len(number) % 2 == 0 and number[:half] == number[half:]:
            number = number[:half]      # GeM contracts print the amount twice, once for each language
        value = float(number.replace(",", ""))
        page_start = vendor_text.rfind("--- PAGE", 0, m.start())
        key = contract if vendor_text.rfind("GEMC-", max(0, page_start - 9000), m.start()) != -1 else str(value)
        if any(abs(value - v) < 1 for v, _ in orders.values()):
            continue
        if key not in orders or value > orders[key][0]:
            orders[key] = (value, m.start())
    return sorted(orders.values(), reverse=True)


def has_order_without_value(own_text: str) -> bool:
    """Whether a page of the vendor's papers names an order but no value was found on it, so the list of orders may not be complete."""
    order = (r"\b(?:purchase|work|supply)\s+order\s*(?:no|number|ref)\b(?!\W*GEMC|\s*submitted)"
             r"|\bP\.?\s?O\.?\s*(?:no|number)\b(?!\W*GEMC|\s*submitted).{0,200}?\d{6}")
    return any(re.search(order, page, re.I | re.S) and not find_orders(page) for _, page in split_pages(own_text))


def meets_order_criterion(orders: List[Tuple[float, int]], choices: List[Tuple[int, float]]) -> bool:
    return any(sum(v >= minimum for v, _ in orders) >= count for count, minimum in choices)
