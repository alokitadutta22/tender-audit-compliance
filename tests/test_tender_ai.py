"""Checks for the audit without built-in rules. A stand-in for the model answers, so no key or network is needed."""

import io
import json
import re
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai_client
import audit_engine
import run_log
import tender_ai
from ai_client import AIClient, AIError, AnswerCutOff

CATERING = """--- PAGE 1 ---
Canteen services for the hostel. Tender ref: HST/CAT/07
Bidders must hold a valid FSSAI licence. Bids without it will be rejected.
The bidder must have served at least 400 meals a day.
--- PAGE 2 ---
Kitchen staff must be vaccinated.
A tasting menu is desirable.
"""
RULES = {
    "tender_number": {"value": "HST/CAT/07", "line": 1},
    "rules": [
        {"name": "FSSAI licence", "type": "document", "asks": "Valid FSSAI licence", "lines": [2], "must": True,
         "reject_line": 2, "find": ["FSSAI", "food licence"]},
        {"name": "Meals a day", "type": "eligibility", "asks": "At least 400 meals a day", "lines": [3], "must": True,
         "reject_line": 0, "compare": "at least", "number": 400, "unit": "meals a day", "find": ["meals", "served"]},
        {"name": "Vaccinated staff", "type": "specification", "asks": "Kitchen staff vaccinated", "lines": [4],
         "must": True, "find": ["vaccinated"]},
        {"name": "Tasting menu", "type": "specification", "asks": "Tasting menu", "lines": [5], "must": False,
         "find": ["tasting", "menu"]},
        {"name": "ISO certificate", "type": "document", "asks": "ISO 9001", "lines": [99], "must": True},
        {"name": "Monthly bill", "type": "document", "asks": "Bill", "lines": [1], "due": "later", "must": True},
    ],
    "notes": [],
}


class FakeClient:
    page_chars, provider, model = 10000, "Test", "test-model"

    def __init__(self, checks):
        self.checks, self.log, self.questions = checks, run_log.RunLog(), []

    def ask(self, step, system, question):
        self.questions.append((step, question))
        if system == tender_ai.RULES_PROMPT:
            return RULES
        if system == tender_ai.TABLE_PROMPT:
            return {"rows": [[int(n), text.split("  ")[0], text] for n, text in re.findall(r"^(\d+): (.*  .*)$", question, re.M)]}
        if system != tender_ai.CHECK_PROMPT:
            return {}
        answers = []
        for number, name in re.findall(r"^Rule (\d+): ([^.]*)\.", question, re.M):
            answer = dict(self.checks.get(name) or {"result": "not_found"})
            words = answer.pop("at", None)
            if words:  # the model answers with the number of the line that it read
                answer["lines"] = [int(n) for n, text in re.findall(r"^(\d+)(?: T)?: (.*)$", question, re.M) if words in text][:1]
            answers.append({"rule": int(number), **answer})
        return {"answers": answers}


def audit(offer, checks, edit=None):
    engine = tender_ai.TenderAI(FakeClient(checks))
    bid = engine.parse_master_bid(CATERING)
    if edit:
        edit(bid["rules"])
    return engine.analyze_vendor("Annapurna", {"offer.pdf": offer}, {}, bid)


GOOD = {"FSSAI licence": {"result": "meets", "value": "Lic. 1234", "at": "Lic. 1234"},
        "Meals a day": {"result": "meets", "value": "650", "number": 650, "at": "650 meals"},
        "Vaccinated staff": {"result": "meets", "value": "Yes", "at": "vaccinated: Yes"}}
OFFER = """--- PAGE 1 ---
FSSAI food licence Lic. 1234 in our name
--- PAGE 2 ---
We have served 650 meals daily since 2019
Kitchen staff vaccinated: Yes
"""


def test_rules_come_only_from_the_tender():
    bid = tender_ai.TenderAI(FakeClient({})).parse_master_bid(CATERING)
    assert bid["tender_id"] == "HST/CAT/07"
    # The ISO rule points at a line that does not exist, so it is not a rule of this tender.
    assert [r["name"] for r in bid["rules"]] == ["FSSAI licence", "Meals a day", "Vaccinated staff", "Tasting menu"]
    assert bid["rules"][2]["quote"] == "Kitchen staff must be vaccinated."
    assert bid["rules"][2]["page"] == 2
    assert bid["mandatory_docs"] == ["FSSAI licence"]
    assert bid["pages_without_rules"] == []


def test_every_row_of_a_specification_table_becomes_a_rule(monkeypatch):
    table = "\n".join(f"Dish {i}  {i * 10} portions" for i in range(1, 9))
    monkeypatch.setitem(RULES, "tables", [{"name": "Menu", "first_line": 6, "last_line": 13, "must": True, "reject_line": 2}])
    rules = tender_ai.TenderAI(FakeClient({})).parse_master_bid(CATERING + "--- PAGE 3 ---\n" + table)["rules"]
    rows = [r for r in rules if r["name"].startswith("Dish")]
    assert [r["quote"] for r in rows] == table.split("\n")
    assert all(r["reject"] and r["page"] == 3 and r["type"] == "Specification" for r in rows)


def test_pages_that_the_ai_passed_over_are_named():
    text = CATERING + "--- PAGE 3 ---\nThe kitchen needs a fire certificate."
    assert tender_ai.TenderAI(FakeClient({})).parse_master_bid(text)["pages_without_rules"] == [3]


def test_vendor_that_shows_proof_is_responsive():
    result = audit(OFFER, GOOD)
    assert not result.disqualified and not result.review_flags
    assert result.document_checklist["FSSAI licence"]["page"] == 1
    assert result.pqc[0].provided == "650" and result.pqc[0].page == 2
    assert result.score == 75  # three of four; the tasting menu is only desirable


NO_LICENCE = OFFER.replace("FSSAI food licence Lic. 1234 in our name", "About our company")


def test_missing_paper_disqualifies_only_if_the_tender_says_so():
    checks = {k: v for k, v in GOOD.items() if k != "FSSAI licence"}
    assert audit(NO_LICENCE, checks).disqualified
    result = audit(NO_LICENCE, checks, edit=lambda rules: rules[0].update(reject=False))
    assert not result.disqualified
    assert [f.title for f in result.review_flags] == ["FSSAI licence"]


def test_unreadable_page_prevents_disqualification():
    checks = {k: v for k, v in GOOD.items() if k != "FSSAI licence"}
    result = audit(NO_LICENCE + "--- PAGE 3 ---\n[Page could not be read]", checks)
    assert not result.disqualified
    assert "offer.pdf, page 3" in result.review_flags[0].finding


def test_signed_copy_of_the_tender_proves_nothing():
    copy = "--- PAGE 1 ---\nKitchen staff must be vaccinated.\n" + OFFER.replace("Kitchen staff vaccinated: Yes", "")
    result = audit(copy, {**GOOD, "Vaccinated staff": {"result": "meets", "value": "Yes", "at": "must be vaccinated"}})
    assert result.mandatory_specs[0].status == "lacking"


@pytest.mark.parametrize("answer", [
    {"result": "meets", "value": "900 meals", "at": "650 meals"},  # number that is not on the page
    {"result": "meets", "value": "", "number": 65, "at": "650 meals"},  # its own number does not reach the limit
    {"result": "not_applicable", "why": "small firm", "at": "650 meals"},  # exception that the tender does not give
])
def test_doubtful_answers_go_to_a_person(answer):
    result = audit(OFFER, {**GOOD, "Meals a day": answer})
    assert not result.pqc[0].passed and not result.disqualified
    assert [f.title for f in result.review_flags] == ["Meals a day"]


def test_long_answer_is_asked_again_in_smaller_parts():
    client = FakeClient(GOOD)
    ask, first = client.ask, []

    def cut_off_once(step, system, question):
        if system == tender_ai.CHECK_PROMPT and not first:
            first.append(step)
            raise AnswerCutOff()
        return ask(step, system, question)

    client.ask = cut_off_once
    engine = tender_ai.TenderAI(client)
    result = engine.analyze_vendor("Annapurna", {"offer.pdf": OFFER}, {}, engine.parse_master_bid(CATERING))
    assert result.score == 75


def test_edited_table_is_what_vendors_are_judged_by():
    rules = tender_ai.TenderAI(FakeClient({})).parse_master_bid(CATERING)["rules"]
    rows = [{"#": 2, "Rule": "Meals a day", "What the tender asks": "At least 500 meals a day", "Type": "Eligibility",
             "Must have": True, "Rejects the bid": True},
            {"#": None, "Rule": "Fire certificate", "Type": "Document", "Must have": None}, {"#": None, "Rule": None}]
    changed, added = tender_ai.edited_rules(rows, rules)
    assert changed["reject"] and changed["number"] is None  # the limit of 400 no longer holds
    assert added["name"] == "Fire certificate" and added["must"] and not added["reject"]


def test_personal_numbers_are_hidden():
    text = ai_client.hide_personal_numbers("PAN ABCDE1234F, GST 27ABCDE1234F1Z5, a@b.com, 9876543210, order of 33,55,000")
    assert text == "PAN [PAN], GST [GSTIN], [EMAIL], [PHONE], order of 33,55,000"


class Ollama(BaseHTTPRequestHandler):
    requests = []

    def _reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._reply({"models": [{"name": "llama3.1:8b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(body)
        self._reply({"message": {"content": '{"ok": 1}'}, "done_reason": "stop", "prompt_eval_count": 9, "eval_count": 3})

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama():
    server = HTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_local_model_gets_room_for_the_question_and_the_log_names_it(ollama):
    assert ai_client.ollama_models(ollama) == ["llama3.1:8b"]
    client = AIClient(ai_client.OLLAMA, "llama3.1:8b", base_url=ollama)
    assert client.ask("Read the rules", "system", "secret question") == {"ok": 1}
    client.ask("Read the rules", "system", "secret question")
    assert Ollama.requests[-1]["options"]["num_ctx"] >= 8192
    first, second = client.log.of_kind("ai")
    assert (first["provider"], first["model"], first["tokens_in"]) == (ai_client.OLLAMA, "llama3.1:8b", 9)
    assert second["reused"]
    assert "secret" not in run_log.as_text(client.log.events) + run_log.as_csv(run_log.ai_rows(client.log.events))


def test_local_model_that_is_off_never_falls_back_to_the_cloud(monkeypatch):
    asked = []
    real = ai_client.urllib.request.urlopen
    monkeypatch.setattr(ai_client.urllib.request, "urlopen", lambda r, **k: (asked.append(r.full_url), real(r, **k))[1])
    with pytest.raises(AIError):
        AIClient(ai_client.OLLAMA, "llama3.1:8b", base_url="http://127.0.0.1:9").ask("Step", "s", "q")
    assert asked == ["http://127.0.0.1:9/api/chat"]


def test_app_reads_rules_checks_vendors_and_shows_the_log(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ARGUS_PUBLIC_DEMO", raising=False)
    monkeypatch.setattr(ai_client, "ollama_models", lambda *a, **k: ["llama3.1:8b"])
    fake = FakeClient(GOOD)

    def ask(self, step, system, question):
        self.log.add("ai", step=step, provider=self.provider, model=self.model, seconds=1.0, tries=1)
        return fake.ask(step, system, question)

    monkeypatch.setattr(AIClient, "ask", ask)
    app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "tender_audit_platform.py"), default_timeout=60)
    app.query_params["page"] = "audit"
    app.session_state["engine_mode"] = "Local Llama RAG (Ollama)"
    app.run()
    app.session_state["bid_text"] = CATERING
    app.session_state["vendor_files"] = {"Annapurna": {"offer.pdf": OFFER}}
    app.session_state["pipeline_stage"] = "rules_review"
    app.run()
    assert not app.exception
    assert len(app.session_state["bid"]["rules"]) == 4
    next(b for b in app.button if "Confirm Rules" in b.label).click()
    app.run()
    assert not app.exception
    result, = app.session_state["results"]
    assert result.name == "Annapurna" and result.score == 75
    assert next(m for m in app.metric if m.label == "AI requests").value == "4"


def test_same_specification_for_two_items_stays_two_rules():
    engine = tender_ai.TenderAI(FakeClient({}))
    row = {"type": tender_ai.SPECIFICATION, "asks": "3 years", "name": "Warranty", "reject": False, "only_if": "",
           "must": True, "page": 1, "quote": "", "reject_quote": ""}
    rules = engine._merge([{**row, "line": 4, "group": "Pump A"}, {**row, "line": 9, "group": "Pump B"}, {**row, "line": 9}], [])
    names = [r["name"] for r in tender_ai.bid_from_rules(rules, "", [], "", "")["rules"]]
    assert names == ["Warranty (Pump A)", "Warranty (Pump B)"]


@pytest.mark.skipif(not audit_engine.HAS_PYTESSERACT or not shutil.which("tesseract"), reason="needs Tesseract")
def test_small_coloured_card_on_a_large_page_is_read():
    from PIL import Image, ImageDraw, ImageFont
    page = Image.new("RGB", (2480, 3508), "white")
    draw = ImageDraw.Draw(page)
    draw.rectangle((900, 1000, 1700, 1500), fill=(150, 200, 215))
    for y in range(1000, 1500, 14):  # the security pattern of a card
        draw.line((900, y, 1700, y + 60), fill=(120, 175, 200), width=3)
    font = ImageFont.load_default(size=34)
    for i, line in enumerate(("INCOME TAX DEPARTMENT", "SAMPLE TRADERS LIMITED", "Permanent Account Number", "ABCDE1234F")):
        draw.text((940, 1060 + i * 100), line, fill=(20, 20, 20), font=font)
    out = io.BytesIO()
    page.save(out, "PDF", resolution=300)
    stats = {}
    text, _ = audit_engine.extract_text_from_pdf_bytes(out.getvalue(), stats=stats)
    assert "SAMPLE TRADERS" in text and "ABCDE1234F" in text
    assert stats["ocr"][0]["sure"] > 0.5


def test_table_name_that_is_not_in_the_tender_is_not_used():
    lines = [tender_ai.Line(1, "LED wall", "tender.pdf", 3), tender_ai.Line(2, "Pixel pitch 1.8 mm or lower", "tender.pdf", 3)]
    engine = tender_ai.TenderAI(FakeClient({}))
    engine._read_rows = lambda step, pages: [{"rows": [[2, "Pixel pitch", "1.8 mm or lower", "at most", 1.8, "mm", True]]}]
    page = tender_ai.Page("tender.pdf", 3, lines)
    groups = [engine._read_table({"name": name, "first_line": 1, "last_line": 2}, [page], {l.number: l for l in lines})[0]["group"]
              for name in ("Specification of the pump", "LED wall")]
    assert groups == ["Table on page 3", "LED wall"]


def test_a_rule_rejects_only_if_the_named_line_speaks_of_rejection():
    texts = ["Bidders shall submit a turnover certificate.", "Phone and email of the bidder", "Name of the bank", "Branch",
             "Address", "An Integrity Pact is needed. Bids without it are", "rejected."]
    lines = {i: tender_ai.Line(i, t, "t.pdf", 1) for i, t in enumerate(texts, start=1)}
    engine = tender_ai.TenderAI(FakeClient({}))
    wrong = engine._make_rule({"name": "Turnover", "asks": "certificate", "lines": [1], "reject_line": 2}, lines)
    right = engine._make_rule({"name": "Pact", "asks": "signed pact", "lines": [6], "reject_line": 6}, lines)
    assert (wrong["reject"], wrong["unsure"]) == (False, True)
    assert (right["reject"], right["unsure"]) == (True, False)


def test_a_table_that_the_ai_ends_too_early_is_read_to_the_end_of_the_page():
    lines = [tender_ai.Line(i, f"Property {i} value {i}", "t.pdf", 1) for i in range(1, 9)]
    engine = tender_ai.TenderAI(FakeClient({}))
    engine._read_rows = lambda step, pages: [{"rows": [[l.number, f"Property {l.number}", f"value {l.number}"] for p in pages for l in p.lines]}]
    args = [tender_ai.Page("t.pdf", 1, lines)], {l.number: l for l in lines}
    assert len(engine._read_table({"name": "Property", "first_line": 1, "last_line": 4}, *args)) == 8
    assert len(engine._read_table({"name": "Property", "first_line": 1, "last_line": 4}, *args, 6)) == 5


def page_and_lines(*texts):
    lines = [tender_ai.Line(i, t, "t.pdf", 1) for i, t in enumerate(texts, start=1)]
    return tender_ai.Page("t.pdf", 1, lines), {l.number: l for l in lines}


def test_table_rows_that_the_ai_passed_over_are_added_from_the_tender():
    page, lines = page_and_lines("SPECIFICATIONS", *[f"{i} Property{i} {i}0 mm" for i in range(1, 7)], "Electrical",
                                 "7 Video Rate 50/60 Hz", "8 Input Power 100-240 VAC", "3 years is the usual period")
    engine = tender_ai.TenderAI(FakeClient({}))
    read = [engine._make_rule({"lines": [n], "name": f"Property{n - 1}", "asks": f"{n - 1}0 mm", "type": "specification"}, lines)
            for n in range(2, 8)]
    rules = engine._missed_rows(read, [page], lines)
    assert [r["asks"] for r in rules[6:]] == ["Video Rate 50/60 Hz", "Input Power 100-240 VAC"]


def test_a_rule_that_the_ai_wants_to_drop_stays_and_is_marked():
    client = FakeClient({})
    client.ask = lambda *a, **k: {"drop": [1], "same": [], "reject": []}
    engine = tender_ai.TenderAI(client)
    _, lines = page_and_lines("Declaration of blacklisting", "Copy of the licence")
    rules = [engine._make_rule({"lines": [n], "name": lines[n].text, "asks": "", "type": "document"}, lines) for n in lines]
    assert [r["unsure"] for r in engine._merge(rules, [])] == [True, False]


def test_a_form_that_another_page_calls_not_applicable_does_not_reject():
    engine = tender_ai.TenderAI(FakeClient({}))
    _, lines = page_and_lines("Integrity Pact (IP) Not Applicable", "Bids without the signed Integrity Pact will be rejected")
    rule = engine._make_rule({"lines": [2], "name": "Integrity Pact", "asks": "signed pact", "type": "document", "reject_line": 2}, lines)
    assert rule["reject"]
    engine._mark_not_applicable([rule], lines)
    assert (rule["reject"], rule["unsure"]) == (False, True)


def test_a_value_taken_from_another_row_is_replaced_by_the_row_itself():
    _, lines = page_and_lines("2 Size (Inch) | 85", "3 Resolution | 3840 x 2160")
    engine = tender_ai.TenderAI(FakeClient({}))
    table = {"name": "Display", "lines": [1, 2]}
    assert engine._table_rule([1, "Size (Inch)", "3840 x 2160", "", None, "", True], table, lines)["asks"] == "Size (Inch): 85"
    assert engine._table_rule([2, "Resolution", "3840 x 2160", "", None, "", True], table, lines)["asks"] == "3840 x 2160"


def test_rules_with_different_names_are_not_removed_as_repeats():
    client = FakeClient({})
    client.ask = lambda *a, **k: {"drop": [], "same": [[1, 2], [3, 4]], "reject": []}
    engine = tender_ai.TenderAI(client)
    names = ["Blacklisting declaration", "Copy of PAN card", "OEM authorisation", "OEM authorisation letter"]
    _, lines = page_and_lines(*names)
    rules = [engine._make_rule({"lines": [n], "name": lines[n].text, "asks": "", "type": "document"}, lines) for n in lines]
    assert [r["name"] for r in engine._merge(rules, [])] == names[:3]


def test_a_bid_that_the_buyer_may_reject_is_left_to_a_person():
    _, lines = page_and_lines("A bid without the test report is", "liable to be rejected.")
    rule = tender_ai.TenderAI(FakeClient({}))._make_rule({"name": "Test report", "asks": "report", "lines": [1], "reject_line": 1}, lines)
    assert (rule["reject"], rule["unsure"]) == (False, True)


def test_a_list_under_a_heading_about_rejection_rejects():
    _, lines = page_and_lines("A bid shall be rejected in these cases:", "1. False papers", "2. Late bid", "3. Joint bid", "4. Bidder is blacklisted",
                              "Payment is made in these steps:", "1. Advance", "2. On delivery", "3. After the test", "4. At the end")
    engine = tender_ai.TenderAI(FakeClient({}))
    rules = [engine._make_rule({"name": "Rule", "asks": "", "lines": [n], "reject_line": n}, lines) for n in (5, 10)]
    assert [r["reject"] for r in rules] == [True, False]


def test_row_numbers_printed_in_the_table_are_not_taken_for_line_numbers():
    texts = [f"text {i}" for i in range(1, 11)] + ["1 Diode Type | SMD", "2 Output | Audio jack", "3 Type | Internal"]
    page, lines = page_and_lines(*texts)
    engine = tender_ai.TenderAI(FakeClient({}))
    engine._read_rows = lambda step, pages: [{"rows": [[1, "Diode Type", "SMD"], [2, "Output", "Audio jack"], [3, "Type", "Internal"]]}]
    rules = engine._read_table({"name": "", "first_line": 11, "last_line": 13}, [page], lines)
    assert [(r["line"], r["name"]) for r in rules] == [(11, "Diode Type"), (12, "Output"), (13, "Type")]


def test_a_limit_stated_on_another_page_is_looked_up():
    client = FakeClient({})
    client.ask = lambda *a, **k: {"found": [{"rule": 1, "asks": "valid for 120 days", "lines": [2], "compare": "at least", "number": 120, "unit": "days"},
                                            {"rule": 2, "asks": "at least 9 years", "lines": [2], "number": 9}]}
    engine = tender_ai.TenderAI(client)
    lines = {1: tender_ai.Line(1, "Bid validity below the period stated in the tender", "t.pdf", 1),
             2: tender_ai.Line(2, "The validity of offers is 120 days", "t.pdf", 2),
             3: tender_ai.Line(3, "Experience as stated in the tender", "t.pdf", 1)}
    rules = [engine._make_rule({"lines": [n], "name": lines[n].text[:12], "asks": "as stated in the tender"}, lines) for n in (1, 3)]
    engine._look_up_limits(rules, [tender_ai.Page("t.pdf", 1, [lines[1], lines[3]]), tender_ai.Page("t.pdf", 2, [lines[2]])], lines)
    assert (rules[0]["op"], rules[0]["number"]) == ("gte", 120) and "page 2" in rules[0]["asks"]
    assert rules[1]["number"] is None and rules[1]["asks"] == "as stated in the tender"


def test_a_long_list_of_rules_is_asked_in_parts_with_similar_names_together():
    client, asked = FakeClient({}), []
    client.page_chars = 200
    client.ask = lambda step, system, question: asked.append(question) or {}
    _, lines = page_and_lines(*["text"] * 6)
    names = ["Insolvency declaration", "Bank account", "Power of attorney", "Company address", "Tax returns", "No insolvency proceedings"]
    engine = tender_ai.TenderAI(client)
    engine._merge([engine._make_rule({"lines": [n], "name": name, "asks": "x" * 40}, lines) for n, name in enumerate(names, start=1)], [])
    assert len(asked) > 1 and "Insolvency declaration" in asked[0] and "No insolvency proceedings" in asked[0]


def test_a_condition_that_no_paper_mentions_goes_to_a_person():
    checks = {k: v for k, v in GOOD.items() if k != "Meals a day"}
    result = audit(OFFER, checks, edit=lambda rules: rules[1].update(reject=True))
    assert not result.disqualified and [f.title for f in result.review_flags] == ["Meals a day"]


def test_only_a_missed_limit_disqualifies_when_the_ai_says_that_a_rule_is_broken():
    says = {**GOOD, "Meals a day": {"result": "fails", "value": "650", "number": 650, "at": "650 meals"}}
    assert audit(OFFER, says, edit=lambda rules: rules[1].update(reject=True, number=700)).disqualified
    result = audit(OFFER, says, edit=lambda rules: rules[1].update(reject=True, op=None, number=None))
    assert not result.disqualified and "decide" in result.review_flags[0].finding


def test_a_paper_whose_title_is_in_the_bid_is_not_called_missing():
    checks = {k: v for k, v in GOOD.items() if k != "FSSAI licence"}
    offer = OFFER.replace("FSSAI food licence Lic. 1234 in our name", "ANNEXURE 2\nFSSAI licence")
    result = audit(offer, checks)
    assert not result.disqualified
    assert [f.title for f in result.review_flags] == ["FSSAI licence"] and "please check" in result.review_flags[0].finding


def test_the_tenders_sentences_are_recognised_in_a_scan():
    tender = tender_ai.TenderText("The bidder shall submit a specific authorisation form\nissued by the maker for the 6 offered goods.")
    assert "Tho bidder shall submit a specific authorisation form issued by the maker" in tender
    assert "The bidder shall submit a specific authorisation form issued by 9 makers" not in tender
    assert "Ports: 48 x 1G/10G plus 4 x 40G uplink ports" not in tender_ai.TenderText("Minimum 48 x 1G/10G ports plus 4 x 40G uplink ports.")
    assert "We supply goods made by Acme and have attached their signed letter to this offer" not in tender


def test_a_rule_without_an_answer_never_disqualifies():
    client = FakeClient({})
    ask = client.ask
    client.ask = lambda step, system, question: {"answers": []} if system == tender_ai.CHECK_PROMPT else ask(step, system, question)
    engine = tender_ai.TenderAI(client)
    result = engine.analyze_vendor("Annapurna", {"offer.pdf": NO_LICENCE}, {}, engine.parse_master_bid(CATERING))
    assert not result.disqualified and "not checked" in result.review_flags[0].finding


def test_a_title_is_found_when_it_is_written_apart():
    page, _ = page_and_lines("ANNEXURE-V", "DECLARATION OF BLACK LISTING")
    assert tender_ai.headed(page, "Blacklisting declaration") and not tender_ai.headed(page, "Insolvency declaration")


def test_a_numbered_clause_that_the_ai_passed_over_is_added():
    page, lines = page_and_lines("5.1 Architecture: a layer-3 switch.", "5.2 Throughput: 800 Gbps", "5.3 Warranty: 36 months",
                                 "5.4 Power: dual supply units", "with hot swap", "9.1 Payment follows in 30 days")
    engine = tender_ai.TenderAI(FakeClient({}))
    read = [engine._make_rule({"lines": [n], "name": lines[n].text[4:14], "asks": "", "type": "specification"}, lines) for n in (2, 3)]
    added = engine._missed_clauses(read, [page], lines)[2:]
    assert [(r["name"], r["unsure"], r["type"]) for r in added] == [("Architecture", True, "Specification"), ("Power", True, "Specification")]
    assert added[1]["asks"].endswith("with hot swap")


def test_a_value_that_the_goods_must_reach_is_a_minimum():
    engine = tender_ai.TenderAI(FakeClient({}))
    _, lines = page_and_lines("The equipment must reliably operate up to 60 degC.", "Weight of up to 60 kg")
    rules = [engine._make_rule({"lines": [n], "name": "Limit", "asks": lines[n].text, "type": "specification",
                                "compare": "at most", "number": 60}, lines) for n in (1, 2)]
    assert [r["op"] for r in rules] == ["gte", "lte"]


def test_a_vendor_with_open_points_is_not_called_responsive():
    assert audit(OFFER, {k: v for k, v in GOOD.items() if k != "Meals a day"}).status == "Needs Review"
    assert audit(OFFER, GOOD).status == "Responsive"


@pytest.mark.parametrize("text, limit", [
    ("must reliably operate up to 60 degC", ("gte", 60)), ("minimum aggregate throughput of 1,800 Gbps", ("gte", 1800)),
    ("turnover of not less than INR 5 Crore", ("gte", 5)), ("delivery within 90 days", ("lte", 90)),
    ("minimum 48 ports plus 4 uplink ports", (None, None)), ("ISO 9001 certificate", (None, None))])
def test_limits_are_read_from_the_words_when_the_ai_names_none(text, limit):
    assert tender_ai.limit_in(text) == limit


def test_an_answer_below_the_limit_is_not_accepted_when_the_ai_calls_it_met():
    result = audit(OFFER, {**GOOD, "Meals a day": {"result": "meets", "value": "65 meals a day", "at": "650 meals"}},
                   edit=lambda rules: rules[1].update(number=400))
    assert [f.title for f in result.review_flags] == ["Meals a day"]


def test_a_line_that_the_ai_miscounted_is_found_by_its_numbers():
    _, lines = page_and_lines("5.1 Architecture: a layer-3 switch.", "5.2 Operating Temperature: reliable use in up to", "60 degC heat.",
                              "5.3 Throughput: at least 800 Gbps", "5.4 Warranty: 36 months", "Payment within 30 days")
    engine = tender_ai.TenderAI(FakeClient({}))
    rule = engine._make_rule({"lines": [1], "name": "Throughput", "asks": "throughput of at least 800 Gbps", "type": "specification"}, lines)
    assert (rule["line"], rule["unsure"]) == (4, False)
    made_up = engine._make_rule({"lines": [1], "name": "Throughput", "asks": "throughput of at least 900 Gbps", "type": "specification"}, lines)
    assert (made_up["line"], made_up["unsure"]) == (1, True)
