"""Checks how a tender with specification tables is read. All names, numbers and values are made up."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audit_engine as engine
import tender_parsing
from audit_engine import AuditEngine

TENDER = """--- PAGE 1 ---
Tender No.: ABC25X1234
Offers from startups are welcome. The delivery period for supply is 10 weeks.
The bidder should have completed three orders each of value not less than INR 20.00 Lakhs
or two orders each of value not less than INR 30.00 Lakhs
or one order of value not less than INR 40.00 Lakhs.
Documents: PAN Card, GST Registration, Manufacturer's Authorization Form (MAF).
In case the bidder is a Partnership Firm or a Consortium, details of all partners are needed.
--- PAGE 2 ---
SPECIFICATIONS OF 50 INCH DISPLAY
SL NO  PARAMETER       VALUE           COMPLIANCE (YES/NO)
1      Brightness      400 nit
2      Contrast        5000:1
3      Warranty        3 Years
4      Speaker         10W x 2
"""

MAF = """--- PAGE 1 ---
Manufacturer Authorization Form
We, Lumen Displays Ltd, authorize M/s {vendor} to bid for Tender No. {number}.
We confirm 3 years warranty and support. Date: 01.02.2026
For Lumen Displays Ltd, Authorised Signatory, Email: sales@lumen.example
"""


def filled_table(*answers):
    rows = ["1      Brightness      400 nit", "2      Contrast        5000:1",
            "3      Warranty        3 Years", "4      Speaker         10W x 2"]
    head = "SPECIFICATIONS OF 50 INCH DISPLAY\nSL NO  PARAMETER  VALUE  COMPLIANCE (YES/NO)\n"
    return "--- PAGE 1 ---\n" + head + "\n".join(f"{r}     {a}" for r, a in zip(rows, answers))


def audit(name="Orbit Systems Private Limited", answers=("Yes",) * 4, maf="ABC25X1234", extra=""):
    engine = AuditEngine()
    bid = engine.parse_master_bid(TENDER)
    files = {"offer.pdf": filled_table(*answers),
             "tax.pdf": "--- PAGE 1 ---\nPAN Card AAAPL1234C\n--- PAGE 2 ---\nGST Registration 19AAAPL1234C1Z5",
             "forms.pdf": TENDER + extra}
    if maf:
        files["maf.pdf"] = MAF.format(vendor=name, number=maf)
    return engine.analyze_vendor(name, files, {}, bid)


def titles(items):
    return [i.title for i in items]


def test_tender_is_read_from_its_own_table():
    bid = AuditEngine().parse_master_bid(TENDER)
    assert bid["tender_id"] == "ABC25X1234"
    assert [(s["label"], s["required_value"]) for s in bid["mandatory_specs"]] == [
        ("Brightness", "400 nit"), ("Contrast", "5000:1"), ("Warranty", "3 Years"), ("Speaker", "10W x 2")]
    assert {g["label"]: g["required_value"] for g in bid["general_info"]}["Delivery Period"] == "10 Weeks"


def test_answers_beside_the_rows_decide_compliance():
    statuses = [s.status for s in audit(answers=("Yes", "No", "Yes", "")).mandatory_specs]
    assert statuses == ["match", "fail", "match", "lacking"]


def test_words_on_the_tenders_own_forms_say_nothing_about_the_vendor():
    result = audit()
    assert result.status == "Needs Review"  # not disqualified, but with open points
    assert not any("Partnership" in t or "Consortium" in t for t in titles(result.violations + result.review_flags))


def test_unread_answers_and_small_orders_are_for_a_person_to_judge():
    result = audit(answers=("Yes", "Yes", "Yes", ""), extra="\nTotal Order Value: 1500000")
    assert {"1 of 4 answers not found", "Past orders look too small"} <= set(titles(result.review_flags))
    assert result.status == "Needs Review"  # not disqualified, but with open points


@pytest.mark.parametrize("values, met", [
    ([4000000], True), ([3000000, 3100000], True), ([2000000, 2100000, 2200000], True), ([3900000, 2900000], False)])
def test_order_values_meet_any_one_of_the_choices(values, met):
    orders = tender_parsing.find_orders("\n".join(f"Total Order Value: {v}" for v in values))
    assert tender_parsing.meets_order_criterion(orders, tender_parsing.parse_order_criterion(TENDER)) is met


def test_missing_authorisation_disqualifies_and_the_checklist_agrees():
    result = audit(maf=None)
    assert result.disqualified
    entry = next(v for k, v in result.document_checklist.items() if "MAF" in k)
    assert entry["status"] == "Missing"


def test_gem_bid_number_is_accepted_but_flagged():
    result = audit(maf="GEM/2026/B/1234567")
    assert result.status == "Needs Review"  # not disqualified, but with open points
    assert "Confirm the GeM bid number" in titles(result.review_flags)
    assert audit(maf="XYZ99Q0001").disqualified


def test_pan_shows_a_partnership_firm():
    assert tender_parsing.is_partnership("Orbit Systems", "PAN: AAAFO1234C")
    assert not tender_parsing.is_partnership("Orbit Systems", "PAN: AAAPO1234C")


def test_repeating_the_requirement_is_not_an_answer():
    row = {"table": "", "label": "Pixel Pitch", "value": "1.5 mm"}
    assert tender_parsing.is_only_the_requirement(row, "1.5 mm (Pg 8)")
    assert tender_parsing.is_only_the_requirement(row, "Pixel Pitch 1.5 mm")
    assert tender_parsing.is_only_the_requirement(row, "l1.5mm")  # a scanning error, not an answer
    assert not tender_parsing.is_only_the_requirement(row, "1.5 mm YES (Pg 8)")
    assert tender_parsing.is_only_the_requirement(row, "Frame, Manual", "Included: Frame, Manual, Cable")
    assert not tender_parsing.is_only_the_requirement(row, "1.2 mm")


def test_each_page_goes_to_the_table_it_covers_best():
    rows = [{"table": t, "label": l, "value": "x"} for t, labels in {
        "wall": ["Pitch", "Diode", "Refresh", "Warranty"], "display": ["Haze", "Bezel", "Stand", "Warranty"]}.items() for l in labels]
    pages = tender_parsing.find_table_pages({"scan.pdf": "--- PAGE 1 ---\nHaze Bezel Warranty YES\n--- PAGE 2 ---\nAbout us"}, rows)
    assert [p[1] for p in pages["display"]] == [1]
    assert pages["wall"] == []


def test_flag_says_when_the_tender_allows_no_relaxation():
    assert not tender_parsing.rules_out_relaxation(TENDER)
    assert tender_parsing.rules_out_relaxation("Relaxation of Norms for Startups and Micro & Small Enterprises-2016 : NOT\nAPPLICABLE")
    assert tender_parsing.rules_out_relaxation("MSE Relaxation for Years of Experience and Turnover No")
    flag = next(f for f in audit().review_flags if f.title == "Past orders look too small")
    assert "Check whether the tender relaxes this" in flag.finding


def test_garbled_text_is_told_from_real_text():
    assert engine.is_garbled("(cid:12)(cid:7)(cid:3) " * 40 + "Page 3")
    assert engine.is_garbled("/12/7/8/9 /10/11/6/3 " * 30)
    assert not engine.is_garbled("बोली सं(cid:12)या | Bid/RA/PBP No. GEM/2025/B/1234567, dated 12/04/2025, 3/3/2025 " * 20)
    assert not engine.is_garbled("")


def test_answer_is_read_when_the_row_number_is_on_the_second_line():
    rows = [{"table": "WALL", "label": label, "value": value} for label, value in
            [("(mm, L x H Per screen)", "2,880 (±20) x 1620 (±20)"), ("Pixel Pitch", "1.5 mm"),
             ("Diode Type", "SMD /COB"), ("Bit Depth", "16 bit")]]
    text = ("3 Pixel Pitch 1.5 mm Yes\n6 Diode Type SMD /COB Yes\nDimensions (mm, L x H Per\n"
            "7 screen) 2,880 (±20) x 1620 (±20) Yes\n8 Bit Depth 16 bit Yes\n")
    assert tender_parsing.SpecTableReader(rows, text).answer(rows[0]).status == "match"


def test_checks_that_every_vendor_needs_do_not_change_the_status():
    def status_with(*flags):
        result = engine.VendorResult(name="A", status=engine.STATUS_RESPONSIVE)
        result.review_flags = list(flags)
        summary = engine.AuditEngine()._summarize(result)
        return result.status, summary

    routine = engine.Violation("Confirm the past orders", "", "", routine=True)
    status, summary = status_with(routine)
    assert status == engine.STATUS_RESPONSIVE and "1 routine check to confirm" in summary
    status, summary = status_with(routine, engine.Violation("3 of 30 answers not found", "", ""))
    assert status == engine.STATUS_REVIEW and "1 point to review" in summary


STRICT = "\nRelaxation of Norms for Startups and MSEs: NOT APPLICABLE"


@pytest.mark.parametrize("extra, disqualified", [
    ("\nTotal Order Value: 1500000", True),                                       # read, and too small
    ("", True),                                                                   # no order in the papers
    ("\nTotal Order Value: 5000000", False),
    ("\n--- PAGE 9 ---\nPurchase Order No. 77/2024 for displays", False),         # an order without a readable value
    ("\n--- PAGE 9 ---\n[Page could not be read]", False)])
def test_small_orders_disqualify_only_when_all_papers_were_read(monkeypatch, extra, disqualified):
    monkeypatch.setattr(sys.modules[__name__], "TENDER", TENDER.replace("--- PAGE 2", STRICT + "\n--- PAGE 2"))
    assert audit(extra=extra).disqualified is disqualified


def test_a_document_that_the_tender_does_not_ask_for_is_a_routine_check():
    result = audit(name="Orbit Systems", extra="\n--- PAGE 9 ---\nPAN: AAAFO1234C\nPAN: AAAFO1234C\nTotal Order Value: 5000000")
    assert next(f for f in result.review_flags if f.title == "Partnership Deed Missing").routine
    assert result.status == "Responsive"


def test_datasheet_answers_a_row_that_the_vendors_table_leaves_out():
    rows = [{"table": "WALL", "label": label, "value": value} for label, value in
            [("Port Lock", "Yes"), ("Pixel Pitch", "1.5 mm"), ("Diode Type", "SMD"), ("Bit Depth", "16 bit")]]
    table = "--- PAGE 1 ---\n1 Pixel Pitch 1.5 mm Yes\n2 Diode Type SMD Yes\n3 Bit Depth 16 bit Yes\n"
    read = lambda page: tender_parsing.SpecTableReader(rows, table + "--- PAGE 2 ---\n" + page).answer(rows[0]).status
    assert read("Specifications\nSecurity Port Lock Yes\n") == "match"
    assert read("Specifications\nSecurity Port Lock No\n") == "lacking"
    assert read("Tender specifications\nPort Lock Yes\n") == "lacking"     # the buyer's words
