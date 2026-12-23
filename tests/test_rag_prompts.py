"""Checks what the AI models are sent. No model or API key is needed."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
rag_engine = pytest.importorskip("rag_engine")

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from audit_engine import VendorResult


@pytest.fixture
def engine():
    engine = object.__new__(rag_engine.LocalRAGAuditEngine)
    engine.has_rag_backend = True
    return engine


def test_every_chunk_of_a_page_reaches_the_model(engine):
    page = {"source": "offer.pdf", "page": 1}
    docs = [Document(page_content=t, metadata=page) for t in ("throughput 800 Gbps", "warranty 36 months", "warranty 36 months")]
    context = engine._build_context_from_docs(docs)
    assert "throughput 800 Gbps" in context
    assert context.count("warranty 36 months") == 1
    assert context.count("[File: offer.pdf, Page: 1]") == 1


def test_summary_prompt_contains_the_results(engine):
    prompts = []

    class Recorder(FakeListChatModel):
        def _call(self, messages, *args, **kwargs):
            prompts.append(messages[0].content)
            return "summary"

    engine.llm = Recorder(responses=["summary"])
    engine.narrate({"tender_id": "NW-4471"}, [VendorResult(name="Delta Systems")])
    assert "Delta Systems" in prompts[0] and "NW-4471" in prompts[0]


def test_ai_findings_are_flags_and_do_not_disqualify(engine):
    bid = {"tender_id": "NW-4471", "mandatory_docs": [], "pqc": []}
    vendor = VendorResult(name="Orbit Networks")
    engine.llm = FakeListChatModel(responses=[
        '{"exemptions": [], "violations": [{"title": "Missing EMD", "rule": "GFR 2017", "evidence": "No EMD found"}]}'])
    engine.evaluate_document_dependencies_and_exemptions(vendor, bid, "We supply network switches.")
    engine._apply_disqualification_gate(vendor, bid)
    assert [f.title for f in vendor.review_flags] == ["Missing EMD"]
    assert not vendor.disqualified
    assert "1 point to review" in engine._summarize(vendor)


def test_table_rows_and_order_values_do_not_depend_on_the_ai(engine):
    from test_real_tender_layout import TENDER
    engine.llm = FakeListChatModel(responses=['{"tender_id": "bidder", "pqc": [], "mandatory_specs": [{"label": "UPS"}]}'])
    bid = engine.parse_master_bid(TENDER)
    assert bid["tender_id"] == "ABC25X1234"
    assert [s["label"] for s in bid["mandatory_specs"]] == ["Brightness", "Contrast", "Warranty", "Speaker"]
    assert [p["key"] for p in bid["pqc"]] == ["order_value"]


def test_documents_found_by_the_fixed_rules_are_not_searched_for_again(engine):
    from audit_engine import InventoryItem
    pages = "--- FILE company.pdf ---\n--- PAGE 1 ---\nPAN Card AAAPL1234C\n--- PAGE 2 ---\nGST Registration 19AAAPL1234C1Z5"
    engine._similarity_search_filtered = lambda *args, **kwargs: []  # a search that misses the page
    docs = engine._validate_document_checklist_rag(
        None, ["PAN Card", "GST Registration"], [InventoryItem("company.pdf", "Unclassified Document", "Readable")], pages)
    assert [d["status"] for d in docs.values()] == ["Compliant", "Compliant"]


def test_long_specification_tables_are_asked_in_batches_and_blank_rows_stay_unread(engine):
    import json
    asked = []

    class Reader(FakeListChatModel):
        def _call(self, messages, *args, **kwargs):
            prompt = messages[0].content
            labels = [line.split('"')[1] for line in prompt.split("\n") if "- Parameter: " in line]
            asked.append(len(labels))
            assert "NOT the vendor's answer" in prompt and "Row 1 YES" in prompt
            return json.dumps({"specs": [{"label": labels[0], "provided": "YES", "status": "match", "page": 2}]})

    engine.llm = Reader(responses=[""])
    specs = [{"label": f"Row {i}", "op": "bool", "required_value": f"{i} mm", "row": {}} for i in range(1, 41)]
    results = engine.extract_all_specs_rag(None, specs, True, [("scan.pdf", 2, "Row 1 YES")])
    assert asked == [15, 15, 10]
    assert [r.param for r in results if r.status == "match"] == ["Row 1", "Row 16", "Row 31"]
    assert len(results) == 40


def test_ai_cannot_waive_a_missing_authorisation(engine):
    from audit_engine import MAFResult, MAF_MISSING
    maf = "Manufacturer's Authorization Form (MAF)"
    vendor = VendorResult(name="Orbit Networks", maf=MAFResult(status=MAF_MISSING, evidence="No MAF"))
    bid = {"tender_id": "NW-4471", "mandatory_docs": [maf], "pqc": []}
    engine.llm = FakeListChatModel(responses=[
        '{"exemptions": [{"doc": "%s", "status": "Exempted", "reason": "Udyam"}], "violations": []}' % maf])
    engine.evaluate_document_dependencies_and_exemptions(vendor, bid, "We supply network switches.")
    engine._apply_disqualification_gate(vendor, bid)
    assert vendor.disqualified
    assert [f.title for f in vendor.review_flags] == ["May be exempt from the MAF"]
