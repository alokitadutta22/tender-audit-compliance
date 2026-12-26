"""Checks for the public demo link and its sample data."""

import base64
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from audit_engine import AuditEngine, MASTER_BID_TEXT
from ui_styles import get_base64_image


@pytest.fixture
def demo_app(monkeypatch, tmp_path):
    """The demo entry point, run in an empty folder so that any file it saves is noticed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ARGUS_PUBLIC_DEMO", "1")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    sys.modules.pop("tender_audit_platform", None)

    def start():
        app = AppTest.from_file(str(ROOT / "demo" / "streamlit_app.py"), default_timeout=60)
        app.query_params["page"] = "audit"
        return app.run()

    yield start
    sys.modules.pop("tender_audit_platform", None)


def click(app, label):
    next(b for b in app.button if label in b.label).click()
    return app.run()


def test_sample_audit_has_two_responsive_vendors_and_one_disqualified(demo_app):
    app = click(click(demo_app(), "Load Demo Corpus"), "Confirm Rules")
    assert not app.exception
    results = {r.name: r for r in app.session_state["results"]}
    assert {n: r.status for n, r in results.items()} == {
        "Delta Systems": "Responsive", "Vibrant IT": "Responsive", "Cyber Infosys": "Disqualified"}
    assert results["Delta Systems"].score == 100
    assert results["Vibrant IT"].score < 100


def test_tender_with_a_specification_table_goes_through_the_rules_page(demo_app):
    from test_real_tender_layout import MAF, TENDER, filled_table
    app = click(demo_app(), "Load Demo Corpus")
    app.session_state["bid_text"] = TENDER
    app.session_state["bid"] = AuditEngine().parse_master_bid(TENDER)
    app.session_state["vendor_files"] = {"Orbit Systems": {
        "offer.pdf": filled_table("Yes", "Yes", "No", "Yes"),
        "maf.pdf": MAF.format(vendor="Orbit Systems", number="ABC25X1234") + "PAN Card, GST Registration"}}
    app = click(app.run(), "Confirm Rules")
    assert not app.exception
    result, = app.session_state["results"]
    assert [s.status for s in result.mandatory_specs] == ["match", "match", "fail", "match"]
    assert result.status == "Needs Review"  # not disqualified, but with open points


def test_visitors_do_not_see_each_others_work(demo_app, tmp_path):
    click(demo_app(), "Load Demo Corpus")
    assert demo_app().session_state["bid_text"] == ""
    assert not list(tmp_path.glob(".sentinel*"))


def test_demo_hides_server_folders_and_ai_modes(demo_app):
    app = demo_app()
    assert not any("Folder path" in t.label for t in app.text_input)
    assert len(next(r for r in app.radio if r.label == "Audit Engine Mode").options) == 1


def test_turnover_in_lakhs_is_not_read_as_crore():
    assert AuditEngine._max_turnover("Average annual turnover: INR 45 Lakhs") == pytest.approx(0.45)
    assert AuditEngine._max_turnover("Average annual turnover: INR 12 Crore") == 12


def test_units_in_a_switch_tender_is_not_read_as_brightness():
    bid = AuditEngine().parse_master_bid(MASTER_BID_TEXT)
    assert "brightness" not in [s["key"] for s in bid["mandatory_specs"]]


def test_fallback_logo_replaces_a_git_lfs_pointer(tmp_path):
    pointer = tmp_path / "logo.jpg"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\n")
    assert base64.b64decode(get_base64_image(str(pointer))).startswith(b"\x89PNG")


def test_review_flags_survive_saving():
    from audit_engine import VendorResult, Violation
    from tender_audit_platform import deserialize_results, serialize_results
    flag = Violation("Missing EMD", "GFR 2017", "No EMD found")
    saved = serialize_results([VendorResult(name="Orbit Networks", review_flags=[flag])])
    assert [vars(f) for f in deserialize_results(saved)[0].review_flags] == [vars(flag)]
    del saved[0]["review_flags"]  # audits saved before flags existed
    assert deserialize_results(saved)[0].review_flags == []
