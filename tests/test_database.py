"""Tests for the PostgreSQL + pgvector storage layer and the code that uses it.

They need a scratch database, so they are skipped unless TEST_DATABASE_URL is set:

    TEST_DATABASE_URL=postgresql://argus:argus@localhost:5432/argus pytest
"""

import hashlib
import os
import re
import sys
import uuid
from pathlib import Path

import pytest

TEST_URL = os.environ.get("TEST_DATABASE_URL", "")
if not TEST_URL:
    pytest.skip("TEST_DATABASE_URL is not set", allow_module_level=True)
os.environ["DATABASE_URL"] = TEST_URL

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import database
import rag_engine
from audit_engine import MASTER_BID_TEXT, AuditEngine
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


class WordEmbeddings(Embeddings):
    """Hashes words into a small vector, so texts that share words are close together."""

    def __init__(self, dims=64):
        self.dims = dims
        self.model_name = f"words-{dims}-{uuid.uuid4().hex}"
        self.embedded = 0

    def embed_query(self, text):
        vector = [0.0] * self.dims
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims] += 1.0
        vector[0] += 0.01
        return vector

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return [self.embed_query(t) for t in texts]


@pytest.fixture(autouse=True)
def workspace(monkeypatch):
    """Points the code at a throwaway workspace, so real data in the database is never touched."""
    name = f"test-{uuid.uuid4().hex}"
    for func in (database.save_workspace, database.load_workspace, database.delete_workspace):
        monkeypatch.setattr(func, "__defaults__", (name,))
    for func in (database.PgVectorStore.find.__func__, database.PgVectorStore.create.__func__):
        monkeypatch.setattr(func, "__defaults__", (name,))
    yield name
    database.delete_workspace(name)


def count(table, where, *params):
    with database.connection() as conn:
        return conn.execute(f"SELECT count(*) FROM {table} WHERE {where}", params).fetchone()[0]


def sample_state():
    files = {"Beta": {"b.pdf": "beta text", "a.pdf": "second file"}, "Alpha": {"mof.pdf": "alpha text"}}
    result = {
        "name": "Beta", "status": "Responsive", "disqualified": False, "score": 91.5,
        "mandatory_score": 100.0, "preferred_score": 71.7, "rank": 1,
        "document_checklist": {"PAN Card": {"status": "Found"}, "Affidavit": {"status": "Missing"}},
    }
    return {
        "bid_text": "tender", "bid_source": "nit.pdf", "bid_file_id": "f1",
        "bid_files": {"nit.pdf": "tender"}, "bid_paths": {"nit.pdf": "/tmp/nit.pdf"},
        "bid": {"tender_id": "T-1", "mandatory_docs": ["PAN Card"], "z": 1, "a": None},
        "vendor_files": files,
        "vendor_errors": {"Beta": {"b.pdf": None, "a.pdf": "bad scan"}, "Alpha": {"mof.pdf": None}},
        "vendor_paths": {"Beta": {"b.pdf": "/x/b.pdf"}},
        "vendor_mtime": {"Beta": {"b.pdf": {"mtime": 1766437000.123456, "size": 5_000_000_000}}},
        "results": [result], "audit_cache": {"Beta": {"hash": "h1", "result": result}},
        "xai": ["<b>Beta</b> wins"], "narrative": None, "processed": True, "last_bid_hash": "bh",
        "pipeline_stage": "audit", "log_events": [{"kind": "note", "text": "Read the rules"}],
        "bid_confirmed": True,
    }


def test_workspace_round_trip_keeps_values_and_order():
    state = sample_state()
    database.save_workspace(state)
    loaded = database.load_workspace()
    assert loaded == state
    assert list(loaded["vendor_files"]) == ["Beta", "Alpha"]
    assert list(loaded["vendor_files"]["Beta"]) == ["b.pdf", "a.pdf"]
    assert list(loaded["bid"]) == ["tender_id", "mandatory_docs", "z", "a"]


def test_nothing_saved_loads_as_none():
    assert database.load_workspace() is None


def test_not_yet_audited_is_different_from_no_vendors():
    state = sample_state()
    state["results"], state["audit_cache"] = None, {}
    database.save_workspace(state)
    assert database.load_workspace()["results"] is None


def test_removed_vendor_and_file_are_deleted(workspace):
    state = sample_state()
    database.save_workspace(state)
    del state["vendor_files"]["Alpha"], state["vendor_files"]["Beta"]["a.pdf"]
    database.save_workspace(state)
    loaded = database.load_workspace()
    assert loaded["vendor_files"] == {"Beta": {"b.pdf": "beta text"}}
    assert count("vendors", "workspace_key = %s", workspace) == 1


def test_characters_postgres_rejects_are_dropped():
    state = sample_state()
    state["vendor_files"]["Beta"]["b.pdf"] = "PAN\x00 card \ud83d ₹5 crore"
    state["bid"]["note"] = "nul\x00"
    database.save_workspace(state)
    loaded = database.load_workspace()
    assert loaded["vendor_files"]["Beta"]["b.pdf"] == "PAN card  ₹5 crore"
    assert loaded["bid"]["note"] == "nul"


def test_failed_save_keeps_the_previous_state():
    state = sample_state()
    database.save_workspace(state)
    broken = {**sample_state(), "bid_source": "changed"}
    broken["results"] = [{"name": "Beta"}]
    broken["audit_cache"] = {}
    with pytest.raises(KeyError):
        database.save_workspace(broken)
    assert database.load_workspace() == state


def make_store(embeddings, vendor, texts):
    parents = [Document(page_content=t, metadata={"source": "f.pdf", "page": i + 1, "doc_type": dt})
               for i, (t, dt) in enumerate(texts)]
    return database.PgVectorStore.create(vendor, "fp", embeddings.model_name, embeddings, parents,
                                         list(enumerate(parents)))


@pytest.mark.parametrize("dims", [384, 768, 3072])
def test_search_stays_inside_one_vendor_for_every_embedding_size(dims):
    embeddings = WordEmbeddings(dims)
    other = make_store(WordEmbeddings(32), "Other", [("switch throughput 800 gbps", "Datasheet")])
    store = make_store(embeddings, "Mine", [
        ("audited balance sheet turnover", "Balance Sheet"),
        ("switch throughput 800 gbps", "Datasheet"),
    ])
    hits = store.similarity_search("switch throughput", k=5)
    assert [h.page_content for h in hits] == ["switch throughput 800 gbps", "audited balance sheet turnover"]
    assert hits[0].metadata["page"] == 2
    only_balance = store.similarity_search("switch throughput", k=5, doc_type="Balance Sheet")
    assert [h.page_content for h in only_balance] == ["audited balance sheet turnover"]
    assert store.get_parents([hits[0].metadata["doc_id"]]) == {hits[0].metadata["doc_id"]: hits[0].page_content}
    assert len(other.get_documents()) == 1


def test_embedding_cache_only_asks_the_model_once():
    inner = WordEmbeddings()
    cached = rag_engine.CachedEmbeddings(inner)
    first = cached.embed_documents(["one", "two", "one"])
    assert inner.embedded == 2
    again = cached.embed_documents(["one", "two", "one"])
    assert inner.embedded == 2
    assert again[0] == pytest.approx(first[0])
    with database.connection() as conn:
        conn.execute("DELETE FROM embedding_cache WHERE key = ANY(%s)", ([cached._get_hash(t) for t in ("one", "two")],))


@pytest.fixture
def engine(monkeypatch):
    inner = WordEmbeddings()
    monkeypatch.setattr(rag_engine, "HuggingFaceEmbeddings", lambda **kwargs: inner)
    monkeypatch.setattr(rag_engine.CachedEmbeddings, "embed_documents", lambda self, t: self.inner.embed_documents(t))
    monkeypatch.setattr(rag_engine.CachedEmbeddings, "embed_query", lambda self, t: self.inner.embed_query(t))
    engine = rag_engine.LocalRAGAuditEngine()
    engine.llm = RunnableLambda(lambda _: AIMessage(content="not json"))
    engine._rerank_documents = lambda query, docs, k: docs[:k]
    return engine


def test_unchanged_vendor_reuses_its_index_and_changed_vendor_replaces_it(engine, workspace):
    files = {"maf.txt": "--- PAGE 1 ---\n" + "Manufacturer authorization for the tender. " * 60}
    first = engine.build_vector_store("V", files, {"maf.txt": "MAF"})
    embedded = engine.embeddings.inner.embedded
    assert embedded > 1

    second = engine.build_vector_store("V", files, {"maf.txt": "MAF"})
    assert second.index_id == first.index_id
    assert engine.embeddings.inner.embedded == embedded

    files["maf.txt"] += " Changed."
    third = engine.build_vector_store("V", files, {"maf.txt": "MAF"})
    assert third.index_id != first.index_id
    assert count("vector_indexes", "workspace_key = %s", workspace) == 1
    assert count("child_chunks", "index_id = %s", first.index_id) == 0


def test_hybrid_search_attaches_the_parent_text(engine):
    page = "Filler sentence about delivery. " * 40 + "Warranty is 36 months on site. " + "More filler here. " * 40
    store = engine.build_vector_store("V", {"d.txt": page}, {"d.txt": "Technical Datasheet / Bid"})
    hit = engine._similarity_search_filtered(store, "warranty months", k=1)[0]
    assert "Warranty" in hit.page_content
    assert hit.page_content in hit.metadata["parent_content"]
    assert len(hit.metadata["parent_content"]) > len(hit.page_content)


def test_full_vendor_audit_and_cleanup(engine, workspace):
    bid = AuditEngine().parse_master_bid(MASTER_BID_TEXT)
    files = {"offer.txt": "--- PAGE 1 ---\nManaged Layer-3 switch. Throughput 960 Gbps. Warranty 60 months."}
    result = engine.analyze_vendor("V", files, {"offer.txt": None}, bid)
    assert result.name == "V" and result.mandatory_specs
    assert count("vector_indexes", "workspace_key = %s", workspace) == 1

    database.delete_workspace()
    assert count("vector_indexes", "workspace_key = %s", workspace) == 0


def test_app_restores_an_audit_in_a_new_browser_session(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)

    def open_app():
        app = AppTest.from_file(str(ROOT / "tender_audit_platform.py"), default_timeout=60)
        app.query_params["page"] = "audit"
        return app.run()

    app = open_app()
    app.button(key="btn_load_demo").click().run()
    app.session_state["bid_confirmed"] = True
    app.session_state["pipeline_stage"] = "audit"
    app.run()
    assert not app.exception and not app.error
    scores = [(r.name, r.score, r.rank) for r in app.session_state["results"]]
    assert len(scores) == 3

    fresh = open_app()
    assert not fresh.exception and not fresh.error
    assert [(r.name, r.score, r.rank) for r in fresh.session_state["results"]] == scores

    fresh.button(key="btn_reset_all").click().run()
    assert not fresh.exception
    assert database.load_workspace() is None
