from pathlib import Path
from src.knowledge import load_chunks, split_on_headings


def test_split_on_headings_keeps_every_section():
    md = "intro\n### A\nbody a\n### B\nbody b\n#### not a split\nstill b"
    assert split_on_headings(md, level=3) == [("A", "body a"), ("B", "body b\n#### not a split\nstill b")]


def test_load_chunks_reads_tables_metrics_and_glossary():
    docs_dir = Path(__file__).resolve().parents[1] / "docs"
    chunks = load_chunks(docs_dir)
    kinds = {c.kind for c in chunks}
    assert kinds == {"table", "metric", "glossary"}
    assert len(chunks) > 0
