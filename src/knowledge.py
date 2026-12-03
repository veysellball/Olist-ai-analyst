import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str          # e.g. "metric:on_time_rate", "table:order_items", "glossary:gmv"
    kind: str        # metric | table | glossary
    title: str
    text: str


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def split_on_headings(markdown: str, level: int = 3) -> list[tuple[str, str]]:
    """Return (heading, body) for every heading of the given level."""
    marker = "#" * level + " "
    parts = re.split(rf"(?m)^{re.escape(marker)}", markdown)
    out = []
    for part in parts[1:]:                       # parts[0] is the text before the first heading
        heading, _, body = part.partition("\n")
        out.append((heading.strip(), body.strip()))
    return out


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks = []
    for f in sorted((docs_dir / "tables").glob("*.md")):
        chunks.append(Chunk(f"table:{f.stem}", "table", f.stem, f.read_text(encoding="utf-8")))
    for f in sorted((docs_dir / "metrics").glob("*.md")):
        chunks.append(Chunk(f"metric:{f.stem}", "metric", f.stem, f.read_text(encoding="utf-8")))
    glossary = (docs_dir / "glossary.md").read_text(encoding="utf-8")
    for heading, body in split_on_headings(glossary, level=2):
        chunks.append(Chunk(f"glossary:{slugify(heading)}", "glossary", heading, f"## {heading}\n{body}"))
    return chunks
