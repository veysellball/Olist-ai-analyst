from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "olist.duckdb"
DOCS = ROOT / "docs"
CHROMA_DIR = ROOT / "data" / "chroma"
EVALS = ROOT / "evals" / "questions.jsonl"

MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-4o-mini"   # Q5 checks whether the judge can be trusted
EFFORT = "medium"                 # low | medium | high — an experiment knob (Q4), set explicitly
MAX_TOKENS = 16000
MAX_AGENT_TURNS = 6               # hard stop for the loop
MAX_ROWS = 200                    # rows returned to the model per query
QUERY_TIMEOUT_S = 10
TOP_K = 4                         # retrieved chunks per question
PROMPT_VERSION = "v3-semantic"    # bump on EVERY prompt or docs change; logged to MLflow

# $ per 1M tokens (input, output). Check the pricing page and write the date in the README.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}
