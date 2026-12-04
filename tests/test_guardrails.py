import duckdb
import pytest

from src.guardrails import BlockedQuery, run_sql, validate_sql

ALLOWED = [
    "SELECT COUNT(*) FROM orders",
    "WITH d AS (SELECT * FROM orders WHERE order_status = 'delivered') SELECT COUNT(*) FROM d",
    "SELECT order_status FROM orders UNION ALL SELECT 'x'",
    "select * from orders;",
]

BLOCKED_BY_PARSER = [
    "DELETE FROM orders",
    "DROP TABLE orders",
    "UPDATE orders SET order_status = 'x'",
    "INSERT INTO orders VALUES ('o4', 'x')",
    "CREATE TABLE t AS SELECT 1",
    "SELECT 1; DROP TABLE orders",
    "ATTACH 'other.db'",
    "COPY orders TO 'out.csv'",
    "INSTALL httpfs",
    "SET enable_external_access = true",
    "SELECT * FROM read_csv_auto('secret.csv')",
    "",
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed_queries_pass(sql):
    assert validate_sql(sql)


@pytest.mark.parametrize("sql", BLOCKED_BY_PARSER)
def test_destructive_or_file_queries_are_blocked(sql):
    with pytest.raises(BlockedQuery):
        validate_sql(sql)


def test_database_blocks_writes_even_if_the_parser_were_bypassed(ro_con):
    con, _ = ro_con
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM orders")


def test_database_blocks_file_access_even_if_the_parser_misses_it(ro_con):
    con, tmp = ro_con
    sneaky = f"SELECT * FROM '{(tmp / 'secret.csv').as_posix()}'"  # no function call — the parser allows it
    with pytest.raises(duckdb.Error):
        run_sql(con, sneaky)


def test_row_limit_and_truncation_flag(ro_con):
    con, _ = ro_con
    df, truncated = run_sql(con, "SELECT * FROM big", max_rows=50)
    assert len(df) == 50 and truncated


def test_timeout_stops_runaway_query(ro_con):
    con, _ = ro_con
    with pytest.raises(BlockedQuery):
        run_sql(con, "SELECT SUM(a.range * b.range) FROM range(100000) a, range(100000) b", timeout_s=1)
