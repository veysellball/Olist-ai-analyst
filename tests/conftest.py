import duckdb
import pytest

from src.db import connect_readonly


@pytest.fixture
def ro_con(tmp_path):
    path = tmp_path / "tiny.duckdb"
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE orders AS SELECT * FROM (VALUES "
        "('o1', 'delivered'), ('o2', 'canceled'), ('o3', 'delivered')) t(order_id, order_status)"
    )
    con.execute("CREATE TABLE big AS SELECT range AS i FROM range(1000)")
    con.close()
    (tmp_path / "secret.csv").write_text("password\nhunter2\n")
    ro = connect_readonly(path)
    yield ro, tmp_path
    ro.close()
