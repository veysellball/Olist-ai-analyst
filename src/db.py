import duckdb

from src.config import DB_PATH, RAW

TABLES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def build_db(raw=RAW, db_path=DB_PATH) -> None:
    """Load the CSVs into a DuckDB file. Run once; the assistant never writes to it."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    for name, file in TABLES.items():
        con.execute(f"CREATE OR REPLACE TABLE {name} AS "
                    f"SELECT * FROM read_csv_auto('{(raw / file).as_posix()}')")
    con.close()


def connect_readonly(db_path=DB_PATH) -> duckdb.DuckDBPyConnection:
    """The ONLY connection the assistant gets.

    read_only            → INSERT/UPDATE/DELETE/DROP fail inside DuckDB itself
    enable_external_access=False → no reading/writing files, no httpfs, no extension installs
    lock_configuration   → a query can't SET those options back
    """
    return duckdb.connect(
        str(db_path),
        read_only=True,
        config={"enable_external_access": False, "lock_configuration": True},
    )
