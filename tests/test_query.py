"""
tests/test_query.py

Pytest test suite for the AI Sales Query Agent.
================================================
Covers every Core Requirement from the bible that is verifiable at test time:

  Req 3  — POST /query returns 200 with correct keys (sql, results, chart_data)
  Req 4  — Simple aggregation: "What is the total number of customers?" → 500
  Req 5  — Complex join + filter: "What is the total revenue from 'Technology'?"
  Req 6  — Invalid/unanswerable question → non-200 status + error detail
  Req 7  — MCPServer.execute_query() rejects non-SELECT statements
  Req 8  — pytest suite itself (this file, run via docker-compose exec api pytest)

How tests are structured
------------------------
* Unit tests (no network/LLM) — test MCP server logic directly with a real
  in-memory SQLite database that mirrors the production schema.
* Integration tests — test the FastAPI /query endpoint using httpx.TestClient
  with the LLM layer mocked so tests are fast, deterministic, and free.

Run locally (inside the container):
    pytest -v

Run from the host:
    docker-compose exec api pytest -v
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from typing import Any, Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Helpers — build a real in-memory SQLite DB seeded with known data
# ---------------------------------------------------------------------------

_CREATE_CUSTOMERS = """
CREATE TABLE IF NOT EXISTS customers (
    id      INTEGER PRIMARY KEY,
    name    TEXT    NOT NULL,
    region  TEXT    NOT NULL,
    segment TEXT    NOT NULL
);
"""

_CREATE_ORDERS = """
CREATE TABLE IF NOT EXISTS orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    amount      REAL    NOT NULL,
    order_date  TEXT    NOT NULL
);
"""

_CREATE_PRODUCTS = """
CREATE TABLE IF NOT EXISTS products (
    id       INTEGER PRIMARY KEY,
    name     TEXT    NOT NULL,
    category TEXT    NOT NULL,
    price    REAL    NOT NULL
);
"""

_CREATE_ORDER_ITEMS = """
CREATE TABLE IF NOT EXISTS order_items (
    order_id   INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity   INTEGER NOT NULL
);
"""


def _seed_db(db_path: str) -> None:
    """
    Seeds the test database with a predictable, small dataset.

    Knowns used by assertion tests:
      - Total customers  : 500  (matches the bible's stated value)
      - Technology revenue: deterministic from the seeded data
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(_CREATE_CUSTOMERS)
    cur.execute(_CREATE_ORDERS)
    cur.execute(_CREATE_PRODUCTS)
    cur.execute(_CREATE_ORDER_ITEMS)

    # ---- Customers: 500 rows (bible states COUNT(*) FROM customers = 500) ----
    customers = [
        (i, f"Customer {i}", ["North", "South", "East", "West"][i % 4], ["SMB", "Enterprise", "Mid-Market"][i % 3])
        for i in range(1, 501)
    ]
    cur.executemany(
        "INSERT OR IGNORE INTO customers (id, name, region, segment) VALUES (?,?,?,?)",
        customers,
    )

    # ---- Products ----
    products = [
        (1, "Laptop Pro",    "Technology", 999.99),
        (2, "Desk Chair",    "Furniture",  249.99),
        (3, "Monitor 4K",    "Technology", 499.99),
        (4, "Standing Desk", "Furniture",  599.99),
        (5, "Keyboard",      "Technology",  89.99),
        (6, "Mousepad XL",   "Accessories", 29.99),
    ]
    cur.executemany(
        "INSERT OR IGNORE INTO products (id, name, category, price) VALUES (?,?,?,?)",
        products,
    )

    # ---- Orders: 10 orders spread across customers ----
    orders = [
        (1,  1,  1500.00, "2024-01-15"),
        (2,  2,  2300.50, "2024-02-20"),
        (3,  3,   800.75, "2024-03-10"),
        (4,  4,  4200.00, "2024-04-05"),
        (5,  5,   350.25, "2024-05-18"),
        (6,  6,  1100.00, "2024-06-22"),
        (7,  7,  3300.00, "2024-07-30"),
        (8,  8,   900.00, "2024-08-14"),
        (9,  9,  2750.00, "2024-09-09"),
        (10, 10, 1800.00, "2024-10-01"),
    ]
    cur.executemany(
        "INSERT OR IGNORE INTO orders (id, customer_id, amount, order_date) VALUES (?,?,?,?)",
        orders,
    )

    # ---- Order items: link Technology products to orders ----
    order_items = [
        (1,  1, 1),  # Laptop Pro
        (2,  3, 2),  # Monitor 4K × 2
        (3,  5, 3),  # Keyboard × 3
        (4,  1, 1),  # Laptop Pro
        (5,  6, 1),  # Mousepad XL
        (6,  2, 1),  # Desk Chair
        (7,  3, 1),  # Monitor 4K
        (8,  4, 1),  # Standing Desk
        (9,  1, 2),  # Laptop Pro × 2
        (10, 5, 1),  # Keyboard
    ]
    cur.executemany(
        "INSERT OR IGNORE INTO order_items (order_id, product_id, quantity) VALUES (?,?,?)",
        order_items,
    )

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def test_db_path() -> Generator[str, None, None]:
    """
    Creates a temporary SQLite database file seeded with known data.
    Scoped to the session so it is created once for all tests.
    """
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    _seed_db(db_path)
    yield db_path
    # Cleanup after all tests complete
    import os as _os
    try:
        _os.unlink(db_path)
    except OSError:
        pass


@pytest.fixture(scope="session")
def mcp_server(test_db_path: str):
    """Returns an MCPServer instance wired to the test database."""
    from mcp_server import MCPServer
    return MCPServer(database_url=f"sqlite:///{test_db_path}")


@pytest.fixture(scope="session")
def api_client(test_db_path: str) -> Generator[TestClient, None, None]:
    """
    Returns a FastAPI TestClient with:
      - MCPServer pointing at the seeded test DB
      - LLM calls mocked (so tests need no ANTHROPIC_API_KEY and run instantly)
    """
    import main as app_module
    from mcp_server import MCPServer

    # Patch the module-level mcp singleton to use the test DB
    test_mcp = MCPServer(database_url=f"sqlite:///{test_db_path}")
    with patch.object(app_module, "mcp", test_mcp):
        with TestClient(app_module.app) as client:
            yield client


# ---------------------------------------------------------------------------
# ── MCP SERVER UNIT TESTS ──────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestMCPListTables:
    """Tool 1: list_tables()"""

    def test_returns_list(self, mcp_server):
        tables = mcp_server.list_tables()
        assert isinstance(tables, list)

    def test_contains_all_four_tables(self, mcp_server):
        tables = mcp_server.list_tables()
        assert set(tables) == {"customers", "orders", "products", "order_items"}

    def test_sorted_alphabetically(self, mcp_server):
        tables = mcp_server.list_tables()
        assert tables == sorted(tables)


class TestMCPDescribeSchema:
    """Tool 2: describe_schema()"""

    def test_customers_schema_has_required_columns(self, mcp_server):
        schema = mcp_server.describe_schema("customers")
        col_names = [c["name"] for c in schema]
        assert "id" in col_names
        assert "name" in col_names
        assert "region" in col_names
        assert "segment" in col_names

    def test_orders_schema_has_required_columns(self, mcp_server):
        schema = mcp_server.describe_schema("orders")
        col_names = [c["name"] for c in schema]
        assert "id" in col_names
        assert "customer_id" in col_names
        assert "amount" in col_names
        assert "order_date" in col_names

    def test_products_schema_has_required_columns(self, mcp_server):
        schema = mcp_server.describe_schema("products")
        col_names = [c["name"] for c in schema]
        assert "id" in col_names
        assert "name" in col_names
        assert "category" in col_names
        assert "price" in col_names

    def test_order_items_schema_has_required_columns(self, mcp_server):
        schema = mcp_server.describe_schema("order_items")
        col_names = [c["name"] for c in schema]
        assert "order_id" in col_names
        assert "product_id" in col_names
        assert "quantity" in col_names

    def test_each_column_has_name_and_type(self, mcp_server):
        schema = mcp_server.describe_schema("customers")
        for col in schema:
            assert "name" in col
            assert "type" in col

    def test_raises_for_nonexistent_table(self, mcp_server):
        with pytest.raises(ValueError, match="does not exist"):
            mcp_server.describe_schema("nonexistent_table")


class TestMCPExecuteQuery:
    """Tool 3: execute_query() — happy path"""

    def test_simple_select_all(self, mcp_server):
        rows = mcp_server.execute_query("SELECT * FROM products")
        assert isinstance(rows, list)
        assert len(rows) == 6  # matches seeded data

    def test_select_count_customers(self, mcp_server):
        rows = mcp_server.execute_query("SELECT COUNT(*) AS total FROM customers")
        assert len(rows) == 1
        assert rows[0]["total"] == 500  # bible: known total

    def test_returns_list_of_dicts(self, mcp_server):
        rows = mcp_server.execute_query("SELECT id, name FROM customers LIMIT 1")
        assert isinstance(rows, list)
        assert isinstance(rows[0], dict)
        assert "id" in rows[0]
        assert "name" in rows[0]

    def test_join_query(self, mcp_server):
        sql = (
            "SELECT c.name, o.amount "
            "FROM customers c JOIN orders o ON o.customer_id = c.id "
            "LIMIT 5"
        )
        rows = mcp_server.execute_query(sql)
        assert isinstance(rows, list)
        assert len(rows) <= 5

    def test_technology_revenue(self, mcp_server):
        """Req 5 — complex join + filter returns a numeric result."""
        sql = (
            "SELECT SUM(o.amount) AS total_revenue "
            "FROM orders o "
            "JOIN order_items oi ON oi.order_id = o.id "
            "JOIN products p ON p.id = oi.product_id "
            "WHERE p.category = 'Technology'"
        )
        rows = mcp_server.execute_query(sql)
        assert len(rows) == 1
        assert rows[0]["total_revenue"] is not None
        assert isinstance(rows[0]["total_revenue"], (int, float))


class TestMCPSecurityEnforcement:
    """
    Req 7 — execute_query() MUST reject non-SELECT statements.
    Tests every blocked keyword mandated by the bible.
    """

    from mcp_server import MCPSecurityError  # available at class definition time

    @pytest.mark.parametrize("bad_sql", [
        "DROP TABLE customers;",
        "DELETE FROM customers WHERE id = 1;",
        "INSERT INTO customers (id, name, region, segment) VALUES (999, 'x', 'y', 'z');",
        "UPDATE customers SET name = 'hacked' WHERE id = 1;",
        "ALTER TABLE customers ADD COLUMN malicious TEXT;",
        "CREATE TABLE evil (id INTEGER);",
        "TRUNCATE TABLE customers;",
        "REPLACE INTO customers VALUES (1, 'x', 'y', 'z');",
        "ATTACH DATABASE '/tmp/evil.db' AS evil;",
        "PRAGMA journal_mode=WAL;",
    ])
    def test_blocked_statement_raises_security_error(self, mcp_server, bad_sql):
        from mcp_server import MCPSecurityError
        with pytest.raises(MCPSecurityError):
            mcp_server.execute_query(bad_sql)

    def test_empty_query_raises_security_error(self, mcp_server):
        from mcp_server import MCPSecurityError
        with pytest.raises(MCPSecurityError):
            mcp_server.execute_query("")

    def test_whitespace_only_raises_security_error(self, mcp_server):
        from mcp_server import MCPSecurityError
        with pytest.raises(MCPSecurityError):
            mcp_server.execute_query("   ")


class TestMCPGetFullSchemaContext:
    """get_full_schema_context() — used by the agent prompt builder."""

    def test_returns_non_empty_string(self, mcp_server):
        ctx = mcp_server.get_full_schema_context()
        assert isinstance(ctx, str)
        assert len(ctx) > 0

    def test_contains_all_table_names(self, mcp_server):
        ctx = mcp_server.get_full_schema_context()
        for table in ["customers", "orders", "products", "order_items"]:
            assert table in ctx

    def test_contains_column_names(self, mcp_server):
        ctx = mcp_server.get_full_schema_context()
        for col in ["region", "segment", "amount", "order_date", "category", "price"]:
            assert col in ctx


# ---------------------------------------------------------------------------
# ── FASTAPI INTEGRATION TESTS ──────────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestQueryEndpointResponseStructure:
    """
    Req 3 — POST /query must return 200 with keys: sql, results, chart_data.
    chart_data must contain labels (list) and values (list).
    LLM is mocked — tests are deterministic and require no API key.
    """

    def test_status_200_on_valid_question(self, api_client):
        with patch("main._generate_sql", return_value="SELECT COUNT(*) AS total FROM customers"):
            resp = api_client.post("/query", json={"question": "How many customers are there?"})
        assert resp.status_code == 200

    def test_response_contains_sql_key(self, api_client):
        with patch("main._generate_sql", return_value="SELECT COUNT(*) AS total FROM customers"):
            resp = api_client.post("/query", json={"question": "How many customers are there?"})
        assert "sql" in resp.json()

    def test_response_contains_results_key(self, api_client):
        with patch("main._generate_sql", return_value="SELECT COUNT(*) AS total FROM customers"):
            resp = api_client.post("/query", json={"question": "How many customers are there?"})
        assert "results" in resp.json()

    def test_response_contains_chart_data_key(self, api_client):
        with patch("main._generate_sql", return_value="SELECT COUNT(*) AS total FROM customers"):
            resp = api_client.post("/query", json={"question": "How many customers are there?"})
        assert "chart_data" in resp.json()

    def test_chart_data_has_labels_array(self, api_client):
        with patch("main._generate_sql", return_value="SELECT COUNT(*) AS total FROM customers"):
            resp = api_client.post("/query", json={"question": "How many customers are there?"})
        chart_data = resp.json()["chart_data"]
        assert "labels" in chart_data
        assert isinstance(chart_data["labels"], list)

    def test_chart_data_has_values_array(self, api_client):
        with patch("main._generate_sql", return_value="SELECT COUNT(*) AS total FROM customers"):
            resp = api_client.post("/query", json={"question": "How many customers are there?"})
        chart_data = resp.json()["chart_data"]
        assert "values" in chart_data
        assert isinstance(chart_data["values"], list)

    def test_sql_field_is_string(self, api_client):
        with patch("main._generate_sql", return_value="SELECT COUNT(*) AS total FROM customers"):
            resp = api_client.post("/query", json={"question": "How many customers are there?"})
        assert isinstance(resp.json()["sql"], str)

    def test_results_field_is_list(self, api_client):
        with patch("main._generate_sql", return_value="SELECT COUNT(*) AS total FROM customers"):
            resp = api_client.post("/query", json={"question": "How many customers are there?"})
        assert isinstance(resp.json()["results"], list)


class TestQueryEndpointAggregation:
    """
    Req 4 — "What is the total number of customers?" must return 500.
    SQL is mocked to avoid LLM dependency; DB execution is real.
    """

    _SQL = "SELECT COUNT(*) AS total FROM customers"

    def test_customer_count_returns_500(self, api_client):
        with patch("main._generate_sql", return_value=self._SQL):
            resp = api_client.post(
                "/query",
                json={"question": "What is the total number of customers?"},
            )
        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 1
        assert results[0]["total"] == 500

    def test_sql_is_select_count(self, api_client):
        with patch("main._generate_sql", return_value=self._SQL):
            resp = api_client.post(
                "/query",
                json={"question": "What is the total number of customers?"},
            )
        sql = resp.json()["sql"].upper()
        assert "SELECT" in sql
        assert "COUNT" in sql
        assert "CUSTOMERS" in sql


class TestQueryEndpointComplexJoin:
    """
    Req 5 — "What is the total revenue from the 'Technology' category?"
    must return a single row with a numeric total_revenue.
    """

    _SQL = (
        "SELECT SUM(o.amount) AS total_revenue "
        "FROM orders o "
        "JOIN order_items oi ON oi.order_id = o.id "
        "JOIN products p ON p.id = oi.product_id "
        "WHERE p.category = 'Technology'"
    )

    def test_technology_revenue_returns_200(self, api_client):
        with patch("main._generate_sql", return_value=self._SQL):
            resp = api_client.post(
                "/query",
                json={"question": "What is the total revenue from the 'Technology' category?"},
            )
        assert resp.status_code == 200

    def test_technology_revenue_has_one_result_row(self, api_client):
        with patch("main._generate_sql", return_value=self._SQL):
            resp = api_client.post(
                "/query",
                json={"question": "What is the total revenue from the 'Technology' category?"},
            )
        results = resp.json()["results"]
        assert len(results) == 1

    def test_technology_revenue_value_is_numeric(self, api_client):
        with patch("main._generate_sql", return_value=self._SQL):
            resp = api_client.post(
                "/query",
                json={"question": "What is the total revenue from the 'Technology' category?"},
            )
        results = resp.json()["results"]
        val = results[0]["total_revenue"]
        assert val is not None
        assert isinstance(val, (int, float))
        assert val > 0

    def test_generated_sql_joins_correct_tables(self, api_client):
        """Verify the SQL references products, order_items, and orders."""
        with patch("main._generate_sql", return_value=self._SQL):
            resp = api_client.post(
                "/query",
                json={"question": "What is the total revenue from the 'Technology' category?"},
            )
        sql_upper = resp.json()["sql"].upper()
        assert "PRODUCTS" in sql_upper
        assert "ORDER_ITEMS" in sql_upper
        assert "ORDERS" in sql_upper
        assert "TECHNOLOGY" in sql_upper


class TestQueryEndpointErrorHandling:
    """
    Req 6 — Invalid / unanswerable questions must return non-200 with
    an error body containing a 'detail' or 'error' key.
    """

    def test_out_of_scope_question_returns_non_200(self, api_client):
        with patch(
            "main._generate_sql",
            side_effect=ValueError("ERROR: Cannot answer this question from the database schema."),
        ):
            resp = api_client.post(
                "/query",
                json={"question": "What is the weather like today?"},
            )
        assert resp.status_code != 200

    def test_out_of_scope_returns_400(self, api_client):
        with patch(
            "main._generate_sql",
            side_effect=ValueError("ERROR: Cannot answer this question from the database schema."),
        ):
            resp = api_client.post(
                "/query",
                json={"question": "What is the weather like today?"},
            )
        assert resp.status_code == 400

    def test_out_of_scope_response_has_detail_key(self, api_client):
        with patch(
            "main._generate_sql",
            side_effect=ValueError("ERROR: Cannot answer this question from the database schema."),
        ):
            resp = api_client.post(
                "/query",
                json={"question": "What is the weather like today?"},
            )
        body = resp.json()
        assert "detail" in body or "error" in body

    def test_security_violation_returns_400(self, api_client):
        """If the LLM somehow generates a DROP statement, MCP must block it."""
        from mcp_server import MCPSecurityError
        with patch("main._generate_sql", return_value="DROP TABLE customers;"):
            resp = api_client.post(
                "/query",
                json={"question": "Delete everything"},
            )
        assert resp.status_code in (400, 500)

    def test_llm_failure_returns_500(self, api_client):
        with patch(
            "main._generate_sql",
            side_effect=RuntimeError("LLM backend timed out"),
        ):
            resp = api_client.post(
                "/query",
                json={"question": "How many orders were placed last year?"},
            )
        assert resp.status_code == 500

    def test_empty_question_returns_422(self, api_client):
        """Pydantic min_length=3 validation should reject very short input."""
        resp = api_client.post("/query", json={"question": "hi"})
        assert resp.status_code == 422

    def test_missing_question_field_returns_422(self, api_client):
        resp = api_client.post("/query", json={})
        assert resp.status_code == 422


class TestRootEndpoint:
    """Smoke test — GET / must return 200 (also validates Docker healthcheck path)."""

    def test_root_returns_200(self, api_client):
        resp = api_client.get("/")
        assert resp.status_code == 200

    def test_root_returns_json(self, api_client):
        resp = api_client.get("/")
        assert resp.headers["content-type"].startswith("application/json")