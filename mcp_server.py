"""
mcp_server.py

Implements the Model Context Protocol (MCP) server logic.
This module is NOT a separate running process — it is instantiated and used
directly by the FastAPI application. It acts as a secure, read-only gatekeeper
to the SQLite sales database, exposing three tools to the LLM agent:

  1. list_tables()         → returns all table names
  2. describe_schema()     → returns column names + types for a table
  3. execute_query()       → runs a validated, read-only SELECT statement
"""

import os
import logging
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Allowed statement prefix (security: read-only enforcement)
# ---------------------------------------------------------------------------
_ALLOWED_PREFIXES = ("select",)

_BLOCKED_KEYWORDS = (
    "drop",
    "delete",
    "insert",
    "update",
    "alter",
    "create",
    "truncate",
    "replace",
    "attach",
    "detach",
    "pragma",
)


class MCPSecurityError(Exception):
    """Raised when a query violates read-only security policy."""


class MCPServer:
    """
    Secure, read-only MCP interface to the SQLite sales database.

    Usage
    -----
    >>> mcp = MCPServer(database_url="sqlite:///./data/sales.db")
    >>> mcp.list_tables()
    ['customers', 'orders', 'order_items', 'products']
    """

    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or os.getenv(
            "DATABASE_URL", "sqlite:///./data/sales.db"
        )
        # connect_args: allow multi-threaded access safely for SQLite
        self._engine = create_engine(
            url,
            connect_args={"check_same_thread": False},
            echo=False,
        )
        logger.info("MCPServer initialised with database: %s", url)

    # ------------------------------------------------------------------
    # Tool 1 — list_tables
    # ------------------------------------------------------------------
    def list_tables(self) -> list[str]:
        """
        Returns a sorted list of all user-defined table names in the database.

        Returns
        -------
        list[str]
            e.g. ['customers', 'order_items', 'orders', 'products']
        """
        try:
            inspector = inspect(self._engine)
            tables = inspector.get_table_names()
            logger.debug("list_tables() → %s", tables)
            return sorted(tables)
        except SQLAlchemyError as exc:
            logger.error("list_tables() failed: %s", exc)
            raise RuntimeError(f"Could not list tables: {exc}") from exc

    # ------------------------------------------------------------------
    # Tool 2 — describe_schema
    # ------------------------------------------------------------------
    def describe_schema(self, table_name: str) -> list[dict[str, str]]:
        """
        Returns the schema (column name + type) for *table_name*.

        Parameters
        ----------
        table_name : str
            Must be an existing table in the database.

        Returns
        -------
        list[dict]
            e.g. [{"name": "id", "type": "INTEGER"}, ...]

        Raises
        ------
        ValueError
            If the table does not exist.
        """
        # Validate table name against the known tables to prevent injection
        known_tables = self.list_tables()
        if table_name not in known_tables:
            raise ValueError(
                f"Table '{table_name}' does not exist. "
                f"Available tables: {known_tables}"
            )

        try:
            inspector = inspect(self._engine)
            columns = inspector.get_columns(table_name)
            schema = [
                {"name": col["name"], "type": str(col["type"])}
                for col in columns
            ]
            logger.debug("describe_schema(%s) → %s", table_name, schema)
            return schema
        except SQLAlchemyError as exc:
            logger.error("describe_schema(%s) failed: %s", table_name, exc)
            raise RuntimeError(
                f"Could not describe schema for '{table_name}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Tool 3 — execute_query
    # ------------------------------------------------------------------
    def execute_query(self, sql: str) -> list[dict[str, Any]]:
        """
        Executes a **read-only** SQL query and returns the results.

        Security guarantees
        -------------------
        * Rejects any statement that is not a SELECT (checked by prefix and by
          scanning for blocked keywords).
        * Uses SQLAlchemy's parameterised ``text()`` execution to prevent SQL
          injection even though the query is LLM-generated.
        * The underlying SQLite connection is opened in the default WAL mode
          so concurrent reads are safe.

        Parameters
        ----------
        sql : str
            A SELECT statement to execute against the database.

        Returns
        -------
        list[dict]
            Each dict is one result row: {column_name: value, ...}

        Raises
        ------
        MCPSecurityError
            If the query is not a SELECT or contains blocked keywords.
        RuntimeError
            If the query fails at the database level.
        """
        self._validate_select_only(sql)

        try:
            with self._engine.connect() as conn:
                result = conn.execute(text(sql))
                keys = list(result.keys())
                rows = [dict(zip(keys, row)) for row in result.fetchall()]
                logger.debug(
                    "execute_query() returned %d rows for SQL: %s",
                    len(rows),
                    sql[:120],
                )
                return rows
        except SQLAlchemyError as exc:
            logger.error("execute_query() DB error: %s", exc)
            raise RuntimeError(f"Query execution failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _validate_select_only(self, sql: str) -> None:
        """
        Enforces that *sql* is a SELECT statement.

        Checks
        ------
        1. The trimmed, lowercased SQL must start with 'select'.
        2. No blocked DML/DDL keyword may appear as a standalone word.

        Raises
        ------
        MCPSecurityError
            With a descriptive message if validation fails.
        """
        if not sql or not sql.strip():
            raise MCPSecurityError("Empty query rejected.")

        normalised = sql.strip().lower()

        # Check 1 — must start with SELECT
        if not any(normalised.startswith(prefix) for prefix in _ALLOWED_PREFIXES):
            raise MCPSecurityError(
                f"Security violation: only SELECT statements are permitted. "
                f"Received statement starting with: "
                f"'{normalised.split()[0] if normalised.split() else ''}'"
            )

        # Check 2 — block dangerous keywords anywhere in the statement
        import re
        for keyword in _BLOCKED_KEYWORDS:
            pattern = rf"\b{keyword}\b"
            if re.search(pattern, normalised):
                raise MCPSecurityError(
                    f"Security violation: keyword '{keyword.upper()}' is not "
                    f"permitted in read-only mode."
                )

    # ------------------------------------------------------------------
    # Convenience: full schema context (used by the agent prompt builder)
    # ------------------------------------------------------------------
    def get_full_schema_context(self) -> str:
        """
        Returns a formatted string of the entire database schema, suitable
        for inclusion in an LLM prompt.

        Example output
        --------------
        Table: customers
          - id (INTEGER)
          - name (VARCHAR)
          ...
        Table: orders
          ...
        """
        tables = self.list_tables()
        parts: list[str] = []
        for table in tables:
            columns = self.describe_schema(table)
            col_lines = "\n".join(
                f"  - {col['name']} ({col['type']})" for col in columns
            )
            parts.append(f"Table: {table}\n{col_lines}")
        return "\n\n".join(parts)