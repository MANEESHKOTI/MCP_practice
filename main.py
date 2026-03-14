"""
main.py

FastAPI AI Sales Query Agent
============================
Exposes a single POST /query endpoint that:
  1. Accepts a natural-language question.
  2. Uses the MCPServer to gather full DB schema context.
  3. Sends the question + schema to an LLM (Claude via Anthropic API, or a
     local Ollama model as a fallback).
  4. Parses the generated SQL from the LLM response.
  5. Executes it via MCPServer.execute_query() (read-only, injection-safe).
  6. Formats results into the required JSON structure incl. chart_data.
  7. Handles all errors gracefully with meaningful HTTP responses.

Environment variables (see .env.example)
-----------------------------------------
  ANTHROPIC_API_KEY   — if set, uses Claude claude-haiku-4-5-20251001 (fast + accurate)
  DATABASE_URL        — SQLite path (default: sqlite:///./data/sales.db)
  OLLAMA_BASE_URL     — Ollama host (default: http://localhost:11434)
  OLLAMA_MODEL        — Ollama model name (default: llama3)
"""

from __future__ import annotations

import logging
import os
import re
import json
from typing import Any

import anthropic
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from mcp_server import MCPSecurityError, MCPServer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Sales Query Agent",
    description=(
        "Translates natural language questions into SQL queries against "
        "a SQLite sales database using MCP + LangChain-style orchestration."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# MCP Server (singleton, shared across requests)
# ---------------------------------------------------------------------------
mcp = MCPServer()

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Natural language question")


class ChartData(BaseModel):
    labels: list[str]
    values: list[float]


class QueryResponse(BaseModel):
    sql: str
    results: list[dict[str, Any]]
    chart_data: ChartData


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an expert SQL assistant. Your ONLY job is to convert
a natural language question into a single, valid SQLite SELECT query using the
provided database schema. You must:

1. Return ONLY the raw SQL query — no markdown, no backticks, no explanation.
2. Use ONLY the tables and columns listed in the schema below.
3. Never use DROP, DELETE, INSERT, UPDATE, ALTER, CREATE, TRUNCATE, or any
   non-SELECT statement.
4. If the question cannot be answered from the schema (e.g. it asks about
   weather, sports scores, or concepts with no matching tables/columns), you
   must respond with exactly: ERROR: Cannot answer this question from the database schema.
5. Always alias aggregate columns for readability (e.g. COUNT(*) AS total).
6. For revenue calculations, use: SUM(o.amount) or SUM(oi.quantity * p.price)
   depending on which tables are relevant.
7. Limit open-ended queries to 100 rows unless a specific limit is requested.
8. NEVER include aggregate functions or their aliases (like SUM, COUNT, revenue, total_spend) in the GROUP BY clause. Only group by the non-aggregated dimension columns.
"""

_FEW_SHOT_EXAMPLES = """
Examples of correct question → SQL mappings:

Q: How many customers are there?
A: SELECT COUNT(*) AS total FROM customers;

Q: Top 3 customers by order count
A: SELECT c.name, COUNT(o.id) AS order_count
   FROM customers c
   JOIN orders o ON o.customer_id = c.id
   GROUP BY c.id, c.name
   ORDER BY order_count DESC
   LIMIT 3;

Q: Average order value by region
A: SELECT c.region, AVG(o.amount) AS avg_order_value
   FROM orders o
   JOIN customers c ON c.id = o.customer_id
   GROUP BY c.region
   ORDER BY avg_order_value DESC;

Q: Monthly revenue for 2024
A: SELECT strftime('%Y-%m', o.order_date) AS month, SUM(o.amount) AS revenue
   FROM orders o
   WHERE strftime('%Y', o.order_date) = '2024'
   GROUP BY month
   ORDER BY month;

Q: Products that have never been ordered
A: SELECT p.name FROM products p
   WHERE p.id NOT IN (SELECT DISTINCT product_id FROM order_items);

Q: Total spend by customer segment
A: SELECT c.segment, SUM(o.amount) AS total_spend
   FROM orders o
   JOIN customers c ON c.id = o.customer_id
   GROUP BY c.segment
   ORDER BY total_spend DESC;

Q: What is the total revenue from the 'Technology' category?
A: SELECT SUM(o.amount) AS total_revenue
   FROM orders o
   JOIN order_items oi ON oi.order_id = o.id
   JOIN products p ON p.id = oi.product_id
   WHERE p.category = 'Technology';
"""


def _build_user_prompt(question: str, schema_context: str) -> str:
    return (
        f"Database Schema:\n{schema_context}\n\n"
        f"{_FEW_SHOT_EXAMPLES}\n"
        f"Now answer this question with a single SQL SELECT query:\n"
        f"Q: {question}\nA:"
    )


def _extract_sql(raw: str) -> str:
    """
    Strips markdown fences and extracts the SQL from the LLM response.
    Also detects the special ERROR: prefix returned when the question is
    out-of-scope.
    """
    raw = raw.strip()

    # Detect explicit refusal from the model
    if raw.upper().startswith("ERROR:"):
        raise ValueError(raw)

    # Strip ```sql ... ``` or ``` ... ``` fences
    fenced = re.search(r"```(?:sql)?\s*([\s\S]+?)```", raw, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    # Strip any leading "A:" that the model may include
    raw = re.sub(r"^A:\s*", "", raw, flags=re.IGNORECASE)
    return raw.strip()


# ------------------------------------------------------------------
# Claude (Anthropic) backend
# ------------------------------------------------------------------

def _llm_claude(question: str, schema_context: str) -> str:
    """Call the Anthropic Claude API and return the raw LLM text."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY is not set.")

    client = anthropic.Anthropic(api_key=api_key)
    user_prompt = _build_user_prompt(question, schema_context)

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return message.content[0].text


# ------------------------------------------------------------------
# Ollama (local) backend
# ------------------------------------------------------------------

def _llm_ollama(question: str, schema_context: str) -> str:
    """Call a local Ollama instance and return the raw LLM text."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3")
    user_prompt = _build_user_prompt(question, schema_context)
    full_prompt = f"{_SYSTEM_PROMPT}\n\n{user_prompt}"

    response = httpx.post(
        f"{base_url}/api/generate",
        json={"model": model, "prompt": full_prompt, "stream": False},
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("response", "")


# ------------------------------------------------------------------
# LLM router — tries Claude first, falls back to Ollama
# ------------------------------------------------------------------

def _generate_sql(question: str, schema_context: str) -> str:
    """
    Routes to Claude if ANTHROPIC_API_KEY is present, otherwise Ollama.
    Returns a validated, extracted SQL string.
    Raises ValueError for out-of-scope questions, RuntimeError for LLM errors.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    try:
        if api_key:
            logger.info("Using Claude LLM backend.")
            raw = _llm_claude(question, schema_context)
        else:
            logger.info("ANTHROPIC_API_KEY not set — falling back to Ollama.")
            raw = _llm_ollama(question, schema_context)
    except (anthropic.APIError, httpx.HTTPError, EnvironmentError) as exc:
        logger.error("LLM backend error: %s", exc)
        raise RuntimeError(f"LLM backend failed: {exc}") from exc

    logger.debug("Raw LLM response: %s", raw[:300])
    sql = _extract_sql(raw)
    logger.info("Extracted SQL: %s", sql[:200])
    return sql


# ---------------------------------------------------------------------------
# Chart data builder
# ---------------------------------------------------------------------------

def _build_chart_data(results: list[dict[str, Any]]) -> ChartData:
    """
    Converts query results into a simplified chart-friendly format.

    Strategy
    --------
    - If results have exactly 2 columns [label_col, value_col], use them.
    - Otherwise use the first column as labels and the first numeric column
      as values.
    - Non-numeric values are replaced with 0.0.
    """
    if not results:
        return ChartData(labels=[], values=[])

    keys = list(results[0].keys())

    if len(keys) == 1:
        # e.g. SELECT COUNT(*) AS total — single value
        col = keys[0]
        labels = [col]
        values = [_to_float(results[0][col])]
        return ChartData(labels=labels, values=values)

    # Find label col (first col) and value col (first numeric col after that)
    label_col = keys[0]
    value_col: str | None = None
    for k in keys[1:]:
        sample = results[0][k]
        if isinstance(sample, (int, float)) or _is_numeric_str(sample):
            value_col = k
            break

    if value_col is None:
        # No numeric column found — return labels only, values = 0
        value_col = keys[1] if len(keys) > 1 else keys[0]

    labels = [str(row.get(label_col, "")) for row in results]
    values = [_to_float(row.get(value_col, 0)) for row in results]
    return ChartData(labels=labels, values=values)


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _is_numeric_str(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        float(value)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "message": "AI Sales Query Agent is running."}


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["agent"],
    summary="Translate a natural language question into SQL and return results.",
)
async def query(request: QueryRequest):
    """
    Accepts a natural language **question**, generates a SQL query via an LLM,
    executes it against the SQLite sales database via the MCP server, and
    returns structured results.

    **Request body**
    ```json
    {"question": "Top 3 customers by order count"}
    ```

    **Success response (200)**
    ```json
    {
      "sql": "SELECT ...",
      "results": [...],
      "chart_data": {"labels": [...], "values": [...]}
    }
    ```

    **Error responses**
    - 400 Bad Request — question out-of-scope or SQL security violation.
    - 500 Internal Server Error — LLM or DB execution failure.
    """
    question = request.question.strip()
    logger.info("Received question: %s", question)

    # Step 1 — Gather schema context via MCP
    try:
        schema_context = mcp.get_full_schema_context()
    except Exception as exc:
        logger.error("Failed to fetch schema context: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve database schema: {exc}",
        )

    # Step 2 — Generate SQL via LLM
    try:
        sql = _generate_sql(question, schema_context)
    except ValueError as exc:
        # Model explicitly flagged the question as out-of-scope
        logger.warning("Out-of-scope question: %s | reason: %s", question, exc)
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )
    except RuntimeError as exc:
        logger.error("SQL generation runtime error: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"LLM failed to generate SQL: {exc}",
        )

    # Step 3 — Execute via MCP (read-only, injection-safe)
    try:
        results = mcp.execute_query(sql)
    except MCPSecurityError as exc:
        logger.error("Security violation in generated SQL: %s", exc)
        raise HTTPException(
            status_code=400,
            detail=f"Security violation: {exc}",
        )
    except ValueError as exc:
        logger.error("Invalid query: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        logger.error("Query execution failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Database query failed: {exc}",
        )

    # Step 4 — Build chart data
    chart_data = _build_chart_data(results)

    logger.info(
        "Query succeeded — %d rows returned for: %s", len(results), question
    )

    return QueryResponse(sql=sql, results=results, chart_data=chart_data)


# ---------------------------------------------------------------------------
# Health / readiness (used by Docker healthcheck → curl /docs)
# ---------------------------------------------------------------------------
# FastAPI auto-generates /docs via Swagger UI — no extra code needed.

# ---------------------------------------------------------------------------
# Entry point (for local dev without Docker)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )