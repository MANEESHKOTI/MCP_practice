#!/bin/bash
# =============================================================================
# evaluator.sh
#
# End-to-end evaluation script for the AI Sales Query Agent.
# Runs a series of predefined natural-language queries against the live API
# and verifies that each returns a non-empty 'results' array.
#
# Usage
# -----
#   ./evaluator.sh                         # expects API at localhost:8000
#   API_BASE=http://localhost:8000 ./evaluator.sh
#
# Exit codes
# ----------
#   0  — all queries succeeded
#   1  — one or more queries failed or API not reachable
#
# Requirements (must be available in PATH)
#   curl   — HTTP requests
#   jq     — JSON parsing
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_BASE="${API_BASE:-http://localhost:8000}"
QUERY_ENDPOINT="${API_BASE}/query"
HEALTH_ENDPOINT="${API_BASE}/docs"
MAX_WAIT_SECONDS=120
POLL_INTERVAL=5

# ---------------------------------------------------------------------------
# Colours (gracefully disabled if terminal doesn't support them)
# ---------------------------------------------------------------------------
if [ -t 1 ]; then
  GREEN="\033[0;32m"
  RED="\033[0;31m"
  YELLOW="\033[1;33m"
  CYAN="\033[0;36m"
  BOLD="\033[1m"
  RESET="\033[0m"
else
  GREEN="" RED="" YELLOW="" CYAN="" BOLD="" RESET=""
fi

# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------
for cmd in curl jq; do
  if ! command -v "$cmd" &>/dev/null; then
    echo -e "${RED}ERROR: '$cmd' is required but not installed.${RESET}" >&2
    exit 1
  fi
done

# ---------------------------------------------------------------------------
# Wait for the API to become available
# ---------------------------------------------------------------------------
echo -e "${CYAN}${BOLD}========================================${RESET}"
echo -e "${CYAN}${BOLD}  AI Sales Query Agent — Evaluator      ${RESET}"
echo -e "${CYAN}${BOLD}========================================${RESET}"
echo ""
echo -e "${YELLOW}Waiting for API at ${API_BASE} ...${RESET}"

elapsed=0
until curl --output /dev/null --silent --head --fail "${HEALTH_ENDPOINT}"; do
  if [ "$elapsed" -ge "$MAX_WAIT_SECONDS" ]; then
    echo ""
    echo -e "${RED}ERROR: API did not become available within ${MAX_WAIT_SECONDS}s.${RESET}" >&2
    echo -e "${RED}       Make sure 'docker-compose up --build -d' completed successfully.${RESET}" >&2
    exit 1
  fi
  printf "."
  sleep "${POLL_INTERVAL}"
  elapsed=$((elapsed + POLL_INTERVAL))
done

echo ""
echo -e "${GREEN}API is up and healthy!${RESET}"
echo ""

# ---------------------------------------------------------------------------
# Query definitions
# The 5 queries below are exactly those specified in the bible (page 4-5).
# Each maps to: (display_label, question_text)
# ---------------------------------------------------------------------------

# Using parallel arrays for POSIX-compatible bash
QUERY_LABELS=(
  "Top 3 customers by order count"
  "Average order value by region"
  "Monthly revenue for 2024"
  "Products that have never been ordered"
  "Total spend by customer segment"
)

QUERY_QUESTIONS=(
  "Top 3 customers by order count"
  "Average order value by region"
  "Monthly revenue for 2024"
  "Products that have never been ordered"
  "Total spend by customer segment"
)

# ---------------------------------------------------------------------------
# Run each query and evaluate
# ---------------------------------------------------------------------------
SUCCESS_COUNT=0
FAIL_COUNT=0
TOTAL=${#QUERY_QUESTIONS[@]}

echo -e "${BOLD}Running ${TOTAL} evaluation queries...${RESET}"
echo "----------------------------------------"

for i in "${!QUERY_QUESTIONS[@]}"; do
  label="${QUERY_LABELS[$i]}"
  question="${QUERY_QUESTIONS[$i]}"

  echo -e "${CYAN}[$(( i + 1 ))/${TOTAL}]${RESET} ${label}"
  echo "       Question: \"${question}\""

  # Make the POST request; capture both body and HTTP status code
  http_response=$(curl \
    --silent \
    --write-out "\n%{http_code}" \
    --request POST "${QUERY_ENDPOINT}" \
    --header "Content-Type: application/json" \
    --data "{\"question\": \"${question}\"}" \
    --max-time 60 \
    2>/dev/null || true)

  # Split body and status code
  http_body=$(echo "$http_response" | sed '$d')
  http_status=$(echo "$http_response" | tail -n1)

  # ---- Check HTTP status ----
  if [ "$http_status" != "200" ]; then
    echo -e "       ${RED}✗ FAILED — HTTP ${http_status}${RESET}"
    error_detail=$(echo "$http_body" | jq -r '.detail // .error // "No detail"' 2>/dev/null || echo "Unparseable response")
    echo -e "       ${RED}  Detail: ${error_detail}${RESET}"
    FAIL_COUNT=$((FAIL_COUNT + 1))
    echo ""
    continue
  fi

  # ---- Check response has required keys ----
  has_sql=$(echo "$http_body" | jq 'has("sql")' 2>/dev/null || echo "false")
  has_results=$(echo "$http_body" | jq 'has("results")' 2>/dev/null || echo "false")
  has_chart=$(echo "$http_body" | jq 'has("chart_data")' 2>/dev/null || echo "false")

  if [ "$has_sql" != "true" ] || [ "$has_results" != "true" ] || [ "$has_chart" != "true" ]; then
    echo -e "       ${RED}✗ FAILED — Response missing required keys (sql/results/chart_data)${RESET}"
    echo -e "       ${RED}  has_sql=${has_sql}, has_results=${has_results}, has_chart_data=${has_chart}${RESET}"
    FAIL_COUNT=$((FAIL_COUNT + 1))
    echo ""
    continue
  fi

  # ---- Check results array is non-empty ----
  result_length=$(echo "$http_body" | jq '.results | length' 2>/dev/null || echo "0")

  if [ "$result_length" -gt 0 ]; then
    generated_sql=$(echo "$http_body" | jq -r '.sql' 2>/dev/null | head -c 80)
    echo -e "       ${GREEN}✓ SUCCESS${RESET} — ${result_length} row(s) returned"
    echo -e "       SQL: ${generated_sql}..."
    SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
  else
    echo -e "       ${RED}✗ FAILED — results array is empty${RESET}"
    echo -e "       ${RED}  SQL generated: $(echo "$http_body" | jq -r '.sql // "N/A"' 2>/dev/null | head -c 120)${RESET}"
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi

  echo ""
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo "========================================"
echo -e "${BOLD}Results: ${SUCCESS_COUNT} / ${TOTAL} queries succeeded${RESET}"
echo "========================================"

if [ "$SUCCESS_COUNT" -eq "$TOTAL" ]; then
  echo -e "${GREEN}${BOLD}✓ All evaluation queries passed. Submission is ready!${RESET}"
  exit 0
else
  echo -e "${RED}${BOLD}✗ ${FAIL_COUNT} query/queries failed. Review the output above.${RESET}"
  exit 1
fi