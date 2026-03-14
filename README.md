# AI Sales Query Agent

A secure, containerized AI agent built with FastAPI that translates natural language questions into SQL queries against a SQLite database. 

This project implements the Model Context Protocol (MCP) to ensure the AI model never has direct access to database credentials or destructive execution capabilities, maintaining a strict read-only security boundary.

## 🏗️ Architecture Explanation

The application bridges the gap between Large Language Models (LLMs) and structured data using a secure orchestration pattern:

1. **FastAPI Agent (`main.py`):** Acts as the orchestrator. It receives natural language questions and routes them to an LLM (Claude via Anthropic API, or a local Ollama fallback).
2. **Model Context Protocol Server (`mcp_server.py`):** Acts as the secure gatekeeper for the database. It exposes three strict tools to the agent:
   - `list_tables()`: Retrieves available tables.
   - `describe_schema()`: Retrieves column names and types.
   - `execute_query()`: Executes the LLM-generated SQL, strictly enforcing read-only `SELECT` statements and parameterized execution to prevent SQL injection.
3. **Containerization:** The entire service, including dependencies and the SQLite database volume, is containerized using Docker for reproducible deployment.

## 🚀 Setup Instructions

### Prerequisites
- Docker and Docker Compose installed.
- (Optional) An Anthropic API key. If not provided, the system falls back to a local Ollama instance.

### 1. Environment Configuration
Copy the provided environment template:
```bash
cp .env.example .env
Open .env and add your ANTHROPIC_API_KEY if you are using Claude. Otherwise, leave it blank to use the local Ollama fallback.

2. Database Setup

Ensure the provided sales.db file is placed inside the ./data/ directory. The Docker container will mount this directory automatically.

3. Build and Run

Start the application using Docker Compose:

Bash
docker-compose up --build -d
The API will be accessible at http://localhost:8000.

💻 Usage
The application exposes a single endpoint for interaction.

Endpoint: POST /query

Request Body:

JSON
{
  "question": "What is the total revenue from the 'Technology' category?"
}
Response Structure (200 OK):
Returns the generated SQL, the data rows, and an automatically formatted chart data structure.

JSON
{
  "sql": "SELECT SUM(o.amount)...",
  "results": [{"total_revenue": 12500.50}],
  "chart_data": {
    "labels": ["total_revenue"],
    "values": [12500.50]
  }
}
🧪 Testing and Evaluation
Unit & Integration Tests
Run the comprehensive Pytest suite inside the running container:

Bash
docker-compose exec api pytest -v
End-to-End Evaluation
Run the provided shell script to verify the core requirements against the live API:

Bash
./evaluator.sh

### The Final Step: Git Submission
The instructions state your final submission must be a "Git repository containing all your source code and required configuration files".

Run these final commands in your terminal to package it all up into a Git repository:

```bash
# Initialize the repository
git init

# Add all your files
git add .

# Commit your absolute masterpiece
git commit -m "Initial commit: Complete AI Sales Query Agent with MCP and Docker"