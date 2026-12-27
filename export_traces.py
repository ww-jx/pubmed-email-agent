"""export recent llm traces from langsmith to local json file

    python export_traces.py

output holds full prompts and replies, which can include user data, so do not commit it
"""

import os
import json
from dotenv import load_dotenv
from langsmith import Client

# load langsmith api key and project name from .env
load_dotenv()


def export_llm_traces_to_file(project_name: str, output_file: str = "llm_traces.json"):
    client = Client()

    print(f"Fetching runs for project: {project_name}...")

    # filter by llm run type to exclude graph nodes, so only openrouter calls are exported
    runs = client.list_runs(project_name=project_name, run_type="llm", limit=8)

    export_data = []

    for run in runs:
        run_data = {
            "run_id": str(run.id),
            "name": run.name,
            "start_time": run.start_time.isoformat() if run.start_time else None,
            "status": run.status,
            # raw chat messages sent to openrouter
            "inputs": run.inputs,
            # raw response from openrouter
            "outputs": run.outputs,
            # token usage
            "total_tokens": run.total_tokens,
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            # model name recorded by langsmith
            "model": run.extra.get("metadata", {}).get("ls_model_name", "unknown")
            if run.extra
            else "unknown",
            "error": run.error,
        }
        export_data.append(run_data)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    print(f"Successfully exported {len(export_data)} LLM traces to {output_file}")


if __name__ == "__main__":
    PROJECT_NAME = os.getenv("LANGSMITH_PROJECT", "pubmed-email-agent-evals")
    export_llm_traces_to_file(PROJECT_NAME)
