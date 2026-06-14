"""Command line entry points for local development."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from graph_data_analysis.dataset_intelligence import DatasetIntelligenceAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Dataset Intelligence on a CSV or Excel file.")
    parser.add_argument("dataset_path", help="Path to a CSV or Excel dataset.")
    parser.add_argument("--sheet-name", default=None, help="Excel sheet name. Ignored for CSV.")
    parser.add_argument("--question", default=None, help="Optional user analysis question.")
    parser.add_argument("--output", default=None, help="Optional path to write JSON output.")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation level.")
    parser.add_argument(
        "--use-llm-role-hints",
        action="store_true",
        help="Use .env LLM settings to assist low-confidence column role inference.",
    )
    parser.add_argument("--env-file", default=".env", help="Path to the LLM .env file.")
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    agent = (
        DatasetIntelligenceAgent.from_env(env_file=args.env_file)
        if args.use_llm_role_hints
        else DatasetIntelligenceAgent()
    )
    result = agent.run(
        args.dataset_path,
        sheet_name=args.sheet_name,
        user_question=args.question,
    )
    json_output = result.model_dump_json(indent=args.indent)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json_output, encoding="utf-8")
    else:
        print(json_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
