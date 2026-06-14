"""Command line entry point for the current multi-agent workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from graph_data_analysis.graph.workflow import DataAnalysisWorkflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the data analysis workflow.")
    parser.add_argument("dataset_path", help="Path to a CSV or Excel dataset.")
    parser.add_argument("--question", required=True, help="User analysis question.")
    parser.add_argument("--sheet-name", default=None, help="Excel sheet name. Ignored for CSV.")
    parser.add_argument("--output", default=None, help="Optional path to write JSON output.")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation level.")
    parser.add_argument("--env-file", default=".env", help="Path to the LLM .env file.")
    parser.add_argument(
        "--use-llm-role-hints",
        action="store_true",
        help="Use LLM hints for ambiguous column role inference.",
    )
    parser.add_argument(
        "--use-llm-planner",
        action="store_true",
        help="Use the shared LLM for intent selection and plan drafting.",
    )
    parser.add_argument(
        "--use-llm-report",
        action="store_true",
        help="Use the shared LLM for report drafting.",
    )
    parser.add_argument(
        "--use-llm-failure-diagnosis",
        action="store_true",
        help="Use the shared LLM to diagnose failed execution before replanning.",
    )
    parser.add_argument(
        "--use-llm-all",
        action="store_true",
        help="Enable all LLM-backed workflow stages.",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Run without the top-level LangGraph wrapper.",
    )
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    use_role_hints = args.use_llm_all or args.use_llm_role_hints
    use_planner = args.use_llm_all or args.use_llm_planner
    use_failure_diagnosis = args.use_llm_all or args.use_llm_failure_diagnosis
    use_report = args.use_llm_all or args.use_llm_report
    workflow = (
        DataAnalysisWorkflow.from_env(
            env_file=args.env_file,
            enable_role_hints=use_role_hints,
            enable_planner=use_planner,
            enable_failure_diagnosis=use_failure_diagnosis,
            enable_report=use_report,
            prefer_langgraph=not args.sequential,
        )
        if use_role_hints or use_planner or use_failure_diagnosis or use_report
        else DataAnalysisWorkflow(prefer_langgraph=not args.sequential)
    )
    result = workflow.run(
        dataset_path=args.dataset_path,
        user_question=args.question,
        sheet_name=args.sheet_name,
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
