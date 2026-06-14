# Graph Data Analysis

LangGraph-based multi-agent data analysis project built around field-material
profiling, LLM planning, rule validation, pandas tool execution, failure repair,
and simple Chinese reporting.

The current workflow has four core agents:

```text
dataset_intelligence
  -> analysis_planner
  -> analysis_executor
      -> failed once: analysis_planner
  -> report_writer
  -> finalize
```

By default, the workflow is deterministic and does not read `.env` or call an
LLM. LLM-backed stages are enabled only through explicit flags or injected
providers. The Streamlit demo enables planner/failure/report LLM usage by default,
because it is intended for interactive testing rather than deterministic CI.

## Quick Start

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -e ".[dev]"
```

For LLM-backed features, copy `.env.example` to `.env` and fill in your own
`GRAPH_DATA_ANALYSIS_LLM_API_KEY`. Do not commit `.env`.

```bash
copy .env.example .env
```

Run tests:

```bash
pytest -q
```

## Agent 1: Dataset Intelligence

Turns a CSV or Excel file into field materials for later planning.

```text
File Loader
  -> Data Profiler
  -> Basic Role Inference
  -> Capability Builder
  -> Context & Evidence Pack Builder
```

Outputs include `dataset_ref`, column profiles, quality findings, basic roles
(`id`, `time`, `flag`, `unknown`), broad capability matrix, compact LLM context,
and initial evidence. It does not decide task-level roles such as metric,
dimension, label, or filter; the planner decides those after reading the user
question.

## Agent 2: Analysis Planner

Turns a user question and `DatasetIntelligenceOutput` into a validated
`AnalysisPlan`.

```text
select_intent
  -> generate_plan
  -> validate_plan
      -> invalid and attempts remain: generate_plan
      -> invalid after retries: fallback_plan
      -> valid: package_plan
```

The planner can use deterministic providers or LLM-backed providers. The plan
validator checks field existence, capability constraints, excluded fields, and
operation-specific requirements. Validation issues include repair suggestions,
which are passed back to the LLM when a plan needs to be regenerated.

The LLM planner is tool-aware. It sees a shared tool registry and is expected to
produce steps such as `correlation_analysis`, `topn_bar_chart`, `line_chart`,
`histogram_chart`, `filter_records`, `aggregation_table`, `group_compare`,
`ranking`, or `distribution_summary`.

## Agent 3: Analysis Executor

Executes a validated `AnalysisPlan` with deterministic pandas operations and
writes calculation results into the evidence ledger.

```text
prepare_execution
  -> execute_next_step
  -> validate_step_result
      -> valid: write_step_evidence
      -> invalid: record_failed_step
  -> has_more_steps?
      -> yes: execute_next_step
      -> no: finalize_execution
```

Supported operations include quality checks, descriptive statistics,
correlation, group comparison, time series, ranking, filtering, aggregation,
distribution, chart data, and outlier sensitivity. Tool functions live under
`src/graph_data_analysis/tools/`, and the executor dispatches deterministically
by `tool_name`.

If execution fails, the executor attaches an `ExecutionFailureReport`. The
workflow can send that diagnosis back to the planner for one repair attempt:

```text
plan -> validate -> execute -> failure diagnosis -> planner repair -> validate -> execute
```

## Agent 4: Report Writer

Turns execution results and evidence into a simple Chinese report. Findings are
derived from evidence first; key claims should cite existing evidence.

```text
derive_findings
  -> draft_report
  -> validate_report
      -> invalid and attempts remain: draft_report
      -> valid or max attempts reached: package_report
```

The default report provider is deterministic. The LLM-backed provider produces
short Chinese title, summary, findings, and next steps from a deterministic
baseline, then the merged report passes light claim validation.

## Shared LLM Layer

Project-level LLM assets live in `llm/` at the repository root:

- `llm/config.py`: reads provider settings from `.env`
- `llm/openai_compatible.py`: OpenAI-compatible chat client
- `llm/prompts/`: prompt templates shared by agents
- `llm/env.example`: visible config template

Default `.env.example` settings target Alibaba Cloud Model Studio / DashScope
OpenAI-compatible mode with `qwen3.7-plus`, plus fallback models
`qwen3.6-flash-2026-04-16` and `qwen3.6-plus-2026-04-02`. Fill only
`GRAPH_DATA_ANALYSIS_LLM_API_KEY` before testing LLM-backed stages.

## Run Dataset Intelligence Only

```bash
python -m graph_data_analysis.cli test_data/anime_10yr_test_dataset.csv \
  --question "Analyze the relationship between rating and views" \
  --output outputs/anime_dataset_intelligence.json
```

## Run Full Workflow Without LLM

```bash
python -m graph_data_analysis.workflow_cli test_data/anime_10yr_test_dataset.csv \
  --question "Analyze the relationship between rating and views" \
  --output outputs/workflow_output.json \
  --sequential
```

Expected final status:

```text
reported
```

## Run Streamlit Demo

```bash
streamlit run frontend/streamlit_app.py
```

The demo lets you upload a CSV or Excel file, enter a question, view the
four-agent process, inspect chart output, and read the evidence-backed report.
Planner, failure diagnosis, and report LLM switches are enabled by default in
the sidebar, and can be turned off for deterministic fallback testing.

## Optional LLM Switches

The workflow CLI supports explicit LLM stage switches:

- `--use-llm-role-hints`
- `--use-llm-planner`
- `--use-llm-failure-diagnosis`
- `--use-llm-report`
- `--use-llm-all`

Example:

```bash
python -m graph_data_analysis.workflow_cli test_data/anime_10yr_test_dataset.csv \
  --question "Analyze the relationship between rating and views" \
  --output outputs/workflow_output_llm.json \
  --use-llm-planner \
  --use-llm-report
```

## Main Output

`DataAnalysisWorkflowOutput` contains:

- `status`
- `dataset_intelligence`
- `planner_output`
- `executor_output`
- `report_output`
- `evidence_ledger`
- `errors`
- `warnings`
