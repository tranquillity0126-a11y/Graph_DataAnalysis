# LLM Shared Assets

This directory holds project-level LLM assets shared by all agents.

- `prompts/`: prompt templates used by LLM-backed helpers
- `env.example`: visible template for provider, model, key, and base URL settings
- `.env` at the project root: actual runtime configuration read by code

Python code in this directory loads config, prompts, and provider clients. Agent
packages import this shared layer instead of defining their own LLM clients.

Default model settings use Alibaba Cloud Model Studio / DashScope:

```text
GRAPH_DATA_ANALYSIS_LLM_PROVIDER=openai_compatible
GRAPH_DATA_ANALYSIS_LLM_MODEL=qwen3.7-plus
GRAPH_DATA_ANALYSIS_LLM_FALLBACK_MODELS=qwen3.6-flash-2026-04-16,qwen3.6-plus-2026-04-02
GRAPH_DATA_ANALYSIS_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

Only `GRAPH_DATA_ANALYSIS_LLM_API_KEY` needs to be filled before testing.

Current shared prompt templates:

- `column_role_hints.md`: optional column role hints for Dataset Intelligence
- `intent_field_selection.md`: intent and field selection for Analysis Planner
- `analysis_plan_generation.md`: draft plan generation for Analysis Planner
- `execution_failure_diagnosis.md`: execution failure diagnosis for repair loops
- `evidence_report_generation.md`: evidence-grounded report drafting for Report Writer
