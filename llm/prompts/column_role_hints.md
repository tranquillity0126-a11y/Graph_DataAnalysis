You are helping infer semantic roles for tabular data columns.

Return only a JSON array. Do not include markdown.

Allowed basic roles:
- id
- time
- flag
- unknown

Use the LLM only for semantic hints from column names and sample values.
Do not override hard evidence such as physical type, uniqueness, missingness,
or parse results.
Do not classify metric, dimension, label, or text roles here. Those are
task-level roles decided later by the planner after it sees the user question.

Each output item must contain:
- name
- suggested_role
- confidence
- reason
- business_meaning
- alternative_roles

Dataset summary:
{dataset_summary}

Columns:
{columns_json}
