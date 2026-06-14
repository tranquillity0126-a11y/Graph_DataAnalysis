"""Streamlit UI for the graph data analysis workflow."""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys
import tempfile

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
DEFAULT_DATASET = PROJECT_ROOT / "test_data" / "anime_10yr_test_dataset.csv"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graph_data_analysis.graph.workflow import DataAnalysisWorkflow  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="多智能体数据分析", layout="wide")
    inject_style()

    st.title("多智能体数据分析")
    st.caption("上传 CSV / Excel，输入问题，系统会理解表格、生成计划、执行计算并输出中文报告。")

    with st.sidebar:
        st.subheader("运行设置")
        use_llm_planner = st.checkbox("使用 LLM 理解问题和生成计划", value=True)
        use_llm_failure_diagnosis = st.checkbox("使用 LLM 诊断执行失败", value=True)
        use_llm_report = st.checkbox("使用 LLM 写报告", value=True)
        use_llm_role_hints = st.checkbox("第一智能体启用 LLM 基础字段提示", value=False)
        st.caption("计算仍由 pandas 工具执行；LLM 负责理解、规划和表达。")

    uploaded_file = st.file_uploader("上传数据文件", type=["csv", "xlsx", "xls"])
    question = st.text_area(
        "分析问题",
        value="评分和播放量有没有关系？",
        height=90,
        placeholder="例如：播放量排名前10的柱状图；各个动漫随着年份的播放量折线图",
    )

    dataset_path = DEFAULT_DATASET
    source_name = DEFAULT_DATASET.name
    if uploaded_file is None:
        st.info(f"未上传文件时使用内置示例：{DEFAULT_DATASET.name}")
        show_preview(DEFAULT_DATASET)
    else:
        source_name = uploaded_file.name
        show_preview(uploaded_file)

    if not st.button("开始分析", type="primary", use_container_width=True):
        return
    if not question.strip():
        st.error("请先输入分析问题。")
        return

    with tempfile.TemporaryDirectory() as temp_dir:
        if uploaded_file is not None:
            dataset_path = Path(temp_dir) / Path(uploaded_file.name).name
            dataset_path.write_bytes(uploaded_file.getvalue())

        with st.status("正在运行多智能体流程", expanded=True) as status:
            st.write("1. 第一智能体：读取表格，生成字段画像、质量信息、基础角色和能力矩阵。")
            st.write("2. 第二智能体：结合问题和字段上下文，用 LLM 生成工具化分析计划。")
            st.write("3. 第三智能体：执行 pandas 工具，生成结构化结果和证据。")
            st.write("4. 第四智能体：基于证据生成中文报告。")
            try:
                workflow = build_workflow(
                    use_llm_role_hints=use_llm_role_hints,
                    use_llm_planner=use_llm_planner,
                    use_llm_failure_diagnosis=use_llm_failure_diagnosis,
                    use_llm_report=use_llm_report,
                )
                output = workflow.run(
                    dataset_path=str(dataset_path),
                    user_question=question.strip(),
                )
            except Exception as exc:  # pragma: no cover - UI boundary
                status.update(label="运行失败", state="error", expanded=True)
                st.exception(exc)
                return
            status.update(label="运行完成", state="complete", expanded=False)

    payload = output.model_dump(mode="json")
    render_runtime_messages(payload)
    render_process(payload)

    chart_tab, report_tab, process_tab, json_tab = st.tabs(["图表", "报告", "过程细节", "原始 JSON"])
    with chart_tab:
        render_charts(payload)
    with report_tab:
        render_report(payload, source_name=source_name)
    with process_tab:
        render_dataset_details(payload)
        render_plan_details(payload)
        render_execution_details(payload)
    with json_tab:
        st.json(payload)


def show_preview(source) -> None:
    try:
        if hasattr(source, "name") and str(source.name).lower().endswith((".xlsx", ".xls")):
            preview = pd.read_excel(source, nrows=5)
        elif isinstance(source, Path) and source.suffix.lower() in {".xlsx", ".xls"}:
            preview = pd.read_excel(source, nrows=5)
        else:
            preview = pd.read_csv(source, nrows=5)
        if hasattr(source, "seek"):
            source.seek(0)
    except Exception as exc:  # pragma: no cover - UI boundary
        st.warning(f"预览失败，但仍可尝试运行：{exc}")
        return
    st.dataframe(preview, use_container_width=True, hide_index=True)


def build_workflow(
    *,
    use_llm_role_hints: bool,
    use_llm_planner: bool,
    use_llm_failure_diagnosis: bool,
    use_llm_report: bool,
) -> DataAnalysisWorkflow:
    if not any([use_llm_role_hints, use_llm_planner, use_llm_failure_diagnosis, use_llm_report]):
        return DataAnalysisWorkflow(prefer_langgraph=True)
    try:
        return DataAnalysisWorkflow.from_env(
            enable_role_hints=use_llm_role_hints,
            enable_planner=use_llm_planner,
            enable_failure_diagnosis=use_llm_failure_diagnosis,
            enable_report=use_llm_report,
            prefer_langgraph=True,
        )
    except Exception as exc:
        st.warning(f"LLM 初始化失败，本次使用规则兜底：{type(exc).__name__}: {exc}")
        return DataAnalysisWorkflow(prefer_langgraph=True)


def render_process(payload: dict) -> None:
    dataset = payload.get("dataset_intelligence") or {}
    profile = dataset.get("dataset_profile") or {}
    planner = payload.get("planner_output") or {}
    plan = planner.get("plan") or {}
    executor = payload.get("executor_output") or {}
    report_output = payload.get("report_output") or {}
    report = report_output.get("report") or {}
    evidence = payload.get("evidence_ledger") or []

    cards = [
        ("理解表格", f"{profile.get('row_count', 0)} 行，{profile.get('column_count', 0)} 列"),
        ("生成计划", f"{plan.get('analysis_type', '-')}，{len(plan.get('steps') or [])} 个步骤"),
        ("执行计算", f"{executor.get('status', '-')}，{len(executor.get('step_results') or [])} 个结果"),
        ("报告生成", f"{report_output.get('status', '-')}，{len(report.get('key_findings') or [])} 条结论，{len(evidence)} 条证据"),
    ]

    st.subheader("运行过程")
    columns = st.columns(4)
    for column, (title, text) in zip(columns, cards, strict=True):
        with column:
            st.markdown(
                f"""
                <div class="process-card">
                  <div class="process-title">{escape(title)}</div>
                  <div class="process-text">{escape(text)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_runtime_messages(payload: dict) -> None:
    warnings = collect_nested_messages(payload, "warnings")
    errors = collect_nested_messages(payload, "errors")
    if warnings:
        st.warning("\n".join(warnings))
    if errors:
        st.error("\n".join(errors))


def render_dataset_details(payload: dict) -> None:
    dataset = payload.get("dataset_intelligence") or {}
    profile = dataset.get("dataset_profile") or {}
    context = dataset.get("column_context") or []
    st.subheader("第一智能体：表格理解")
    if profile:
        st.write(
            f"数据集共 **{profile.get('row_count', 0)} 行**、**{profile.get('column_count', 0)} 列**，"
            f"重复行比例 **{profile.get('duplicate_rate', 0):.1%}**。"
        )
    if context:
        rows = []
        for item in context[:20]:
            rows.append(
                {
                    "字段": item.get("name"),
                    "原始列名": item.get("original_name"),
                    "物理类型": item.get("physical_type"),
                    "基础角色": item.get("basic_role"),
                    "缺失率": item.get("missing_rate"),
                    "唯一值数": item.get("unique_count"),
                    "能力": ", ".join(item.get("capability_flags") or []),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_plan_details(payload: dict) -> None:
    planner = payload.get("planner_output") or {}
    intent = planner.get("intent_selection") or {}
    plan = planner.get("plan") or {}

    st.subheader("第二智能体：意图与计划")
    if intent:
        st.markdown(
            f"**意图类型**：`{intent.get('analysis_type', '-')}`  "
            f"**工具提示**：`{intent.get('operation_hint', '-')}`"
        )
        selected = {
            "主指标": _safe_join(intent.get("primary_metrics")),
            "维度": _safe_join(intent.get("dimensions")),
            "标签字段": _safe_join(intent.get("label_fields")),
            "时间字段": _safe_join(intent.get("time_fields")),
            "图表类型": intent.get("chart_type") or "-",
            "数量限制": intent.get("limit") or "-",
            "排序": intent.get("sort_order") or "-",
        }
        st.dataframe(pd.DataFrame([selected]), use_container_width=True, hide_index=True)

    step_rows = []
    for step in plan.get("steps") or []:
        step_rows.append(
            {
                "步骤": step.get("step_id"),
                "工具": step.get("tool_name"),
                "操作": step.get("operation"),
                "目的": step.get("purpose"),
                "指标": _safe_join(step.get("metric_fields")),
                "维度": _safe_join(step.get("dimension_fields")),
                "时间": _safe_join(step.get("time_fields")),
                "图表": step.get("chart_type") or "-",
                "limit": step.get("limit") or "-",
                "排序": step.get("sort_order") or "-",
            }
        )
    if step_rows:
        st.dataframe(pd.DataFrame(step_rows), use_container_width=True, hide_index=True)
    else:
        st.info("本次没有生成可执行计划。")


def render_execution_details(payload: dict) -> None:
    executor = payload.get("executor_output") or {}
    step_results = executor.get("step_results") or []
    st.subheader("第三智能体：工具执行")
    failure_report = executor.get("failure_report")
    if failure_report:
        diagnosis = failure_report.get("diagnosis") or {}
        with st.expander("执行失败诊断", expanded=True):
            st.write(f"失败类型：`{diagnosis.get('category', '-')}`")
            st.write(f"失败步骤：`{failure_report.get('failed_step_id') or '-'}`")
            st.write(f"失败工具：`{failure_report.get('failed_tool_name') or '-'}`")
            st.write(diagnosis.get("reason") or "暂无诊断原因。")
            st.info(diagnosis.get("repair_hint") or "暂无修复建议。")
    if not step_results:
        st.info("本次还没有执行结果。")
        return

    for index, step_result in enumerate(step_results, start=1):
        title = (
            f"{step_result.get('step_id', f'step_{index:03d}')} | "
            f"{step_result.get('tool_name') or step_result.get('operation', '-')} | "
            f"{step_result.get('status', '-')}"
        )
        with st.expander(title, expanded=index == len(step_results)):
            stats = pd.DataFrame(
                [
                    {
                        "总行数": step_result.get("row_count", 0),
                        "有效行数": step_result.get("valid_row_count", 0),
                        "输入字段": _safe_join(step_result.get("input_fields")),
                        "证据 ID": step_result.get("evidence_id") or "-",
                    }
                ]
            )
            st.dataframe(stats, use_container_width=True, hide_index=True)
            table = step_result_to_frame(step_result)
            if table is not None and not table.empty:
                st.dataframe(localize_result_columns(table), use_container_width=True, hide_index=True)
            else:
                st.json(step_result.get("result") or {})
            if step_result.get("warnings"):
                st.warning("\n".join(str(item) for item in step_result.get("warnings") or []))
            if step_result.get("errors"):
                st.error("\n".join(str(item) for item in step_result.get("errors") or []))


def render_report(payload: dict, *, source_name: str) -> None:
    report_output = payload.get("report_output") or {}
    report = report_output.get("report") or {}
    findings = report.get("key_findings") or []
    st.subheader("最终报告")
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-meta">数据源：{escape(source_name)} | 状态：{escape(str(payload.get("status", "-")))}</div>
          <h3>{escape(report.get("title") or "分析报告")}</h3>
          <p>{escape(report.get("executive_summary") or "暂无摘要。")}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if findings:
        st.markdown("**关键结论**")
        for finding in findings:
            evidence_ids = ", ".join(finding.get("evidence_ids") or [])
            st.markdown(
                f"""
                <div class="finding-card">
                  <div>{escape(finding.get("text") or "")}</div>
                  <small>证据：{escape(evidence_ids)}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("暂时没有生成可验证结论。")

    if report.get("markdown"):
        with st.expander("查看 Markdown 报告"):
            st.markdown(report["markdown"])


def render_charts(payload: dict) -> None:
    chart_frames = build_chart_frames(payload)
    st.subheader("图表结果")
    if not chart_frames:
        st.info("本次没有可直接绘制的图表。可以在问题中明确写“柱状图”“折线图”“前10”等。")
        return

    for title, chart_type, chart_frame in chart_frames:
        st.markdown(f"**{title}**")
        if chart_type == "bar":
            st.bar_chart(chart_frame, use_container_width=True)
        elif chart_type == "line":
            st.line_chart(chart_frame, use_container_width=True)
        elif chart_type == "histogram":
            st.bar_chart(chart_frame, use_container_width=True)
        else:
            st.dataframe(chart_frame, use_container_width=True)
        with st.expander("查看图表数据"):
            st.dataframe(chart_frame, use_container_width=True)


def build_chart_frames(payload: dict) -> list[tuple[str, str, pd.DataFrame]]:
    executor = payload.get("executor_output") or {}
    frames: list[tuple[str, str, pd.DataFrame]] = []
    for step_result in executor.get("step_results") or []:
        operation = step_result.get("operation")
        result = step_result.get("result") or {}
        if operation == "chart":
            rows = result.get("rows") or []
            bins = result.get("bins") or []
            metric = result.get("metric")
            chart_type = result.get("chart_type") or "bar"
            if chart_type == "histogram" and bins:
                frame = pd.DataFrame(bins)
                if {"left", "right", "count"}.issubset(frame.columns):
                    frame["bucket"] = frame.apply(lambda row: f"{row['left']} - {row['right']}", axis=1)
                    chart_frame = frame.set_index("bucket")[["count"]]
                    frames.append((f"{metric} 分布直方图", "histogram", chart_frame))
                continue
            if rows and metric:
                frame = pd.DataFrame(rows)
                if "label" in frame.columns:
                    frame = frame.set_index("label")
                chart_frame = frame[[metric]] if metric in frame.columns else frame
                limit = result.get("limit")
                sort_order = result.get("sort_order")
                dimension = result.get("dimension") or "选中记录"
                note = ""
                if limit and sort_order:
                    note = f" | {'前' if sort_order == 'desc' else '后'} {limit}"
                frames.append((f"{metric} 按 {dimension}{note}", chart_type, chart_frame))
            continue
        if operation != "time_series":
            continue
        metrics = result.get("metrics") or []
        if not metrics:
            continue
        metric = metrics[0]
        dimension = result.get("dimension_field")
        series = result.get("series") or []
        if dimension and series:
            rows = []
            for item in series:
                metric_value = (item.get(metric) or {}).get("mean")
                if metric_value is None:
                    continue
                rows.append(
                    {
                        "time_bucket": item.get("time_bucket"),
                        dimension: str(item.get("dimension_value")),
                        metric: metric_value,
                    }
                )
            if rows:
                frame = pd.DataFrame(rows)
                chart_frame = frame.pivot_table(
                    index="time_bucket",
                    columns=dimension,
                    values=metric,
                    aggfunc="mean",
                ).sort_index()
                frames.append((f"{metric} 按 {dimension} 随时间变化", "line", chart_frame))
            continue

        rows = []
        for item in result.get("buckets") or []:
            metric_value = (item.get(metric) or {}).get("mean")
            if metric_value is None:
                continue
            rows.append({"time_bucket": item.get("time_bucket"), metric: metric_value})
        if rows:
            frame = pd.DataFrame(rows).set_index("time_bucket").sort_index()
            frames.append((f"{metric} 随时间变化", "line", frame))
    return frames


def step_result_to_frame(step_result: dict) -> pd.DataFrame | None:
    operation = step_result.get("operation")
    result = step_result.get("result") or {}
    if operation == "chart":
        rows = result.get("rows") or []
        if not rows and result.get("bins"):
            return pd.DataFrame(result.get("bins") or [])
        return pd.DataFrame(rows) if rows else None
    if operation in {"filter", "aggregation"}:
        rows = result.get("rows") or []
        return pd.DataFrame(rows) if rows else None
    if operation == "ranking":
        rows = result.get("primary") or result.get("top") or []
        return pd.DataFrame(rows) if rows else None
    if operation == "correlation":
        rows = result.get("pairs") or []
        return pd.DataFrame(rows) if rows else None
    if operation == "group_compare":
        rows = []
        metrics = result.get("metrics") or []
        for group in result.get("groups") or []:
            row = {"group_value": group.get("group_value"), "row_count": group.get("row_count")}
            for metric in metrics:
                details = group.get(metric) or {}
                for key in ["count", "sum", "mean", "median", "minimum", "maximum"]:
                    row[f"{metric}_{key}"] = details.get(key)
            rows.append(row)
        return pd.DataFrame(rows) if rows else None
    if operation == "time_series":
        rows = []
        metrics = result.get("metrics") or []
        for item in (result.get("series") or result.get("buckets") or []):
            row = {key: value for key, value in item.items() if not isinstance(value, dict)}
            for metric in metrics:
                details = item.get(metric) or {}
                for key in ["count", "sum", "mean", "median"]:
                    row[f"{metric}_{key}"] = details.get(key)
            rows.append(row)
        return pd.DataFrame(rows) if rows else None
    if operation == "quality_check":
        rows = []
        for field, details in (result.get("fields") or {}).items():
            numeric_quality = details.get("numeric_quality") or {}
            rows.append(
                {
                    "field": field,
                    "missing_count": details.get("missing_count"),
                    "missing_rate": details.get("missing_rate"),
                    "valid_count": details.get("valid_count"),
                    "unique_count": details.get("unique_count"),
                    "minimum": numeric_quality.get("minimum"),
                    "maximum": numeric_quality.get("maximum"),
                    "mean": numeric_quality.get("mean"),
                    "outlier_rate": numeric_quality.get("outlier_rate"),
                }
            )
        return pd.DataFrame(rows) if rows else None
    if operation == "descriptive_stats":
        rows = []
        for metric, details in (result.get("metrics") or {}).items():
            row = {"field": metric, "kind": "metric"}
            row.update(details)
            rows.append(row)
        for dimension, values in (result.get("dimensions") or {}).items():
            rows.append(
                {
                    "field": dimension,
                    "kind": "dimension",
                    "top_values": "; ".join(f"{item.get('value')} ({item.get('count')})" for item in values),
                }
            )
        return pd.DataFrame(rows) if rows else None
    if operation == "distribution":
        rows = []
        for metric, details in (result.get("metrics") or {}).items():
            row = {"field": metric}
            row.update({key: value for key, value in details.items() if key != "histogram"})
            rows.append(row)
        return pd.DataFrame(rows) if rows else None
    return None


def collect_nested_messages(payload: dict, key: str) -> list[str]:
    containers = [
        payload,
        payload.get("dataset_intelligence") or {},
        payload.get("planner_output") or {},
        payload.get("executor_output") or {},
        payload.get("report_output") or {},
    ]
    messages: list[str] = []
    for container in containers:
        for item in container.get(key) or []:
            messages.append(str(item))
    return list(dict.fromkeys(messages))


def localize_result_columns(frame: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "label": "标签",
        "mean": "均值",
        "row_count": "行数",
        "group_value": "分组值",
        "time_bucket": "时间桶",
        "dimension_value": "维度值",
        "left_field": "左字段",
        "right_field": "右字段",
        "sample_count": "样本数",
        "pearson": "Pearson 相关系数",
        "spearman": "Spearman 相关系数",
        "field": "字段",
        "kind": "字段类型",
        "missing_count": "缺失数",
        "missing_rate": "缺失率",
        "valid_count": "有效数",
        "unique_count": "唯一值数",
        "minimum": "最小值",
        "maximum": "最大值",
        "count": "计数",
        "sum": "总和",
        "median": "中位数",
        "std": "标准差",
        "q1": "第一四分位",
        "q3": "第三四分位",
        "outlier_rate": "异常值率",
        "top_values": "高频值",
        "left": "区间左端",
        "right": "区间右端",
        "bucket": "区间",
    }
    renamed = {}
    for column in frame.columns:
        if column in mapping:
            renamed[column] = mapping[column]
            continue
        translated = str(column)
        translated = translated.replace("_count", "_计数")
        translated = translated.replace("_sum", "_总和")
        translated = translated.replace("_mean", "_均值")
        translated = translated.replace("_median", "_中位数")
        translated = translated.replace("_minimum", "_最小值")
        translated = translated.replace("_maximum", "_最大值")
        renamed[column] = translated
    return frame.rename(columns=renamed)


def _safe_join(items) -> str:
    if not items:
        return "-"
    return ", ".join(str(item) for item in items)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1120px;
            padding-top: 2rem;
        }
        .stButton > button {
            height: 2.8rem;
            font-weight: 700;
            border-radius: 8px;
        }
        .process-card,
        .result-card,
        .finding-card {
            border: 1px solid #d8e1ee;
            border-radius: 8px;
            background: #ffffff;
            padding: 1rem;
            box-shadow: 0 8px 20px rgba(32, 45, 64, 0.06);
        }
        .process-title {
            color: #667085;
            font-size: 0.9rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .process-text {
            color: #172033;
            font-size: 1rem;
            font-weight: 700;
            line-height: 1.4;
        }
        .result-meta {
            color: #667085;
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
        }
        .result-card h3 {
            margin: 0.2rem 0 0.5rem;
        }
        .result-card p {
            color: #344054;
            line-height: 1.65;
            margin-bottom: 0;
        }
        .finding-card {
            margin-bottom: 0.75rem;
        }
        .finding-card small {
            display: block;
            color: #667085;
            margin-top: 0.45rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
