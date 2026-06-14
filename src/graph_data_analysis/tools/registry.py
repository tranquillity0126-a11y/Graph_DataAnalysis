"""Analysis tool registry shared by the planner and executor."""

from __future__ import annotations

import json

from graph_data_analysis.schemas.common import EvidenceType
from graph_data_analysis.schemas.planning import PlanOperation
from graph_data_analysis.tools.schemas import AnalysisToolSpec


def get_analysis_tools() -> list[AnalysisToolSpec]:
    """Return the supported execution tools."""

    return [
        AnalysisToolSpec(
            tool_name="quality_check",
            operation=PlanOperation.QUALITY_CHECK,
            description="检查选中字段的缺失、唯一值、数值范围和异常值风险。",
            use_cases=["用户询问数据质量", "关键字段有明显质量风险时作为前置步骤"],
            required_inputs={"input_fields": "至少一个需要检查的字段"},
            output_schema={"fields": "每个字段的质量统计"},
            expected_evidence_type=EvidenceType.QUALITY_ISSUE,
            default_method="selected_field_quality_summary",
        ),
        AnalysisToolSpec(
            tool_name="descriptive_stats",
            operation=PlanOperation.DESCRIPTIVE_STATS,
            description="生成数值字段描述统计和类别字段高频值。",
            use_cases=["概览数据", "用户问题不够具体时给出保守分析"],
            required_inputs={"input_fields": "至少一个指标或维度字段"},
            optional_inputs={"metric_fields": "候选数值字段", "dimension_fields": "候选类别或标签字段"},
            output_schema={"metrics": "数值统计", "dimensions": "高频类别"},
            default_method="descriptive_summary",
        ),
        AnalysisToolSpec(
            tool_name="correlation_analysis",
            operation=PlanOperation.CORRELATION,
            description="计算两个或多个数值指标之间的 Pearson 和 Spearman 相关系数。",
            use_cases=["关系", "相关", "有没有关系", "是否越高越高"],
            required_inputs={"metric_fields": "至少两个 can_correlate 的数值字段"},
            optional_inputs={"filters": "可选行筛选条件"},
            constraints=["metric_fields 至少两个", "不要把文本或类别字段放入 metric_fields"],
            output_schema={"pairs": "字段对、样本数、Pearson、Spearman"},
            default_method="pearson_and_spearman",
        ),
        AnalysisToolSpec(
            tool_name="group_compare",
            operation=PlanOperation.GROUP_COMPARE,
            description="按一个维度分组，对一个或多个数值指标做均值、总和、计数对比。",
            use_cases=["不同类别对比", "按类型、地区、平台比较指标"],
            required_inputs={"metric_fields": "至少一个可聚合数值字段", "dimension_fields": "一个可分组字段"},
            output_schema={"groups": "每个分组的指标统计"},
            default_method="groupby_mean_count",
        ),
        AnalysisToolSpec(
            tool_name="time_series",
            operation=PlanOperation.TIME_SERIES,
            description="按时间字段聚合数值指标，可选再按标签字段分系列。",
            use_cases=["趋势", "随时间变化", "按年份或日期变化"],
            required_inputs={"metric_fields": "一个可聚合数值字段", "time_fields": "一个时间字段"},
            optional_inputs={"dimension_fields": "可选系列字段，例如标题或类别"},
            output_schema={"buckets": "时间桶聚合结果", "series": "可选分组序列"},
            default_method="time_bucket_aggregation",
        ),
        AnalysisToolSpec(
            tool_name="ranking",
            operation=PlanOperation.RANKING,
            description="按数值指标返回排名前 N 或后 N 的记录。",
            use_cases=["排名", "前 N", "最高", "最低", "top/bottom"],
            required_inputs={"metric_fields": "一个可排序数值字段"},
            optional_inputs={"dimension_fields": "展示字段", "limit": "返回条数", "sort_order": "desc 或 asc"},
            output_schema={"primary": "按指定方向排序后的记录"},
            default_method="top_bottom_ranking",
        ),
        AnalysisToolSpec(
            tool_name="topn_bar_chart",
            operation=PlanOperation.CHART,
            description="按维度聚合数值指标，排序后生成前 N 或后 N 的柱状图数据。",
            use_cases=["排名柱状图", "前 N 柱状图", "top N bar chart"],
            required_inputs={"metric_fields": "一个数值指标", "dimension_fields": "一个标签或分组字段"},
            optional_inputs={"limit": "默认 10", "sort_order": "desc 或 asc", "filters": "可选筛选条件"},
            constraints=["chart_type 必须是 bar", "limit 必须为正整数"],
            output_schema={"rows": "label、指标值、均值、行数"},
            expected_evidence_type=EvidenceType.CHART,
            default_method="topn_bar_chart",
        ),
        AnalysisToolSpec(
            tool_name="line_chart",
            operation=PlanOperation.TIME_SERIES,
            description="生成时间趋势折线图所需的数据。",
            use_cases=["折线图", "趋势图", "随年份变化"],
            required_inputs={"metric_fields": "一个数值指标", "time_fields": "一个时间字段"},
            optional_inputs={"dimension_fields": "可选系列字段"},
            constraints=["chart_type 应为 line"],
            output_schema={"buckets_or_series": "折线图数据"},
            expected_evidence_type=EvidenceType.CHART,
            default_method="time_line_chart",
        ),
        AnalysisToolSpec(
            tool_name="distribution_summary",
            operation=PlanOperation.DISTRIBUTION,
            description="计算数值字段分布摘要和直方图桶。",
            use_cases=["分布", "评分集中在哪", "数值范围"],
            required_inputs={"metric_fields": "至少一个数值字段"},
            output_schema={"metrics": "分布统计和 histogram"},
            default_method="distribution_summary",
        ),
        AnalysisToolSpec(
            tool_name="histogram_chart",
            operation=PlanOperation.CHART,
            description="为一个数值字段生成直方图数据。",
            use_cases=["直方图", "分布图", "histogram"],
            required_inputs={"metric_fields": "一个数值字段"},
            optional_inputs={"parameters.bins": "直方图桶数量"},
            constraints=["chart_type 必须是 histogram"],
            output_schema={"bins": "left、right、count 的桶列表"},
            expected_evidence_type=EvidenceType.CHART,
            default_method="histogram_chart",
        ),
        AnalysisToolSpec(
            tool_name="filter_records",
            operation=PlanOperation.FILTER,
            description="按筛选条件返回匹配记录的轻量表格。",
            use_cases=["查看某个实体", "筛选记录", "过滤明细"],
            required_inputs={"filters": "至少一个筛选条件"},
            optional_inputs={"input_fields": "要返回的字段", "limit": "返回条数上限"},
            output_schema={"rows": "筛选后的记录"},
            default_method="filtered_records",
        ),
        AnalysisToolSpec(
            tool_name="aggregation_table",
            operation=PlanOperation.AGGREGATION,
            description="按一个或多个维度聚合数值字段，输出表格。",
            use_cases=["汇总表", "按类别求和/均值", "透视表"],
            required_inputs={"metric_fields": "至少一个数值字段", "dimension_fields": "至少一个分组字段"},
            optional_inputs={"parameters.aggregation": "sum、mean、median、count"},
            output_schema={"rows": "分组聚合表"},
            default_method="aggregation_table",
        ),
    ]


def get_tool_by_name(tool_name: str | None) -> AnalysisToolSpec | None:
    if not tool_name:
        return None
    return {tool.tool_name: tool for tool in get_analysis_tools()}.get(tool_name)


def render_tool_registry_json() -> str:
    """Render compact JSON for planner prompts."""

    return json.dumps(
        [tool.to_prompt_dict() for tool in get_analysis_tools()],
        ensure_ascii=False,
        indent=2,
    )
