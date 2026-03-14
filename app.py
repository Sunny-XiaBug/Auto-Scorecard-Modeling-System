from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from pipeline import run_scorecard_pipeline, score_single_customer
from utils import (
    DEFAULT_EXAMPLE_CSV,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TARGET,
    build_field_dictionary,
    build_upload_profile,
    build_coefficient_figure,
    build_confusion_matrix_figure,
    build_drift_summary_figure,
    build_feature_psi_figure,
    build_lift_curve_figure,
    build_pr_curve_figure,
    build_quality_overview_figure,
    build_score_distribution_figure,
    build_single_customer_contribution_figure,
    describe_numeric_features,
    detect_feature_types,
    ensure_example_csv,
    get_target_label_options,
    guess_target_column,
    list_output_files,
    load_sample_data,
    load_dataframe_if_exists,
    load_json_file,
    missing_profile,
    prepare_uploaded_dataframe,
    rank_target_candidates,
    suggest_identifier_columns,
    style_bank_figure,
    summarize_dataset,
    target_distribution,
)


st.set_page_config(
    page_title="自动评分卡建模与监控平台",
    page_icon="💳",
    layout="wide",
)

STATUS_LABELS = {
    "Stable": "稳定",
    "Monitor": "关注",
    "Unstable": "预警",
}

SOURCE_LABELS = {
    "example_csv": "内置示例",
    "generated_sample": "随机生成样本",
    "uploaded_csv": "用户上传 CSV",
    "demo": "默认演示",
}


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;500;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');

        :root {
            --bg: #f5f1e8;
            --paper: rgba(255, 252, 246, 0.92);
            --paper-strong: #fffdfa;
            --ink: #162235;
            --muted: #5b6675;
            --gold: #8f6d2a;
            --gold-soft: rgba(143, 109, 42, 0.10);
            --navy: #1e385b;
            --green: #206b52;
            --red: #9d3136;
            --border: rgba(22, 34, 53, 0.10);
            --shadow: 0 18px 40px rgba(21, 32, 46, 0.07);
            --glow: 0 0 0 1px rgba(255,255,255,0.18) inset;
        }

        .stApp {
            font-family: 'Noto Sans SC', sans-serif;
            background:
                linear-gradient(rgba(255,255,255,0.22) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255,255,255,0.18) 1px, transparent 1px),
                radial-gradient(circle at top left, rgba(143, 109, 42, 0.16), transparent 28%),
                radial-gradient(circle at top right, rgba(30, 56, 91, 0.14), transparent 24%),
                radial-gradient(circle at 20% 80%, rgba(32, 107, 82, 0.10), transparent 20%),
                linear-gradient(180deg, #faf7f0 0%, #f2ede4 100%);
            background-size: 24px 24px, 24px 24px, auto, auto, auto, auto;
            color: var(--ink);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .stApp [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(25, 39, 58, 0.98) 0%, rgba(34, 51, 74, 0.98) 100%);
        }

        .stApp [data-testid="stSidebar"] * {
            color: #f4f1eb;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: rgba(255, 255, 255, 0.48);
            border: 1px solid var(--border);
            border-radius: 999px;
            padding: 0.35rem;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            font-weight: 600;
            color: var(--muted);
            padding: 0.55rem 1rem;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, rgba(30, 56, 91, 0.95), rgba(143, 109, 42, 0.95));
            color: #fff !important;
        }

        div[data-testid="metric-container"] {
            background: var(--paper);
            border: 1px solid var(--border);
            border-radius: 18px;
            box-shadow: var(--shadow);
            backdrop-filter: blur(6px);
            position: relative;
            padding: 0.9rem 1rem;
        }

        div[data-testid="metric-container"] label {
            color: var(--muted);
            font-weight: 600;
        }

        div[data-testid="metric-container"]::before {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: 18px;
            box-shadow: var(--glow);
            pointer-events: none;
        }

        .bank-hero {
            background:
                radial-gradient(circle at 82% 18%, rgba(255,255,255,0.14), transparent 16%),
                radial-gradient(circle at 12% 80%, rgba(255,255,255,0.10), transparent 22%),
                linear-gradient(135deg, rgba(20, 34, 53, 0.98) 0%, rgba(31, 55, 87, 0.94) 48%, rgba(143, 109, 42, 0.92) 100%);
            border-radius: 32px;
            padding: 1.9rem 1.9rem;
            color: #f8f4eb;
            box-shadow: 0 28px 48px rgba(19, 28, 40, 0.20);
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 1rem;
            position: relative;
            overflow: hidden;
        }

        .bank-hero::after {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(110deg, transparent 20%, rgba(255,255,255,0.08) 38%, transparent 56%);
            transform: translateX(-60%);
            animation: shimmer 7s infinite linear;
            pointer-events: none;
        }

        .bank-hero h1 {
            margin: 0;
            font-size: 2.2rem;
            line-height: 1.18;
            letter-spacing: 0.01em;
        }

        .bank-hero p {
            margin: 0.65rem 0 0;
            max-width: 860px;
            color: rgba(248, 244, 235, 0.9);
            font-size: 1rem;
            line-height: 1.7;
        }

        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1rem;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.48rem 0.9rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.10);
            font-size: 0.85rem;
            letter-spacing: 0.01em;
            backdrop-filter: blur(6px);
        }

        .section-card {
            background: var(--paper);
            border: 1px solid var(--border);
            border-radius: 20px;
            box-shadow: var(--shadow);
            padding: 1.05rem 1.1rem;
            margin-bottom: 1rem;
            position: relative;
            overflow: hidden;
            backdrop-filter: blur(7px);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }

        .section-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 24px 44px rgba(21, 32, 46, 0.10);
        }

        .section-card::before {
            content: "";
            position: absolute;
            left: 0;
            top: 0;
            width: 100%;
            height: 3px;
            background: linear-gradient(90deg, rgba(30,56,91,0.95), rgba(143,109,42,0.95), rgba(32,107,82,0.85));
        }

        .section-card h3 {
            margin: 0;
            color: var(--ink);
            font-size: 1.05rem;
        }

        .section-card p {
            margin: 0.45rem 0 0;
            color: var(--muted);
            font-size: 0.95rem;
            line-height: 1.55;
        }

        .eyebrow {
            color: var(--gold);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.74rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }

        .section-header {
            margin-top: 0.5rem;
            margin-bottom: 0.85rem;
        }

        .section-header h2 {
            margin: 0;
            color: var(--ink);
            font-size: 1.45rem;
        }

        .section-header p {
            margin: 0.35rem 0 0;
            color: var(--muted);
            max-width: 820px;
        }

        .workflow-box {
            background: var(--paper);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 1rem 1.1rem;
            box-shadow: var(--shadow);
            position: relative;
            overflow: hidden;
        }

        .workflow-line {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.88rem;
            line-height: 1.8;
            color: var(--navy);
            white-space: pre-wrap;
        }

        .workflow-box::after {
            content: "";
            position: absolute;
            right: -18px;
            top: -18px;
            width: 92px;
            height: 92px;
            background: radial-gradient(circle, rgba(143,109,42,0.18), transparent 70%);
        }

        .status-banner {
            border-radius: 18px;
            padding: 1rem 1.05rem;
            margin-bottom: 1rem;
            border: 1px solid transparent;
        }

        .status-banner.stable {
            background: rgba(32, 107, 82, 0.10);
            border-color: rgba(32, 107, 82, 0.18);
        }

        .status-banner.monitor {
            background: rgba(193, 125, 27, 0.10);
            border-color: rgba(193, 125, 27, 0.20);
        }

        .status-banner.unstable {
            background: rgba(157, 49, 54, 0.10);
            border-color: rgba(157, 49, 54, 0.20);
        }

        .status-banner h4 {
            margin: 0;
            font-size: 1rem;
            color: var(--ink);
        }

        .status-banner p {
            margin: 0.4rem 0 0;
            color: var(--muted);
        }

        code {
            font-family: 'IBM Plex Mono', monospace !important;
        }

        .stButton button, .stDownloadButton button {
            border-radius: 14px !important;
            border: 1px solid rgba(255,255,255,0.14) !important;
            background: linear-gradient(135deg, rgba(30,56,91,0.98), rgba(143,109,42,0.96)) !important;
            color: #fff8ee !important;
            box-shadow: 0 10px 22px rgba(30,56,91,0.18);
            transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease;
        }

        .stButton button:hover, .stDownloadButton button:hover {
            transform: translateY(-1px);
            filter: brightness(1.04);
            box-shadow: 0 18px 28px rgba(30,56,91,0.22);
        }

        .stFileUploader {
            background: rgba(255,255,255,0.06);
            border-radius: 16px;
            padding: 0.35rem 0.45rem;
        }

        @keyframes shimmer {
            0% { transform: translateX(-60%); }
            100% { transform: translateX(120%); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_sample_data(n_samples: int, random_state: int) -> pd.DataFrame:
    return load_sample_data(
        n_samples=n_samples,
        random_state=random_state,
        output_dir=DEFAULT_OUTPUT_DIR,
    )


@st.cache_data(show_spinner=False)
def get_example_data() -> pd.DataFrame:
    example_path = ensure_example_csv(
        file_path=DEFAULT_EXAMPLE_CSV,
        n_samples=5000,
        random_state=42,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    return pd.read_csv(example_path)


@st.cache_data(show_spinner=False)
def get_example_csv_payload() -> tuple[str, bytes]:
    example_path = ensure_example_csv(
        file_path=DEFAULT_EXAMPLE_CSV,
        n_samples=5000,
        random_state=42,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    return example_path.name, example_path.read_bytes()


@st.cache_data(show_spinner=False)
def parse_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


def render_artifact_list(output_dir: Path) -> None:
    files = list_output_files(output_dir)
    if not files:
        st.info("当前还没有输出产物，先运行一次完整流程即可自动生成。")
        return
    artifact_df = pd.DataFrame({"输出文件": files})
    st.dataframe(artifact_df, use_container_width=True, hide_index=True)


def render_hero() -> None:
    st.markdown(
        """
        <div class="bank-hero">
            <div class="eyebrow">可直接展示的银行风控作品</div>
            <h1>自动评分卡建模、稳定性监控与数据质量校验平台</h1>
            <p>
                这是一个轻量级的端到端风控智能分析系统。它将经典的银行评分卡流程转化为交互式应用，
                不仅涵盖了从底层数据到离线建模的完整链路，更将数据治理、模型稳定性监控（Drift）与单客评分可解释性深度融合，
                提供全局式的风控视角。
            </p>
            <div class="hero-badges">
                <span class="hero-badge">评分卡主链路</span>
                <span class="hero-badge">最优分箱增强</span>
                <span class="hero-badge">漂移监控</span>
                <span class="hero-badge">数据质量校验</span>
                <span class="hero-badge">单页演示系统</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_intro_cards() -> None:
    intro_cols = st.columns(3)
    intro_cols[0].markdown(
        """
        <div class="section-card">
            <div class="eyebrow">项目背景</div>
            <h3>不是 notebook，而是成品化展示</h3>
            <p>
                传统风控项目往往止步于 Jupyter Notebook 里的离线准确率，但成熟的风控体系离不开对模型全生命周期的把控。
                本平台将数据治理与模型监控能力前置，把零散的分析代码转化为可视化的交互系统，直观展示模型在模拟生产环境下的综合表现。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    intro_cols[1].markdown(
        """
        <div class="section-card">
            <div class="eyebrow">为什么是评分卡</div>
            <h3>透明、稳健、适合风控沟通</h3>
            <p>
                评分卡仍然是银行和消费金融常见的风险工具，因为它可解释、便于策略联动、也更容易做监控与审计沟通。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    intro_cols[2].markdown(
        """
        <div class="section-card">
            <div class="eyebrow">演示定位</div>
            <h3>三分钟内讲清方法与工程感</h3>
            <p>
                页面布局按 GitHub 展示和面试讲解顺序设计，打开即可看结果，也支持一键重跑与上传自己的 CSV。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="section-header">
            <h2>{title}</h2>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_box() -> None:
    st.markdown(
        """
        <div class="workflow-box">
            <div class="eyebrow">方法流程</div>
            <div class="workflow-line">
样例数据 / 用户上传数据
  -> 字段识别
  -> 缺失值与异常值处理
  -> 变量筛选（缺失率 / 单值率 / IV / 相关性）
  -> scorecardpy 分箱与 WOE 转换
  -> optbinning 数值变量增强分箱
  -> Logistic Regression 评分卡模型
  -> AUC / KS / PR / Lift / 评分卡表
  -> PSI + Evidently 稳定性监控
  -> Great Expectations 数据质量校验
  -> 单客户评分演示
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_banner(status: str, title: str, description: str) -> None:
    css_class = {
        "Stable": "stable",
        "Monitor": "monitor",
        "Unstable": "unstable",
    }.get(status, "monitor")
    st.markdown(
        f"""
        <div class="status-banner {css_class}">
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_demo_metrics(output_dir: Path) -> dict | None:
    metrics_path = output_dir / "model_metrics.json"
    if not metrics_path.exists():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def render_upload_card(title: str, eyebrow: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="section-card">
            <div class="eyebrow">{eyebrow}</div>
            <h3>{title}</h3>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_status(status: str) -> str:
    return STATUS_LABELS.get(status, status)


def display_source_type(source_type: str) -> str:
    return SOURCE_LABELS.get(source_type, source_type.replace("_", " "))


def localize_target_candidates(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.rename(
        columns={
            "candidate": "候选字段",
            "score": "推荐分",
            "unique_count": "唯一值数",
            "missing_rate": "缺失率",
            "sample_values": "样例取值",
            "reason": "推荐理由",
        }
    )


def localize_field_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    display_df = df.copy()
    display_df["inferred_type"] = display_df["inferred_type"].replace(
        {"numerical": "数值型", "categorical": "类别型", "datetime": "时间型"}
    )
    return display_df.rename(
        columns={
            "feature": "字段名",
            "role_hint": "字段角色",
            "inferred_type": "识别类型",
            "missing_rate_pct": "缺失率(%)",
            "unique_count": "唯一值数",
        }
    )


def localize_feature_types(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    display_df = df.copy()
    display_df["inferred_type"] = display_df["inferred_type"].replace(
        {"numerical": "数值型", "categorical": "类别型", "datetime": "时间型"}
    )
    return display_df.rename(
        columns={
            "feature": "字段名",
            "raw_dtype": "原始类型",
            "inferred_type": "识别类型",
            "missing_rate": "缺失率",
            "unique_count": "唯一值数",
        }
    )


def localize_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.rename(columns={"feature": "字段名", "count": "样本数", "mean": "均值", "std": "标准差", "min": "最小值", "25%": "25分位", "50%": "中位数", "75%": "75分位", "max": "最大值"})


def localize_feature_psi_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    display_df = df.copy()
    display_df["feature_type"] = display_df["feature_type"].replace({"numerical": "数值型", "categorical": "类别型"})
    display_df["stability_level"] = display_df["stability_level"].replace(STATUS_LABELS)
    return display_df.rename(
        columns={
            "feature": "字段名",
            "feature_type": "字段类型",
            "psi": "PSI",
            "stability_level": "稳定性判断",
            "reference_missing_rate": "基准缺失率",
            "current_missing_rate": "当前缺失率",
        }
    )


def localize_quality_overview(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    display_df = df.copy()
    display_df["dataset_name"] = display_df["dataset_name"].replace({"train_input": "训练集输入", "test_input": "测试集输入"})
    return display_df.rename(
        columns={
            "dataset_name": "数据集",
            "total_checks": "检查总数",
            "passed_checks": "通过数",
            "failed_checks": "失败数",
            "pass_rate": "通过率",
        }
    )


def localize_contribution_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.rename(columns={"feature": "字段名", "raw_value": "原始取值", "points": "分值贡献"})


@st.cache_data(show_spinner=False)
def load_saved_demo_bundle(output_dir: str) -> dict | None:
    output_path = Path(output_dir)
    metrics = load_json_file(output_path / "model_metrics.json")
    required_files = [
        output_path / "train_scored.csv",
        output_path / "test_scored.csv",
        output_path / "scorecard_points.csv",
        output_path / "feature_psi_summary.csv",
        output_path / "data_quality_overview.csv",
        output_path / "single_customer_score.csv",
    ]
    if not metrics or any(not path.exists() for path in required_files):
        return None

    feature_psi_summary = load_dataframe_if_exists(output_path / "feature_psi_summary.csv")
    drift_summary = load_dataframe_if_exists(output_path / "evidently_drift_summary.csv")
    quality_overview = load_dataframe_if_exists(output_path / "data_quality_overview.csv")
    selected_features_df = load_dataframe_if_exists(output_path / "selected_features.csv")
    score_band_summary = load_dataframe_if_exists(output_path / "score_band_summary.csv")
    stability_summary = load_json_file(output_path / "stability_summary.json", default={}) or {}
    quality_rules = load_json_file(output_path / "data_quality_rules.json", default={}) or {}

    return {
        "metrics": metrics,
        "train_scored": load_dataframe_if_exists(output_path / "train_scored.csv"),
        "test_scored": load_dataframe_if_exists(output_path / "test_scored.csv"),
        "pr_curve": load_dataframe_if_exists(output_path / "pr_curve.csv"),
        "lift_table": load_dataframe_if_exists(output_path / "lift_table.csv"),
        "confusion_matrix": load_dataframe_if_exists(output_path / "confusion_matrix.csv"),
        "coefficient_table": load_dataframe_if_exists(output_path / "model_coefficients.csv"),
        "feature_selection_report": load_dataframe_if_exists(output_path / "feature_selection_report.csv"),
        "optbinning_summary": load_dataframe_if_exists(output_path / "optbinning_summary.csv"),
        "scorecard_table": load_dataframe_if_exists(output_path / "scorecard_points.csv"),
        "selected_features": selected_features_df["feature"].tolist() if "feature" in selected_features_df.columns else [],
        "score_band_count": int(score_band_summary["risk_band"].nunique()) if "risk_band" in score_band_summary.columns else 0,
        "feature_psi_summary": feature_psi_summary,
        "evidently_drift_summary": drift_summary,
        "stability_summary": stability_summary,
        "evidently_overview": {
            "dataset_drift": bool(stability_summary.get("dataset_drift", False)),
            "number_of_drifted_columns": int(stability_summary.get("drifted_feature_count", 0)),
            "share_of_drifted_columns": float(stability_summary.get("drift_share", 0.0)),
        },
        "quality_overview": quality_overview,
        "quality_rules": quality_rules,
        "quality_summary": load_dataframe_if_exists(output_path / "data_quality_summary.csv"),
        "quality_failed_checks": load_dataframe_if_exists(output_path / "data_quality_failed_checks.csv"),
        "demo_single_customer": {
            "score_summary": load_dataframe_if_exists(output_path / "single_customer_score.csv"),
            "contribution_table": load_dataframe_if_exists(output_path / "single_customer_contributions.csv"),
        },
        "artifacts": list_output_files(output_path),
    }


def main() -> None:
    inject_styles()
    render_hero()
    render_intro_cards()

    output_dir = Path(DEFAULT_OUTPUT_DIR)
    example_csv_path = ensure_example_csv(
        file_path=DEFAULT_EXAMPLE_CSV,
        n_samples=5000,
        random_state=42,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    example_file_name, example_csv_bytes = get_example_csv_payload()
    demo_metrics = load_demo_metrics(output_dir)
    saved_demo = load_saved_demo_bundle(str(output_dir))

    with st.sidebar:
        st.subheader("演示控制台")
        st.caption("没有数据也没关系，可以直接浏览内置演示，或者上传你自己的 CSV。")
        uploaded_file = st.file_uploader("上传你的 CSV", type=["csv"])
        sample_size = st.slider("生成样本量", min_value=2000, max_value=10000, value=5000, step=500)
        random_state = st.number_input("随机种子", min_value=1, max_value=9999, value=42, step=1)
        use_optbinning = st.checkbox("对数值变量启用严格最优分箱", value=True)
        browse_demo_clicked = st.button("浏览内置演示", use_container_width=True)
        run_demo_clicked = st.button("一键运行默认演示", use_container_width=True)
        load_clicked = st.button("生成一份新样本", use_container_width=True)
        train_clicked = st.button("启动完整建模流程", type="primary", use_container_width=True)
        st.download_button(
            "下载示例 CSV",
            data=example_csv_bytes,
            file_name=example_file_name,
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(f"示例文件：`{example_csv_path}`")
        st.caption(f"所有产物统一写入：`{output_dir}`")
        if demo_metrics:
            st.markdown("---")
            st.caption("最近一次演示快照")
            st.write(
                f"AUC `{demo_metrics.get('test_auc', 0):.4f}`  \n"
                f"KS `{demo_metrics.get('test_ks', 0):.4f}`  \n"
                f"稳定性 `{display_status(demo_metrics.get('stability_status', 'N/A'))}`"
            )

    uploaded_df = None
    uploaded_df_error = None
    upload_apply_clicked = False
    upload_target_column = None
    upload_positive_label = None
    upload_ignore_columns: list[str] = []
    target_recommendations = pd.DataFrame()
    upload_profile = {}
    upload_field_dictionary = pd.DataFrame()

    if uploaded_file is not None:
        try:
            uploaded_df = parse_uploaded_csv(uploaded_file.getvalue())
            target_recommendations = rank_target_candidates(uploaded_df, top_n=5)
            upload_profile = build_upload_profile(uploaded_df)
            upload_field_dictionary = build_field_dictionary(uploaded_df, top_n=20)
        except Exception as exc:
            uploaded_df_error = str(exc)

    if uploaded_file is not None:
        with st.sidebar:
            st.markdown("---")
            st.caption("上传数据映射")
            if uploaded_df_error:
                st.error(f"CSV 读取失败：{uploaded_df_error}")
            elif uploaded_df is not None:
                guessed_target = (
                    target_recommendations.iloc[0]["candidate"]
                    if not target_recommendations.empty
                    else guess_target_column(uploaded_df.columns)
                )
                if not target_recommendations.empty:
                    top_pick = target_recommendations.iloc[0]
                    st.info(
                        f"推荐目标列：`{top_pick['candidate']}`，原因：{top_pick['reason']}。"
                    )
                target_options = uploaded_df.columns.tolist()
                target_index = target_options.index(guessed_target) if guessed_target in target_options else max(len(target_options) - 1, 0)
                upload_target_column = st.selectbox(
                    "目标列",
                    options=target_options,
                    index=target_index,
                    help="选择二分类目标列，支持好坏样本、0/1、yes/no 等标签形式。",
                )

                label_options = get_target_label_options(uploaded_df[upload_target_column])
                preferred_positive_labels = ["1", "bad", "default", "yes", "true", "y", "event"]
                positive_index = 0
                for preferred_label in preferred_positive_labels:
                    matches = [idx for idx, option in enumerate(label_options) if option.lower() == preferred_label]
                    if matches:
                        positive_index = matches[0]
                        break
                if len(label_options) >= 2:
                    upload_positive_label = st.selectbox(
                        "坏样本 / 正样本标签",
                        options=label_options,
                        index=positive_index,
                        help="所选标签会被映射为 1，其余非空标签映射为 0。",
                    )
                else:
                    st.warning("当前目标列的非空取值少于两类，暂时不能用于二分类建模。")
                suggested_ignore_columns = [column for column in suggest_identifier_columns(uploaded_df) if column != upload_target_column]
                upload_ignore_columns = st.multiselect(
                    "忽略字段",
                    options=[column for column in uploaded_df.columns.tolist() if column != upload_target_column],
                    default=suggested_ignore_columns,
                    help="适合排除 ID、流水号、UUID 等不建议入模的字段。",
                )
                with st.expander("查看目标列候选推荐", expanded=False):
                    st.dataframe(localize_target_candidates(target_recommendations), use_container_width=True, hide_index=True)
                upload_apply_clicked = st.button("使用这份上传数据", use_container_width=True)
                st.caption(f"上传文件规模：{uploaded_df.shape[0]:,} 行 x {uploaded_df.shape[1]} 列")

    if "dataset" not in st.session_state:
        st.session_state["dataset"] = get_example_data()
        st.session_state["dataset_source"] = f"内置示例 CSV：{example_csv_path.name}"
        st.session_state["dataset_metadata"] = {"source_type": "example_csv", "file_name": example_csv_path.name}
        st.session_state["result"] = None
        st.session_state["single_customer_result"] = None

    if browse_demo_clicked:
        st.session_state["dataset"] = get_example_data()
        st.session_state["dataset_source"] = f"内置示例 CSV：{example_csv_path.name}"
        st.session_state["dataset_metadata"] = {"source_type": "example_csv", "file_name": example_csv_path.name}
        st.session_state["result"] = None
        st.session_state["single_customer_result"] = None
        saved_demo = load_saved_demo_bundle(str(output_dir))
    elif run_demo_clicked:
        st.session_state["dataset"] = get_example_data()
        st.session_state["dataset_source"] = f"内置示例 CSV：{example_csv_path.name}"
        st.session_state["dataset_metadata"] = {"source_type": "example_csv", "file_name": example_csv_path.name}
        st.session_state["result"] = None
        st.session_state["single_customer_result"] = None
    elif load_clicked:
        st.session_state["dataset"] = get_sample_data(sample_size, int(random_state))
        st.session_state["dataset_source"] = f"新生成模拟样本（{sample_size:,} 行，随机种子={int(random_state)}）"
        st.session_state["dataset_metadata"] = {
            "source_type": "generated_sample",
            "sample_size": int(sample_size),
            "random_state": int(random_state),
        }
        st.session_state["result"] = None
        st.session_state["single_customer_result"] = None
    elif upload_apply_clicked and uploaded_df is not None and upload_target_column and upload_positive_label is not None:
        prepared_df, upload_metadata = prepare_uploaded_dataframe(
            uploaded_df,
            target_column=upload_target_column,
            positive_label=upload_positive_label,
            ignore_columns=upload_ignore_columns,
        )
        target_counts = prepared_df[DEFAULT_TARGET].value_counts(dropna=False)
        if prepared_df.empty or len(target_counts) < 2:
            st.sidebar.error("上传数据的目标列无法转换成同时包含 0 和 1 的有效二分类标签。")
        elif prepared_df.shape[0] < 300:
            st.sidebar.error("目标清洗后可用样本少于 300 行，建议换一份更大的数据再试。")
        else:
            st.session_state["dataset"] = prepared_df
            st.session_state["dataset_source"] = f"用户上传 CSV：{uploaded_file.name}"
            st.session_state["dataset_metadata"] = upload_metadata | {"file_name": uploaded_file.name}
            st.session_state["result"] = None
            st.session_state["single_customer_result"] = None

    dataset = st.session_state["dataset"]
    dataset_source = st.session_state.get("dataset_source", f"内置示例 CSV：{example_csv_path.name}")
    dataset_metadata = st.session_state.get("dataset_metadata", {})
    overview = summarize_dataset(dataset, target=DEFAULT_TARGET)
    feature_types = detect_feature_types(dataset, target=DEFAULT_TARGET)
    distribution_df = target_distribution(dataset, DEFAULT_TARGET)
    missing_df = missing_profile(dataset, top_n=8)

    render_section_header(
        "管理视角总览",
        "",
    )
    snapshot_metrics = st.columns(6)
    snapshot_metrics[0].metric("样本量", f"{overview['rows']:,}")
    snapshot_metrics[1].metric("字段数", overview["columns"])
    snapshot_metrics[2].metric("坏样本率", f"{overview.get('bad_rate_pct', 0):.2f}%")
    snapshot_metrics[3].metric("整体缺失率", f"{overview['missing_rate_pct']:.2f}%")
    snapshot_metrics[4].metric("数值字段", overview["numeric_features"])
    snapshot_metrics[5].metric("类别字段", overview["categorical_features"])
    st.caption(
        f"当前数据来源：`{dataset_source}`。你可以直接浏览内置演示、下载示例 CSV，或者上传自己的数据集。"
    )
    if dataset_metadata:
        metadata_cols = st.columns(4)
        metadata_cols[0].metric("数据类型", display_source_type(str(dataset_metadata.get("source_type", "demo"))))
        metadata_cols[1].metric("可用样本", dataset_metadata.get("final_row_count", overview["rows"]))
        metadata_cols[2].metric("坏样本标签", dataset_metadata.get("positive_label", "未指定"))
        metadata_cols[3].metric("忽略字段数", len(dataset_metadata.get("ignored_columns", [])))

    overview_chart_cols = st.columns([1.05, 1.05, 0.9])
    with overview_chart_cols[0]:
        overview_distribution_fig = px.bar(
            distribution_df,
            x="label_name",
            y="count",
            color="label_name",
            text="ratio_pct",
            color_discrete_map={"好样本 (0)": "#1E385B", "坏样本 (1)": "#8F6D2A"},
            title="总览：样本标签分布",
        )
        overview_distribution_fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        overview_distribution_fig.update_layout(showlegend=False, yaxis_title="样本数", xaxis_title="")
        style_bank_figure(overview_distribution_fig)
        st.plotly_chart(overview_distribution_fig, use_container_width=True)

    with overview_chart_cols[1]:
        overview_missing_fig = px.bar(
            missing_df,
            x="feature",
            y="missing_pct",
            color="missing_pct",
            color_continuous_scale=["#E9E0CF", "#B49A63", "#8F6D2A"],
            title="总览：高缺失字段",
        )
        overview_missing_fig.update_layout(xaxis_title="", yaxis_title="缺失率(%)", coloraxis_showscale=False)
        style_bank_figure(overview_missing_fig)
        st.plotly_chart(overview_missing_fig, use_container_width=True)

    with overview_chart_cols[2]:
        field_mix_df = pd.DataFrame(
            {
                "字段类型": ["数值字段", "类别字段"],
                "数量": [overview["numeric_features"], overview["categorical_features"]],
            }
        )
        field_mix_fig = px.pie(
            field_mix_df,
            names="字段类型",
            values="数量",
            hole=0.62,
            color="字段类型",
            color_discrete_map={"数值字段": "#1E385B", "类别字段": "#8F6D2A"},
            title="总览：字段结构",
        )
        field_mix_fig.update_traces(textinfo="label+value", pull=[0.02, 0.02])
        style_bank_figure(field_mix_fig)
        st.plotly_chart(field_mix_fig, use_container_width=True)

    if uploaded_df is not None and not uploaded_df_error:
        render_section_header(
            "上传助手",
            "在正式训练前，系统会先帮你识别目标列、疑似 ID 字段和字段结构，让上传数据也能快速进入演示状态。",
        )
        top_candidate = target_recommendations.iloc[0] if not target_recommendations.empty else None
        likely_ids = upload_profile.get("likely_identifier_columns", [])
        high_missing_columns = upload_profile.get("high_missing_columns", [])

        upload_card_cols = st.columns(4)
        with upload_card_cols[0]:
            if top_candidate is not None:
                render_upload_card(
                    title=str(top_candidate["candidate"]),
                    eyebrow="推荐目标列",
                    body=(
                        f"这是当前最像目标列的字段，综合考虑了字段名、唯一值个数和标签形态。"
                        f"推荐理由：{top_candidate['reason']}。"
                    ),
                )
            else:
                render_upload_card(
                    title="暂无明确推荐",
                    eyebrow="推荐目标列",
                    body="系统没有识别出特别强的目标列候选，请在左侧手动选择。",
                )
        with upload_card_cols[1]:
            render_upload_card(
                title=f"{upload_profile.get('numeric_columns', 0)} 个数值字段 / {upload_profile.get('categorical_columns', 0)} 个类别字段",
                eyebrow="字段结构",
                body=(
                    f"共识别出 {upload_profile.get('columns', 0)} 个字段，其中 "
                    f"{upload_profile.get('datetime_columns', 0)} 个看起来像时间字段。"
                ),
            )
        with upload_card_cols[2]:
            render_upload_card(
                title=", ".join(likely_ids[:3]) if likely_ids else "未发现明显 ID 字段",
                eyebrow="疑似 ID 字段",
                body=(
                    "这些字段看起来更像编号、流水号或高唯一值字段，通常建议从模型输入中剔除。"
                    if likely_ids
                    else "根据字段名和唯一值特征，没有发现特别明显的 ID 类字段。"
                ),
            )
        with upload_card_cols[3]:
            readiness_note = (
                f"有 {len(high_missing_columns)} 个字段缺失率超过 30%，建议训练前重点检查。"
                if high_missing_columns
                else "当前没有字段超过 30% 的缺失预警线。"
            )
            render_upload_card(
                title=f"{upload_profile.get('duplicate_rows', 0)} 行重复样本",
                eyebrow="数据就绪度",
                body=readiness_note,
            )

        detail_left, detail_right = st.columns([1, 1.35])
        with detail_left:
            st.subheader("目标列候选推荐")
            st.dataframe(localize_target_candidates(target_recommendations), use_container_width=True, hide_index=True)
        with detail_right:
            st.subheader("字段字典预览")
            st.dataframe(localize_field_dictionary(upload_field_dictionary), use_container_width=True, hide_index=True)

    tabs = st.tabs(
        [
            "项目简介",
            "数据概览",
            "建模结果",
            "评分卡表",
            "稳定性监控",
            "数据质量",
            "单客户评分",
            "输出文件",
        ]
    )
    brief_tab, overview_tab, modeling_tab, scorecard_tab, monitoring_tab, quality_tab, single_customer_tab, outputs_tab = tabs

    if train_clicked or run_demo_clicked:
        with st.spinner("正在执行预处理、筛选、分箱、建模、监控与数据质量校验，请稍候..."):
            st.session_state["result"] = run_scorecard_pipeline(
                dataset,
                target=DEFAULT_TARGET,
                output_dir=output_dir,
                random_state=int(random_state),
                use_optbinning=use_optbinning,
                source_name=dataset_source,
                input_metadata=dataset_metadata,
            )
            st.session_state["single_customer_result"] = st.session_state["result"]["demo_single_customer"]
            load_saved_demo_bundle.clear()
            saved_demo = load_saved_demo_bundle(str(output_dir))

    live_result = st.session_state.get("result")
    display_result = live_result if live_result is not None else saved_demo

    if live_result is not None:
        st.success("当前页面展示的是本次会话刚生成的结果，`outputs/` 下的演示产物也已同步刷新。")
    elif saved_demo is not None:
        st.info("当前展示的是 `outputs/` 中最近一次保存的演示快照。需要刷新结果时，直接点击左侧“启动完整建模流程”。")

    with brief_tab:
        render_section_header(
            "项目简介",
            "这个页面把银行风控常见的评分卡方法做成了一个轻量级小系统，重点展示建模能力之外的监控与治理意识。",
        )
        left_col, right_col = st.columns([1.2, 1])
        with left_col:
            st.markdown(
                """
                <div class="section-card">
                    <div class="eyebrow">能力覆盖</div>
                    <h3>建模、监控、治理一页看完</h3>
                    <p>
                        系统覆盖从信贷风格样本生成、预处理、变量筛选、WOE 评分卡建模，到稳定性监控、数据质量校验、单客户评分解释的完整闭环。
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="section-card">
                    <div class="eyebrow">面试定位</div>
                    <h3>为什么它比 notebook 更有说服力</h3>
                    <p>
                        notebook 证明你会实验；小系统则证明你能组织流程、持久化结果、呈现指标，并理解模型上线后的漂移与质量控制。
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right_col:
            st.markdown(
                """
                <div class="section-card">
                    <div class="eyebrow">适配岗位</div>
                    <h3>适合哪些风控方向</h3>
                    <p>
                        适合银行风控、信用风险建模、评分卡开发、模型监控、数据管理与风险策略分析等强调可解释与流程意识的岗位。
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="section-card">
                    <div class="eyebrow">展示顺序</div>
                    <h3>最适合截图与讲解的路线</h3>
                    <p>
                        1）数据概览，2）建模结果，3）评分卡表，4）稳定性监控，5）数据质量，6）单客户评分。
                        这条路径最符合面试官理解风控项目的顺序。
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        workflow_col, positioning_col = st.columns([1.25, 1])
        with workflow_col:
            render_workflow_box()
        with positioning_col:
            st.markdown(
                """
                <div class="section-card">
                    <div class="eyebrow">演示建议</div>
                    <h3>三分钟讲解顺序</h3>
                    <p>
                        先讲数据全貌，再展示模型结果，然后强调稳定性监控和数据质量，最后用单客户评分收尾，最容易打动面试官。
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="section-card">
                    <div class="eyebrow">展示素材</div>
                    <h3>结果可直接截图</h3>
                    <p>
                        所有 CSV、JSON 与 HTML 结果都统一写到 <code>outputs/</code>，一次运行即可同时满足作品展示和技术复核。
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with overview_tab:
        render_section_header(
            "数据概览",
            "内置样本被设计成信贷风格数据，这样即使没有真实银行数据，也能快速呈现一个足够真实的风控场景。",
        )
        chart_col, missing_col = st.columns(2)
        with chart_col:
            distribution_fig = px.bar(
                distribution_df,
                x="label_name",
                y="count",
                color="label_name",
                text="ratio_pct",
                color_discrete_map={"好样本 (0)": "#1E385B", "坏样本 (1)": "#8F6D2A"},
                title="样本标签分布",
            )
            distribution_fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            distribution_fig.update_layout(showlegend=False, yaxis_title="样本数", xaxis_title="")
            style_bank_figure(distribution_fig)
            st.plotly_chart(distribution_fig, use_container_width=True)

        with missing_col:
            missing_fig = px.bar(
                missing_df,
                x="feature",
                y="missing_pct",
                color="missing_pct",
                color_continuous_scale=["#E9E0CF", "#B49A63", "#8F6D2A"],
                title="缺失率最高的字段",
            )
            missing_fig.update_layout(xaxis_title="", yaxis_title="缺失率(%)", coloraxis_showscale=False)
            style_bank_figure(missing_fig)
            st.plotly_chart(missing_fig, use_container_width=True)

        left_col, right_col = st.columns([1, 1.35])
        with left_col:
            st.subheader("字段类型识别")
            st.dataframe(localize_feature_types(feature_types), use_container_width=True, hide_index=True)
        with right_col:
            st.subheader("数据预览")
            st.dataframe(dataset.head(15), use_container_width=True)

        st.subheader("数值字段统计摘要")
        numeric_summary = describe_numeric_features(dataset)
        if numeric_summary.empty:
            st.info("当前数据中没有可用的数值字段。")
        else:
            st.dataframe(localize_numeric_summary(numeric_summary), use_container_width=True, hide_index=True)

    with modeling_tab:
        result = display_result
        if result is None:
            st.info("请先点击左侧“启动完整建模流程”，系统会自动生成建模结果演示。")
        else:
            render_section_header(
                "建模结果",
                "先看核心指标，再看模型诊断与变量筛选证据，这也是评分卡面试里最常见的讲解顺序。",
            )
            headline_metrics = st.columns(6)
            headline_metrics[0].metric("训练集 AUC", f"{result['metrics']['train_auc']:.4f}")
            headline_metrics[1].metric("测试集 AUC", f"{result['metrics']['test_auc']:.4f}")
            headline_metrics[2].metric("测试集 KS", f"{result['metrics']['test_ks']:.4f}")
            headline_metrics[3].metric("平均精确率", f"{result['metrics']['average_precision']:.4f}")
            headline_metrics[4].metric("评分 PSI", f"{result['metrics']['score_psi']:.4f}")
            headline_metrics[5].metric("入模变量数", result["metrics"]["selected_feature_count"])

            st.plotly_chart(
                build_score_distribution_figure(result["train_scored"], result["test_scored"]),
                use_container_width=True,
            )

            chart_row_1 = st.columns(2)
            chart_row_1[0].plotly_chart(
                build_pr_curve_figure(result["pr_curve"], result["metrics"]["average_precision"]),
                use_container_width=True,
            )
            chart_row_1[1].plotly_chart(
                build_lift_curve_figure(result["lift_table"]),
                use_container_width=True,
            )

            chart_row_2 = st.columns(2)
            chart_row_2[0].plotly_chart(
                build_confusion_matrix_figure(result["confusion_matrix"]),
                use_container_width=True,
            )
            chart_row_2[1].plotly_chart(
                build_coefficient_figure(result["coefficient_table"]),
                use_container_width=True,
            )

            st.subheader("变量筛选审计表")
            st.dataframe(result["feature_selection_report"], use_container_width=True, hide_index=True)

            st.subheader("OptBinning 分箱摘要")
            st.dataframe(result["optbinning_summary"], use_container_width=True, hide_index=True)

    with scorecard_tab:
        result = display_result
        if result is None:
            st.info("请先运行完整流程，系统会自动生成评分卡表。")
        else:
            render_section_header(
                "评分卡表",
                "这一页用来强调：这不是普通分类模型，而是可解释、可拆解、可落地的评分卡体系。",
            )
            info_cols = st.columns(4)
            info_cols[0].metric("评分卡行数", f"{len(result['scorecard_table']):,}")
            info_cols[1].metric("变量数量", len(result["selected_features"]))
            info_cols[2].metric("分类阈值", f"{result['metrics']['classification_threshold']:.4f}")
            score_band_count = (
                len(result["runtime_artifacts"]["score_band_labels"])
                if "runtime_artifacts" in result
                else int(result.get("score_band_count", 0))
            )
            info_cols[3].metric("评分分层数", score_band_count)

            st.subheader("评分卡分值表预览")
            st.dataframe(result["scorecard_table"], use_container_width=True, hide_index=True)

    with monitoring_tab:
        result = display_result
        if result is None:
            st.info("请先运行完整流程，系统会自动生成稳定性监控结果。")
        else:
            render_section_header(
                "稳定性监控",
                "这一页强调模型生命周期意识，证明你不只是会训练模型，也会看上线后的稳定性和漂移。",
            )
            overall_status = result["stability_summary"]["overall_status"]
            render_status_banner(
                overall_status,
                f"总体稳定性状态：{display_status(overall_status)}",
                "综合评分 PSI、变量 PSI、漂移占比和 Evidently 数据集漂移信号给出总体判断。",
            )

            monitor_metrics = st.columns(6)
            monitor_metrics[0].metric("评分 PSI", f"{result['metrics']['score_psi']:.4f}")
            monitor_metrics[1].metric("最大变量 PSI", f"{result['metrics']['max_feature_psi']:.4f}")
            monitor_metrics[2].metric("漂移占比", f"{result['metrics']['drift_share']:.2%}")
            monitor_metrics[3].metric("数据集漂移", "是" if result["evidently_overview"]["dataset_drift"] else "否")
            monitor_metrics[4].metric("漂移变量数", result["evidently_overview"]["number_of_drifted_columns"])
            monitor_metrics[5].metric("坏样本率变化", f"{result['stability_summary']['bad_rate_delta']:.4f}")

            monitor_row = st.columns(2)
            monitor_row[0].plotly_chart(
                build_feature_psi_figure(result["feature_psi_summary"]),
                use_container_width=True,
            )
            monitor_row[1].plotly_chart(
                build_drift_summary_figure(result["evidently_drift_summary"]),
                use_container_width=True,
            )

            detail_row = st.columns(2)
            with detail_row[0]:
                st.subheader("稳定性摘要")
                st.json(result["stability_summary"])
            with detail_row[1]:
                st.subheader("变量级 PSI 明细")
                st.dataframe(localize_feature_psi_summary(result["feature_psi_summary"]), use_container_width=True, hide_index=True)

            st.subheader("Evidently 漂移摘要")
            st.dataframe(result["evidently_drift_summary"], use_container_width=True, hide_index=True)

    with quality_tab:
        result = display_result
        if result is None:
            st.info("请先运行完整流程，系统会自动生成数据质量校验结果。")
        else:
            render_section_header(
                "数据质量校验",
                "这一页强调的是前置治理能力：在模型执行前后，数据本身是否可靠、是否满足基本质量规则。",
            )
            quality_overview = result["quality_overview"]
            total_failed_checks = int(quality_overview["failed_checks"].sum())
            train_pass_rate = quality_overview.loc[quality_overview["dataset_name"] == "train_input", "pass_rate"].iloc[0]
            test_pass_rate = quality_overview.loc[quality_overview["dataset_name"] == "test_input", "pass_rate"].iloc[0]

            quality_status = "Stable" if total_failed_checks == 0 else "Monitor"
            render_status_banner(
                quality_status,
                f"数据质量状态：{display_status(quality_status)}",
                "校验内容包括必需列、标签合法性、缺失率阈值，以及数值字段范围是否异常。",
            )

            quality_metrics = st.columns(4)
            quality_metrics[0].metric("训练集通过率", f"{train_pass_rate:.2%}")
            quality_metrics[1].metric("测试集通过率", f"{test_pass_rate:.2%}")
            quality_metrics[2].metric("失败检查数", total_failed_checks)
            quality_metrics[3].metric("缺失率阈值", f"{result['quality_rules']['missing_rate_limit']:.0%}")

            st.plotly_chart(
                build_quality_overview_figure(quality_overview),
                use_container_width=True,
            )

            quality_left, quality_right = st.columns(2)
            with quality_left:
                st.subheader("质量概览")
                st.dataframe(localize_quality_overview(quality_overview), use_container_width=True, hide_index=True)
            with quality_right:
                st.subheader("校验规则")
                st.json(result["quality_rules"])

            st.subheader("全部校验明细")
            st.dataframe(result["quality_summary"], use_container_width=True, hide_index=True)

            st.subheader("失败项")
            if result["quality_failed_checks"].empty:
                st.success("本次运行没有发现失败的质量检查。")
            else:
                st.dataframe(result["quality_failed_checks"], use_container_width=True, hide_index=True)

    with single_customer_tab:
        result = live_result
        saved_customer_demo = display_result["demo_single_customer"] if display_result is not None else None
        if result is None and saved_customer_demo is None:
            st.info("请先运行完整流程，然后就可以做单客户评分演示。")
        elif result is None:
            render_section_header(
                "单客户评分示例",
                "这里展示的是默认演示快照，适合截图放到作品集中；如果想换样本实时评分，可以重新运行当前会话。",
            )
            summary_df = saved_customer_demo["score_summary"]
            contribution_df = saved_customer_demo["contribution_table"]
            if not summary_df.empty:
                summary = summary_df.iloc[0]
                summary_cols = st.columns(4)
                summary_cols[0].metric("总分", f"{summary['score']:.2f}")
                summary_cols[1].metric("预测 PD", f"{summary['pred_probability']:.2%}")
                summary_cols[2].metric("预测标签", int(summary["predicted_label"]))
                summary_cols[3].metric("风险分层", summary["risk_band"])
            if not contribution_df.empty:
                st.plotly_chart(
                    build_single_customer_contribution_figure(contribution_df),
                    use_container_width=True,
                )
                st.subheader("默认示例客户分值贡献")
                st.dataframe(localize_contribution_table(contribution_df), use_container_width=True, hide_index=True)
            st.caption("如果你想自己切换客户行号并实时打分，先在当前会话里重新运行一次建模流程。")
        else:
            render_section_header(
                "单客户评分示例",
                "这一页是业务解释视角：把单个客户映射成总分、PD、风险分层和变量分值贡献。",
            )
            selected_row = st.number_input(
                "客户行号",
                min_value=0,
                max_value=max(0, len(dataset) - 1),
                value=0,
                step=1,
            )
            sample_df = dataset.iloc[[int(selected_row)]]

            preview_col, action_col = st.columns([1.35, 1])
            with preview_col:
                st.subheader("当前客户原始信息")
                st.dataframe(sample_df.T.rename(columns={sample_df.index[0]: "字段值"}), use_container_width=True)
            with action_col:
                st.markdown(
                    """
                    <div class="section-card">
                        <div class="eyebrow">评分操作</div>
                        <h3>刷新单客户评分结果</h3>
                        <p>
                            选择某一行样本后，可以演示同一套评分卡如何把原始字段转成业务可读的总分和分值拆解。
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("为该客户打分", use_container_width=True):
                    st.session_state["single_customer_result"] = score_single_customer(
                        sample_df,
                        result["runtime_artifacts"],
                        output_dir=output_dir,
                    )

            single_customer_result = st.session_state.get("single_customer_result")
            if single_customer_result is not None:
                summary = single_customer_result["score_summary"].iloc[0]
                summary_cols = st.columns(4)
                summary_cols[0].metric("总分", f"{summary['score']:.2f}")
                summary_cols[1].metric("预测 PD", f"{summary['pred_probability']:.2%}")
                summary_cols[2].metric("预测标签", int(summary["predicted_label"]))
                summary_cols[3].metric("风险分层", summary["risk_band"])

                st.plotly_chart(
                    build_single_customer_contribution_figure(single_customer_result["contribution_table"]),
                    use_container_width=True,
                )
                st.subheader("分值贡献明细")
                st.dataframe(localize_contribution_table(single_customer_result["contribution_table"]), use_container_width=True, hide_index=True)

    with outputs_tab:
        render_section_header(
            "输出文件",
            "所有结果都会落到 `outputs/`，既方便 GitHub 展示，也方便你在本地复核流程细节。",
        )
        render_artifact_list(output_dir)
        st.caption(
            "重点产物包括评分卡表、监控结果、质量校验报告、打分样本以及适合截图展示的 HTML 图表。"
        )


if __name__ == "__main__":
    main()
