from __future__ import annotations

import contextlib
import io
import json
import re
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve


DEFAULT_TARGET = "target"
DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_EXAMPLE_CSV = Path("example_credit_data.csv")
BANK_COLORS = {
    "navy": "#1E385B",
    "gold": "#8F6D2A",
    "green": "#206B52",
    "red": "#9D3136",
    "sand": "#E9E0CF",
    "ink": "#162235",
    "grid": "rgba(22, 34, 53, 0.10)",
    "paper": "rgba(255, 253, 250, 0.88)",
}
TARGET_NAME_HINTS = ("target", "label", "y", "bad", "default", "is_default", "overdue", "event")
IDENTIFIER_NAME_HINTS = ("id", "uuid", "order_no", "loan_no", "customer_no", "cust_id", "apply_no")


def ensure_output_dir(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer, np.int64, np.int32)):
        return int(value)
    if isinstance(value, (np.floating, np.float64, np.float32)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_json(payload: Dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False, default=_json_default)
    return path


def save_dataframe(df: pd.DataFrame, output_path: str | Path, index: bool = False) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    return path


def save_plotly_figure(fig: go.Figure, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def load_json_file(file_path: str | Path, default: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    path = Path(file_path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def load_dataframe_if_exists(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def list_output_files(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> list[str]:
    output_path = ensure_output_dir(output_dir)
    return sorted(
        str(path.relative_to(output_path))
        for path in output_path.rglob("*")
        if path.is_file()
    )


def summarize_dataset(df: pd.DataFrame, target: str = DEFAULT_TARGET) -> Dict[str, float]:
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_features": int(df.select_dtypes(include=[np.number]).shape[1]),
        "categorical_features": int(df.select_dtypes(include=["object", "category", "string"]).shape[1]),
        "missing_rate_pct": round(float(df.isna().mean().mean() * 100), 2),
    }
    if target in df.columns:
        summary["bad_rate_pct"] = round(float(df[target].mean() * 100), 2)
    return summary


def _make_unique_names(columns: Iterable[str]) -> list[str]:
    seen: dict[str, int] = {}
    unique_names = []
    for column in columns:
        base = column
        count = seen.get(base, 0)
        if count == 0:
            unique_names.append(base)
        else:
            unique_names.append(f"{base}_{count + 1}")
        seen[base] = count + 1
    return unique_names


def standardize_column_names(columns: Iterable[Any]) -> list[str]:
    normalized = []
    for column in columns:
        cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", str(column).strip().lower())
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")
        normalized.append(cleaned or "column")
    return _make_unique_names(normalized)


def _column_name_tokens(column_name: str) -> list[str]:
    return [token for token in re.split(r"[_\W]+", column_name.lower()) if token]


def _column_matches_hint(column_name: str, hint: str) -> bool:
    normalized_name = column_name.lower()
    normalized_hint = hint.lower()
    tokens = _column_name_tokens(normalized_name)
    hint_tokens = _column_name_tokens(normalized_hint)

    if normalized_name == normalized_hint:
        return True
    if normalized_name.endswith(f"_{normalized_hint}"):
        return True
    if len(hint_tokens) == 1:
        return hint_tokens[0] in tokens
    return tokens[-len(hint_tokens) :] == hint_tokens or tokens[: len(hint_tokens)] == hint_tokens


def guess_target_column(columns: Iterable[str]) -> Optional[str]:
    column_list = [str(column) for column in columns]
    for hint in TARGET_NAME_HINTS:
        for column in column_list:
            if _column_matches_hint(column, hint):
                return column
    return None


def suggest_identifier_columns(df: pd.DataFrame) -> list[str]:
    suggestions = []
    row_count = max(len(df), 1)
    for column in df.columns:
        column_name = str(column).lower()
        unique_ratio = float(df[column].nunique(dropna=True) / row_count)
        if any(_column_matches_hint(column_name, hint) for hint in IDENTIFIER_NAME_HINTS) or unique_ratio >= 0.98:
            suggestions.append(column)
    return suggestions


def get_target_label_options(series: pd.Series) -> list[str]:
    clean_series = series.dropna()
    unique_values = clean_series.astype(str).unique().tolist()
    return sorted(unique_values)


def normalize_binary_target(series: pd.Series, positive_label: str) -> pd.Series:
    normalized = series.copy()
    non_null_str = normalized.dropna().astype(str)

    if non_null_str.nunique() <= 1:
        return pd.Series(np.nan, index=series.index, dtype="float64")

    mapped = pd.Series(np.nan, index=series.index, dtype="float64")
    positive_mask = normalized.astype(str) == str(positive_label)
    mapped.loc[positive_mask] = 1.0
    mapped.loc[~positive_mask & normalized.notna()] = 0.0
    return mapped


def prepare_uploaded_dataframe(
    df: pd.DataFrame,
    target_column: str,
    positive_label: str,
    ignore_columns: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    working_df = df.copy()
    original_columns = working_df.columns.tolist()
    cleaned_columns = standardize_column_names(original_columns)
    rename_map = dict(zip(original_columns, cleaned_columns))
    working_df.columns = cleaned_columns

    cleaned_target = rename_map.get(target_column, target_column)
    ignore_columns = ignore_columns or []
    cleaned_ignore_columns = [rename_map.get(column, column) for column in ignore_columns if column != target_column]

    normalized_target = normalize_binary_target(working_df[cleaned_target], positive_label=positive_label)
    dropped_target_missing_rows = int(normalized_target.isna().sum())
    working_df[DEFAULT_TARGET] = normalized_target
    working_df = working_df.loc[working_df[DEFAULT_TARGET].notna()].copy()
    working_df[DEFAULT_TARGET] = working_df[DEFAULT_TARGET].astype(int)

    retained_columns = [column for column in working_df.columns if column not in cleaned_ignore_columns and column != cleaned_target]
    working_df = working_df[retained_columns + [DEFAULT_TARGET]].copy()

    metadata = {
        "source_type": "uploaded_csv",
        "original_row_count": int(len(df)),
        "final_row_count": int(len(working_df)),
        "original_column_count": int(df.shape[1]),
        "final_column_count": int(working_df.shape[1]),
        "original_target_column": target_column,
        "cleaned_target_column": cleaned_target,
        "positive_label": str(positive_label),
        "ignored_columns": cleaned_ignore_columns,
        "dropped_target_missing_rows": dropped_target_missing_rows,
        "column_rename_map": rename_map,
    }
    return working_df, metadata


def rank_target_candidates(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    candidate_rows = []
    row_count = max(len(df), 1)

    for column in df.columns:
        series = df[column]
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        missing_rate = float(series.isna().mean())
        column_name = str(column).lower()
        score = 0.0
        reasons = []

        if any(_column_matches_hint(column_name, hint) for hint in TARGET_NAME_HINTS):
            score += 6.0
            reasons.append("字段名像目标列")

        if unique_count == 2:
            score += 5.0
            reasons.append("疑似二分类标签")
        elif 2 < unique_count <= 5:
            score += 2.5
            reasons.append("唯一值较少")

        if pd.api.types.is_numeric_dtype(series):
            numeric_series = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric_series.empty:
                allowed_binary = set(numeric_series.unique().tolist()).issubset({0, 1})
                if allowed_binary:
                    score += 4.0
                    reasons.append("数值呈 0/1 形态")
                elif numeric_series.between(0, 1).mean() >= 0.98 and unique_count <= 5:
                    score += 1.5
                    reasons.append("数值标签范围较小")

        if 0 < unique_count <= max(10, int(row_count * 0.02)) and missing_rate <= 0.20:
            score += 1.0

        candidate_rows.append(
            {
                "candidate": column,
                "score": round(score, 2),
                "unique_count": unique_count,
                "missing_rate": round(missing_rate, 4),
                "sample_values": ", ".join(non_null.astype(str).head(4).tolist()),
                "reason": " | ".join(reasons) if reasons else "可能是标签列",
            }
        )

    ranked = pd.DataFrame(candidate_rows).sort_values(
        by=["score", "unique_count", "missing_rate"],
        ascending=[False, True, True],
    )
    return ranked.head(top_n).reset_index(drop=True)


def build_upload_profile(df: pd.DataFrame) -> Dict[str, Any]:
    feature_types = detect_feature_types(df, target="__no_target__")
    likely_ids = suggest_identifier_columns(df)
    high_missing_columns = (
        df.isna().mean().sort_values(ascending=False).loc[lambda series: series >= 0.30].index.tolist()
    )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": int((feature_types["inferred_type"] == "numerical").sum()),
        "categorical_columns": int((feature_types["inferred_type"] == "categorical").sum()),
        "datetime_columns": int((feature_types["inferred_type"] == "datetime").sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "overall_missing_rate": round(float(df.isna().mean().mean()), 4),
        "likely_identifier_columns": likely_ids,
        "high_missing_columns": high_missing_columns,
    }


def build_field_dictionary(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    feature_types = detect_feature_types(df, target="__no_target__")
    likely_ids = set(suggest_identifier_columns(df))
    target_guess = guess_target_column(df.columns)
    rows = []

    for row in feature_types.itertuples(index=False):
        role_hint = "模型字段"
        if row.feature in likely_ids:
            role_hint = "疑似 ID 字段"
        elif row.feature == target_guess:
            role_hint = "推荐目标列"

        rows.append(
            {
                "feature": row.feature,
                "role_hint": role_hint,
                "inferred_type": row.inferred_type,
                "missing_rate_pct": round(float(row.missing_rate) * 100, 2),
                "unique_count": int(row.unique_count),
            }
        )

    role_order = {"推荐目标列": 0, "疑似 ID 字段": 1, "模型字段": 2}
    field_dict = pd.DataFrame(rows)
    if field_dict.empty:
        return field_dict
    return (
        field_dict.assign(role_order=field_dict["role_hint"].map(role_order).fillna(9))
        .sort_values(by=["role_order", "missing_rate_pct", "feature"])
        .drop(columns="role_order")
        .head(top_n)
        .reset_index(drop=True)
    )


def style_bank_figure(fig: go.Figure, title: Optional[str] = None) -> go.Figure:
    if title is not None:
        fig.update_layout(title=title)

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor=BANK_COLORS["paper"],
        font={"family": "Noto Sans SC, Arial, sans-serif", "color": BANK_COLORS["ink"]},
        title={"x": 0.02, "font": {"size": 18, "color": BANK_COLORS["ink"]}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0, 0, 0, 0)",
        },
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    fig.update_xaxes(showgrid=False, linecolor=BANK_COLORS["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=BANK_COLORS["grid"], linecolor=BANK_COLORS["grid"], zeroline=False)
    return fig


def target_distribution(df: pd.DataFrame, target: str = DEFAULT_TARGET) -> pd.DataFrame:
    distribution = (
        df[target]
        .value_counts(dropna=False)
        .rename_axis("label")
        .reset_index(name="count")
        .sort_values("label")
        .reset_index(drop=True)
    )
    distribution["ratio_pct"] = (distribution["count"] / distribution["count"].sum() * 100).round(2)
    distribution["label_name"] = distribution["label"].map({0: "好样本 (0)", 1: "坏样本 (1)"}).fillna(distribution["label"].astype(str))
    return distribution


def missing_profile(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    profile = (
        df.isna()
        .mean()
        .sort_values(ascending=False)
        .rename("missing_rate")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    profile["missing_pct"] = (profile["missing_rate"] * 100).round(2)
    return profile.head(top_n)


def describe_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return pd.DataFrame()
    return numeric_df.describe().T.reset_index().rename(columns={"index": "feature"})


def calculate_psi(
    expected: Iterable[float],
    actual: Iterable[float],
    bins: int = 10,
) -> Tuple[float, pd.DataFrame]:
    expected_series = pd.Series(expected, dtype="float64").dropna()
    actual_series = pd.Series(actual, dtype="float64").dropna()

    if expected_series.empty or actual_series.empty:
        return 0.0, pd.DataFrame(columns=["bin", "expected_pct", "actual_pct", "psi"])

    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(np.quantile(expected_series, quantiles))

    if len(breakpoints) < 3:
        lower = min(float(expected_series.min()), float(actual_series.min()))
        upper = max(float(expected_series.max()), float(actual_series.max()))
        breakpoints = np.linspace(lower, upper, bins + 1)

    breakpoints = np.asarray(breakpoints, dtype="float64")
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_bins = pd.cut(expected_series, bins=breakpoints, include_lowest=True, duplicates="drop")
    actual_bins = pd.cut(actual_series, bins=breakpoints, include_lowest=True, duplicates="drop")

    expected_dist = expected_bins.value_counts(normalize=True, sort=False)
    actual_dist = actual_bins.value_counts(normalize=True, sort=False)
    psi_df = pd.concat([expected_dist, actual_dist], axis=1).fillna(0.0).reset_index()
    psi_df.columns = ["bin", "expected_pct", "actual_pct"]

    epsilon = 1e-6
    psi_df["psi"] = (
        (psi_df["actual_pct"] - psi_df["expected_pct"])
        * np.log((psi_df["actual_pct"] + epsilon) / (psi_df["expected_pct"] + epsilon))
    )
    psi_df["bin"] = psi_df["bin"].astype(str)
    psi_total = float(psi_df["psi"].sum())
    return psi_total, psi_df


def calculate_categorical_psi(
    expected: Iterable[Any],
    actual: Iterable[Any],
) -> Tuple[float, pd.DataFrame]:
    expected_series = pd.Series(expected).fillna("缺失").astype(str)
    actual_series = pd.Series(actual).fillna("缺失").astype(str)

    if expected_series.empty or actual_series.empty:
        return 0.0, pd.DataFrame(columns=["bin", "expected_pct", "actual_pct", "psi"])

    categories = sorted(set(expected_series.tolist()).union(set(actual_series.tolist())))
    expected_dist = expected_series.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    actual_dist = actual_series.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    psi_df = pd.DataFrame(
        {
            "bin": categories,
            "expected_pct": expected_dist.values,
            "actual_pct": actual_dist.values,
        }
    )

    epsilon = 1e-6
    psi_df["psi"] = (
        (psi_df["actual_pct"] - psi_df["expected_pct"])
        * np.log((psi_df["actual_pct"] + epsilon) / (psi_df["expected_pct"] + epsilon))
    )
    return float(psi_df["psi"].sum()), psi_df


def classify_psi(psi_value: float) -> str:
    if psi_value < 0.10:
        return "Stable"
    if psi_value < 0.25:
        return "Monitor"
    return "Unstable"


def calculate_feature_psi_table(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_types: pd.DataFrame,
    features: list[str],
    bins: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    type_lookup = feature_types.set_index("feature")["inferred_type"].to_dict()
    summary_rows = []
    detail_frames = []

    for feature in features:
        if feature not in reference_df.columns or feature not in current_df.columns:
            continue

        feature_type = type_lookup.get(feature, "categorical")
        if feature_type == "numerical":
            psi_value, psi_detail = calculate_psi(reference_df[feature], current_df[feature], bins=bins)
        else:
            psi_value, psi_detail = calculate_categorical_psi(reference_df[feature], current_df[feature])

        psi_detail = psi_detail.copy()
        psi_detail.insert(0, "feature", feature)
        psi_detail.insert(1, "feature_type", feature_type)
        detail_frames.append(psi_detail)

        summary_rows.append(
            {
                "feature": feature,
                "feature_type": feature_type,
                "psi": round(float(psi_value), 4),
                "stability_level": classify_psi(float(psi_value)),
                "reference_missing_rate": round(float(reference_df[feature].isna().mean()), 4),
                "current_missing_rate": round(float(current_df[feature].isna().mean()), 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(by="psi", ascending=False).reset_index(drop=True)
    detail_df = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    return summary_df, detail_df


def build_stability_judgement(
    score_psi: float,
    feature_psi_summary: pd.DataFrame,
    drift_share: float,
) -> Dict[str, Any]:
    max_feature_psi = float(feature_psi_summary["psi"].max()) if not feature_psi_summary.empty else 0.0
    avg_feature_psi = float(feature_psi_summary["psi"].mean()) if not feature_psi_summary.empty else 0.0
    unstable_feature_count = int((feature_psi_summary["psi"] >= 0.25).sum()) if not feature_psi_summary.empty else 0

    if score_psi < 0.10 and max_feature_psi < 0.10 and drift_share < 0.30:
        overall_status = "Stable"
    elif score_psi < 0.25 and max_feature_psi < 0.25 and drift_share < 0.50:
        overall_status = "Monitor"
    else:
        overall_status = "Unstable"

    return {
        "overall_status": overall_status,
        "score_psi": round(float(score_psi), 4),
        "max_feature_psi": round(max_feature_psi, 4),
        "avg_feature_psi": round(avg_feature_psi, 4),
        "unstable_feature_count": unstable_feature_count,
        "drift_share": round(float(drift_share), 4),
    }


def derive_quality_rules(
    reference_df: pd.DataFrame,
    feature_types: pd.DataFrame,
    target: str = DEFAULT_TARGET,
    missing_rate_limit: float = 0.35,
) -> Dict[str, Any]:
    numeric_features = feature_types.loc[feature_types["inferred_type"] == "numerical", "feature"].tolist()
    numeric_bounds: Dict[str, Dict[str, float]] = {}

    for feature in numeric_features:
        series = pd.to_numeric(reference_df[feature], errors="coerce").dropna()
        if series.empty:
            continue

        lower_quantile = float(series.quantile(0.005))
        upper_quantile = float(series.quantile(0.995))
        span = max(upper_quantile - lower_quantile, abs(upper_quantile) * 0.1, 1.0)
        numeric_bounds[feature] = {
            "lower": round(lower_quantile - 0.20 * span, 4),
            "upper": round(upper_quantile + 0.20 * span, 4),
            "mostly": 0.98,
        }

    return {
        "required_columns": reference_df.columns.tolist(),
        "label_values": [0, 1],
        "missing_rate_limit": missing_rate_limit,
        "numeric_bounds": numeric_bounds,
        "target": target,
    }


def run_data_quality_checks(
    df: pd.DataFrame,
    quality_rules: Dict[str, Any],
    dataset_name: str,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    import great_expectations as gx

    results = []
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        context = gx.get_context(mode="ephemeral")
        datasource = context.data_sources.add_pandas(name=f"pandas_{dataset_name}_{uuid.uuid4().hex[:8]}")
        asset = datasource.add_dataframe_asset(name=f"{dataset_name}_asset")
        batch_request = asset.build_batch_request(options={"dataframe": df})
        validator = context.get_validator(
            batch_request=batch_request,
            create_expectation_suite_with_name=f"{dataset_name}_suite_{uuid.uuid4().hex[:8]}",
        )

        required_columns = quality_rules["required_columns"]
        for column in required_columns:
            results.append(validator.expect_column_to_exist(column).to_json_dict())

        existing_columns = [column for column in required_columns if column in df.columns]
        for column in existing_columns:
            min_non_null = 1.0 if column == quality_rules["target"] else max(0.0, 1.0 - quality_rules["missing_rate_limit"])
            results.append(
                validator.expect_column_proportion_of_non_null_values_to_be_between(
                    column,
                    min_value=min_non_null,
                ).to_json_dict()
            )

        target = quality_rules["target"]
        if target in df.columns:
            results.append(
                validator.expect_column_values_to_be_in_set(
                    target,
                    value_set=quality_rules["label_values"],
                ).to_json_dict()
            )

        for column, bounds in quality_rules["numeric_bounds"].items():
            if column not in df.columns:
                continue
            results.append(
                validator.expect_column_values_to_be_between(
                    column,
                    min_value=bounds["lower"],
                    max_value=bounds["upper"],
                    mostly=bounds.get("mostly", 0.98),
                ).to_json_dict()
            )

    summary_rows = []
    for result in results:
        expectation_config = result.get("expectation_config", {})
        kwargs = expectation_config.get("kwargs", {})
        expectation_type = expectation_config.get("type", "")
        column = kwargs.get("column", "")
        observed_value = result.get("result", {}).get("observed_value")
        unexpected_percent = (
            result.get("result", {}).get("unexpected_percent_total")
            or result.get("result", {}).get("unexpected_percent")
            or 0.0
        )
        threshold_desc = ""
        if expectation_type == "expect_column_values_to_be_between":
            threshold_desc = f"[{kwargs.get('min_value')}, {kwargs.get('max_value')}]"
        elif expectation_type == "expect_column_values_to_be_in_set":
            threshold_desc = str(kwargs.get("value_set"))
        elif expectation_type == "expect_column_proportion_of_non_null_values_to_be_between":
            threshold_desc = f">= {kwargs.get('min_value')}"

        summary_rows.append(
            {
                "dataset_name": dataset_name,
                "expectation_type": expectation_type,
                "column": column,
                "success": bool(result.get("success", False)),
                "observed_value": observed_value,
                "unexpected_percent": round(float(unexpected_percent), 4),
                "threshold": threshold_desc,
                "exception_raised": bool(result.get("exception_info", {}).get("raised_exception", False)),
                "exception_message": result.get("exception_info", {}).get("exception_message"),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    failed_df = summary_df.loc[~summary_df["success"]].reset_index(drop=True)
    overview = {
        "dataset_name": dataset_name,
        "total_checks": int(summary_df.shape[0]),
        "passed_checks": int(summary_df["success"].sum()),
        "failed_checks": int((~summary_df["success"]).sum()),
        "pass_rate": round(float(summary_df["success"].mean()) if not summary_df.empty else 0.0, 4),
    }
    return overview, summary_df, failed_df


def run_evidently_drift_analysis(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    monitored_columns: list[str],
    output_dir: str | Path,
    report_name: str = "evidently_drift_report",
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    output_path = ensure_output_dir(output_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from evidently.legacy.metrics import DataDriftTable
        from evidently.legacy.report import Report

        report = Report(metrics=[DataDriftTable(columns=monitored_columns)])
        report.run(
            reference_data=reference_df[monitored_columns],
            current_data=current_df[monitored_columns],
        )

        report.save_html(str(output_path / f"{report_name}.html"))
        report_dict = report.as_dict()
    save_json(report_dict, output_path / f"{report_name}.json")

    drift_metric = next(
        metric["result"]
        for metric in report_dict["metrics"]
        if metric["metric"] == "DataDriftTable" and metric["result"].get("drift_by_columns") is not None
    )

    drift_rows = []
    for feature, info in drift_metric["drift_by_columns"].items():
        drift_rows.append(
            {
                "feature": feature,
                "column_type": info.get("column_type"),
                "stattest_name": info.get("stattest_name"),
                "drift_score": round(float(info.get("drift_score", 0.0)), 6),
                "drift_detected": bool(info.get("drift_detected", False)),
                "threshold": info.get("stattest_threshold"),
            }
        )

    drift_summary_df = pd.DataFrame(drift_rows).sort_values(
        by=["drift_detected", "drift_score"],
        ascending=[False, True],
    ).reset_index(drop=True)
    overview = {
        "number_of_columns": int(drift_metric.get("number_of_columns", 0)),
        "number_of_drifted_columns": int(drift_metric.get("number_of_drifted_columns", 0)),
        "share_of_drifted_columns": round(float(drift_metric.get("share_of_drifted_columns", 0.0)), 4),
        "dataset_drift": bool(drift_metric.get("dataset_drift", False)),
    }
    return overview, drift_summary_df


def _infer_column_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    non_null = series.dropna()
    if non_null.empty:
        return "categorical"

    numeric_cast = pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False), errors="coerce")
    if float(numeric_cast.notna().mean()) >= 0.95:
        return "numerical"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        datetime_cast = pd.to_datetime(non_null, errors="coerce")
    if float(datetime_cast.notna().mean()) >= 0.95:
        return "datetime"

    return "categorical"


def detect_feature_types(df: pd.DataFrame, target: str = DEFAULT_TARGET) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        if column == target:
            continue
        series = df[column]
        rows.append(
            {
                "feature": column,
                "raw_dtype": str(series.dtype),
                "inferred_type": _infer_column_type(series),
                "missing_rate": round(float(series.isna().mean()), 4),
                "unique_count": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows).sort_values(by=["inferred_type", "feature"]).reset_index(drop=True)


def coerce_feature_types(
    df: pd.DataFrame,
    feature_types: pd.DataFrame,
    target: str = DEFAULT_TARGET,
) -> pd.DataFrame:
    coerced = df.copy()
    for row in feature_types.itertuples(index=False):
        column = row.feature
        inferred_type = row.inferred_type
        if inferred_type == "numerical":
            coerced[column] = pd.to_numeric(
                coerced[column].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            )
        elif inferred_type == "datetime":
            coerced[column] = pd.to_datetime(coerced[column], errors="coerce").astype("string")
        else:
            coerced[column] = coerced[column].astype("string")

    if target in coerced.columns:
        coerced[target] = pd.to_numeric(coerced[target], errors="coerce").fillna(0).astype(int)
    return coerced


def build_feature_profile(
    df: pd.DataFrame,
    feature_types: pd.DataFrame,
    target: str = DEFAULT_TARGET,
) -> pd.DataFrame:
    profile_rows = []
    feature_type_lookup = feature_types.set_index("feature")["inferred_type"].to_dict()

    for column in df.columns:
        if column == target:
            continue
        series = df[column]
        value_counts = series.fillna("__missing__").value_counts(normalize=True, dropna=False)
        single_value_rate = float(value_counts.iloc[0]) if not value_counts.empty else 1.0
        profile_rows.append(
            {
                "feature": column,
                "inferred_type": feature_type_lookup.get(column, "unknown"),
                "missing_rate": round(float(series.isna().mean()), 4),
                "single_value_rate": round(single_value_rate, 4),
                "unique_count": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(profile_rows).sort_values(by="feature").reset_index(drop=True)


def fit_preprocessor(
    train_df: pd.DataFrame,
    feature_types: pd.DataFrame,
    target: str = DEFAULT_TARGET,
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    processed = train_df.copy()

    numeric_features = feature_types.loc[feature_types["inferred_type"] == "numerical", "feature"].tolist()
    categorical_features = feature_types.loc[feature_types["inferred_type"] != "numerical", "feature"].tolist()

    fill_values: Dict[str, Any] = {}
    clipping_rules: Dict[str, Dict[str, float]] = {}
    report_rows = []

    for column in numeric_features:
        median_value = processed[column].median()
        if pd.isna(median_value):
            median_value = 0.0
        q1 = processed[column].quantile(0.25)
        q3 = processed[column].quantile(0.75)
        if pd.isna(q1) or pd.isna(q3):
            lower_bound = float(median_value)
            upper_bound = float(median_value)
        else:
            iqr = q3 - q1
            if not np.isfinite(iqr) or iqr <= 0:
                lower_bound = float(processed[column].min(skipna=True) if processed[column].notna().any() else median_value)
                upper_bound = float(processed[column].max(skipna=True) if processed[column].notna().any() else median_value)
            else:
                lower_bound = float(q1 - 1.5 * iqr)
                upper_bound = float(q3 + 1.5 * iqr)

        fill_values[column] = float(median_value)
        clipping_rules[column] = {"lower": lower_bound, "upper": upper_bound}
        processed[column] = processed[column].fillna(median_value).clip(lower=lower_bound, upper=upper_bound)

        report_rows.append(
            {
                "feature": column,
                "inferred_type": "numerical",
                "missing_strategy": "median",
                "fill_value": float(median_value),
                "outlier_strategy": "iqr_clip",
                "clip_lower": lower_bound,
                "clip_upper": upper_bound,
            }
        )

    for column in categorical_features:
        fill_values[column] = "缺失"
        processed[column] = processed[column].astype("string").fillna("缺失").replace("<NA>", "缺失").astype(str)
        report_rows.append(
            {
                "feature": column,
                "inferred_type": "categorical",
                "missing_strategy": "fill_missing_token",
                "fill_value": "缺失",
                "outlier_strategy": "not_applied",
                "clip_lower": np.nan,
                "clip_upper": np.nan,
            }
        )

    preprocessor = {
        "feature_types": feature_types.to_dict(orient="records"),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "fill_values": fill_values,
        "clipping_rules": clipping_rules,
        "target": target,
    }
    preprocessing_summary = pd.DataFrame(report_rows).sort_values(by="feature").reset_index(drop=True)
    return processed, preprocessor, preprocessing_summary


def apply_preprocessor(
    df: pd.DataFrame,
    preprocessor: Dict[str, Any],
    target: str = DEFAULT_TARGET,
) -> pd.DataFrame:
    feature_types = pd.DataFrame(preprocessor["feature_types"])
    processed = coerce_feature_types(df.copy(), feature_types=feature_types, target=target if target in df.columns else "")

    for column in preprocessor["numeric_features"]:
        if column not in processed.columns:
            processed[column] = preprocessor["fill_values"][column]
        fill_value = preprocessor["fill_values"][column]
        lower = preprocessor["clipping_rules"][column]["lower"]
        upper = preprocessor["clipping_rules"][column]["upper"]
        processed[column] = pd.to_numeric(processed[column], errors="coerce").fillna(fill_value).clip(lower=lower, upper=upper)

    for column in preprocessor["categorical_features"]:
        if column not in processed.columns:
            processed[column] = preprocessor["fill_values"][column]
        processed[column] = processed[column].astype("string").fillna("缺失").replace("<NA>", "缺失").astype(str)

    if target and target in df.columns:
        processed[target] = pd.to_numeric(df[target], errors="coerce").fillna(0).astype(int)
    return processed


def choose_optimal_threshold(y_true: Iterable[int], y_score: Iterable[float]) -> Tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    ks_values = tpr - fpr
    best_index = int(np.argmax(ks_values))
    best_threshold = float(thresholds[best_index])
    if not np.isfinite(best_threshold):
        best_threshold = 0.5
    return best_threshold, float(ks_values[best_index])


def build_confusion_dataframe(
    y_true: Iterable[int],
    y_pred: Iterable[int],
) -> pd.DataFrame:
    actual = pd.Series(list(y_true), name="actual")
    predicted = pd.Series(list(y_pred), name="predicted")
    confusion = pd.crosstab(actual, predicted, dropna=False).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    confusion.index = ["实际好样本 (0)", "实际坏样本 (1)"]
    confusion.columns = ["预测好样本 (0)", "预测坏样本 (1)"]
    return confusion.reset_index().rename(columns={"index": "actual_label"})


def build_pr_curve_dataframe(
    y_true: Iterable[int],
    y_score: Iterable[float],
) -> Tuple[pd.DataFrame, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    average_precision = float(average_precision_score(y_true, y_score))
    threshold_values = np.append(thresholds, np.nan)
    pr_curve = pd.DataFrame(
        {
            "recall": recall,
            "precision": precision,
            "threshold": threshold_values,
        }
    )
    return pr_curve, average_precision


def build_lift_table(
    y_true: Iterable[int],
    y_score: Iterable[float],
    bins: int = 10,
) -> pd.DataFrame:
    lift_df = pd.DataFrame({"target": list(y_true), "pred_probability": list(y_score)})
    lift_df = lift_df.sort_values(by="pred_probability", ascending=False).reset_index(drop=True)

    bucket_count = min(bins, max(1, lift_df.shape[0]))
    lift_df["bucket"] = pd.qcut(
        lift_df.index + 1,
        q=bucket_count,
        labels=[f"Top {idx}" for idx in range(1, bucket_count + 1)],
    )

    grouped = (
        lift_df.groupby("bucket", observed=False)
        .agg(records=("target", "size"), bads=("target", "sum"), avg_pred=("pred_probability", "mean"))
        .reset_index()
    )
    grouped["bad_rate"] = grouped["bads"] / grouped["records"]
    overall_bad_rate = max(float(lift_df["target"].mean()), 1e-6)
    grouped["lift"] = grouped["bad_rate"] / overall_bad_rate
    grouped["cum_bads"] = grouped["bads"].cumsum()
    grouped["cum_bad_capture"] = grouped["cum_bads"] / max(float(grouped["bads"].sum()), 1e-6)
    grouped["cum_population"] = grouped["records"].cumsum() / float(grouped["records"].sum())
    return grouped


def create_score_band_edges(
    scores: Iterable[float],
    n_bands: int = 5,
) -> Tuple[list[float], list[str]]:
    score_series = pd.Series(scores, dtype="float64").dropna()
    if score_series.empty:
        return [-np.inf, np.inf], ["中风险"]

    quantiles = np.linspace(0, 1, min(n_bands, score_series.nunique()) + 1)
    edges = np.unique(np.quantile(score_series, quantiles))
    if len(edges) < 2:
        edges = np.array([score_series.min(), score_series.max()], dtype="float64")

    edges = edges.astype("float64")
    edges[0] = -np.inf
    edges[-1] = np.inf

    label_pool = ["高风险", "较高风险", "中风险", "较低风险", "低风险"]
    band_count = len(edges) - 1
    labels = label_pool[-band_count:] if band_count < len(label_pool) else label_pool
    if band_count != len(labels):
        labels = [f"分层 {idx}" for idx in range(1, band_count + 1)]
    return edges.tolist(), labels


def assign_score_band(
    scores: Iterable[float],
    edges: list[float],
    labels: list[str],
) -> pd.Series:
    score_series = pd.Series(scores, dtype="float64")
    banded = pd.cut(score_series, bins=edges, labels=labels, include_lowest=True, duplicates="drop")
    return pd.Series(banded.astype(str), index=score_series.index)


def build_score_band_summary(scored_df: pd.DataFrame, target: str = DEFAULT_TARGET) -> pd.DataFrame:
    summary = (
        scored_df.groupby(["sample_type", "risk_band"], observed=False)
        .agg(records=(target, "size"), bads=(target, "sum"), avg_score=("score", "mean"), avg_pd=("pred_probability", "mean"))
        .reset_index()
    )
    summary["bad_rate"] = summary["bads"] / summary["records"]
    return summary.sort_values(by=["sample_type", "avg_score"]).reset_index(drop=True)


def build_score_distribution_figure(train_scored: pd.DataFrame, test_scored: pd.DataFrame) -> go.Figure:
    plot_df = pd.concat(
        [
            train_scored[["score"]].assign(sample="训练集"),
            test_scored[["score"]].assign(sample="测试集"),
        ],
        ignore_index=True,
    )
    figure = px.histogram(
        plot_df,
        x="score",
        color="sample",
        nbins=30,
        barmode="overlay",
        opacity=0.65,
        color_discrete_map={"训练集": BANK_COLORS["navy"], "测试集": BANK_COLORS["gold"]},
        title="训练集 / 测试集评分分布",
    )
    figure.update_layout(xaxis_title="评分", yaxis_title="样本数")
    return style_bank_figure(figure)


def build_coefficient_figure(coefficient_table: pd.DataFrame, top_n: int = 12) -> go.Figure:
    display_df = coefficient_table.head(top_n).copy()
    figure = px.bar(
        display_df,
        x="feature",
        y="coefficient",
        color="coefficient",
        color_continuous_scale=[BANK_COLORS["red"], BANK_COLORS["sand"], BANK_COLORS["navy"]],
        title="评分卡核心系数",
    )
    figure.update_layout(xaxis_title="", yaxis_title="系数", coloraxis_showscale=False)
    return style_bank_figure(figure)


def build_confusion_matrix_figure(confusion_df: pd.DataFrame) -> go.Figure:
    pivot = confusion_df.set_index("actual_label")
    figure = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale=[
                [0.0, "#F4EBDC"],
                [0.5, "#B49A63"],
                [1.0, BANK_COLORS["navy"]],
            ],
            text=pivot.values,
            texttemplate="%{text}",
        )
    )
    figure.update_layout(title="混淆矩阵", xaxis_title="预测结果", yaxis_title="实际结果")
    return style_bank_figure(figure)


def build_pr_curve_figure(pr_curve_df: pd.DataFrame, average_precision: float) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=pr_curve_df["recall"],
            y=pr_curve_df["precision"],
            mode="lines",
            name="PR 曲线",
            line={"width": 3, "color": BANK_COLORS["navy"]},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[pr_curve_df["precision"].iloc[-1] if not pr_curve_df.empty else 0, 0],
            mode="lines",
            name="参考线",
            line={"width": 2, "dash": "dash", "color": BANK_COLORS["gold"]},
        )
    )
    figure.update_layout(
        title=f"PR 曲线 (AP={average_precision:.4f})",
        xaxis_title="召回率",
        yaxis_title="精确率",
    )
    return style_bank_figure(figure)


def build_lift_curve_figure(lift_table: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=lift_table["bucket"],
            y=lift_table["lift"],
            name="Lift 值",
            marker_color=BANK_COLORS["gold"],
        )
    )
    figure.add_trace(
        go.Scatter(
            x=lift_table["bucket"],
            y=lift_table["cum_bad_capture"],
            mode="lines+markers",
            name="累计坏样本捕获率",
            yaxis="y2",
            line={"width": 3, "color": BANK_COLORS["red"]},
        )
    )
    figure.update_layout(
        title="分桶 Lift 与坏样本捕获",
        xaxis_title="风险分桶",
        yaxis={"title": "Lift 值"},
        yaxis2={"title": "累计坏样本捕获率", "overlaying": "y", "side": "right"},
    )
    return style_bank_figure(figure)


def build_feature_psi_figure(feature_psi_summary: pd.DataFrame, top_n: int = 15) -> go.Figure:
    display_df = feature_psi_summary.head(top_n).copy()
    display_df["stability_level_cn"] = display_df["stability_level"].map(
        {"Stable": "稳定", "Monitor": "关注", "Unstable": "预警"}
    ).fillna(display_df["stability_level"])
    figure = px.bar(
        display_df,
        x="feature",
        y="psi",
        color="stability_level_cn",
        color_discrete_map={
            "稳定": BANK_COLORS["green"],
            "关注": BANK_COLORS["gold"],
            "预警": BANK_COLORS["red"],
        },
        title="变量级 PSI 稳定性监控",
    )
    figure.add_hline(y=0.10, line_dash="dash", line_color=BANK_COLORS["gold"])
    figure.add_hline(y=0.25, line_dash="dash", line_color=BANK_COLORS["red"])
    figure.update_layout(xaxis_title="", yaxis_title="PSI")
    return style_bank_figure(figure)


def build_drift_summary_figure(drift_summary: pd.DataFrame, top_n: int = 15) -> go.Figure:
    display_df = drift_summary.head(top_n).copy()
    display_df["drift_flag"] = display_df["drift_detected"].map({True: "发生漂移", False: "稳定"})
    figure = px.bar(
        display_df,
        x="feature",
        y="drift_score",
        color="drift_flag",
        color_discrete_map={"发生漂移": BANK_COLORS["red"], "稳定": BANK_COLORS["navy"]},
        title="Evidently 漂移检测结果",
    )
    figure.update_layout(xaxis_title="", yaxis_title="漂移检验值")
    return style_bank_figure(figure)


def build_quality_overview_figure(quality_overview_df: pd.DataFrame) -> go.Figure:
    display_df = quality_overview_df.copy()
    if "dataset_name" in display_df.columns:
        display_df["dataset_name"] = display_df["dataset_name"].replace({"train_input": "训练集输入", "test_input": "测试集输入"})
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=display_df["dataset_name"],
            y=display_df["passed_checks"],
            name="通过检查",
            marker_color=BANK_COLORS["green"],
        )
    )
    figure.add_trace(
        go.Bar(
            x=display_df["dataset_name"],
            y=display_df["failed_checks"],
            name="失败检查",
            marker_color=BANK_COLORS["red"],
        )
    )
    figure.update_layout(
        title="Great Expectations 数据质量校验概览",
        xaxis_title="数据集",
        yaxis_title="检查数量",
        barmode="stack",
    )
    return style_bank_figure(figure)


def build_single_customer_contribution_figure(contribution_table: pd.DataFrame, top_n: int = 12) -> go.Figure:
    display_df = contribution_table.head(top_n).copy()
    figure = px.bar(
        display_df,
        x="feature",
        y="points",
        color="points",
        color_continuous_scale=[BANK_COLORS["red"], BANK_COLORS["sand"], BANK_COLORS["green"]],
        title="单客户评分贡献拆解",
    )
    figure.update_layout(xaxis_title="", yaxis_title="分值贡献", coloraxis_showscale=False)
    return style_bank_figure(figure)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def generate_synthetic_credit_data(
    n_samples: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    age = np.clip(np.round(rng.normal(36, 8.5, n_samples)), 21, 60)
    monthly_income = np.clip(rng.lognormal(np.log(15000), 0.45, n_samples), 4000, 65000)
    employment_years = np.clip(np.round(age - rng.normal(23, 4.5, n_samples)), 0, 30)
    credit_history_years = np.clip(np.round(age - rng.normal(24, 5.0, n_samples), 1), 1, 32)
    debt_to_income = np.clip(rng.beta(2.2, 4.0, n_samples) * 100, 5, 95)
    utilization_rate = np.clip(rng.beta(2.0, 2.8, n_samples) * 100, 1, 100)
    recent_inquiries_6m = np.clip(rng.poisson(1.6, n_samples), 0, 8)
    delinquency_2y = np.clip(rng.poisson(0.35, n_samples), 0, 5)
    open_accounts = np.clip(np.round(rng.normal(7, 2.5, n_samples)), 1, 18)
    existing_loans = np.clip(rng.poisson(1.4, n_samples), 0, 6)
    loan_amount = np.clip(
        monthly_income * rng.uniform(2.5, 10.0, n_samples) + rng.normal(0, 18000, n_samples),
        5000,
        300000,
    )

    loan_term = rng.choice(["12m", "24m", "36m"], size=n_samples, p=[0.24, 0.38, 0.38])
    education_level = rng.choice(
        ["high_school", "bachelor", "master_plus"],
        size=n_samples,
        p=[0.38, 0.49, 0.13],
    )
    residence_status = rng.choice(
        ["rent", "mortgage", "own", "family"],
        size=n_samples,
        p=[0.34, 0.29, 0.19, 0.18],
    )
    application_channel = rng.choice(
        ["app", "branch", "partner"],
        size=n_samples,
        p=[0.54, 0.22, 0.24],
    )
    region_tier = rng.choice(
        ["tier_1", "tier_2", "tier_3"],
        size=n_samples,
        p=[0.25, 0.43, 0.32],
    )
    income_stability = rng.choice(
        ["stable", "moderate", "volatile"],
        size=n_samples,
        p=[0.47, 0.36, 0.17],
    )

    loan_to_income = loan_amount / np.maximum(monthly_income, 1)

    term_effect = np.select(
        [loan_term == "36m", loan_term == "24m"],
        [0.34, 0.12],
        default=-0.10,
    )
    education_effect = np.select(
        [education_level == "high_school", education_level == "master_plus"],
        [0.16, -0.12],
        default=0.0,
    )
    residence_effect = np.select(
        [residence_status == "rent", residence_status == "mortgage", residence_status == "family"],
        [0.24, -0.04, 0.08],
        default=-0.15,
    )
    channel_effect = np.select(
        [application_channel == "partner", application_channel == "app"],
        [0.20, 0.05],
        default=-0.08,
    )
    region_effect = np.select(
        [region_tier == "tier_3", region_tier == "tier_1"],
        [0.16, -0.10],
        default=0.0,
    )
    stability_effect = np.select(
        [income_stability == "volatile", income_stability == "stable"],
        [0.28, -0.12],
        default=0.02,
    )

    logit = (
        -2.05
        + 1.18 * ((debt_to_income - 35) / 20)
        + 1.08 * ((utilization_rate - 45) / 25)
        + 0.52 * delinquency_2y
        + 0.18 * recent_inquiries_6m
        + 0.12 * existing_loans
        + 0.16 * ((loan_to_income - 6) / 3)
        + term_effect
        + education_effect
        + residence_effect
        + channel_effect
        + region_effect
        + stability_effect
        - 0.26 * np.log1p(monthly_income / 5000)
        - 0.05 * employment_years
        - 0.04 * credit_history_years
        - 0.03 * ((age - 35) / 5)
        + rng.normal(0, 0.42, n_samples)
    )
    default_probability = _sigmoid(logit)
    target = rng.binomial(1, default_probability)

    df = pd.DataFrame(
        {
            "age": age.astype(int),
            "monthly_income": np.round(monthly_income, 0),
            "employment_years": employment_years.astype(int),
            "credit_history_years": credit_history_years,
            "debt_to_income": np.round(debt_to_income, 2),
            "utilization_rate": np.round(utilization_rate, 2),
            "recent_inquiries_6m": recent_inquiries_6m.astype(int),
            "delinquency_2y": delinquency_2y.astype(int),
            "open_accounts": open_accounts.astype(int),
            "existing_loans": existing_loans.astype(int),
            "loan_amount": np.round(loan_amount, 0),
            "loan_term": loan_term,
            "education_level": education_level,
            "residence_status": residence_status,
            "application_channel": application_channel,
            "region_tier": region_tier,
            "income_stability": income_stability,
            DEFAULT_TARGET: target.astype(int),
        }
    )

    missing_ratio_map = {
        "monthly_income": 0.03,
        "employment_years": 0.04,
        "credit_history_years": 0.03,
        "debt_to_income": 0.05,
        "utilization_rate": 0.04,
        "loan_amount": 0.03,
        "education_level": 0.02,
        "residence_status": 0.03,
        "income_stability": 0.03,
    }
    for column, ratio in missing_ratio_map.items():
        missing_count = max(1, int(n_samples * ratio))
        missing_index = rng.choice(df.index.to_numpy(), size=missing_count, replace=False)
        df.loc[missing_index, column] = np.nan

    return df


def load_sample_data(
    file_path: Optional[str | Path] = None,
    n_samples: int = 5000,
    random_state: int = 42,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    output_path = ensure_output_dir(output_dir)

    if file_path:
        path = Path(file_path)
        if path.exists():
            return pd.read_csv(path)

    df = generate_synthetic_credit_data(n_samples=n_samples, random_state=random_state)
    df.to_csv(output_path / "sample_credit_data.csv", index=False)
    if file_path:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


def ensure_example_csv(
    file_path: str | Path = DEFAULT_EXAMPLE_CSV,
    n_samples: int = 5000,
    random_state: int = 42,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    path = Path(file_path)
    if path.exists():
        return path

    load_sample_data(
        file_path=path,
        n_samples=n_samples,
        random_state=random_state,
        output_dir=output_dir,
    )
    return path
