from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


INPUT_PATH = Path(r"C:\Users\USER\Documents\messy data.txt")
OUTPUT_DIR = Path(__file__).resolve().parent / "messy_sales_analysis_output"
DATA_DIR = OUTPUT_DIR / "data"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_DIR = OUTPUT_DIR / "reports"

COLUMN_MAP = {
    "date": "date",
    "product": "product",
    "region": "region",
    "sales_ngn": "sales_ngn",
    "quantity": "quantity",
    "customer_type": "customer_type",
    "payment_method": "payment_method",
    "satisfaction_rating": "satisfaction_rating",
}

BUSINESS_COLUMNS = [
    "date",
    "product",
    "region",
    "sales_ngn",
    "quantity",
    "customer_type",
    "payment_method",
    "satisfaction_rating",
]


def read_messy_csv(path: Path) -> tuple[pd.DataFrame, str, str]:
    for encoding in ["utf-16", "utf-8-sig", "utf-8", "cp1252"]:
        for sep in ["\t", ",", ";", "|"]:
            try:
                df = pd.read_csv(path, encoding=encoding, sep=sep)
                normalized = {str(c).strip().lower().replace(" ", "_") for c in df.columns}
                if {"date", "product", "region", "sales_ngn"}.issubset(normalized):
                    return df, encoding, sep
            except Exception:
                continue
    raise RuntimeError(f"Could not read {path} as a delimited text file.")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    return out


def clean_category(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"^[\"']+|[\"']+$", "", regex=True)
        .str.strip()
        .str.title()
    )


def parse_dates(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    parsed = pd.to_datetime(text, format="%m/%d/%Y", errors="coerce")

    for fmt in ["%b %d %Y", "%B %d %Y", "%Y-%m-%d", "%d %b %Y", "%d %B %Y"]:
        mask = parsed.isna() & text.notna()
        if not mask.any():
            break
        alt = pd.to_datetime(text[mask], format=fmt, errors="coerce")
        parsed.loc[mask] = alt

    return parsed


def clean_sales(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    text = series.astype("string").str.strip()
    numeric_text = text.str.replace(r"[^0-9.\-]", "", regex=True)
    numeric_text = numeric_text.replace({"": pd.NA, "-": pd.NA, ".": pd.NA})
    numeric = pd.to_numeric(numeric_text, errors="coerce")

    invalid = text.notna() & (numeric.isna() | (numeric <= 0))
    cleaned = numeric.where(~invalid).round(2)
    return cleaned, invalid


def clean_quantity(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(series.astype("string").str.strip(), errors="coerce")
    non_integer = numeric.notna() & (numeric % 1 != 0)
    invalid = numeric.isna() | (numeric <= 0) | non_integer
    cleaned = numeric.where(~invalid).astype("Int64")
    return cleaned, invalid


def clean_rating(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(series.astype("string").str.strip(), errors="coerce")
    invalid_text = series.astype("string").str.strip().notna() & numeric.isna()
    cleaned = numeric.where(~invalid_text)
    return cleaned, invalid_text


def add_flags(df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    flags = pd.Series([[] for _ in range(len(df))], index=df.index, dtype=object)

    def add(mask: pd.Series, label: str) -> None:
        if mask.any():
            for idx in df.index[mask.fillna(False)]:
                flags.loc[idx] = flags.loc[idx] + [label]

    add(df["date"].isna() & raw_df["date"].astype("string").str.strip().notna(), "invalid_date")
    add(raw_df["date"].astype("string").str.strip().isna(), "missing_date")
    add(df["product"].isna(), "missing_product")
    add(df["region"].isna(), "missing_region")
    add(df["sales_ngn"].isna() & raw_df["sales_ngn"].astype("string").str.strip().notna(), "invalid_sales_ngn")
    add(raw_df["sales_ngn"].astype("string").str.strip().isna(), "missing_sales_ngn")
    add(df["quantity"].isna() & raw_df["quantity"].astype("string").str.strip().notna(), "invalid_quantity")
    add(raw_df["quantity"].astype("string").str.strip().isna(), "missing_quantity")
    add(df["customer_type"].isna(), "missing_customer_type")
    add(df["payment_method"].isna(), "missing_payment_method")
    add(df["satisfaction_rating"].isna() & raw_df["satisfaction_rating"].astype("string").str.strip().notna(), "invalid_satisfaction_rating")
    add(raw_df["satisfaction_rating"].astype("string").str.strip().isna(), "missing_satisfaction_rating")
    add(df["satisfaction_rating"].notna() & ((df["satisfaction_rating"] < 1) | (df["satisfaction_rating"] > 5)), "satisfaction_rating_outside_1_to_5")

    dup_all = df[BUSINESS_COLUMNS].duplicated(keep=False)
    dup_extra = df[BUSINESS_COLUMNS].duplicated(keep="first")
    add(dup_all, "exact_duplicate_row")
    add(dup_extra, "duplicate_extra_row")

    df["quality_flags"] = flags.map(lambda x: ";".join(x) if x else "")
    df["is_exact_duplicate"] = dup_all.fillna(False)
    df["is_duplicate_extra"] = dup_extra.fillna(False)

    critical_invalid = (
        df["date"].isna()
        | df["product"].isna()
        | df["region"].isna()
        | df["sales_ngn"].isna()
        | df["quantity"].isna()
        | df["customer_type"].isna()
        | df["payment_method"].isna()
        | df["is_duplicate_extra"]
    )
    df["is_valid_for_analysis"] = ~critical_invalid.fillna(False)
    return df


def build_group_summary(df: pd.DataFrame, key: str) -> pd.DataFrame:
    grouped = (
        df.groupby(key, dropna=False)
        .agg(
            transactions=("sales_ngn", "size"),
            total_reported_sales_ngn=("sales_ngn", "sum"),
            total_units_sold=("quantity", "sum"),
            avg_reported_sales_ngn=("sales_ngn", "mean"),
            avg_quantity=("quantity", "mean"),
        )
        .reset_index()
    )
    total_sales = grouped["total_reported_sales_ngn"].sum()
    grouped["share_of_reported_sales_pct"] = np.where(
        total_sales == 0,
        np.nan,
        grouped["total_reported_sales_ngn"] / total_sales * 100,
    )
    return grouped.sort_values("total_reported_sales_ngn", ascending=False)


def fmt_ngn(value: float) -> str:
    if pd.isna(value):
        return "NA"
    return f"NGN {value:,.0f}"


def fmt_pct(value: float) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.1f}%"


def write_charts(monthly: pd.DataFrame, product: pd.DataFrame, region: pd.DataFrame, chart_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    formatter = plt.FuncFormatter(lambda x, _: f"{x/1_000_000:.1f}M")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    monthly_sorted = monthly.sort_values("sale_month")
    sns.barplot(
        data=monthly_sorted,
        x="sale_month",
        y="total_reported_sales_ngn",
        color="#4C78A8",
        ax=axes[0],
    )
    axes[0].set_title("Reported sales by month")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Reported sales (NGN)")
    axes[0].yaxis.set_major_formatter(formatter)
    axes[0].tick_params(axis="x", rotation=45)

    product_sorted = product.sort_values("total_reported_sales_ngn", ascending=True)
    sns.barplot(
        data=product_sorted,
        x="total_reported_sales_ngn",
        y="product",
        color="#F58518",
        ax=axes[1],
    )
    axes[1].set_title("Reported sales by product")
    axes[1].set_xlabel("Reported sales (NGN)")
    axes[1].set_ylabel("")
    axes[1].xaxis.set_major_formatter(formatter)

    region_sorted = region.sort_values("total_reported_sales_ngn", ascending=True)
    sns.barplot(
        data=region_sorted,
        x="total_reported_sales_ngn",
        y="region",
        color="#54A24B",
        ax=axes[2],
    )
    axes[2].set_title("Reported sales by region")
    axes[2].set_xlabel("Reported sales (NGN)")
    axes[2].set_ylabel("")
    axes[2].xaxis.set_major_formatter(formatter)

    fig.suptitle("Messy sales data: cleaned EDA dashboard", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    for directory in [DATA_DIR, CHART_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    raw_df, encoding_used, delimiter_used = read_messy_csv(INPUT_PATH)
    delimiter_label = "tab" if delimiter_used == "\t" else delimiter_used
    raw_df = normalize_columns(raw_df)

    missing_required = {"date", "product", "region", "sales_ngn", "quantity", "customer_type", "payment_method", "satisfaction_rating"}
    absent = missing_required - set(raw_df.columns)
    if absent:
        raise RuntimeError(f"Missing expected columns after normalization: {sorted(absent)}")

    df = raw_df.copy()
    df["source_row_number"] = df.index + 2

    df["date"] = parse_dates(raw_df["date"])
    for col in ["product", "region", "customer_type", "payment_method"]:
        df[col] = clean_category(raw_df[col])

    df["sales_ngn"], _ = clean_sales(raw_df["sales_ngn"])
    df["quantity"], _ = clean_quantity(raw_df["quantity"])
    df["satisfaction_rating"], _ = clean_rating(raw_df["satisfaction_rating"])

    df = add_flags(df, raw_df)
    df["sale_month"] = df["date"].dt.to_period("M").astype("string")

    cleaned_path = DATA_DIR / "messy_sales_cleaned.csv"
    df.to_csv(cleaned_path, index=False)

    analysis_df = df.loc[df["is_valid_for_analysis"]].copy()
    analysis_df["sale_month"] = analysis_df["sale_month"].astype(str)

    monthly = build_group_summary(analysis_df, "sale_month").rename(columns={"sale_month": "month"})
    monthly = monthly.rename(columns={"month": "sale_month"})
    monthly = monthly.sort_values("sale_month")
    product = build_group_summary(analysis_df, "product")
    region = build_group_summary(analysis_df, "region")

    monthly.to_csv(DATA_DIR / "monthly_summary.csv", index=False)
    product.to_csv(DATA_DIR / "product_summary.csv", index=False)
    region.to_csv(DATA_DIR / "region_summary.csv", index=False)

    quality_counts = df["quality_flags"].str.split(";").explode().value_counts()
    quality_counts = quality_counts[quality_counts.index != ""].rename_axis("issue").reset_index(name="rows_affected")
    quality_counts.to_csv(DATA_DIR / "data_quality_summary.csv", index=False)

    issue_records = []
    for idx, flags in df["quality_flags"].items():
        if not flags:
            continue
        for flag in flags.split(";"):
            column = flag.replace("missing_", "").replace("invalid_", "").replace("exact_duplicate_row", "business_columns").replace("duplicate_extra_row", "business_columns").replace("satisfaction_rating_outside_1_to_5", "satisfaction_rating")
            issue_records.append(
                {
                    "source_row_number": int(df.loc[idx, "source_row_number"]),
                    "issue": flag,
                    "column": column,
                    "raw_value": str(raw_df.loc[idx, column]) if column in raw_df.columns else "",
                }
            )
    pd.DataFrame(issue_records).to_csv(DATA_DIR / "data_quality_issues.csv", index=False)

    chart_path = CHART_DIR / "sales_analysis_dashboard.png"
    write_charts(monthly, product, region, chart_path)

    total_reported_sales = float(analysis_df["sales_ngn"].sum())
    total_units = float(analysis_df["quantity"].sum())
    transaction_count = int(len(analysis_df))
    date_min = analysis_df["date"].min()
    date_max = analysis_df["date"].max()
    satisfaction_valid = analysis_df["satisfaction_rating"].dropna()
    satisfaction_mean = float(satisfaction_valid.mean()) if len(satisfaction_valid) else np.nan
    satisfaction_missing = int(analysis_df["satisfaction_rating"].isna().sum())
    satisfaction_counts = analysis_df["satisfaction_rating"].value_counts().sort_index()
    satisfaction_distribution = ", ".join(f"{int(k)}:{int(v)}" for k, v in satisfaction_counts.items()) if len(satisfaction_counts) else "none"
    satisfaction_outside_1_5 = int(((analysis_df["satisfaction_rating"] < 1) | (analysis_df["satisfaction_rating"] > 5)).sum())

    duplicate_extra = df.loc[df["is_duplicate_extra"]]
    duplicate_extra_sales = float(duplicate_extra["sales_ngn"].sum()) if len(duplicate_extra) else 0.0
    duplicate_extra_units = float(duplicate_extra["quantity"].sum()) if len(duplicate_extra) else 0.0

    validation_rows = [
        {"check": "raw_rows_equal_cleaned_rows", "result": "PASS" if len(raw_df) == len(df) else "FAIL", "detail": f"raw={len(raw_df)}, cleaned={len(df)}"},
        {"check": "analysis_sales_all_present", "result": "PASS" if analysis_df["sales_ngn"].notna().all() else "FAIL", "detail": f"missing={int(analysis_df['sales_ngn'].isna().sum())}"},
        {"check": "analysis_quantity_positive_integer", "result": "PASS" if ((analysis_df["quantity"] > 0) & (analysis_df["quantity"] % 1 == 0)).all() else "FAIL", "detail": f"rows={len(analysis_df)}"},
        {"check": "analysis_dates_valid", "result": "PASS" if analysis_df["date"].notna().all() else "FAIL", "detail": f"date_range={date_min.date()} to {date_max.date()}"},
        {"check": "analysis_no_duplicate_extra", "result": "PASS" if not analysis_df["is_duplicate_extra"].any() else "FAIL", "detail": f"duplicate_extra_rows={int(analysis_df['is_duplicate_extra'].sum())}"},
        {"check": "monthly_total_matches_analysis", "result": "PASS" if abs(monthly['total_reported_sales_ngn'].sum() - total_reported_sales) < 0.01 else "FAIL", "detail": f"monthly_sum={monthly['total_reported_sales_ngn'].sum():.2f}, analysis_sum={total_reported_sales:.2f}"},
        {"check": "product_total_matches_analysis", "result": "PASS" if abs(product['total_reported_sales_ngn'].sum() - total_reported_sales) < 0.01 else "FAIL", "detail": f"product_sum={product['total_reported_sales_ngn'].sum():.2f}, analysis_sum={total_reported_sales:.2f}"},
        {"check": "region_total_matches_analysis", "result": "PASS" if abs(region['total_reported_sales_ngn'].sum() - total_reported_sales) < 0.01 else "FAIL", "detail": f"region_sum={region['total_reported_sales_ngn'].sum():.2f}, analysis_sum={total_reported_sales:.2f}"},
    ]
    validation_df = pd.DataFrame(validation_rows)
    validation_df.to_csv(DATA_DIR / "validation_report.csv", index=False)
    overall_validation = "PASS" if (validation_df["result"] == "PASS").all() else "FAIL"

    top_product = product.iloc[0]
    top_region = region.iloc[0]
    best_month = monthly.loc[monthly["total_reported_sales_ngn"].idxmax()]
    worst_month = monthly.loc[monthly["total_reported_sales_ngn"].idxmin()]

    report_lines = [
        "# Messy Sales Data Analysis Report",
        "",
        "## 1. Source and method",
        f"- Source file: `{INPUT_PATH}`",
        f"- Encoding detected: `{encoding_used}`",
        f"- Delimiter detected: `{delimiter_label}`",
        f"- Reproducible script: `{Path(__file__).name}`",
        "- Tools used: Python, pandas, numpy, matplotlib, seaborn.",
        "",
        "## 2. Data understanding",
        f"- Raw rows read: **{len(raw_df)}**",
        f"- Columns: {', '.join(raw_df.columns)}",
        f"- Analysis rows after cleaning/exclusions: **{transaction_count}**",
        f"- Date range in analysis set: **{date_min.date()} to {date_max.date()}**",
        "",
        "## 3. Data quality findings",
        "- Mixed date formats were present, including numeric month/day/year values and month-name values such as `Jan 06 2026`.",
        "- `Sales_NGN` contained currency-like symbols, commas, quotes, and one missing value.",
        "- `Quantity` contained zero and negative values that are not valid for sold-unit analysis.",
        "- Categorical fields contained inconsistent case and whitespace.",
        "- At least one exact duplicate business row was present; duplicate extras were excluded from headline totals to avoid double counting.",
        "",
        "### Quality issue counts",
        "",
        "| Issue | Rows affected |",
        "|---|---:|",
    ]
    for _, row in quality_counts.iterrows():
        report_lines.append(f"| {row['issue']} | {int(row['rows_affected'])} |")

    report_lines += [
        "",
        "## 4. Cleaning rules applied",
        "- Standardized column names to lowercase snake_case.",
        "- Trimmed whitespace and normalized categorical values to title case.",
        "- Parsed dates using month/day/year for numeric dates and month-name formats where required.",
        "- Converted `Sales_NGN` to numeric NGN after removing non-numeric symbols; non-positive or unparseable sales were excluded from analysis.",
        "- Converted `Quantity` to positive integers; zero, negative, missing, or non-integer quantities were excluded from analysis.",
        "- Kept satisfaction rating as numeric where possible; missing ratings were allowed for sales analysis but counted separately.",
        "- Excluded exact duplicate extra rows from headline totals while preserving them in the cleaned file with flags.",
        "",
        "## 5. EDA results",
        f"- Total reported sales amount: **{fmt_ngn(total_reported_sales)}**",
        f"- Total units sold: **{total_units:,.0f}**",
        f"- Transactions analyzed: **{transaction_count}**",
        f"- Average reported sales per transaction: **{fmt_ngn(total_reported_sales / transaction_count) if transaction_count else 'NA'}**",
        f"- Average quantity per transaction: **{(total_units / transaction_count):.2f}**" if transaction_count else "- Average quantity per transaction: NA",
        f"- Satisfaction rating mean (non-missing, scale undocumented): **{satisfaction_mean:.2f}**" if not pd.isna(satisfaction_mean) else "- Satisfaction rating mean (non-missing, scale undocumented): NA",
        f"- Satisfaction rating distribution (non-missing): **{satisfaction_distribution}**",
        f"- Ratings outside 1-5 in analysis set: **{satisfaction_outside_1_5}**",
        f"- Missing satisfaction ratings in analysis set: **{satisfaction_missing}**",
        "",
        "### Top product by reported sales",
        f"- {top_product['product']}: {fmt_ngn(top_product['total_reported_sales_ngn'])} across {int(top_product['transactions'])} transactions ({fmt_pct(top_product['share_of_reported_sales_pct'])} of reported sales).",
        "",
        "### Top region by reported sales",
        f"- {top_region['region']}: {fmt_ngn(top_region['total_reported_sales_ngn'])} across {int(top_region['transactions'])} transactions ({fmt_pct(top_region['share_of_reported_sales_pct'])} of reported sales).",
        "",
        "### Monthly pattern",
        f"- Highest reported-sales month: **{best_month['sale_month']}** with {fmt_ngn(best_month['total_reported_sales_ngn'])}.",
        f"- Lowest reported-sales month: **{worst_month['sale_month']}** with {fmt_ngn(worst_month['total_reported_sales_ngn'])}.",
        "",
        "## 6. Validation",
        f"- Overall validation status: **{overall_validation}**",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for _, row in validation_df.iterrows():
        report_lines.append(f"| {row['check']} | {row['result']} | {row['detail']} |")

    report_lines += [
        "",
        "## 7. Insights",
        f"1. {top_product['product']} is the largest contributor to reported sales, accounting for {fmt_pct(top_product['share_of_reported_sales_pct'])} of the cleaned total.",
        f"2. {top_region['region']} is the strongest region by reported sales, contributing {fmt_pct(top_region['share_of_reported_sales_pct'])} of the cleaned total.",
        f"3. Reported sales were highest in {best_month['sale_month']} and lowest in {worst_month['sale_month']}; this should be interpreted cautiously because the period contains uneven transaction counts and possible date-entry issues.",
        f"4. Duplicate-extra rows would add {fmt_ngn(duplicate_extra_sales)} and {duplicate_extra_units:,.0f} units if confirmed as legitimate separate transactions.",
        "5. The dataset should not be used for precise revenue forecasting until the meaning of `Sales_NGN` is confirmed: the file does not state whether it is unit price or total sales, and it is not consistently multiplied by `Quantity` in the source.",
        "",
        "## 8. Limitations",
        "- No transaction ID exists, so exact duplicates cannot be definitively classified as accidental or legitimate.",
        "- `Sales_NGN` is treated as the reported sales amount; it is not multiplied by `Quantity` because the source does not define the field as a unit price.",
        "- Satisfaction rating scale is not documented; one rating outside the common 1-5 range was flagged rather than silently corrected.",
        "- Date values required format assumptions for ambiguous numeric dates; month/day/year was used because it is the only format consistent with values such as `1/14/2026`.",
        "",
        "## 9. Output files",
        f"- Cleaned dataset: `{cleaned_path}`",
        f"- Monthly summary: `{DATA_DIR / 'monthly_summary.csv'}`",
        f"- Product summary: `{DATA_DIR / 'product_summary.csv'}`",
        f"- Region summary: `{DATA_DIR / 'region_summary.csv'}`",
        f"- Data quality summary: `{DATA_DIR / 'data_quality_summary.csv'}`",
        f"- Data quality issues: `{DATA_DIR / 'data_quality_issues.csv'}`",
        f"- Validation report: `{DATA_DIR / 'validation_report.csv'}`",
        f"- Dashboard chart: `{chart_path}`",
        "",
    ]

    report_path = REPORT_DIR / "messy_sales_analysis_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Encoding used: {encoding_used}")
    print(f"Raw rows: {len(raw_df)}")
    print(f"Analysis rows: {transaction_count}")
    print(f"Total reported sales: {fmt_ngn(total_reported_sales)}")
    print(f"Validation: {overall_validation}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
