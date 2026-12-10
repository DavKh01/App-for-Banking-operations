"""Early Loan Closure Detection & Risk Analysis (AML) - independent page."""
from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import streamlit as st

from data_loader import DataLoader, LoadOptions
from storage import Dataset, date_col_expr
from utils import download_dataframe


COLS = {
    "contract_no": ["Պայմ․ համար", "Պայմ. համար", "Պայմանագրի համար", "Պայմանագիր համար"],
    "branch": ["Մասնաճյուղ"],
    "name": ["Անվանում", "Անուն"],
    "customer_id": ["Փաստ. համար", "Փաստաթղթի համար", "ID", "Հաճախորդի համար"],
    "principal_balance": ["Պայմ. մնացորդ"],
    "interest_balance": ["Տոկոսի մնացորդ"],
    "fee_balance": ["Վարձ. մնացորդ"],
    "amount": ["Գումար"],
    "currency": ["Արժույթ"],
    "note": ["Նշումներ"],
    "disbursement_date": ["Տրամ. օր", "Տրամադրման օր", "Տրամադրության օր"],
    "payment_date": ["Վճարման ամսաթիվ"],
    "maturity_date": ["Մարման ամսաթիվ"],
    "closure_date": ["Փակման օր", "Փակման ամսաթիվ"],
    "transaction_date": ["Գործ. ամսաթիվ", "Գործարքի ամսաթիվ"],
    "country": ["Երկիր"],
    "region": ["Մարզ"],
    "district": ["Շրջան"],
    "address": ["Հասցե"],
    "res_country": ["Բնակ. երկիր"],
    "res_region": ["Բնակ. մարզ"],
    "res_district": ["Բնակ. շրջան"],
    "res_address": ["Բնակ. հասցե"],
    "email": ["Էլ. հասցե"],
    "phone": ["Բջջ. հեռախոս"],
    "product": ["Պրոդուկտ"],
    "reserve_rate": ["Պահուստի տոկոս"],
    "risk_class": ["Ռիսկի դասիչ"],
    "external_code": ["Արտաքին կոդ"],
    "cb_external_code": ["ԿԲ արտաքին կոդ"],
    "interest_rate": ["Տոկոս"],
    "rent_rate": ["Վարձ. տոկոս"],
    "annual_effective_rate": ["Տարեկան փաստացի տոկոսադրույք"],
    "interest_account": ["Տոկոսի հաշիվ"],
    "rent_account": ["Վարձ. հաշիվ"],
    "contract_account": ["Պայմ. հաշիվ"],
    "sector": ["Ոլորտ"],
    "principal_base_ccy": ["Մնացորդ հիմն․ արժույթով"],
    "interest_base_ccy": ["Տոկոսի մն. հիմն․ արժույթով"],
    "fee_base_ccy": ["Վարձ․ մն․ հիմն․ արժ․"],
    "written_off_balance": ["Դուրս գրված մնացորդ"],
    "written_off_base_ccy": ["Դուրս գրված մնացորդ հիմն. արժ."],
    "seizure_date": ["Բռնագանձման ամսաթիվ"],
    "notice_date": ["Ծանուցման ամսաթիվ"],
    "notice_note": ["Ծանուցման նշումներ"],
    "responsible": ["Պատասխանատու"],
    "code": ["Կոդ"],
    "last_tx_date": ["Վերջին գործարքի ամսաթիվ"],
    "risk_group": ["Ռիսկի խումբ"],
    "terms_review": ["Պայմանների վերանայում"],
    "probation_end": ["Փորձաշրջանի ավարտի ամսաթիվ"],
    "improvement_count": ["Բարելավումների քանակ"],
}


def _find_col(df_cols: List[str], candidates: List[str]) -> Optional[str]:
    col_map = {c.strip().lower(): c for c in df_cols}
    for cand in candidates:
        key = cand.strip().lower()
        if key in col_map:
            return col_map[key]
    for cand in candidates:
        key = cand.strip().lower()
        for k, orig in col_map.items():
            if key == k or key in k or k in key:
                return orig
    return None


def _num_from_str(col: str) -> pl.Expr:
    return (
        pl.col(col).cast(pl.String, strict=False)
        .str.replace_all(",", "")
        .str.replace_all(" ", "")
        .str.replace_all("\u00a0", "")
        .cast(pl.Float64, strict=False)
    )


def early_loan_closure_page():
    st.header("Early Loan Closure Detection & Risk Analysis (AML)")
    st.caption("Այս էջը անկախ է մնացած էջերից։ Վերբեռնեք վարկային Excel ֆայլը՝ վերլուծությունը կատարելու համար։")

    uploaded = st.file_uploader("Upload loan Excel file (.xlsx/.xls)", type=["xlsx", "xls"], key="elc_uploader")
    if not uploaded:
        st.info("Խնդրում ենք վերբեռնել Excel ֆայլը։")
        return

    with st.expander("Loading options", expanded=False):
        try:
            sheets = DataLoader.excel_sheets(uploaded)
            uploaded.seek(0)
            sheet_name = st.selectbox("Excel sheet", sheets, key="elc_sheet")
        except Exception as exc:
            st.warning(f"Could not read sheet names: {exc}")
            sheet_name = 0
        load_as_text = st.checkbox("Load everything as text", value=False, key="elc_text")

    if st.button("Load & Analyze", type="primary", key="elc_run"):
        try:
            uploaded.seek(0)
            opts = LoadOptions(
                delimiter=",", encoding="utf-8", decimal=".", thousands=None,
                sheet_name=sheet_name, header=0, skiprows=0, nrows=None, load_as_text=load_as_text,
            )
            ds: Dataset = DataLoader.load(uploaded.getvalue(), uploaded.name, opts)
        except Exception as exc:
            st.error(f"Loading failed: {exc}")
            return
        st.session_state["elc_ds"] = ds
        if "elc_export_date" not in st.session_state:
            st.session_state["elc_export_date"] = date.today()

    ds = st.session_state.get("elc_ds")
    if ds is None:
        return
    export_dt = st.session_state.get("elc_export_date", date.today())

    cols = list(ds.columns)
    cmap: Dict[str, Optional[str]] = {}
    for key, candidates in COLS.items():
        cmap[key] = _find_col(cols, candidates)

    try:
        result = _run_analysis(ds, cmap, export_dt)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        import traceback
        st.code(traceback.format_exc())
        return

    _render_results(result, cmap, export_dt)


def _run_analysis(ds: Dataset, cmap: Dict[str, Optional[str]], export_dt: date) -> Dict[str, Any]:
    lf = ds.lazy()
    schema_names = list(ds.columns)

    exprs = []
    for key in ["disbursement_date", "maturity_date", "closure_date", "last_tx_date", "payment_date", "transaction_date"]:
        c = cmap.get(key)
        if c and c in schema_names:
            exprs.append(date_col_expr(c).alias(f"__{key}"))
    for key in ["amount", "principal_balance", "interest_balance", "fee_balance"]:
        c = cmap.get(key)
        if c and c in schema_names:
            exprs.append(_num_from_str(c).alias(f"__{key}"))
    if exprs:
        lf = lf.with_columns(exprs)

    df = lf.collect()
    export_dt_pl = pl.lit(export_dt).cast(pl.Date)
    out = df.clone()

    closed_expr = pl.lit(False)
    if "__closure_date" in out.columns:
        closed_expr = closed_expr | pl.col("__closure_date").is_not_null()
    if "__principal_balance" in out.columns:
        closed_expr = closed_expr | (pl.col("__principal_balance").is_not_null() & (pl.col("__principal_balance").abs() < 1e-9))
    out = out.with_columns(closed_expr.alias("__is_closed"))

    if "__disbursement_date" in out.columns and "__maturity_date" in out.columns:
        out = out.with_columns((pl.col("__maturity_date") - pl.col("__disbursement_date")).dt.total_days().alias("__contractual_days"))
    else:
        out = out.with_columns(pl.lit(None).cast(pl.Int64).alias("__contractual_days"))

    if "__disbursement_date" in out.columns:
        out = out.with_columns(
            pl.when(pl.col("__is_closed") & pl.col("__closure_date").is_not_null())
            .then((pl.col("__closure_date") - pl.col("__disbursement_date")).dt.total_days())
            .otherwise((export_dt_pl - pl.col("__disbursement_date")).dt.total_days())
            .alias("__actual_days")
        )
    else:
        out = out.with_columns(pl.lit(None).cast(pl.Int64).alias("__actual_days"))

    out = out.with_columns(
        pl.when((pl.col("__contractual_days").is_not_null()) & (pl.col("__contractual_days") > 0))
        .then(pl.col("__actual_days") / pl.col("__contractual_days"))
        .otherwise(None)
        .alias("__elapsed_ratio")
    )

    out = out.with_columns(
        pl.when(pl.col("__is_closed") & pl.col("__contractual_days").is_not_null() & pl.col("__actual_days").is_not_null())
        .then(pl.col("__contractual_days") - pl.col("__actual_days"))
        .otherwise(None)
        .alias("__days_saved")
    )

    if "__closure_date" in out.columns and "__maturity_date" in out.columns and "__disbursement_date" in out.columns:
        out = out.with_columns(
            (
                pl.col("__is_closed") & pl.col("__closure_date").is_not_null() & pl.col("__maturity_date").is_not_null()
                & pl.col("__disbursement_date").is_not_null() & (pl.col("__closure_date") < pl.col("__maturity_date"))
                & (pl.col("__contractual_days") > 0)
            ).alias("__early_closure_flag")
        )
    else:
        out = out.with_columns(pl.lit(False).alias("__early_closure_flag"))

    out = out.with_columns(
        pl.when(pl.col("__early_closure_flag") & pl.col("__elapsed_ratio").is_not_null())
        .then(1.0 - pl.col("__elapsed_ratio")).otherwise(None).alias("__early_closure_ratio")
    )

    out = out.with_columns([
        (pl.col("__early_closure_flag") & (pl.col("__elapsed_ratio") <= 0.25)).fill_null(False).alias("B1_elapsed_le_25pct"),
        (pl.col("__early_closure_flag") & (pl.col("__elapsed_ratio") <= 0.50)).fill_null(False).alias("B2_elapsed_le_50pct"),
        (pl.col("__early_closure_flag") & (pl.col("__actual_days") <= 90)).fill_null(False).alias("B3_closed_le_90d"),
        (pl.col("__early_closure_flag") & (pl.col("__actual_days") <= 365)).fill_null(False).alias("B4_closed_le_365d"),
    ])

    if "__amount" in out.columns and "__principal_balance" in out.columns:
        out = out.with_columns((pl.col("__amount") - pl.col("__principal_balance")).alias("__repaid_principal"))
        out = out.with_columns(
            pl.when((pl.col("__amount").is_not_null()) & (pl.col("__amount") > 0))
            .then((pl.col("__amount") - pl.col("__principal_balance")) / pl.col("__amount"))
            .otherwise(None).alias("__repaid_ratio")
        )
    else:
        out = out.with_columns([pl.lit(None).cast(pl.Float64).alias("__repaid_principal"), pl.lit(None).cast(pl.Float64).alias("__repaid_ratio")])

    if "__disbursement_date" in out.columns:
        out = out.with_columns((export_dt_pl - pl.col("__disbursement_date")).dt.total_days().alias("__elapsed_days_export"))
        out = out.with_columns(
            pl.when((pl.col("__contractual_days").is_not_null()) & (pl.col("__contractual_days") > 0))
            .then(pl.col("__elapsed_days_export") / pl.col("__contractual_days"))
            .otherwise(None).alias("__elapsed_ratio_export")
        )
    else:
        out = out.with_columns([pl.lit(None).cast(pl.Int64).alias("__elapsed_days_export"), pl.lit(None).cast(pl.Float64).alias("__elapsed_ratio_export")])

    rr = pl.col("__repaid_ratio")
    er = pl.col("__elapsed_ratio_export")
    out = out.with_columns([
        ((rr >= 0.50) & (er <= 0.50)).fill_null(False).alias("S1_repaid50_elapsed50"),
        ((rr >= 0.50) & (er <= 0.25)).fill_null(False).alias("S2_repaid50_elapsed25"),
        ((rr >= 0.70) & (er <= 0.50)).fill_null(False).alias("S3_repaid70_elapsed50"),
        ((rr >= 0.30) & (er <= 0.25)).fill_null(False).alias("S4_repaid30_elapsed25"),
        ((rr >= 0.80) & (er <= 0.75)).fill_null(False).alias("S5_repaid80_elapsed75"),
    ])
    # International practice (simple, explainable): time-adjusted repayment / ahead of schedule
    # ahead_ratio = repaid_ratio - elapsed_ratio_export: >0 means repaid more principal than time elapsed suggests (linear schedule proxy)
    out = out.with_columns(
        (pl.col("__repaid_ratio") - pl.col("__elapsed_ratio_export")).alias("__ahead_ratio")
    )
    out = out.with_columns(
        (pl.col("__ahead_ratio") >= 0.25).fill_null(False).alias("Ahead_ge_25pct_schedule")
    )

    if "__interest_balance" in out.columns:
        out = out.with_columns([
            pl.when(pl.col("__interest_balance") < 0).then(pl.col("__interest_balance").abs()).otherwise(0.0).alias("__future_interest_prepayment"),
            (pl.col("__interest_balance") < 0).fill_null(False).alias("__future_interest_flag"),
        ])
    else:
        out = out.with_columns([pl.lit(0.0).alias("__future_interest_prepayment"), pl.lit(False).alias("__future_interest_flag")])

    out = out.with_columns(
        (
            pl.col("__future_interest_flag")
            & (pl.col("S1_repaid50_elapsed50") | pl.col("S2_repaid50_elapsed25") | pl.col("S3_repaid70_elapsed50")
               | pl.col("S4_repaid30_elapsed25") | pl.col("S5_repaid80_elapsed75") | pl.col("__early_closure_flag"))
        ).alias("__combined_flag")
    )

    prod_col = cmap.get("product")
    curr_col = cmap.get("currency")
    if "__amount" in out.columns and curr_col and curr_col in out.columns:
        try:
            grp_cols = [curr_col]
            if prod_col and prod_col in out.columns:
                grp_cols = [prod_col, curr_col]
            p95 = (
                out.filter(pl.col("__amount").is_not_null() & (pl.col("__amount") > 0))
                .group_by(grp_cols).agg(pl.col("__amount").quantile(0.95, interpolation="nearest").alias("__p95"))
            )
            out = out.join(p95, on=grp_cols, how="left")
            out = out.with_columns(((pl.col("__amount").is_not_null()) & (pl.col("__amount") >= pl.col("__p95"))).fill_null(False).alias("__large_loan_flag"))
        except Exception:
            out = out.with_columns(pl.lit(False).alias("__large_loan_flag"))
    else:
        out = out.with_columns(pl.lit(False).alias("__large_loan_flag"))

    dq_issues = []
    if "__amount" in out.columns:
        n = int(out.filter(pl.col("__amount") <= 0).height)
        if n > 0:
            dq_issues.append(("non_positive_amount", n))
    if "__principal_balance" in out.columns:
        n = int(out.filter(pl.col("__principal_balance") < 0).height)
        if n > 0:
            dq_issues.append(("negative_principal_balance", n))
        if "__amount" in out.columns:
            n = int(out.filter((pl.col("__principal_balance").is_not_null()) & (pl.col("__amount").is_not_null()) & (pl.col("__principal_balance") > pl.col("__amount"))).height)
            if n > 0:
                dq_issues.append(("principal_balance_exceeds_amount", n))
    if "__disbursement_date" in out.columns and "__closure_date" in out.columns:
        n = int(out.filter(pl.col("__closure_date").is_not_null() & pl.col("__disbursement_date").is_not_null() & (pl.col("__closure_date") < pl.col("__disbursement_date"))).height)
        if n > 0:
            dq_issues.append(("closure_before_disbursement", n))
    if "__disbursement_date" in out.columns and "__maturity_date" in out.columns:
        n = int(out.filter(pl.col("__maturity_date").is_not_null() & pl.col("__disbursement_date").is_not_null() & (pl.col("__maturity_date") < pl.col("__disbursement_date"))).height)
        if n > 0:
            dq_issues.append(("maturity_before_disbursement", n))

    return {"df": out, "orig_cols": list(ds.columns), "cmap": cmap, "export_dt": export_dt, "dq_issues": dq_issues}


def show_table(data, *, height=None):
    columns = list(getattr(data, "columns", []))
    config = {str(col): st.column_config.Column(width=180) for col in columns}
    kwargs = {"width": "stretch"}
    if height is not None:
        kwargs["height"] = height
    if config:
        kwargs["column_config"] = config
    st.dataframe(data, **kwargs)


def _render_results(result: Dict[str, Any], cmap: Dict[str, Optional[str]], export_dt: date):
    out: pl.DataFrame = result["df"]
    # Remove only the specific computed/flag columns the user asked to remove (except those they want kept)
    remove_cols = {
        "__principal_balance", "__interest_balance", "__fee_balance", "__is_closed",
        "__elapsed_ratio", "__days_saved",
        "__early_closure_flag",
        "B1_elapsed_le_25pct", "B2_elapsed_le_50pct", "B3_closed_le_90d", "B4_closed_le_365d",
        "__repaid_principal", "__repaid_ratio", "__elapsed_days_export", "__elapsed_ratio_export",
        "S1_repaid50_elapsed50", "S2_repaid50_elapsed25", "S3_repaid70_elapsed50", "S4_repaid30_elapsed25", "S5_repaid80_elapsed75",
        "__ahead_ratio", "Ahead_ge_25pct_schedule",
        "__future_interest_prepayment", "__future_interest_flag", "__combined_flag",
        "__p95", "__large_loan_flag",
    }
    keep = [c for c in out.columns if c not in remove_cols]
    out_clean = out.select(keep) if keep else out
    dq_issues = result["dq_issues"]

    st.subheader("Filters")
    cfa, cfb, cfc, cfd = st.columns(4)
    with cfa:
        min_amount_filter = st.number_input(
            "Minimum loan amount (ignore smaller loans)",
            min_value=0.0,
            value=0.0,
            step=100000.0,
            key="elc_min_amount",
        )
    with cfb:
        elapsed_pct = st.slider("Maximum time passed % (disbursement → cutoff, early)", 0, 100, 100, 1, key="elc_elapsed_pct")
    with cfc:
        repay_pct = st.slider("Minimum repaid % of principal", 0, 100, 0, 1, key="elc_repay_pct")
    with cfd:
        new_export_dt = st.date_input("Export cutoff date", value=export_dt, key="elc_export_date_filter")
    if new_export_dt != export_dt:
        st.session_state["elc_export_date"] = new_export_dt
        st.rerun()

    filtered = out
    if "__amount" in filtered.columns:
        filtered = filtered.filter(pl.col("__amount").is_null() | (pl.col("__amount") >= min_amount_filter))
    if "__elapsed_ratio_export" in filtered.columns:
        filtered = filtered.filter(pl.col("__elapsed_ratio_export").is_not_null() & (pl.col("__elapsed_ratio_export") <= elapsed_pct / 100.0))
    if "__repaid_ratio" in filtered.columns:
        filtered = filtered.filter(pl.col("__repaid_ratio").is_not_null() & (pl.col("__repaid_ratio") >= repay_pct / 100.0))
    filtered_clean = filtered.select(keep) if keep else filtered

    st.write(
        f"Loans matching filters (amount >= {min_amount_filter:,.0f}, time passed <= {elapsed_pct}%, repaid >= {repay_pct}%): {filtered_clean.height:,}"
    )
    if filtered_clean.height > 0:
        show_table(filtered_clean.head(500), height=500)

    st.subheader("Export")
    if filtered_clean.height > 0:
        download_dataframe(filtered_clean, "early_loan_closure_filtered")
    else:
        st.info("No rows to export with current filters.")