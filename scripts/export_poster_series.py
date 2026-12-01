"""Export monthly return series for the FE Club poster line chart.

Read-only: stitches existing backtest + holdout portfolio parquets, applies
10 bps/side costs, joins Fama-French market and ^GSPC total-return proxy.

    python scripts/export_poster_series.py [--dev] [--end 2026-08-31]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factor_model.data import loaders
from factor_model.evaluation.costs import apply_costs
from factor_model.evaluation.metrics import ann_return
from factor_model.external.ff import load_ff_factors
from factor_model.factors.classic import return_month

PRED = ROOT / "data" / "predictions"
REPORT = ROOT / "reports" / "poster"
REF_METRICS = ROOT / "reports" / "holdout" / "full_period_metrics.csv"

STRATEGIES = (
    "ew_universe",
    "classic4",
    "lasso",
    "ridge",
    "random_forest",
    "xgboost",
    "mlp",
    "ensemble",
)
COST_BPS = 10.0
BASELINE_MONTH = pd.Timestamp("2010-12-31")
DEFAULT_END = pd.Timestamp("2026-08-31")
SP500_SYMBOL = "^GSPC"


def _load_gross_turnover() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Backtest months, then holdout; holdout wins on duplicate return_month."""
    oos_r = pd.read_parquet(PRED / "all_portfolio_returns.parquet")
    oos_t = pd.read_parquet(PRED / "all_portfolio_turnover.parquet")
    hold_r = pd.read_parquet(PRED / "holdout" / "holdout_portfolio_returns.parquet")
    hold_t = pd.read_parquet(PRED / "holdout" / "holdout_portfolio_turnover.parquet")
    notes: list[str] = []
    for df in (oos_r, oos_t, hold_r, hold_t):
        df.index = pd.to_datetime(df.index).astype("datetime64[ns]")
        df.index.name = "return_month"

    dup = oos_r.index.intersection(hold_r.index)
    if len(dup):
        notes.append(
            f"{len(dup)} duplicate return_month(s) in backtest and holdout; using holdout values."
        )
        oos_r = oos_r.drop(index=dup)
        oos_t = oos_t.drop(index=dup, errors="ignore")

    gross = pd.concat([oos_r, hold_r], axis=0).sort_index()
    turn = pd.concat([oos_t, hold_t], axis=0).sort_index()
    turn = turn.reindex(gross.index)
    return gross, turn, notes


def _net_strategies(gross: pd.DataFrame, turn: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for col in STRATEGIES:
        if col not in gross.columns:
            continue
        out[col] = apply_costs(gross[col], turn[col], COST_BPS)
    return pd.DataFrame(out, index=gross.index)


def _ff_market_series(ff: pd.DataFrame) -> pd.Series:
    mkt = (ff["Mkt_RF"] + ff["RF"]).rename("ff_market")
    mkt.index = pd.to_datetime(mkt.index).astype("datetime64[ns]")
    mkt.index.name = "return_month"
    return mkt


def _sp500_monthly(*, dev: bool) -> tuple[pd.Series, dict]:
    """Month-end ^GSPC return labeled by ``return_month`` (dividend-adjusted close)."""
    me = loaders.month_ends("2010-01-01", "2026-10-15", complete_only=True, dev=dev)
    idx = loaders.index_prices(SP500_SYMBOL, "2010-01-01", "2026-10-15", dev=dev)
    idx = idx.sort_values("date")
    if "price_quality" in idx.columns:
        idx = idx[idx["price_quality"].fillna("ok") != "suspect"]
    px = pd.merge_asof(
        me.to_frame("formation"),
        idx[["date", "close_adj"]].sort_values("date"),
        left_on="formation",
        right_on="date",
        direction="backward",
    )
    px["return_month"] = return_month(px["formation"])
    px["sp500"] = px["close_adj"].shift(-1) / px["close_adj"] - 1.0
    px = px.dropna(subset=["sp500"])
    s = (
        px.groupby("return_month", sort=True)["sp500"]
        .last()
        .astype("float64")
    )
    s.index = pd.to_datetime(s.index).astype("datetime64[ns]")
    s.index.name = "return_month"
    meta = {
        "symbol": SP500_SYMBOL,
        "source_table": "market.index_price_daily",
        "return_basis": "close_adj",
        "total_return_vs_price_only": "dividend-adjusted (split + dividend); total-return proxy",
    }
    return s, meta


def _align_series(
    strategies: pd.DataFrame,
    ff_mkt: pd.Series,
    sp500: pd.Series,
    *,
    end: pd.Timestamp | None,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    parts = {"ff_market": ff_mkt, "sp500": sp500}
    idx = strategies.index
    for s in parts.values():
        idx = idx.union(s.index)
    idx = idx.sort_values()
    if end is not None:
        idx = idx[idx <= end]
    df = strategies.reindex(idx).copy()
    df["ff_market"] = ff_mkt.reindex(idx)
    df["sp500"] = sp500.reindex(idx)
    df = df.dropna(how="any")
    return df, df.index.min(), df.index.max()


def _growth_of_10k(monthly: pd.DataFrame) -> pd.DataFrame:
    wealth = (1.0 + monthly).cumprod() * 10_000.0
    baseline = pd.DataFrame(index=[BASELINE_MONTH], columns=wealth.columns, data=10_000.0)
    out = pd.concat([baseline, wealth]).sort_index()
    out.index.name = "return_month"
    return out


def _sanity_check(net: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in STRATEGIES:
        if col not in net.columns:
            continue
        computed = ann_return(net[col])
        ref_val = float("nan")
        if REF_METRICS.exists():
            ref = pd.read_csv(REF_METRICS)
            sub = ref[(ref["name"] == col) & (ref["window"] == "full_2011_2026")]
            if len(sub):
                ref_val = float(sub["net_ann_return_10bps"].iloc[0])
        rows.append(
            {
                "name": col,
                "computed_net_ann_10bps": computed,
                "ref_net_ann_10bps": ref_val,
                "diff_pp": computed - ref_val if pd.notna(ref_val) else float("nan"),
            }
        )
    for bench in ("sp500", "ff_market"):
        rows.append(
            {
                "name": bench,
                "computed_net_ann_10bps": ann_return(net[bench]),
                "ref_net_ann_10bps": float("nan"),
                "diff_pp": float("nan"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="Use STOCKDB_DEV_DSN")
    parser.add_argument(
        "--end",
        default=DEFAULT_END.strftime("%Y-%m-%d"),
        help="Last return_month to include (default 2026-08-31)",
    )
    args = parser.parse_args()
    end = pd.Timestamp(args.end)

    gross, turn, stitch_notes = _load_gross_turnover()
    net_strat = _net_strategies(gross, turn)
    ff = load_ff_factors()
    ff_mkt = _ff_market_series(ff)
    sp500, sp_meta = _sp500_monthly(dev=args.dev)

    monthly, t0, t1 = _align_series(net_strat, ff_mkt, sp500, end=end)
    growth = _growth_of_10k(monthly)

    REPORT.mkdir(parents=True, exist_ok=True)
    monthly_path = REPORT / "monthly_returns_2011_2026.csv"
    growth_path = REPORT / "growth_of_10k.csv"
    sanity_path = REPORT / "sanity_check.csv"
    meta_path = REPORT / "export_meta.json"

    monthly_out = monthly.reset_index()
    monthly_out["return_month"] = monthly_out["return_month"].dt.strftime("%Y-%m-%d")
    monthly_out.to_csv(monthly_path, index=False)

    growth_out = growth.reset_index()
    growth_out["return_month"] = growth_out["return_month"].dt.strftime("%Y-%m-%d")
    growth_out.to_csv(growth_path, index=False)

    sanity = _sanity_check(monthly)
    sanity.to_csv(sanity_path, index=False)

    meta = {
        "monthly_returns_path": str(monthly_path.relative_to(ROOT)),
        "growth_path": str(growth_path.relative_to(ROOT)),
        "n_rows": int(len(monthly)),
        "return_month_start": str(t0.date()),
        "return_month_end": str(t1.date()),
        "cost_bps_per_side": COST_BPS,
        "stitch_notes": stitch_notes,
        "sp500": sp_meta,
        "benchmark_ann_return": {
            "sp500": ann_return(monthly["sp500"]),
            "ff_market": ann_return(monthly["ff_market"]),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(json.dumps(meta, indent=2))
    print()
    print(sanity.to_string(index=False))
    strat_sanity = sanity[sanity["name"].isin(STRATEGIES)]
    bad = strat_sanity["diff_pp"].abs() > 0.002
    if bad.any():
        print("\nWARNING: strategy annualized net return differs from reference by >0.2%/yr on:")
        print(strat_sanity.loc[bad.values, ["name", "diff_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()