# Audit Part 4 — Dashboard UI, CV Metadata & Graded CSV
Generated: Dec 12, 2026 10:56 AM CST

### File: `signals.py`
```python
"""Zero-clutter vertical mobile cockpit renderer with Cover %, Legend & Cover Margins."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import pandas as pd

import config
from data_fetcher import get_central_now_str
from forward_log import (
    compute_live_performance_summary,
    get_previous_slate_results,
)

logger = logging.getLogger(__name__)


def _fmt_odds(val: Any) -> str:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return ""
    iv = int(round(float(val)))
    if abs(iv) < config.MIN_AMERICAN_ODDS_ABS:
        return ""
    return f"+{iv}" if iv > 0 else str(iv)


def _fmt_spread(val: Any) -> str:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return "—"
    fv = float(val)
    if abs(fv) < 0.05:
        return "PK"
    return f"+{fv:.1f}" if fv > 0 else f"{fv:.1f}"


def _format_matchup_cell(row: dict[str, Any]) -> str:
    away = str(row["away_team_name"])
    home = str(row["home_team_name"])
    sep = "vs" if bool(row.get("is_neutral", False)) else "@"
    neutral_tag = " (N)" if bool(row.get("is_neutral", False)) else ""
    state = str(row.get("game_state", "pre")).lower()

    if state == "post" and pd.notna(row.get("home_pts")) and pd.notna(row.get("away_pts")):
        time_tag = f"Final {int(row['away_pts'])}-{int(row['home_pts'])}"
    elif state == "in" and pd.notna(row.get("home_pts")) and pd.notna(row.get("away_pts")):
        time_tag = f"Live {int(row['away_pts'])}-{int(row['home_pts'])}"
    else:
        time_tag = str(row.get("tipoff_ct") or "TBD")

    proj_sc = f"{float(row['proj_away_pts']):.0f}-{float(row['proj_home_pts']):.0f}"
    return f"**{away}** {sep} **{home}**{neutral_tag}<br><sub>{time_tag} · Proj {proj_sc}</sub>"


def _format_graded_badge(
    res: Any,
    units: Any,
    margin: Any = None,
    clv: Any = None,
    is_ml: bool = False,
) -> str:
    """Format outcome badge with exact cover margin (bad beat vs easy cover)."""
    r = str(res or "")
    if r not in ("WIN", "LOSS", "PUSH"):
        return ""
    u = float(units) if units is not None and not pd.isna(units) else 0.0
    icon = "✅" if r == "WIN" else ("❌" if r == "LOSS" else "➖")

    margin_str = ""
    if margin is not None and not pd.isna(margin):
        m_val = float(margin)
        if is_ml:
            margin_str = (
                f" Won by {int(abs(m_val))}"
                if m_val > 0
                else (f" Lost by {int(abs(m_val))}" if m_val < 0 else " Tied")
            )
        else:
            margin_str = f" {m_val:+.1f} pt"

    clv_str = ""
    if clv is not None and not pd.isna(clv):
        c_val = float(clv)
        c_suf = "%" if is_ml else "p"
        clv_str = f" · CLV {c_val:+.2f}{c_suf}"

    return f"{icon}{margin_str} ({u:+.2f}u{clv_str})"


def _format_vertical_active_plays(
    row: dict[str, Any],
    graded_info: dict[str, Any] | None = None,
) -> str:
    """Stack active Spread, Total, and +EV ML picks vertically with Cover % & Edge %."""
    parts: list[str] = []

    def _grade_tag(res_key: str, u_key: str, m_key: str, clv_key: str, is_ml: bool = False) -> str:
        if not graded_info or not graded_info.get("graded"):
            return ""
        return " " + _format_graded_badge(
            graded_info.get(res_key),
            graded_info.get(u_key),
            margin=graded_info.get(m_key),
            clv=graded_info.get(clv_key),
            is_ml=is_ml,
        )

    s_side = str(row.get("spread_pick_side") or "PASS")
    if s_side != "PASS":
        team = str(row.get("spread_pick_team") or "")
        line = _fmt_spread(row.get("spread_pick_line"))
        juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
        edge = float(row.get("spread_edge_pts") or 0.0)
        proj_sp = float(row.get("proj_spread") or 0.0)
        team_mod = _fmt_spread(proj_sp if s_side == "HOME" else -proj_sp)
        star = "⭐ " if bool(row.get("is_sweet_spot", False)) else "🎯 "
        gtag = _grade_tag("spread_result", "spread_units", "spread_cover_margin", "spread_clv", is_ml=False)

        cov_p = row.get("spread_cover_prob")
        edge_pct = row.get("spread_edge_pct")
        pct_tag = ""
        if pd.notna(cov_p) and pd.notna(edge_pct) and float(cov_p) > 0.0:
            pct_tag = f" · {float(cov_p):.0f}% cov ({float(edge_pct):+.1f}% Edge)"

        parts.append(
            f"{star}**{team} {line}** ({juice}){gtag}<br><sub>Mod {team_mod} · +{edge:.1f} pt{pct_tag}</sub>"
        )

    t_side = str(row.get("total_pick_side") or "PASS")
    if t_side != "PASS":
        line = float(row.get("total_pick_line") or 0.0)
        juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
        edge = float(row.get("total_edge_pts") or 0.0)
        proj_tot = float(row.get("proj_total_pts") or 0.0)
        icon = "🔥 " if t_side == "OVER" else "❄️ "
        gtag = _grade_tag("total_result", "total_units", "total_cover_margin", "total_clv", is_ml=False)

        cov_p = row.get("total_cover_prob")
        edge_pct = row.get("total_edge_pct")
        pct_tag = ""
        if pd.notna(cov_p) and pd.notna(edge_pct) and float(cov_p) > 0.0:
            pct_tag = f" · {float(cov_p):.0f}% cov ({float(edge_pct):+.1f}% Edge)"

        parts.append(
            f"{icon}**{t_side} {line:.1f}** ({juice}){gtag}<br><sub>Mod {proj_tot:.1f} · +{edge:.1f} pt{pct_tag}</sub>"
        )

    ml_side = str(row.get("ml_pick_side") or "PASS")
    if ml_side != "PASS":
        ml_team = str(row.get("ml_pick_team") or "")
        ml_odds = _fmt_odds(row.get("ml_pick_odds"))
        ml_edge = float(row.get("ml_edge_pct") or 0.0)
        ml_prob = float(
            row.get("ml_model_prob")
            or (row.get("home_win_prob") if ml_side == "HOME" else row.get("away_win_prob"))
            or 50.0
        )
        gtag = _grade_tag("ml_result", "ml_units", "ml_win_margin", "ml_clv", is_ml=True)
        parts.append(
            f"💰 **{ml_team} {ml_odds}** (+EV){gtag}<br><sub>{ml_prob:.0f}% blended · +{ml_edge:.1f}% Edge</sub>"
        )

    return "<br>".join(parts) if parts else "Pass"


def _build_top_edges_spotlight(upcoming_active_df: pd.DataFrame) -> list[str]:
    """Return up to 3 crisp single-line spotlight edges with unified Edge %."""
    if upcoming_active_df.empty:
        return ["- No unstarted qualifying edges remaining today."]

    candidates: list[tuple[float, str, str]] = []
    for row in upcoming_active_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        matchup = f"{row['away_team_name']} {'vs' if row['is_neutral'] else '@'} {row['home_team_name']}"
        tip = str(row.get("tipoff_ct") or "TBD")

        s_side = str(row.get("spread_pick_side") or "PASS")
        if s_side != "PASS":
            edge = float(row["spread_edge_pts"])
            sweet = "⭐ Sweet Spot" if bool(row.get("is_sweet_spot")) else "Spread"
            juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
            line = _fmt_spread(row.get("spread_pick_line"))
            proj_sp = float(row["proj_spread"])
            team_model_line = proj_sp if s_side == "HOME" else -proj_sp
            pct_s = f" ({float(row['spread_edge_pct']):+.1f}% Edge)" if pd.notna(row.get("spread_edge_pct")) else ""
            txt = (
                f"- **{sweet}:** **{row['spread_pick_team']} {line}** ({juice}) · *{matchup}* ({tip}) "
                f"— Mod `{_fmt_spread(team_model_line)}` vs `{line}` (**+{edge:.1f} pt**{pct_s})"
            )
            candidates.append((edge + (1.5 if bool(row.get("is_sweet_spot")) else 0.0), gid, txt))

        t_side = str(row.get("total_pick_side") or "PASS")
        if t_side != "PASS":
            edge = float(row["total_edge_pts"])
            icon = "🔥" if t_side == "OVER" else "❄️"
            juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
            pct_s = f" ({float(row['total_edge_pct']):+.1f}% Edge)" if pd.notna(row.get("total_edge_pct")) else ""
            txt = (
                f"- **{icon} Total:** **{t_side} {float(row['total_pick_line']):.1f}** ({juice}) · *{matchup}* ({tip}) "
                f"— Mod `{float(row['proj_total_pts']):.1f}` vs `{float(row['book_total']):.1f}` (**+{edge:.1f} pt**{pct_s})"
            )
            candidates.append((edge * 0.85, gid, txt))

        if row.get("ml_pick_side") != "PASS":
            edge_pct = float(row["ml_edge_pct"])
            ml_odds = _fmt_odds(row.get("ml_pick_odds"))
            prob = float(row.get("ml_model_prob") or 50.0)
            txt = (
                f"- **💰 +EV ML:** **{row['ml_pick_team']} {ml_odds}** · *{matchup}* ({tip}) "
                f"— Blended **{prob:.1f}%** (**+{edge_pct:.1f}% Edge**)"
            )
            candidates.append((edge_pct * 0.65, gid, txt))

    candidates.sort(key=lambda x: x[0], reverse=True)

    chosen: list[str] = []
    seen_games: set[str] = set()
    for _, gid, txt in candidates:
        if gid not in seen_games:
            chosen.append(txt)
            seen_games.add(gid)
        if len(chosen) == 3:
            return chosen

    for _, _, txt in candidates:
        if txt not in chosen:
            chosen.append(txt)
        if len(chosen) == 3:
            break
    return chosen


def _summarize_prev_day(prev_df: pd.DataFrame) -> str:
    if prev_df.empty:
        return "0-0 · +0.00u"
    wins = losses = pushes = 0
    net_u = 0.0
    for res_col, u_col in (
        ("spread_result", "spread_units"),
        ("total_result", "total_units"),
        ("ml_result", "ml_units"),
    ):
        sub = prev_df[prev_df[res_col].isin(["WIN", "LOSS", "PUSH"])]
        wins += int((sub[res_col] == "WIN").sum())
        losses += int((sub[res_col] == "LOSS").sum())
        pushes += int((sub[res_col] == "PUSH").sum())
        net_u += float(sub[u_col].fillna(0.0).sum())
    rec = f"{wins}-{losses}-{pushes}" if pushes else f"{wins}-{losses}"
    return f"{rec} · {net_u:+.2f}u"


def render_dashboard(
    pred_df: pd.DataFrame,
    log_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    slate_date_et: str,
    pipeline_alert: str | None = None,
) -> str:
    """Build zero-clutter mobile cockpit synced to README.md and reports/cbb_signals.md."""
    config.ensure_directories()
    now_ct = get_central_now_str()
    perf = compute_live_performance_summary(log_df)

    meta: dict[str, Any] = {}
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
        except Exception:
            meta = {}
    cv = meta.get("cv_metrics") or {}

    log_by_gid: dict[str, dict[str, Any]] = {}
    if not log_df.empty:
        for r in log_df.to_dict(orient="records"):
            log_by_gid[str(r["game_id"])] = r

    total_games = int(len(pred_df)) if not pred_df.empty else 0

    if not pred_df.empty:
        is_pre = pred_df["game_state"].astype(str).str.lower() == "pre"
        is_active = pred_df["has_active_pick"] == True  # noqa: E712

        upcoming_active_df = (
            pred_df[is_pre & is_active]
            .sort_values(["tipoff_utc", "max_edge_score", "game_id"], ascending=[True, False, True])
            .copy()
        )
        live_finished_df = (
            pred_df[~is_pre]
            .sort_values(["has_active_pick", "tipoff_utc", "game_id"], ascending=[False, True, True])
            .copy()
        )
        upcoming_pass_df = (
            pred_df[is_pre & (~is_active)]
            .sort_values(["tipoff_utc", "game_id"])
            .copy()
        )
    else:
        upcoming_active_df = pd.DataFrame()
        live_finished_df = pd.DataFrame()
        upcoming_pass_df = pd.DataFrame()

    n_sp = int((upcoming_active_df["spread_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0
    n_tot = int((upcoming_active_df["total_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0
    n_ml = int((upcoming_active_df["ml_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0

    team_name_map: dict[str, str] = {}
    if not pred_df.empty:
        for r in pred_df[["home_team_id", "home_team_name", "away_team_id", "away_team_name"]].to_dict(
            orient="records"
        ):
            team_name_map[str(r["home_team_id"])] = str(r["home_team_name"])
            team_name_map[str(r["away_team_id"])] = str(r["away_team_name"])

    lines: list[str] = []

    # 1. Header & Status
    lines.append("# 🏀 NCAA D-I Basketball Quantitative Signals")
    status_tag = f"⚠️ **Alert:** {pipeline_alert}" if pipeline_alert else "🟢 **Live**"
    lines.append(
        f"{status_tag} · `{slate_date_et}` (ET) · {now_ct}<br>"
        f"<sub>**Slate:** {total_games} games · **{len(upcoming_active_df)} Upcoming Plays** · {len(live_finished_df)} Live/Final</sub>"
    )
    lines.append("")

    # 2. Compact Live Performance, P&L & Real CLV Table
    lines.append("## 📊 Live Performance & P&L")
    lines.append("")
    lines.append("| Bucket | W-L-P | Net (ROI) | Avg CLV |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for label, key in (
        ("⭐ Sweet Spot", "sweet_spot"),
        ("All Spreads", "all_spreads"),
        ("Totals", "totals"),
        ("💰 +EV MLs", "moneylines"),
    ):
        b = perf[key]
        rec_str = f"{b['record']} ({b['win_pct']})" if b["win_pct"] != "—" else b["record"]
        net_str = f"{b['units']} ({b['roi']})" if b["roi"] != "—" else b["units"]
        lines.append(f"| {label} | {rec_str} | {net_str} | {b.get('avg_clv', '—')} |")
    lines.append("")

    live_s_mae = f"{perf['live_spread_mae']:.2f}" if perf["live_spread_mae"] is not None else "—"
    live_t_mae = f"{perf['live_total_mae']:.2f}" if perf["live_total_mae"] is not None else "—"
    cv_s_mae = f"{cv['spread_mae']:.2f}" if "spread_mae" in cv else "—"
    cv_t_mae = f"{cv['total_mae']:.2f}" if "total_mae" in cv else "—"
    cv_win = f"{cv['winner_acc'] * 100.0:.1f}%" if "winner_acc" in cv else "—"
    n_train = meta.get("n_train_games", 0)
    lines.append(
        f"<sub>**Calibration ({meta.get('model_version', config.MODEL_VERSION)}):** Live MAE `{live_s_mae}` / `{live_t_mae}` "
        f"({perf['n_graded_games']}g) · OOS MAE `{cv_s_mae}` / `{cv_t_mae}` · SU `{cv_win}` (`{n_train:,}` games)</sub>"
    )
    lines.append("")

    # 2B. System Glossary & Icon Legend Drawer (dynamically synced with config)
    lines.append("<details>")
    lines.append("<summary>📖 System Glossary & Icon Legend</summary>")
    lines.append("")
    lines.append("| Icon / Term | Definition & Qualification Rule |")
    lines.append("| :--- | :--- |")
    lines.append(
        f"| ⭐ **Sweet Spot** | Spread edge {config.SWEET_SPOT_EDGE_MIN:.1f}–{config.SWEET_SPOT_EDGE_MAX:.1f} pts "
        f"on book lines ≤ {config.SWEET_SPOT_MAX_BOOK_SPREAD:.1f} with ≥ +{config.MIN_SPREAD_EDGE_PCT:.1f}% juice-adjusted edge. |"
    )
    lines.append(
        f"| 🎯 **Value Spread** | Standard spread edge ≥ {config.SPREAD_EDGE_THRESHOLD:.1f} pts "
        f"({config.SPREAD_EDGE_SIGMA_MULT:.2f} × heteroscedastic σ, cap {config.SPREAD_MAX_SANE_EDGE:.1f}) & ≥ +{config.MIN_SPREAD_EDGE_PCT:.1f}% edge. |"
    )
    lines.append(
        f"| 🔥 **OVER** / ❄️ **UNDER** | Dedicated totals edge ≥ {config.TOTAL_EDGE_THRESHOLD:.1f} pts "
        f"({config.TOTAL_EDGE_SIGMA_MULT:.2f} × heteroscedastic σ) & ≥ +{config.MIN_TOTAL_EDGE_PCT:.1f}% edge. |"
    )
    lines.append(
        f"| 💰 **+EV ML** | +EV Moneyline with ≥ {config.ML_MIN_WIN_PROB * 100:.1f}% blended win prob, "
        f"odds ≥ {config.ML_MAX_CHALK_ODDS}, and ≥ +{config.ML_EDGE_THRESHOLD * 100:.1f}% edge (de-correlated). |"
    )
    lines.append("| **Cover %** | Market-blended probability of covering the current sportsbook line. |")
    lines.append("| **Edge %** | Percentage advantage above the book's break-even implied probability (e.g. 52.4% at -110). |")
    lines.append("| **Avg CLV** | Closing Line Value: line movement in our favor between locked trigger line and pre-tip closing line. |")
    lines.append("| **Cover Margin** | Actual point margin by which a bet covered (+) or missed (-) the locked line. |")
    lines.append("| **Mod vs Bk** | Model Projected Margin or Total vs. Sportsbook line. |")
    lines.append("| **Proj Score** | Projected 40-minute score (Away - Home). |")
    lines.append(
        f"| **Recent DNP** | Key rotation player (≥{config.RECENT_DNP_MIN_MPG:.0f}m / ≥{config.RECENT_DNP_MIN_PPG:.0f}p) "
        "who sat out the team's last non-blowout-win game (watch flag). |"
    )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    # 3. Top 3 Upcoming Plays
    lines.append("## 🎯 Top Upcoming Edges")
    lines.extend(_build_top_edges_spotlight(upcoming_active_df))
    lines.append("")

    # 4. Upcoming Action Board (pre-game only — zero clutter)
    lines.append("## ⚡ Upcoming Action Board")
    lines.append(
        f"<sub>**Unstarted Plays Only (Chronological CT):** {len(upcoming_active_df)} Games "
        f"({n_sp} Spread · {n_tot} Total · {n_ml} +EV ML)</sub>"
    )
    lines.append("")
    if upcoming_active_df.empty:
        lines.append("_No unstarted qualifying plays remaining right now. Check Live & Finished drawer below._")
    else:
        lines.append("| Matchup (CT) | Active Plays & Model |")
        lines.append("| :--- | :--- |")
        for row in upcoming_active_df.to_dict(orient="records"):
            lines.append(
                f"| {_format_matchup_cell(row)} | {_format_vertical_active_plays(row)} |"
            )
    lines.append("")

    # 5. Clean Collapsible Drawers
    n_lf_active = int((live_finished_df["has_active_pick"] == True).sum()) if not live_finished_df.empty else 0  # noqa: E712
    lines.append("<details>")
    lines.append(
        f"<summary>🔴 Live & Finished Today ({len(live_finished_df)} games · {n_lf_active} active)</summary>"
    )
    lines.append("")
    if live_finished_df.empty:
        lines.append("_No games have tipped off yet today._")
    else:
        lines.append("| Matchup & Score | Plays / Status |")
        lines.append("| :--- | :--- |")
        for row in live_finished_df.to_dict(orient="records"):
            gid = str(row["game_id"])
            g_info = log_by_gid.get(gid)
            if bool(row.get("has_active_pick", False)):
                status_cell = _format_vertical_active_plays(row, graded_info=g_info)
            else:
                b_sp = _fmt_spread(row.get("book_spread"))
                p_sp = _fmt_spread(row.get("proj_spread"))
                b_tot = f"{float(row['book_total']):.1f}" if pd.notna(row.get("book_total")) else "—"
                status_cell = f"Pass<br><sub>Sp {p_sp}/{b_sp} · Tot {float(row['proj_total_pts']):.1f}/{b_tot}</sub>"
            lines.append(f"| {_format_matchup_cell(row)} | {status_cell} |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    prev_date, prev_df = get_previous_slate_results(log_df, slate_date_et)
    lines.append("<details>")
    if prev_date is None or prev_df.empty:
        lines.append("<summary>📋 Yesterday's Graded Slate (Pending)</summary>")
        lines.append("")
        lines.append("_Awaiting first completed prior-day slate for automated grading._")
    else:
        prev_summary = _summarize_prev_day(prev_df)
        lines.append(f"<summary>📋 Yesterday's Graded Slate ({prev_date} · {prev_summary})</summary>")
        lines.append("")
        lines.append("| Matchup & Score | Graded Plays |")
        lines.append("| :--- | :--- |")
        for row in prev_df.to_dict(orient="records"):
            matchup = f"**{row['away_team_name']}** {'vs' if row.get('is_neutral') else '@'} **{row['home_team_name']}**"
            score = (
                f"Final {int(row['actual_away_pts'])}-{int(row['actual_home_pts'])}"
                if pd.notna(row.get("actual_home_pts")) and pd.notna(row.get("actual_away_pts"))
                else "Pending"
            )
            badges: list[str] = []
            sb = _format_graded_badge(
                row.get("spread_result"),
                row.get("spread_units"),
                margin=row.get("spread_cover_margin"),
                clv=row.get("spread_clv"),
                is_ml=False,
            )
            if sb:
                badges.append(f"{row['spread_pick_team']} {_fmt_spread(row['spread_pick_line'])} {sb}")
            tb = _format_graded_badge(
                row.get("total_result"),
                row.get("total_units"),
                margin=row.get("total_cover_margin"),
                clv=row.get("total_clv"),
                is_ml=False,
            )
            if tb:
                badges.append(f"{row['total_pick_side']} {float(row['total_pick_line']):.1f} {tb}")
            mb = _format_graded_badge(
                row.get("ml_result"),
                row.get("ml_units"),
                margin=row.get("ml_win_margin"),
                clv=row.get("ml_clv"),
                is_ml=True,
            )
            if mb:
                badges.append(f"{row['ml_pick_team']} {_fmt_odds(row['ml_pick_odds'])} {mb}")
            play_txt = "<br>".join(badges) if badges else "Pass"
            lines.append(f"| {matchup}<br><sub>{score}</sub> | {play_txt} |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    inj_count = int(len(inj_df)) if inj_df is not None and not inj_df.empty else 0
    lines.append("<details>")
    lines.append(f"<summary>🏥 Injury Report & Ghost Filter ({inj_count} listed)</summary>")
    lines.append("")
    if inj_df is None or inj_df.empty:
        lines.append("_No active Out/Doubtful injury reports affecting today's D-I slate._")
    else:
        lines.append("| Team / Player | Status | 14d & Impact |")
        lines.append("| :--- | :---: | :---: |")
        for r in inj_df.sort_values(["is_ghost", "impact_pts"], ascending=[True, False]).to_dict(
            orient="records"
        ):
            t_id = str(r["team_id"])
            t_name = team_name_map.get(t_id, t_id)
            imp_val = float(r.get("impact_pts") or 0.0)
            if r.get("is_ghost"):
                tag = "Ghost / Cleared (0.0)"
            elif imp_val <= 0.0:
                tag = "Watch Only (0.0)"
            else:
                tag = f"-{imp_val:.2f} pts"
            stats_14d = f"{float(r.get('mpg_14d') or 0.0):.1f}m / {float(r.get('ppg_14d') or 0.0):.1f}p"
            lines.append(
                f"| **{t_name}**<br><sub>{r.get('athlete_name', 'Player')}</sub> "
                f"| {r.get('status_clean', '')} "
                f"| {tag}<br><sub>{stats_14d}</sub> |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    lines.append("<details>")
    lines.append(f"<summary>📐 Upcoming Pass & Full Math ({len(upcoming_pass_df)} pass · {total_games} total)</summary>")
    lines.append("")
    if upcoming_pass_df.empty:
        lines.append("_No remaining upcoming Pass / Off-Board games today._")
    else:
        lines.append("| Matchup (CT) | Spread (Mod/Bk) | Total & ML |")
        lines.append("| :--- | :---: | :---: |")
        for row in upcoming_pass_df.to_dict(orient="records"):
            b_tot = f"{float(row['book_total']):.1f}" if pd.notna(row.get("book_total")) else "—"
            a_ml = _fmt_odds(row.get("away_ml")) or "—"
            h_ml = _fmt_odds(row.get("home_ml")) or "—"
            h_wp = float(row.get("home_win_prob") or 50.0)
            fnote = f" · {row['filter_note']}" if row.get("filter_note") else ""
            lines.append(
                f"| {_format_matchup_cell(row)} "
                f"| Mod {_fmt_spread(row.get('proj_spread'))}<br><sub>Bk {_fmt_spread(row.get('book_spread'))}{fnote}</sub> "
                f"| Mod {float(row['proj_total_pts']):.1f} / Bk {b_tot}<br><sub>Home {h_wp:.0f}% · {a_ml}/{h_ml}</sub> |"
            )
    lines.append("")
    lines.append("</details>")

    markdown_text = "\n".join(lines).strip() + "\n"
    config.SIGNALS_REPORT_FILE.write_text(markdown_text, encoding="utf-8")
    config.README_FILE.write_text(markdown_text, encoding="utf-8")
    logger.info(
        "Synced dashboard to %s and %s (%d upcoming active, %d live/final).",
        config.README_FILE,
        config.SIGNALS_REPORT_FILE,
        len(upcoming_active_df),
        len(live_finished_df),
    )
    return markdown_text
```

## Model Metadata & Regime-Pure Nested Walk-Forward CV (`models/model_meta.pkl`)
```json
{
  "schema_rev": 4,
  "model_version": "4.1-production",
  "n_train_games": 11333,
  "latest_game_date": "2026-12-11",
  "trained_at_ct": "Dec 12, 2026 10:46 AM CST",
  "margin_feature_cols": [
    "kenpom_margin",
    "maturity_x_kenpom",
    "anch_ortg_diff",
    "anch_drtg_diff",
    "efg_diff",
    "opp_efg_diff",
    "tov_diff",
    "opp_tov_diff",
    "oreb_diff",
    "ftr_diff",
    "ft_pct_diff",
    "is_home_court",
    "rest_diff",
    "b2b_diff"
  ],
  "total_feature_cols": [
    "tot_kenpom_sum",
    "tot_exp_pace",
    "home_tot_ortg",
    "home_tot_drtg",
    "away_tot_ortg",
    "away_tot_drtg",
    "tot_efg_mean",
    "tot_opp_efg_mean",
    "tot_fg3a_rate_mean",
    "tot_fta_rate_mean",
    "tot_tov_rate_mean",
    "tot_oreb_pct_mean",
    "tot_ft_pct_mean",
    "home_is_b2b",
    "away_is_b2b",
    "is_home_court",
    "sample_maturity"
  ],
  "margin_ridge_weight": 1.0,
  "total_ridge_weight": 1.0,
  "spread_resid_mean": -0.3002,
  "spread_resid_mean_home": -0.3002,
  "spread_resid_mean_neutral": 0.0,
  "spread_resid_mean_global": -0.3194,
  "spread_resid_std": 11.7577,
  "spread_rmse_raw": 11.7569,
  "spread_sigma": 11.7577,
  "spread_sigma_model": {
    "intercept": 10.97272,
    "coef": [
      1.22829,
      0.73429,
      0.59138,
      0.43439
    ],
    "lo": 9.0,
    "hi": 15.5
  },
  "total_resid_mean": 0.558,
  "total_resid_std": 17.0326,
  "total_rmse_raw": 17.0312,
  "total_sigma": 17.0326,
  "total_sigma_model": {
    "intercept": 17.15055,
    "coef": [
      -0.11357,
      0.74289,
      0.22874,
      -0.36578
    ],
    "lo": 12.0,
    "hi": 20.5
  },
  "cv_metrics": {
    "n_oos_games": 6222,
    "val_start_date": "2025-11-13",
    "val_end_date": "2026-12-11",
    "spread_mae": 9.28,
    "ridge_only_spread_mae": 9.28,
    "nested_spread_mae": 9.28,
    "total_mae": 13.49,
    "ridge_only_total_mae": 13.48,
    "nested_total_mae": 13.48,
    "winner_acc": 0.7123,
    "log_loss": 0.5377,
    "brier_score": 0.1834
  },
  "cv_folds": [
    {
      "fold": 1,
      "regime": "S2026 Early",
      "start_date": "2025-11-13",
      "end_date": "2025-12-16",
      "n_train": 5111,
      "n_val": 1162,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.91,
      "nested_spread_mae": 9.91,
      "ridge_total_mae": 13.4,
      "nested_total_mae": 13.4
    },
    {
      "fold": 2,
      "regime": "S2026 Early",
      "start_date": "2025-12-17",
      "end_date": "2026-01-22",
      "n_train": 6273,
      "n_val": 1492,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.11,
      "nested_spread_mae": 9.11,
      "ridge_total_mae": 13.85,
      "nested_total_mae": 13.85
    },
    {
      "fold": 3,
      "regime": "S2026 Late",
      "start_date": "2026-01-23",
      "end_date": "2026-02-09",
      "n_train": 7765,
      "n_val": 860,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 8.82,
      "nested_spread_mae": 8.82,
      "ridge_total_mae": 13.68,
      "nested_total_mae": 13.68
    },
    {
      "fold": 4,
      "regime": "S2026 Late",
      "start_date": "2026-02-10",
      "end_date": "2026-02-26",
      "n_train": 8625,
      "n_val": 810,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 8.6,
      "nested_spread_mae": 8.6,
      "ridge_total_mae": 13.32,
      "nested_total_mae": 13.32
    },
    {
      "fold": 5,
      "regime": "S2026 Late",
      "start_date": "2026-02-27",
      "end_date": "2026-03-15",
      "n_train": 9435,
      "n_val": 684,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.0,
      "nested_spread_mae": 9.0,
      "ridge_total_mae": 13.21,
      "nested_total_mae": 13.21
    },
    {
      "fold": 6,
      "regime": "S2026 Late",
      "start_date": "2026-03-17",
      "end_date": "2026-04-06",
      "n_train": 10119,
      "n_val": 105,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.76,
      "nested_spread_mae": 9.76,
      "ridge_total_mae": 12.03,
      "nested_total_mae": 12.03
    },
    {
      "fold": 7,
      "regime": "S2027 Active",
      "start_date": "2026-11-12",
      "end_date": "2026-12-11",
      "n_train": 10224,
      "n_val": 1109,
      "inner_w_m": 1.0,
      "inner_w_t": 1.0,
      "ridge_spread_mae": 9.86,
      "nested_spread_mae": 9.86,
      "ridge_total_mae": 13.32,
      "nested_total_mae": 13.32
    }
  ],
  "ridge_alpha_grid": {
    "min_alpha": 10.0,
    "max_alpha": 31622.776601683792,
    "n_grid": 45,
    "sample_alphas": [
      10.0,
      43.2876,
      187.3817,
      811.1308,
      3511.1917,
      15199.1108
    ],
    "margin": 10.0,
    "total": 43.2876
  }
}
```

## Forward Projections & Graded Logs (`data/historical_projections.csv`)
Total logged rows: 362 (showing latest 60)
```csv
game_date,model_version,game_state,away_team_name,home_team_name,proj_home_margin,proj_total_pts,book_spread,book_total,odds_provider,lines_captured,spread_pick_side,spread_pick_line,spread_edge_pts,spread_cover_prob,spread_edge_pct,is_sweet_spot,total_pick_side,total_pick_line,total_edge_pts,total_cover_prob,total_edge_pct,ml_pick_side,ml_pick_odds,ml_edge_pct,ml_model_prob,actual_away_pts,actual_home_pts,spread_result,spread_units,spread_cover_margin,total_result,total_units,total_cover_margin,ml_result,ml_units,ml_win_margin,spread_clv,total_clv,ml_clv,graded
2026-12-12,4.1-production,pre,Tennessee Tech,Arizona,14.43,172.35,-23.5,175.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Ohio State,Notre Dame,1.04,150.81,-1.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,FAU,VCU,9.85,156.52,-10.5,156.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Texas A&M-CC,Boise St,14.78,159.62,-17.5,157.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Florida St,Texas A&M,2.04,170.42,-6.5,170.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,UC Riverside,California,15.55,153.08,-15.5,150.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Chicago St,Valparaiso,12.65,143.72,-16.5,138.5,Draft Kings,True,AWAY,15.5,3.54,55.4,2.4,False,OVER,138.5,5.56,56.0,3.6,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Arkansas St,St Thomas,1.43,168.73,-2.5,168.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Florida A&M,Tulsa,34.62,146.18,-32.5,145.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,AR-Pine Bluff,E Illinois,13.31,143.27,-14.5,141.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,UIC,Milwaukee,-5.44,141.3,5.5,143.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Louisiana,Oral Roberts,7.79,137.11,-6.5,133.5,Draft Kings,True,HOME,-5.5,6.06,58.9,6.0,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Texas Southern,Georgia St,14.84,154.86,-13.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,OVER,146.5,8.36,58.8,6.2,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,St John's,Alabama,-10.33,173.73,3.5,175.5,Draft Kings,True,AWAY,-3.5,8.15,60.8,7.8,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Washington St,UNLV,3.46,150.97,-4.5,155.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Louisville,Kentucky,-2.24,153.33,2.5,152.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Youngstown St,South Carolina,17.76,144.78,-17.5,143.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,NC A&T,Furman,5.2,147.76,-10.5,147.5,Draft Kings,True,AWAY,11.5,7.27,60.3,7.2,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,SC Upstate,Davidson,23.4,140.38,-21.5,139.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,SF Austin,Louisiana Tech,0.08,145.51,-1.5,140.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,OVER,140.5,5.28,55.6,4.4,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Norfolk St,Hampton,4.04,136.84,-4.5,133.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Indiana St,Oregon,17.6,147.96,-19.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Clemson,TCU,13.43,144.64,-9.5,143.5,Draft Kings,True,HOME,-9.5,4.11,56.2,3.2,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Fullerton,BYU,17.86,172.17,-22.5,172.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Seton Hall,Rutgers,2.26,142.99,-2.5,139.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Kansas City,SE Missouri,-2.31,154.13,-1.5,148.5,Draft Kings,True,AWAY,1.5,4.92,57.5,4.9,True,OVER,148.5,5.63,56.0,4.3,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,San Francisco,Fresno St,3.66,146.93,-1.5,144.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Northwestern,Michigan,14.97,154.12,-17.5,151.5,Draft Kings,True,AWAY,17.5,6.01,58.6,4.7,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Mercyhurst,Syracuse,24.09,140.49,-23.5,133.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,OVER,134.5,6.19,56.8,3.1,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Utah Valley,Pacific,2.48,141.79,-3.5,140.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,UNC Wilmington,GA Southern,-7.05,162.94,5.5,162.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,ETSU,Jax State,-0.88,135.62,1.5,134.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Miami,Texas,-0.42,152.93,-1.5,153.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Montana,Cal Poly,5.08,149.4,-5.5,153.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Idaho,S Dakota St,6.91,149.85,-4.5,144.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,OVER,144.5,5.35,55.7,3.3,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,FIU,Xavier,19.32,166.58,-23.5,167.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Elon,Richmond,4.91,149.03,-7.5,146.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Mississippi St,Marquette,8.22,143.5,-8.5,143.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,DePaul,Saint Louis,-3.27,154.13,-2.5,147.5,Draft Kings,True,AWAY,2.5,6.48,59.1,6.0,True,OVER,147.5,6.28,56.4,4.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Saint Mary's,New Mexico,1.75,157.25,-5.5,152.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,UMass,Kent State,5.5,144.15,-5.5,147.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,South Florida,Dayton,-4.7,154.66,-2.5,154.5,Draft Kings,True,AWAY,2.5,7.09,60.2,6.7,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,UAB,Western KY,8.48,156.86,-7.5,156.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Colgate,Iona,-2.75,133.05,1.5,131.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Missouri,Nebraska,4.05,150.93,-5.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Siena,UAlbany,-14.52,169.2,10.5,171.5,Draft Kings,True,AWAY,-10.5,6.02,58.6,5.6,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Samford,Presbyterian,-1.65,151.72,-1.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Canisius,Duquesne,24.17,137.38,-22.5,136.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Kansas,UConn,-0.4,152.1,-4.5,148.5,Draft Kings,True,AWAY,3.5,4.34,56.4,5.0,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,S Illinois,Little Rock,-7.54,156.74,3.5,153.5,Draft Kings,True,AWAY,-3.5,3.96,56.0,2.5,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,IU Indy,Loyola Chicago,10.48,151.79,-12.5,153.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Yale,Santa Barbara,11.98,133.12,-7.5,134.5,Draft Kings,True,HOME,-7.5,5.46,58.1,5.5,True,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,C Arkansas,Colorado,11.65,145.85,-11.5,148.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Southern Utah,San José St,14.91,147.23,-13.5,149.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Gonzaga,Creighton,-2.6,160.8,-1.5,160.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Sam Houston,Nevada,10.52,156.11,-14.5,152.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,North Dakota,CSU Northridge,7.29,163.54,-10.5,164.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Winthrop,Utah State,34.39,168.96,-31.5,171.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,Santa Clara,Murray St,4.55,164.52,-3.5,166.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
2026-12-12,4.1-production,pre,SE Louisiana,Hawai'i,9.64,140.86,-11.5,136.5,Draft Kings,True,PASS,,0.0,0.0,0.0,False,PASS,,0.0,0.0,0.0,PASS,,0.0,,,,,,,,,,,,,,,,False
```
