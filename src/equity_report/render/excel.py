"""Formula-driven Excel model (openpyxl) -> bytes.

Colour code: blue = hard-coded input, black = formula, green = link to another sheet,
yellow fill = key assumption the user is expected to change. Amounts in USD millions,
per-share values in USD. The DCF starts from the base period on the Assumptions sheet (trailing
twelve months to the latest 10-Q when available) and discounts from the price date. Changing any yellow cell recalculates DCF, sensitivity, scenarios
and the summary. A test recalculates this workbook in LibreOffice and checks it matches the
Python engine to 1e-6.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as L

from ..engine.analysis import Report
from ..engine.dcf import FOMC_NOTE

FONT = "Arial"
BLUE, GREEN, BLACK, WHITE = "0000FF", "008000", "000000", "FFFFFF"
HDR = PatternFill("solid", fgColor="1A1A4E")
KEY = PatternFill("solid", fgColor="FFFF00")
STRIPE = PatternFill("solid", fgColor="F2F2F2")
F_M = '#,##0;(#,##0);"-"'
F_PS = '$#,##0.00;($#,##0.00);"-"'
F_PCT = '0.0%;(0.0%);"-"'
F_X = '0.0"x"'
M = 1e6
FIN_ROWS = [("revenue", "Revenue"), ("operating_income", "Operating income"), ("net_income", "Net income"),
            ("eps_diluted", "Diluted EPS ($)"), ("total_assets", "Total assets"), ("total_liabilities", "Total liabilities"),
            ("total_equity", "Shareholders' equity"), ("cash", "Cash & equivalents"), ("debt", "Total debt"),
            ("operating_cf", "Cash from operations"), ("capex", "Capital expenditures"),
            ("depreciation", "Depreciation & amortization"), ("interest_expense", "Interest expense"),
            ("dividends", "Dividends paid")]



def _margin_fml(mult: str, t_ref: str) -> str:
    """Excel FCFF margin for year t (= dcf.margin_path): B29 fading linearly to B41 by year B42, x mult."""
    return (f"{mult}*(Assumptions!$B$41+(Assumptions!$B$29-Assumptions!$B$41)"
            f"*MAX(0,1-{t_ref}/Assumptions!$B$42))")


def _norm_note(A: dict) -> str:
    yrs = A.get("fcf_margin_norm_years") or []
    return f"median FCFF margin FY{yrs[0]}-FY{yrs[-1]}" if yrs else "multi-year median FCFF margin"

def _f(color=BLACK, bold=False, size=10):
    return Font(name=FONT, color=color, bold=bold, size=size)


def _title(ws, text, sub=None):
    ws["A1"], ws["A1"].font = text, _f(bold=True, size=14)
    if sub:
        ws["A2"], ws["A2"].font = sub, _f("595959", size=9)


def _hdr(ws, row, values, col=1):
    for j, v in enumerate(values):
        c = ws.cell(row=row, column=col + j, value=v)
        c.font, c.fill = _f(WHITE, True), HDR
        c.alignment = Alignment(horizontal="center", vertical="center")


def _put(ws, ref, value, fmt=None, color=BLACK, bold=False, fill=None, note=None):
    c = ws[ref]
    c.value, c.font = value, _f(color, bold)
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = fill
    if note:
        c.comment = Comment(note, "MacroPulse")
    return c


def _num(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v) else float(v)


def _growth_fml(g1: str, t: str, n: int, half_life) -> str:
    """Year-t growth: decay of the excess over terminal growth (Assumptions!B28) with half-life B31,
    rescaled so year n is exactly terminal growth; linear fade when there is no half-life (same as dcf.growth_path)."""
    gT = "Assumptions!$B$28"
    if n <= 1:
        return f"={g1}"
    if not half_life:
        return f"={g1}+({gT}-{g1})*({t}-1)/{n - 1}"
    phi = "0.5^(1/Assumptions!$B$31)"
    return f"={gT}+({g1}-{gT})*(({phi})^({t}-1)-({phi})^{n - 1})/(1-({phi})^{n - 1})"


def build(rep: Report, chart_png: bytes | None = None) -> bytes:
    b, val, ctx = rep.bundle, rep.val, rep.ctx
    fin: pd.DataFrame = val["history"]
    years = list(fin.index.astype(str))
    ny = len(years)
    A, rg = val["assumptions"], val["regime"]
    N = int(A["projection_years"])
    last_col = L(1 + ny)
    src = "; ".join(b.get("sources", []))
    wb = Workbook()

    # ── Financials ──
    wf = wb.active
    wf.title = "Financials"
    _title(wf, f"{b['name']} ({b['ticker']}) — annual financials (USD millions)", f"Source: {src}")
    t12 = val.get("ttm")
    ttm_col = L(2 + ny) if t12 else None
    _hdr(wf, 4, ["Item (USD m)"] + [f"FY{y}" for y in years] + ([f"TTM {t12['period_end']}"] if t12 else []))
    wf.cell(row=5, column=1, value="Fiscal year end").font = _f()
    for j, y in enumerate(years):
        c = wf.cell(row=5, column=2 + j, value=str(fin.loc[y, "fy_end"]) if "fy_end" in fin else y)
        c.font, c.alignment = _f(BLUE), Alignment(horizontal="right")
    R = {}
    for i, (k, label) in enumerate(FIN_ROWS):
        r = 6 + i
        R[k] = r
        wf.cell(row=r, column=1, value=label).font = _f()
        for j, y in enumerate(years):
            v = _num(fin.loc[y, k]) if k in fin.columns else None
            if v is not None and k != "eps_diluted":
                v /= M
            c = wf.cell(row=r, column=2 + j, value=v)
            c.font, c.number_format = _f(BLUE), ('$0.00' if k == "eps_diluted" else F_M)
        if t12 and k in t12 and k != "eps_diluted":
            v = _num(t12[k])
            c = wf.cell(row=r, column=2 + ny, value=v / M if v is not None else None)
            c.font, c.number_format = _f(BLUE), F_M
            if k == "interest_expense" and t12.get("interest_expense_from_fy"):
                c.comment = Comment("No year-to-date interest in the 10-Q under the 10-K's tags: "
                                    "last fiscal year's interest used.", "MacroPulse")
    if t12:
        c = wf.cell(row=5, column=2 + ny, value=f"10-Q {t12['period_end']}")
        c.font, c.alignment = _f(BLUE), Alignment(horizontal="right")
    r0 = 6 + len(FIN_ROWS) + 1
    _hdr(wf, r0, ["Ratios & derived"] + [f"FY{y}" for y in years] + ([f"TTM {t12['period_end']}"] if t12 else []))
    ratios = [
        ("Revenue growth", lambda c, p: f'=IFERROR({c}{R["revenue"]}/{p}{R["revenue"]}-1,"")' if p else None, F_PCT),
        ("Operating margin", lambda c, p: f'=IFERROR({c}{R["operating_income"]}/{c}{R["revenue"]},"")', F_PCT),
        ("Net margin", lambda c, p: f'=IFERROR({c}{R["net_income"]}/{c}{R["revenue"]},"")', F_PCT),
        ("ROE", lambda c, p: f'=IFERROR({c}{R["net_income"]}/{c}{R["total_equity"]},"")', F_PCT),
        ("Liabilities / equity", lambda c, p: f'=IFERROR({c}{R["total_liabilities"]}/{c}{R["total_equity"]},"")', F_X),
        ("FCFF (CFO - CapEx + interest x (1 - tax))",
         lambda c, p: f'={c}{R["operating_cf"]}-{c}{R["capex"]}+ABS({c}{R["interest_expense"]})*(1-Assumptions!$B$19)',
         F_M),
        ("FCF margin", lambda c, p: f'=IFERROR(({c}{R["operating_cf"]}-{c}{R["capex"]}+ABS({c}{R["interest_expense"]})'
                                    f'*(1-Assumptions!$B$19))/{c}{R["revenue"]},"")', F_PCT),
        ("EBITDA (EBIT + D&A)", lambda c, p: f'={c}{R["operating_income"]}+{c}{R["depreciation"]}', F_M),
        ("Net debt", lambda c, p: f'={c}{R["debt"]}-{c}{R["cash"]}', F_M),
    ]
    RR = {}
    for i, (label, fn, fmt) in enumerate(ratios):
        r = r0 + 1 + i
        RR[label] = r
        wf.cell(row=r, column=1, value=label).font = _f()
        for j in range(ny + (1 if t12 else 0)):
            is_ttm = j == ny
            if is_ttm and label == "Liabilities / equity":          # total liabilities not taken from the 10-Q
                continue
            fml = fn(L(2 + j), L(1 + j) if j and not is_ttm else None)
            if is_ttm and label == "Revenue growth" and t12.get("ytd_growth") is not None:
                fml = _num(t12["ytd_growth"])     # year-to-date vs same period last year (10-Q), not TTM vs FY
            if fml is not None:
                c = wf.cell(row=r, column=2 + j, value=fml)
                c.font, c.number_format = _f(BLUE if isinstance(fml, float) else BLACK), fmt
                if is_ttm and label == "Revenue growth":
                    c.comment = Comment("Year-to-date revenue vs. the same period last year (10-Q)", "MacroPulse")
    wf.column_dimensions["A"].width = 38
    for j in range(ny + (1 if t12 else 0)):
        wf.column_dimensions[L(2 + j)].width = 13
    wf.freeze_panes = "B6"

    # ── Assumptions ──
    wa = wb.create_sheet("Assumptions")
    _title(wa, "Assumptions — edit the yellow cells", "Blue = input · Green = link · Black = formula")
    _hdr(wa, 4, ["Item", "Value", "Basis / note"])
    be = A["beta_est"]
    beta_note = (f"{be['n_weeks']}w weekly (raw {be['raw_weekly']:.2f}) and {be['n_months']}m monthly "
                 f"(raw {be['raw_monthly']:.2f}) regressions vs S&P 500 weighted 2:5 by window length, Blume-adjusted"
                 if be.get("raw_monthly") is not None else
                 f"{be['n_weeks']}w weekly regression vs S&P 500, raw {be['raw']:.2f}, Blume-adjusted")
    inp = val["inputs"]
    HL = inp.get("half_life")

    def _opt(x):
        return _num(x) if x is not None else "n/a"
    rows = [
        (5, "Company", b["name"], None, BLUE, False, f"CIK {b.get('cik') or '-'}"),
        (6, "Ticker", b["ticker"], None, BLUE, False, ""),
        (7, "Price date", b["as_of"], None, BLUE, False, "last close in the price history"),
        (8, "Share price ($)", b["last_price"], F_PS, BLUE, False, "Yahoo Finance close"),
        (9, "Shares outstanding", b["shares"], "#,##0", BLUE, False, "dei:EntityCommonStockSharesOutstanding (all classes)"),
        (10, "Market cap ($m)", "=B8*B9/1E6", F_M, BLACK, False, ""),
        (12, "Risk-free rate", A["risk_free_used"], F_PCT, BLUE, True, f"source: {A['risk_free_source']}"),
        (13, "Equity risk premium (base)", A["erp_base"], F_PCT, BLUE, True, "US implied ERP typically 4-6%"),
        (14, "Regime ERP shift", rg["erp_shift"], F_PCT, BLUE, True, f"MacroPulse regime: {rg['regime']}"),
        (15, "Equity risk premium used", "=B13+B14", F_PCT, BLACK, False, ""),
        (16, "Beta", A["beta_used"], "0.00", BLUE, True, beta_note),
        (17, "Cost of equity", "=B12+B16*B15", F_PCT, BLACK, False, "CAPM"),
        (18, "Pre-tax cost of debt", A["cost_of_debt_used"], F_PCT, BLUE, True, "interest expense / debt, clipped 3-10%"),
        (19, "Tax rate", A["tax_rate"], F_PCT, BLUE, True, "21% federal + ~4% state"),
        (20, "After-tax cost of debt", "=B18*(1-B19)", F_PCT, BLACK, False, ""),
        (21, "Total debt ($m)", val["debt"] / M, F_M, BLUE, False, f"balance sheet {A['balance_sheet_date']}"),
        (22, "Cash ($m)", val["cash"] / M, F_M, BLUE, False, f"balance sheet {A['balance_sheet_date']}"),
        (23, "Net debt ($m)", "=B21-B22", F_M, BLACK, False, ""),
        (24, "Equity weight", "=IFERROR(B10/(B10+B21),1)", F_PCT, BLACK, False, "market values"),
        (25, "WACC", "=B24*B17+(1-B24)*B20", F_PCT, BLACK, False, ""),
        (27, "Year-1 revenue growth", A["growth_high_used"], F_PCT, BLUE, True,
         f"{A['growth_source']}; default clipped to -10%..50%"),
        (28, "Terminal growth", A["terminal_growth"], F_PCT, BLUE, True, "keep at or below long-run nominal GDP"),
        (29, "FCFF margin", A["fcf_margin_used"], F_PCT, BLUE, True,
         f"{A['fcf_margin_source']}; FCFF = CFO - CapEx + interest x (1 - tax)"),
        (30, "Projection years", N, "0", BLUE, False, "sheet layout is generated for this value"),
        (31, "Growth half-life (years)", HL if HL else "linear", "0.0", BLUE, True,
         "excess growth over terminal halves every this many years; year N lands on terminal growth"),
        (32, "Macro regime", rg["regime"], None, BLUE, False, rg["source"]),
        (34, "Base period", A["base_period"], None, BLUE, False, f"period end {A['base_period_end']}"),
        (35, "Base revenue ($m)", inp["revenue0"] / M, F_M, BLUE, True,
         "trailing twelve months (10-K + 10-Q year-to-date - prior-year year-to-date)" if t12 else "last fiscal year"),
        (36, "Stub (years)", inp["stub"], "0.000", BLUE, False,
         "years from the base period end to the price date; discount exponent = t - stub"),
        (37, "Market-implied year-1 growth", _opt(A["implied_growth"]), F_PCT, BLUE, False,
         "reverse DCF: growth at which the base value equals the price (other inputs held; computed, not live)"),
        (38, "Market-implied WACC", _opt(A["implied_wacc"]), F_PCT, BLUE, False,
         "reverse DCF: WACC at which the base value equals the price (computed, not live)"),
        (39, "Dilution factor (diluted / basic)", A["dilution_factor"], "0.0000", BLUE, True,
         (f"weighted-average diluted / basic shares, {A['dilution_period']} (RSUs, options)"
          if A.get("dilution_period") else "no diluted share count in the filings: 1.0")),
        (40, "Diluted shares", "=B9*B39", "#,##0", BLACK, False,
         "used for every per-share value; market cap and WACC weights use basic shares (B9)"),
        (41, "Normalized FCFF margin", A["fcf_margin_target"] if A.get("fcf_margin_target") is not None else "=B29",
         F_PCT, BLUE, True,
         (f"{_norm_note(A)}; the FCFF margin (B29) fades linearly to this by year B42, then stays flat"
          if A.get("fcf_margin_target") is not None
          else "= B29: margin held flat (TTM not below the multi-year median, or overridden)"
          + (f"; {_norm_note(A)} is {A['fcf_margin_normalized']:.1%}" if A.get("fcf_margin_normalized") is not None else ""))),
        (42, "Margin fade years", A.get("fcf_margin_fade_years") or 1, "0", BLUE, True,
         "year by which B29 reaches B41: margin_t = B41 + (B29 - B41) x MAX(0, 1 - t / B42)"),
    ]
    for r, label, v, fmt, color, key, note in rows:
        wa.cell(row=r, column=1, value=label).font = _f()
        _put(wa, f"B{r}", v, fmt, color, fill=KEY if key else None)
        wa.cell(row=r, column=3, value=note).font = _f("595959", size=9)
    wa.column_dimensions["A"].width = 28
    wa.column_dimensions["B"].width = 18
    wa.column_dimensions["C"].width = 64

    # ── DCF ──
    wd = wb.create_sheet("DCF")
    _title(wd, "DCF — FCFF (CFO - CapEx + after-tax interest), discounted from the price date",
           f"USD millions · base {A['base_period']} · growth decays to terminal g by year {N} "
           + (f"(half-life {HL:g}y)" if HL else "(linear)"))
    cols = [L(3 + i) for i in range(N)]
    lc = cols[-1]
    _hdr(wd, 4, ["Item", f"Base: {A['base_period']}"] + [f"Year {i + 1}" for i in range(N)])
    for r, t in {5: "Year t", 6: "Revenue growth", 7: "Revenue", 8: "Free cash flow (FCFF)", 9: "Discount factor",
                 10: "PV of FCF", 11: "Discount period (t - stub)"}.items():
        wd.cell(row=r, column=1, value=t).font = _f()
    _put(wd, "B5", 0, "0")
    _put(wd, "B7", "=Assumptions!B35", F_M, GREEN)
    for i, c in enumerate(cols):
        p = L(2 + i)
        _put(wd, f"{c}5", i + 1, "0", BLUE)
        _put(wd, f"{c}6", _growth_fml("Assumptions!$B$27", f"{c}5", N, HL), F_PCT)
        _put(wd, f"{c}7", f"={p}7*(1+{c}6)", F_M)
        _put(wd, f"{c}8", f"={c}7*{_margin_fml('1', f'{c}5')}", F_M)
        _put(wd, f"{c}9", f"=1/(1+Assumptions!$B$25)^{c}11", "0.0000")
        _put(wd, f"{c}10", f"={c}8*{c}9", F_M)
        _put(wd, f"{c}11", f"={c}5-Assumptions!$B$36", "0.000")
    out = [(12, "Sum of PV (FCF)", f"=SUM({cols[0]}10:{lc}10)", F_M),
           (13, "Terminal value (Gordon)", f"={lc}8*(1+Assumptions!B28)/(Assumptions!B25-Assumptions!B28)", F_M),
           (14, "PV of terminal value", f"=B13*{lc}9", F_M),
           (15, "Enterprise value", "=B12+B14", F_M),
           (16, "(-) Net debt", "=Assumptions!B23", F_M),
           (17, "Equity value", "=B15-B16", F_M),
           (18, "Intrinsic value per share ($)", "=B17*1E6/Assumptions!B40", F_PS),
           (19, "Share price ($)", "=Assumptions!B8", F_PS),
           (20, "Upside / (downside)", "=B18/B19-1", F_PCT),
           (21, "Terminal value % of EV", "=B14/B15", F_PCT),
           (22, "Implied EV / EBITDA" + (" (TTM)" if t12 else ""),
            f'=IFERROR(B15/Financials!{ttm_col or last_col}{RR["EBITDA (EBIT + D&A)"]},"")', F_X)]
    for r, label, fml, fmt in out:
        wd.cell(row=r, column=1, value=label).font = _f(bold=r in (18, 20))
        _put(wd, f"B{r}", fml, fmt, GREEN if fml.startswith(("=Assumptions", "=Financials")) else BLACK, bold=r in (18, 20))
    wd.column_dimensions["A"].width = 30
    for c in ["B"] + cols:
        wd.column_dimensions[c].width = 14

    # ── Sensitivity ──
    ws = wb.create_sheet("Sensitivity")
    _title(ws, "Sensitivity — value per share ($): WACC (rows) x terminal growth (columns)",
           "FCF path fixed from the DCF sheet; only the discount rate and terminal growth change")
    steps = [-0.01, -0.005, 0, 0.005, 0.01]          # terminal growth (columns), = dcf.SENS_STEPS
    w_steps = [-0.02, -0.01, 0, 0.01, 0.02]          # WACC (rows), = dcf.SENS_WACC_STEPS
    ws["A4"], ws["A4"].font, ws["A4"].fill = "WACC \\ g", _f(WHITE, True), HDR
    for j, s in enumerate(steps):
        c = ws.cell(row=4, column=2 + j, value=f"=Assumptions!$B$28+({s})")
        c.font, c.number_format, c.fill = _f(WHITE, True), F_PCT, HDR
    rf_, rt_ = f"DCF!${cols[0]}$8:${lc}$8", f"DCF!${cols[0]}$11:${lc}$11"
    for i, s in enumerate(w_steps):
        r = 5 + i
        c = ws.cell(row=r, column=1, value=f"=Assumptions!$B$25+({s})")
        c.font, c.number_format = _f(bold=True), F_PCT
        for j in range(len(steps)):
            g = f"{L(2 + j)}$4"
            cell = ws.cell(row=r, column=2 + j, value=(
                f'=IFERROR((SUMPRODUCT({rf_}/(1+$A{r})^{rt_})+DCF!${lc}$8*(1+{g})/($A{r}-{g})/(1+$A{r})^DCF!${lc}$11'
                f'-Assumptions!$B$23)*1E6/Assumptions!$B$40,"")'))
            cell.font, cell.number_format = _f(), F_PS
            if i == 2 and j == 2:
                cell.fill = KEY
    ws.cell(row=11, column=1, value="vs. share price").font = _f(bold=True)
    for i in range(len(steps)):
        c = ws.cell(row=12 + i, column=1, value=f"=A{5 + i}")
        c.font, c.number_format = _f(), F_PCT
        for j in range(len(steps)):
            cell = ws.cell(row=12 + i, column=2 + j, value=f'=IFERROR({L(2 + j)}{5 + i}/Assumptions!$B$8-1,"")')
            cell.font, cell.number_format = _f(), F_PCT
    # FOMC shock overlay (tab 13 scenarios): each one is a (WACC, g) point on the grid above.
    _hdr(ws, 18, ["FOMC scenario (tab 13)", "d rf", "d ERP", "d spread", "d g", "WACC", "g", "Value / share ($)",
                  "vs. price", "Tab-13 price shock"])
    for i, x in enumerate(val.get("fomc_overlay", [])):
        r = 19 + i
        ws.cell(row=r, column=1, value=x["title"]).font = _f()
        for col, k in ((2, "d_rf"), (3, "d_erp"), (4, "d_spread"), (5, "d_g")):
            _put(ws, f"{L(col)}{r}", x[k], '0.00%;(0.00%);"-"', BLUE)
        _put(ws, f"F{r}", f"=Assumptions!$B$24*(Assumptions!$B$12+B{r}+Assumptions!$B$16*(Assumptions!$B$15+C{r}))"
                          f"+(1-Assumptions!$B$24)*(Assumptions!$B$18+B{r}+D{r})*(1-Assumptions!$B$19)", F_PCT)
        _put(ws, f"G{r}", f"=Assumptions!$B$28+E{r}", F_PCT)
        _put(ws, f"H{r}", (f'=IFERROR((SUMPRODUCT({rf_}/(1+F{r})^{rt_})+DCF!${lc}$8*(1+G{r})/(F{r}-G{r})'
                           f'/(1+F{r})^DCF!${lc}$11-Assumptions!$B$23)*1E6/Assumptions!$B$40,"")'), F_PS, bold=True)
        _put(ws, f"I{r}", f'=IFERROR(H{r}/Assumptions!$B$8-1,"")', F_PCT)
        _put(ws, f"J{r}", x["tab13_price_shock"], F_PCT, BLUE)
    ws.cell(row=24, column=1, value=FOMC_NOTE).font = _f("595959", size=9)
    ws.column_dimensions["A"].width = 38
    for j in range(len(steps)):
        ws.column_dimensions[L(2 + j)].width = 14
    for c in "HIJ":
        ws.column_dimensions[c].width = 16

    # ── Scenarios (regime-weighted) ──
    wsc = wb.create_sheet("Scenarios")
    _title(wsc, f"Scenarios — probabilities set by the MacroPulse regime ({rg['regime']})",
           "Edit the blue deltas / probabilities; the expected value is probability-weighted")
    _hdr(wsc, 4, ["Scenario", "Growth delta", "FCF margin x", "WACC delta", "Probability", "Year-1 growth",
                  "Start FCF margin", "WACC", "Value / share ($)", "vs. price"])
    blk = 10
    for i, (nm, s) in enumerate(val["scenarios"].items()):
        r = 5 + i
        wsc.cell(row=r, column=1, value=nm).font = _f(bold=True)
        for col, v, fmt in ((2, s["d_growth"], F_PCT), (3, s["margin_mult"], "0.00"), (4, s["d_wacc"], F_PCT),
                            (5, s["prob"], F_PCT)):
            _put(wsc, f"{L(col)}{r}", v, fmt, BLUE, note=f"{rg['regime']} weight" if col == 5 else None)
        _put(wsc, f"F{r}", f"=Assumptions!$B$27+B{r}", F_PCT)
        _put(wsc, f"G{r}", f"=Assumptions!$B$29*C{r}", F_PCT)
        _put(wsc, f"H{r}", f"=Assumptions!$B$25+D{r}", F_PCT)
        b0 = blk + i * 6
        wsc.cell(row=b0, column=1, value=f"[{nm}] t / growth / revenue / FCF / PV").font = _f("595959", size=9)
        _put(wsc, f"B{b0 + 2}", "=DCF!B7", F_M, GREEN)
        for k in range(N):
            c, p = L(3 + k), L(2 + k)
            _put(wsc, f"{c}{b0}", k + 1, "0")
            _put(wsc, f"{c}{b0 + 1}", _growth_fml(f"$F${r}", f"{c}{b0}", N, HL), F_PCT)
            _put(wsc, f"{c}{b0 + 2}", f"={p}{b0 + 2}*(1+{c}{b0 + 1})", F_M)
            _put(wsc, f"{c}{b0 + 3}", f"={c}{b0 + 2}*{_margin_fml(f'$C${r}', f'{c}{b0}')}", F_M)
            _put(wsc, f"{c}{b0 + 4}", f"={c}{b0 + 3}/(1+$H${r})^({c}{b0}-Assumptions!$B$36)", F_M)
        lk = L(2 + N)
        ev = (f"SUM(C{b0 + 4}:{lk}{b0 + 4})+{lk}{b0 + 3}*(1+Assumptions!$B$28)/($H${r}-Assumptions!$B$28)"
              f"/(1+$H${r})^({lk}{b0}-Assumptions!$B$36)")
        _put(wsc, f"I{r}", f"=({ev}-Assumptions!$B$23)*1E6/Assumptions!$B$40", F_PS, bold=True)
        _put(wsc, f"J{r}", f"=I{r}/Assumptions!$B$8-1", F_PCT)
    wsc.cell(row=8, column=1, value="Probability-weighted").font = _f(bold=True)
    _put(wsc, "E8", "=SUM(E5:E7)", F_PCT, note="must be 100%")
    _put(wsc, "I8", "=SUMPRODUCT(E5:E7,I5:I7)", F_PS, bold=True, fill=KEY)
    _put(wsc, "J8", "=I8/Assumptions!$B$8-1", F_PCT, bold=True)
    for c, w in zip("ABCDEFGHIJ", (26, 12, 12, 11, 11, 13, 11, 10, 15, 11)):
        wsc.column_dimensions[c].width = w

    # ── Technicals / Patterns / Prices ──
    wt = wb.create_sheet("Technicals")
    _title(wt, "Multi-timeframe technical snapshot",
           "MACD(12,26,9) · slow stochastic KD(14,3,3) · RSI(14) · Bollinger(20,2) · ADX(14) · CMF(20)")
    _hdr(wt, 4, ["Indicator", "Monthly", "Weekly", "Daily"])
    tech = ctx["technical"]

    def cross(x):
        return f"{x['type']} ({x['date']})" if x else "none in last 10 bars"

    trows = [("Date", lambda s: s["date"]), ("Close", lambda s: s["close"]), ("MA alignment", lambda s: s["ma_alignment"]),
             ("MACD", lambda s: f"{s['macd']['state']}, histogram {s['macd']['hist_trend']}"),
             ("MACD last cross", lambda s: cross(s["macd"]["last_cross"])),
             ("KD %K / %D", lambda s: f"{s['kd']['k'] or 0:.0f} / {s['kd']['d'] or 0:.0f} ({s['kd']['zone']})"),
             ("KD last cross", lambda s: cross(s["kd"]["last_cross"])),
             ("RSI(14)", lambda s: f"{s['rsi']['value'] or 0:.0f} ({s['rsi']['zone']})"),
             ("Bollinger %B", lambda s: s["bollinger"]["pct_b"]),
             ("Bollinger squeeze", lambda s: "yes" if s["bollinger"]["squeeze"] else "no"),
             ("ADX", lambda s: f"{s['adx']['value'] or 0:.0f} ({s['adx']['trend_strength']})"),
             ("Chaikin money flow (20)", lambda s: s["cmf_20"])]
    for i, (label, fn) in enumerate(trows):
        r = 5 + i
        wt.cell(row=r, column=1, value=label).font = _f()
        for j, tf in enumerate(("Monthly", "Weekly", "Daily")):
            c = wt.cell(row=r, column=2 + j, value=fn(tech[tf]))
            c.font = _f(BLUE)
            if label in ("Close",):
                c.number_format = F_PS
            elif label in ("Bollinger %B", "Chaikin money flow (20)"):
                c.number_format = "0.00"
    r = 5 + len(trows) + 1
    _hdr(wt, r, ["Support / resistance (daily)", "Price ($)", "Touches", ""])
    for k, lab in (("resistance", "Resistance"), ("support", "Support")):
        for j, lv in enumerate(rep.sr.get(k, []), 1):
            r += 1
            wt.cell(row=r, column=1, value=f"{lab} {j}").font = _f()
            _put(wt, f"B{r}", lv["price"], F_PS, BLUE)
            _put(wt, f"C{r}", lv["touches"], "0", BLUE)
    r += 2
    _hdr(wt, r, ["Pattern screen (daily, 20 bars)", "Value", "", ""])
    for k in ("bullish_count", "bearish_count", "bull_score", "bear_score", "overall"):
        r += 1
        wt.cell(row=r, column=1, value=k).font = _f()
        _put(wt, f"B{r}", rep.screen[k], None, BLUE)
    for c, w in zip("ABCD", (30, 34, 34, 34)):
        wt.column_dimensions[c].width = w

    wp = wb.create_sheet("Patterns")
    _title(wp, "Candlestick patterns & indicator events (daily, last 120 bars)")
    _hdr(wp, 4, ["Date", "Signal", "Direction", "Strength", "Close ($)"])
    sig = pd.concat([rep.screen["_all_candles"], rep.screen["_all_signals"]], ignore_index=True)
    sig = sig[sig["date"] >= b["prices"].index[-min(120, len(b["prices"]))]].sort_values("date", ascending=False)
    for i, rr in enumerate(sig.itertuples(), start=5):
        for j, v in enumerate([str(pd.Timestamp(rr.date).date()), rr.name, rr.direction, int(rr.strength), float(rr.price)]):
            c = wp.cell(row=i, column=1 + j, value=v)
            c.font = _f(BLUE)
            if j == 4:
                c.number_format = F_PS
    for c, w in zip("ABCDE", (12, 40, 10, 9, 12)):
        wp.column_dimensions[c].width = w

    wpx = wb.create_sheet("Prices")
    d = rep.mtf["Daily"][0].iloc[-260:]
    cols_px = [c for c in ["open", "high", "low", "close", "volume", "ma5", "ma20", "ma50", "ma200", "macd", "signal",
                           "hist", "k", "d", "rsi", "bb_up", "bb_lo", "adx", "cmf"] if c in d.columns]
    _hdr(wpx, 1, ["date"] + cols_px)
    for i, (dt, row) in enumerate(d[cols_px].iterrows(), start=2):
        wpx.cell(row=i, column=1, value=dt.date()).number_format = "yyyy-mm-dd"
        for j, c in enumerate(cols_px):
            cell = wpx.cell(row=i, column=2 + j, value=_num(row[c]))
            cell.font = _f(BLUE, size=9)
            cell.number_format = "#,##0" if c == "volume" else "#,##0.00"
    wpx.freeze_panes = "B2"

    # ── Summary (first sheet) ──
    wsu = wb.create_sheet("Summary", 0)
    syn = "SYNTHETIC DEMO DATA — not a real company · " if b.get("is_synthetic") else ""
    _title(wsu, f"{b['name']} ({b['ticker']}) — equity report summary", f"{syn}Sources: {src}")
    if syn:
        wsu["A2"].font = _f("C00000", True)
    _hdr(wsu, 4, ["Item", "Value", "Note"])
    rb, v = ctx["rule_based"], ctx["valuation"]
    summ = [("Share price ($)", "=Assumptions!B8", F_PS, GREEN, b["as_of"]),
            ("DCF value / share, base ($)", "=DCF!B18", F_PS, GREEN,
             f"FCFF, base {A['base_period']}, {N}-year fade + Gordon terminal"),
            ("Upside, base", "=DCF!B20", F_PCT, GREEN, ""),
            ("Probability-weighted value ($)", "=Scenarios!I8", F_PS, GREEN, "bear/base/bull weighted by regime"),
            ("Upside, probability-weighted", "=Scenarios!J8", F_PCT, GREEN, ""),
            ("WACC", "=Assumptions!B25", F_PCT, GREEN, ""),
            ("Terminal growth", "=Assumptions!B28", F_PCT, GREEN, ""),
            ("Sensitivity range ($)", '=TEXT(MIN(Sensitivity!B5:F9),"$#,##0.00")&" - "&TEXT(MAX(Sensitivity!B5:F9),"$#,##0.00")',
             None, GREEN, "WACC ±2pp x g ±1pp"),
            ("Market-implied year-1 growth", "=Assumptions!B37", F_PCT, GREEN,
             f"reverse DCF; model uses {A['growth_high_used']:.1%}"),
            ("Market-implied WACC", "=Assumptions!B38", F_PCT, GREEN, f"reverse DCF; model uses {A['wacc']:.2%}"),
            ("Macro regime", rg["regime"], None, BLUE,
             f"weights bear/base/bull {rg['probs']['Bear']:.0%}/{rg['probs']['Base']:.0%}/{rg['probs']['Bull']:.0%}, "
             f"ERP shift {rg['erp_shift']:+.2%}"),
            ("52-week range ($)", f"{v['range_52w']['low']:,.2f} - {v['range_52w']['high']:,.2f}", None, BLUE, "")]
    for mname, bd in v["relative_bands"].items():
        summ.append((f"{mname} band value 10/50/90 ($)", f"{bd['low']:,.2f} / {bd['mid']:,.2f} / {bd['high']:,.2f}",
                     None, BLUE, "historical multiple percentiles x " + (f"{bd['eps_basis']} EPS" if "eps_basis" in bd
                                                                          else "current fundamentals")))
    for tf in ("Monthly", "Weekly", "Daily"):
        s = ctx["technical"][tf]
        summ.append((f"{tf} trend", f"{s['ma_alignment']}, MACD {s['macd']['state']}", None, BLUE, ""))
    summ += [("Pattern screen (daily)", f"{rep.screen['overall']} — bull {rep.screen['bull_score']} : bear "
              f"{rep.screen['bear_score']}", None, BLUE, "candles + indicator events, strength-weighted"),
             ("Rule-based rating", rb["rating"], None, BLUE, rb["basis"])]
    for i, (label, vv, fmt, color, note) in enumerate(summ):
        r = 5 + i
        wsu.cell(row=r, column=1, value=label).font = _f(bold=label.startswith(("DCF value", "Probability", "Rule")))
        _put(wsu, f"B{r}", vv, fmt, color)
        wsu.cell(row=r, column=3, value=note).font = _f("595959", size=9)
        if i % 2:
            for c in "ABC":
                wsu[f"{c}{r}"].fill = STRIPE
    nr = 5 + len(summ) + 1
    for k, t in enumerate(v["notes"] + ["Not investment advice. Results depend heavily on the yellow assumptions."]):
        wsu.cell(row=nr + k, column=1, value=f"* {t}").font = _f("C00000" if k < len(v["notes"]) else "595959", size=9)
    wsu.column_dimensions["A"].width = 32
    wsu.column_dimensions["B"].width = 34
    wsu.column_dimensions["C"].width = 52
    if chart_png:
        img = XLImage(io.BytesIO(chart_png))
        img.width, img.height = img.width * 0.5, img.height * 0.5
        wsu.add_image(img, "E4")
    for s in wb.worksheets:
        s.sheet_view.showGridLines = False
    wb.calculation.fullCalcOnLoad = True
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
