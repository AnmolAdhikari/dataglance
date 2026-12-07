"""Text and notebook (HTML) views of a Glance or a Comparison."""
from __future__ import annotations

import html

from ._describe import _fmt, _short

BLOCKS = " ▁▂▃▄▅▆▇█"


def spark(h: list) -> str:
    if not h:
        return ""
    return "".join(BLOCKS[min(8, int(round(v * 8)))] if v > 0 else " " for v in h)


def _summary(c) -> str:
    st = c.stats
    k = c.kind
    if k in ("number", "number as text") and "median" in st:
        s = f"median {_fmt(st['median'])} · mean {_fmt(st['mean'])}"
        if st.get("ci_low") == st.get("ci_low"):
            s += f" ({_fmt(st['ci_low'])} to {_fmt(st['ci_high'])})"
        s += f" · range {_fmt(st['min'])} to {_fmt(st['max'])}"
        return s
    if k == "id" and "min" in st:
        if st.get("min") is None:
            return "all different"
        return f"all different · {_fmt(st['min'])} to {_fmt(st['max'])}"
    if k == "boolean":
        return " · ".join(f"{_short(v, 12)} {n / max(c.n - c.missing, 1):.0%}" for v, n in c.top[:2])
    if k in ("date", "date as text") and "min" in st:
        s = f"{_fmt(st['min'])} to {_fmt(st['max'])}"
        if st.get("largest_gap_days"):
            s += f" · longest gap {st['largest_gap_days']:,} days"
        return s
    if k in ("category", "constant") and c.top:
        return " · ".join(f"{_short(v, 16)} {n / max(c.n - c.missing, 1):.0%}" for v, n in c.top[:3])
    if k == "text":
        return f"length {st.get('len_min', 0)} to {st.get('len_max', 0)} (median {_fmt(st.get('len_median', 0))})"
    if k == "id":
        return "all different"
    return ""


def glance_text(g) -> str:
    flags = g.all_flags
    nfix = sum(f.severity == "fix" for f in flags)
    head = (f"dataglance: {g.n_rows:,} rows × {g.n_cols} columns · "
            f"{len(flags)} issue{'s' if len(flags) != 1 else ''}" + (f" ({nfix} to fix)" if nfix else "")
            + (f" · {len(g.totals_rows)} totals row left out of the summaries" if g.totals_rows else ""))
    names = [_short(c.column, 22) for c in g.columns]
    w = max([len(x) for x in names] + [6])
    lines = [head, "", f"{'column':<{w}}  {'type':<14} {'missing':>8} {'unique':>7}  {'shape':<12}  summary"]
    for c, nm in zip(g.columns, names, strict=True):
        miss = "–" if c.missing == 0 else f"{100 * c.pct_missing:.1f}%" + ("*" if c.n_hidden else "")
        lines.append(f"{nm:<{w}}  {c.kind:<14} {miss:>8} {c.n_unique:>7,}  {spark(c.hist):<12}  {_summary(c)}")
    if any(c.n_hidden for c in g.columns):
        lines.append("* includes hidden missing values such as 'N/A' or -999")
    if flags:
        lines.append("")
        for f in flags[:40]:
            lines.append(str(f))
        if len(flags) > 40:
            lines.append(f"... and {len(flags) - 40} more: see .flags")
    return "\n".join(lines)


_CSS = """<style>
.dg{font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;font-size:13px;color:#0f172a;max-width:1100px}
.dg h4{margin:0 0 8px;font-size:15px}.dg h4 span{font-weight:400;color:#475569}
.dg table{border-collapse:collapse;width:100%}
.dg th{text-align:left;font-weight:600;color:#475569;border-bottom:1.5px solid #0f172a;padding:4px 8px;font-size:12px}
.dg td{border-bottom:1px solid #e2e8f0;padding:5px 8px;vertical-align:middle}
.dg td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.dg .k{display:inline-block;font-size:11px;padding:1px 7px;border-radius:99px;background:#eef2ff;color:#3730a3;white-space:nowrap}
.dg .b{display:inline-block;min-width:44px;height:6px;border-radius:3px;background:#e2e8f0;position:relative;vertical-align:middle;margin-left:6px}
.dg .b i{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:#dc2626}
.dg ul{margin:10px 0 0;padding:0;list-style:none}.dg li{padding:3px 0}
.dg .s{display:inline-block;font-size:10.5px;font-weight:700;border-radius:4px;padding:1px 6px;margin-right:6px;color:#fff}
.dg .fix{background:#dc2626}.dg .check{background:#d97706}.dg .note{background:#64748b}
.dg code{font-family:JetBrains Mono,ui-monospace,monospace;font-size:12px}
</style>"""


def _svg(h: list, kind: str) -> str:
    if not h:
        return ""
    w, ht = 84, 20
    bw = w / len(h)
    col = "#2563eb" if kind.startswith("number") or kind == "id" else "#0f766e" if kind.startswith("date") else "#7c3aed"
    bars = "".join(f'<rect x="{i * bw + 0.5:.1f}" y="{ht - max(v * ht, 0.8):.1f}" width="{max(bw - 1, 1):.1f}" '
                   f'height="{max(v * ht, 0.8):.1f}" fill="{col}" rx="0.5"/>' for i, v in enumerate(h))
    return f'<svg width="{w}" height="{ht}" viewBox="0 0 {w} {ht}" role="img" aria-label="distribution">{bars}</svg>'


def glance_html(g) -> str:
    e = html.escape
    flags = g.all_flags
    rows = []
    for c in g.columns:
        pct = 100 * c.pct_missing
        miss = "–" if c.missing == 0 else (f"{pct:.1f}%" + ("*" if c.n_hidden else "")
                                           + f'<span class="b"><i style="width:{min(pct, 100):.0f}%"></i></span>')
        warn = len(c.flags)
        rows.append(f"<tr><td><b>{e(str(c.column))}</b></td><td><span class='k'>{e(c.kind)}</span></td>"
                    f"<td class='n'>{miss}</td><td class='n'>{c.n_unique:,}</td><td>{_svg(c.hist, c.kind)}</td>"
                    f"<td>{e(_summary(c))}</td><td class='n'>{'⚠ ' + str(warn) if warn else ''}</td></tr>")
    items = "".join(f"<li><span class='s {f.severity}'>{f.severity.upper()}</span><b>"
                    f"{e('table' if f.column is None else str(f.column))}</b>: {e(f.message)}</li>"
                    for f in flags[:60])
    more = f"<li>… and {len(flags) - 60} more in <code>.flags</code></li>" if len(flags) > 60 else ""
    note = "<div style='font-size:11.5px;color:#64748b;margin-top:4px'>* includes hidden missing values such as " \
           "'N/A' or -999</div>" if any(c.n_hidden for c in g.columns) else ""
    return (f"{_CSS}<div class='dg'><h4>dataglance <span>· {g.n_rows:,} rows × {g.n_cols} columns · {len(flags)} "
            f"issue{'s' if len(flags) != 1 else ''}</span></h4><table><thead><tr><th>column</th><th>type</th>"
            f"<th>missing</th><th>unique</th><th>shape</th><th>summary</th><th>issues</th></tr></thead><tbody>"
            f"{''.join(rows)}</tbody></table>{note}<ul>{items}{more}</ul></div>")


def compare_html(cmp) -> str:
    e = html.escape
    t = cmp.table.sort_values("p_adj")
    diff = "<span class='s fix'>DIFF</span>"
    rows = "".join(
        f"<tr><td><b>{e(str(r['column']))}</b></td><td>{e(r['what'])}</td><td>{e(r['summary'])}</td>"
        f"<td class='n'>{r['effect']} {r['effect_size']:+.2f}</td><td class='n'>{r['p_adj']:.2g}</td>"
        f"<td>{diff if r['p_adj'] <= cmp.alpha else ''}</td></tr>"
        for _, r in t.iterrows())
    groups = ", ".join(f"{e(str(g))} (n={k:,})" for g, k in cmp.groups)
    return (f"{_CSS}<div class='dg'><h4>dataglance compare <span>· by {e(str(cmp.by))}: {groups}</span></h4>"
            f"<table><thead><tr><th>column</th><th>what</th><th>by group</th><th>effect</th><th>p (Holm)</th><th></th>"
            f"</tr></thead><tbody>{rows}</tbody></table></div>")
