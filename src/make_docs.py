"""Render README.md from docs/templates/*.md + results/*.json.
Placeholders: {{dotted.path}} or {{dotted.path:fmt}} (python format spec); {{@table_name}}."""
import json
import re

from .results_io import ROOT, RESULTS, load_summary

TEMPLATES = ROOT / "docs" / "templates"


def _get(ctx, path):
    cur = ctx
    for part in path.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _tables(c):
    mc = c["monte_carlo"]
    rows = ["| Metric | PID | LQR | Requirement |", "|---|---|---|---|"]
    def r(label, key, fmt, req=""):
        rows.append(f"| {label} | " + " | ".join(
            f"{mc[k][key]['mean']:{fmt}} ± {mc[k][key]['std']:{fmt}} (p95 {mc[k][key]['p95']:{fmt}})"
            for k in ("PID", "LQR")) + f" | {req} |")
    R = mc["requirements"]
    r("Rise time 10-90 % [s]", "rise_time_s", ".2f")
    r("Overshoot [%]", "overshoot_pct", ".1f", f"< {R['overshoot_pct']:.0f}")
    r("Settling time ±10 % [s]", "settling_time_s", ".2f", f"< {R['settling_time_s']:.1f}")
    r("RMS pointing error [deg]", "rms_pointing_deg", ".2f", f"< {R['rms_pointing_deg']:.1f}")
    r("Peak pointing error [deg]", "peak_pointing_deg", ".2f", f"< {R['peak_pointing_deg']:.1f}")
    r("Peak gimbal deflection [deg]", "peak_gimbal_deg", ".1f", "< 15 (limit)")
    rows.append("| **Requirement pass rate** | " + " | ".join(
        f"**{mc[k]['pass_rate_pct']:.0f} %** (95 % CI lower bound {mc[k]['pass_rate_wilson95_low_pct']:.0f} %)"
        for k in ("PID", "LQR")) + f" | ≥ {R['pass_rate_pct']:.0f} % |")
    rows.append("| Stable runs | " + " | ".join(f"{mc[k]['stable_rate_pct']:.0f} %" for k in ("PID", "LQR")) + " | 100 % |")
    d = ["| Transport delay | LQR phase margin | PID phase margin |", "|---|---|---|"]
    for s in c["margins"]["delay_sweep"]:
        d.append(f"| {s['delay_ms']} ms | {s['LQR_pm_deg']:.1f}° | {s['PID_pm_deg']:.1f}° |")
    t = ["| Contributor | Play at pushrod [mm] | Gimbal angle [deg] |", "|---|---|---|"]
    for x in c["tolerance"]["contributors"]:
        t.append(f"| {x['name']} | {x['play_mm']:.4f} | {x['play_deg']:.3f} |")
    return {"mc_table": "\n".join(rows), "delay_table": "\n".join(d), "tol_table": "\n".join(t)}


def render(name_in, name_out, ctx, tables):
    text = (TEMPLATES / name_in).read_text()
    def sub(m):
        key, fmt = m.group(1), m.group(2)
        if key.startswith("@"):
            return tables[key[1:]]
        v = _get(ctx, key)
        return format(v, fmt) if fmt else str(v)
    out = re.sub(r"\{\{([@\w\.]+)(?::([^}]+))?\}\}", sub, text)
    (ROOT / name_out).write_text(out)


def main():
    ctx = load_summary()
    ctx["tolerance"] = json.loads((RESULTS / "tolerance_stack.json").read_text())
    tables = _tables(ctx)
    render("README.template.md", "README.md", ctx, tables)
    print("rendered README.md")


if __name__ == "__main__":
    main()
