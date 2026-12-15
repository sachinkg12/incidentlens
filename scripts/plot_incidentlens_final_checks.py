"""Compact, verified calendar and known-truth simulation figure.

Only completed, verified result folders are accepted. Frozen files are read-only;
all summaries, checks and PDFs are written to a separate review-figure folder.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["uci", "bpic2013", "bpic2014", "helpdesk", "bpic2012", "external_helpdesk"]
NAMES = dict(zip(SOURCES, ["ServiceNow", "BPIC-2013", "BPIC-2014", "Helpdesk", "BPIC-2012", "Helpdesk-2025"]))
REGIMES = ["fully_matured", "stationary_delays", "prevalence_drop", "terminal_omission"]
REGIME_NAMES = ["Fully matured", "Stationary delays", "Prevalence drop", "Terminal omission"]
HASHES = {}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tracked(path):
    path = Path(path).resolve()
    key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    value = digest(path)
    if key in HASHES:
        assert HASHES[key] == value, f"Input changed during plotting: {key}"
    HASHES[key] = value
    return path


def csv(path, **kwargs):
    return pd.read_csv(tracked(path), float_precision="round_trip", **kwargs)


def js(path):
    return json.loads(tracked(path).read_text())


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-11)


def verified(folder):
    assert (folder / "COMPLETE.json").is_file(), f"Incomplete run: {folder}"
    assert js(folder / "verification.json")["all_checks_passed"], f"Unverified run: {folder}"
    return js(folder / "manifest.json"), js(folder / "COMPLETE.json")


def calendar_data(folder):
    manifest, complete = verified(folder)
    metrics, contrasts, contexts = [csv(folder / f"{name}.csv") for name in ["metrics", "contrasts", "contexts"]]
    selected = contrasts[contrasts.fold.eq("f70") & contrasts.reference.eq("terminal_observed")]
    expected = set(itertools.product(SOURCES, [4, 24], [7, 14, 28]))
    columns = ["dataset", "horizon", "window_days"]
    assert not selected.duplicated(columns).any()
    assert set(selected[columns].itertuples(index=False, name=None)) == expected
    rows, supported = [], 0
    for ds, horizon in itertools.product(SOURCES, [4, 24]):
        key = f"{ds}_f70_h{horizon}"
        meta = js(folder / "predictions" / f"{key}.meta.json")
        pred_path = folder / "predictions" / f"{key}.csv.gz"
        pred = csv(pred_path, dtype={"incident_id": str}).set_index("incident_id")
        assert meta["prediction_sha256"] == digest(pred_path)
        assert pred.index.is_unique and pred.index.tolist() == meta["test_ids"]
        context = contexts[contexts.dataset.eq(ds) & contexts.horizon.eq(horizon) & contexts.fold.eq("f70")].iloc[0]
        assert context.n_test == len(pred)
        original = ROOT / ("outputs/incidentlens_external_helpdesk_20261117" if ds == "external_helpdesk" else "outputs/incidentlens_horizon_20261117")
        orig = csv(original / "predictions" / f"{ds}_f70_h{horizon}_horizon_witness_dynamic.csv.gz", dtype={"incident_id": str}).set_index("incident_id")
        assert pred.index.equals(orig.index) and np.array_equal(pred.y, orig.y)
        m = metrics[metrics.dataset.eq(ds) & metrics.horizon.eq(horizon) & metrics.fold.eq("f70")]
        for days in [7, 14, 28]:
            rec = selected[selected.dataset.eq(ds) & selected.horizon.eq(horizon) & selected.window_days.eq(days)].iloc[0]
            maps = m[m.window_days.eq(days) & m.variant.eq("calibrated")].set_index("rule")
            r0, r1 = maps.loc["terminal_observed"], maps.loc["horizon_witness"]
            ok = r0.status == r1.status == "ok"
            assert (rec.status == "ok") == ok
            row = dict(dataset=ds, horizon=horizon, fold="f70", window_days=days,
                       n_test=len(pred), terminal_n=int(r0.n_cal), witness_n=int(r1.n_cal),
                       terminal_status=r0.status, witness_status=r1.status,
                       supported=ok, delta_brier=np.nan)
            if ok:
                a = pred[f"p_w{days}_horizon_witness"].to_numpy(float)
                b = pred[f"p_w{days}_terminal_observed"].to_numpy(float)
                y = pred.y.to_numpy(int)
                delta = float(np.mean(np.square(a-y) - np.square(b-y)))
                close(delta, rec.delta_brier)
                close(delta, r1.brier-r0.brier)
                row["delta_brier"] = delta
                supported += 1
            else:
                assert pd.isna(rec.delta_brier)
                for rule, mr in [("horizon_witness", r1), ("terminal_observed", r0)]:
                    assert (f"p_w{days}_{rule}" in pred) == (mr.status == "ok")
            rows.append(row)
    return pd.DataFrame(rows), dict(cells=len(rows), supported=supported,
                                    unsupported=len(rows)-supported,
                                    original_test_identities_and_labels_retained=True,
                                    raw_score_vector_shared_across_windows=True)


def simulation_data(folder):
    manifest, complete = verified(folder)
    protocol = manifest["protocol"]
    assert protocol["regimes"] == REGIMES
    assert protocol["positive_delay_days"] == [2, 14]
    assert protocol["followup_mean_hours"] == [2, 48]
    assert protocol["nonterminal_drop"] == [0, .75]
    assert len(protocol["seeds"]) == len(set(protocol["seeds"])) == 20
    assert complete["contexts"] == protocol["expected_contexts"] == 640
    c = csv(folder / "contrasts.csv")
    m = csv(folder / "metrics.csv")
    c = c[c.population.eq("all_truth") & c.reference.eq("terminal_observed")].copy()
    fields = ["regime", "delay_days", "wait_hours", "drop", "seed"]
    expected = set(itertools.product(REGIMES, [2, 14], [2, 48], [0, .75], protocol["seeds"]))
    assert not c.duplicated(fields).any()
    assert set(c[fields].itertuples(index=False, name=None)) == expected
    results = js(folder / "result_hashes.json")
    checked = 0
    for rec in c.itertuples():
        path = folder / "streams" / f"{rec.key}.predictions.csv.gz"
        pred = csv(path, dtype={"incident_id": str}).set_index("incident_id")
        assert results[str(path.relative_to(folder))] == digest(path)
        assert pred.index.is_unique and len(pred) == protocol["n_test"]
        if rec.status != "ok":
            assert pd.isna(rec.delta_expected_brier)
            continue
        a = pred.p_cal_horizon_witness.to_numpy(float)
        b = pred.p_cal_terminal_observed.to_numpy(float)
        t, y = pred.p_true.to_numpy(float), pred.y_true.to_numpy(int)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert np.all((a >= 0) & (a <= 1)) and np.all((b >= 0) & (b <= 1))
        # Compute both complete expected Bernoulli losses, independently of the
        # driver's canceled probability-MSE formula. The irreducible terms cancel.
        ea, eb = t*np.square(1-a)+(1-t)*np.square(a), t*np.square(1-b)+(1-t)*np.square(b)
        delta = float(np.mean(ea-eb))
        close(delta, rec.delta_expected_brier)
        close(np.mean(np.square(a-y)-np.square(b-y)), rec.delta_brier)
        mm = m[m.key.eq(rec.key) & m.population.eq("all_truth")].set_index("variant")
        close(delta, mm.loc["cal_horizon_witness", "expected_brier_true"]-mm.loc["cal_terminal_observed", "expected_brier_true"])
        assert rec.n == protocol["n_test"]
        checked += 1
    points = []
    factor_cells = list(itertools.product([2, 14], [2, 48], [0, .75]))
    for regime in REGIMES:
        for cell, (delay, wait, drop) in enumerate(factor_cells):
            cc = c[c.regime.eq(regime) & c.delay_days.eq(delay) & c.wait_hours.eq(wait) & c["drop"].eq(drop)]
            assert set(cc.seed) == set(protocol["seeds"]) and len(cc) == 20
            ok = cc.status.eq("ok")
            # Do not turn a partially supported factor cell into a selected-seed
            # mean. Its planned 20-seed mean is explicitly unavailable.
            value = float(cc.delta_expected_brier.mean()) if ok.all() else np.nan
            points.append(dict(regime=regime, delay_days=delay, wait_hours=wait, drop=drop,
                               cell=cell, planned_seeds=20, supported_seeds=int(ok.sum()),
                               all_seeds_supported=bool(ok.all()), delta_expected_brier_mean=value))
    points = pd.DataFrame(points)
    ranges = points.groupby("regime").delta_expected_brier_mean.agg(["count", "min", "max"]).reindex(REGIMES).reset_index()
    return c, points, ranges, dict(contexts=len(c), reconstructed_expected_brier_contrasts=checked,
                                  unsupported_contexts=len(c)-checked, planned_factor_cell_means=len(points),
                                  complete_factor_cell_means=int(points.all_seeds_supported.sum()),
                                  population="all_truth", reference="terminal_observed",
                                  known_truth_not_observed_label_subset=True,
                                  expectation="Bernoulli expected Brier under generated p_true, all test cases")


def figure(calendar, points, ranges, path):
    fig = plt.figure(figsize=(122/25.4, 85/25.4))
    ax = fig.add_axes([.275, .455, .575, .43])
    keys = list(itertools.product(SOURCES, [4, 24]))
    values = np.full((12, 3), np.nan)
    index = calendar.set_index(["dataset", "horizon", "window_days"])
    for i, (ds, horizon) in enumerate(keys):
        for j, days in enumerate([7, 14, 28]):
            values[i, j] = index.loc[(ds, horizon, days), "delta_brier"]
    limit = max(float(np.nanmax(np.abs(values))), .001)
    cmap = plt.get_cmap("BrBG").copy()
    cmap.set_bad("#eeeeee")
    im = ax.pcolormesh(np.arange(4)-.5, np.arange(13)-.5,
                       np.ma.masked_invalid(values), cmap=cmap,
                       norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                       edgecolors="white", linewidth=.6, rasterized=False)
    ax.set(xlim=(-.5, 2.5), ylim=(11.5, -.5))
    for i in range(12):
        for j in range(3):
            value = values[i, j]
            text = "--" if np.isnan(value) else f"{value:+.3f}"
            color = "white" if np.isfinite(value) and abs(value) > .58*limit else "#202020"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)
    ax.set_yticks(range(12), [f"{NAMES[ds]}, {horizon} h" for ds, horizon in keys], fontsize=8)
    ax.set_xticks(range(3), ["7 days", "14 days", "28 days"], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=3)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 12, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=.6)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes([.875, .455, .022, .43])
    cb = fig.colorbar(im, cax=cax, ticks=[-limit, 0, limit])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0)
    cb.solids.set_antialiased(False)
    cb.ax.set_yticklabels([f"{-limit:+.3f}", "0", f"{limit:+.3f}"])
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    fig.text(.015, .965, "A  Calendar windows: final-block "+r"$\Delta$ Brier", fontsize=8, weight="bold")

    bx = fig.add_axes([.275, .14, .665, .205])
    min_value = min(0., float(points.delta_expected_brier_mean.min()))
    max_value = max(0., float(points.delta_expected_brier_mean.max()))
    span = max(max_value-min_value, .005)
    offsets = np.linspace(-.22, .22, 8)
    for i, regime in enumerate(REGIMES):
        rr = ranges[ranges.regime.eq(regime)].iloc[0]
        if rr["count"]:
            bx.plot([rr["min"], rr["max"]], [i, i], color=".55", lw=1.4, zorder=1)
            bx.plot([rr["min"], rr["max"]], [i, i], "|", color=".4", ms=5, zorder=1)
        pp = points[points.regime.eq(regime)].sort_values("cell")
        for rec in pp.itertuples():
            if rec.all_seeds_supported:
                bx.plot(rec.delta_expected_brier_mean, i+offsets[rec.cell], "o", ms=2.7,
                        color="#236b83", markeredgewidth=0, zorder=3)
        if not pp.all_seeds_supported.all():
            bx.text(max_value+.03*span, i, f"{int(pp.all_seeds_supported.sum())}/8", fontsize=8, va="center")
    bx.axvline(0, color=".4", lw=.7)
    bx.set(ylim=(3.55, -.55), xlim=(min_value-.08*span, max_value+.10*span), yticks=range(4))
    bx.set_yticklabels(REGIME_NAMES, fontsize=8)
    bx.tick_params(axis="y", length=0, pad=4)
    bx.tick_params(axis="x", length=2, pad=2, labelsize=8)
    bx.locator_params(axis="x", nbins=4)
    bx.grid(axis="x", alpha=.16, lw=.5)
    bx.spines["left"].set_visible(False)
    bx.set_xlabel(r"$\Delta$ expected Brier on all test cases", fontsize=8, labelpad=2)
    fig.text(.015, .395, "B  Known-truth simulation: 20-seed cell means", fontsize=8, weight="bold")
    fig.text(.275, .009, "Dots: 8 cell means; line: range (not a CI)", fontsize=8)
    fig.savefig(path, metadata={"Title": "Calendar sensitivity and known-truth controlled-stream checks", "Author": "Sachin Gupta"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calendar", type=Path, default=ROOT/"outputs/incidentlens_calendar_windows_20261117_v3")
    parser.add_argument("--simulation", type=Path, default=ROOT/"outputs/incidentlens_controlled_stream_20261117_v3")
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/incidentlens_final_check_figures_20261117")
    parser.add_argument("--paper", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.parent == ROOT/"outputs" and out.name.startswith("incidentlens_final_check_figures_")
    if args.paper:
        assert not args.paper.resolve().is_relative_to(ROOT)
    calendar, cchecks = calendar_data(args.calendar.resolve())
    context, points, ranges, schecks = simulation_data(args.simulation.resolve())
    out.mkdir(parents=True, exist_ok=True)
    tables = {"calendar_cells.csv": calendar, "simulation_contexts.csv": context,
              "simulation_cell_means.csv": points, "simulation_cell_ranges.csv": ranges}
    for name, frame in tables.items():
        frame.to_csv(out/name, index=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6})
    pdf = out/"final_experiment_checks.pdf"
    figure(calendar, points, ranges, pdf)
    for name, value in HASHES.items():
        assert digest(ROOT/name if not Path(name).is_absolute() else name) == value
    provenance = dict(script_sha256=digest(__file__), inputs=HASHES, calendar_checks=cchecks,
                      simulation_checks=schecks, figure_mm=[122,85], final_font_pt=8,
                      delta_convention="witness calibration minus terminal-observed calibration",
                      calendar_scope="All 12 source/horizon final contexts; same newly fitted GB scores/test cases within context across windows; not original-vs-calendar causal comparison",
                      simulation_scope="All 640 planned contexts; all-truth expected Bernoulli Brier; 20 seed streams with common random numbers across factor cells; no independent-deployment inference",
                      aggregation="Equal arithmetic mean of all 20 prespecified seed results per factor cell, never a mean over selected supported seeds",
                      outputs={p.name:digest(p) for p in [pdf,*(out/n for n in tables)]})
    (out/"provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True)+"\n")
    if args.paper:
        dest = args.paper.resolve()/"figures"/pdf.name
        assert dest.parent.is_dir()
        shutil.copy2(pdf, dest)
    print(json.dumps(dict(calendar=cchecks, simulation=schecks), indent=2))
    print(pdf)


if __name__ == "__main__":
    main()
