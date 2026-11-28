"""Summary table per dataset from the pipeline outputs in processed/<dataset>/ (run scenario_probe.run first).

Per dataset:
  scenes        logs processed by run.py / logs available on disk
  duration      sum over processed logs of (last frame - first frame + 1) at 10 Hz
  events        cut_in, hard_braking, pedestrian_crossing (+ path_conflict / stopped_vehicle split)
  actors        distinct (log, track) road users after QA (static objects excluded), and how many are motorcycles

Usage (from d:\\TestDatasets):
    python -m scenario_probe.stats                      # all datasets that have outputs
    python -m scenario_probe.stats --datasets sind amit # a subset
Writes processed/dataset_stats.csv and processed/dataset_stats.md
"""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["av2", "sind", "amit", "vrud", "cityartery", "uit"]
EVENTS = ["cut_in", "hard_braking", "pedestrian_crossing"]


def available_logs(ds):
    """number of logs/scenes on disk (independent of what was processed)"""
    if ds == "av2":
        return sum(1 for p in (ROOT / "AV2 Motion").iterdir() if p.is_dir())
    if ds == "sind":
        return len(list((ROOT / "SinD" / "Data").glob("*/*/Veh_smoothed_tracks.csv")))
    if ds == "amit":
        return len(list((ROOT / "AMIT").rglob("*_TRJ.csv")))
    if ds == "vrud":
        return len(list((ROOT / "VRUD").glob("site*/site*/output/*/*/Tracksfiles/*_STD_TRK.csv")))
    if ds == "cityartery":
        return len(list((ROOT / "CityArtery" / "CityArtery" / "Dataset" / "Processed Data").glob("ssh_data_*.csv")))
    if ds == "uit":
        from .loaders import _uit_files
        return len(_uit_files(ROOT))          # clips prepared by scenario_probe.uit (not the whole dataset)
    return None


def fmt_duration(sec):
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def summarize(ds):
    out = ROOT / "processed" / ds
    ev = pd.read_csv(out / "events.csv") if (out / "events.csv").stat().st_size > 2 else pd.DataFrame(columns=["event"])
    if (out / "logs.csv").exists():                       # written by run.py (streamed runs)
        span = pd.read_csv(out / "logs.csv", dtype={"log_id": str}).set_index("log_id").rename(columns={"f_min": "min", "f_max": "max"})
    else:                                                 # older outputs
        span = pd.read_parquet(out / "tracks_clean.parquet", columns=["log_id", "f"]).groupby("log_id").f.agg(["min", "max"])
    duration = float(((span["max"] - span["min"] + 1) / 10.0).sum())
    # actors = distinct (log, original track) kept by QA, static objects excluded
    q = pd.read_csv(out / "qa_actors.csv", dtype={"log_id": str, "track_id": str}, usecols=["log_id", "track_id", "type", "status"])
    actors = q[(q.status == "kept") & ~q.type.isin(["static", "unknown"])].drop_duplicates(["log_id", "track_id"])
    n_act, n_moto = len(actors), int((actors.type == "motorcycle").sum())
    row = {"dataset": ds, "scenes_processed": int(len(span)), "scenes_available": available_logs(ds),
           "duration_s": round(duration, 1), "duration": fmt_duration(duration)}
    for e in EVENTS:
        row[e] = int((ev.event == e).sum()) if len(ev) else 0
    ci = ev[ev.event == "cut_in"] if len(ev) else ev
    for t in ("merge", "cross", "enter"):
        row[f"cut_in_{t}"] = int((ci.get("cut_type") == t).sum()) if len(ci) else 0
    pc = ev[ev.event == "pedestrian_crossing"] if len(ev) else ev
    row["ped_path_conflict"] = int((pc.get("category") == "path_conflict").sum()) if len(pc) else 0
    row["ped_stopped_vehicle"] = int((pc.get("category") == "stopped_vehicle").sum()) if len(pc) else 0
    row["events_total"] = sum(row[e] for e in EVENTS)
    row["actors"] = n_act
    row["motorcycles"] = n_moto
    row["motorcycle_pct"] = round(100 * n_moto / n_act, 1) if n_act else 0.0
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=None, help=f"subset of {ORDER}")
    a = ap.parse_args()
    names = a.datasets or [d for d in ORDER if (ROOT / "processed" / d / "tracks_clean.parquet").exists()]
    rows = []
    for ds in names:
        if not (ROOT / "processed" / ds / "tracks_clean.parquet").exists():
            print(f"skip {ds}: no outputs, run  python -m scenario_probe.run --dataset {ds}")
            continue
        rows.append(summarize(ds))
    df = pd.DataFrame(rows)
    if df.empty:
        return
    tot = {"dataset": "TOTAL", "scenes_processed": int(df.scenes_processed.sum()),
           "scenes_available": int(df.scenes_available.fillna(0).sum()), "duration_s": round(df.duration_s.sum(), 1),
           "duration": fmt_duration(df.duration_s.sum())}
    for c in EVENTS + ["cut_in_merge", "cut_in_cross", "cut_in_enter", "ped_path_conflict", "ped_stopped_vehicle", "events_total", "actors", "motorcycles"]:
        tot[c] = int(df[c].sum())
    tot["motorcycle_pct"] = round(100 * tot["motorcycles"] / tot["actors"], 1) if tot["actors"] else 0.0
    df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)

    df.to_csv(ROOT / "processed" / "dataset_stats.csv", index=False)
    view = pd.DataFrame({
        "Dataset": df.dataset,
        "Scenes (processed/available)": df.scenes_processed.astype(str) + " / " + df.scenes_available.astype(str),
        "Duration": df.duration,
        "Cut-in (merge/cross/enter)": df.cut_in.astype(str) + " (" + df.cut_in_merge.astype(str) + "/"
                                      + df.cut_in_cross.astype(str) + "/" + df.cut_in_enter.astype(str) + ")",
        "Hard braking": df.hard_braking,
        "Ped. crossing (path/stopped)": df.pedestrian_crossing.astype(str) + " (" + df.ped_path_conflict.astype(str)
                                        + "/" + df.ped_stopped_vehicle.astype(str) + ")",
        "Events total": df.events_total,
        "Motorcycles / actors": df.motorcycles.astype(str) + " / " + df.actors.astype(str) + " (" + df.motorcycle_pct.astype(str) + "%)",
    })
    md = "| " + " | ".join(view.columns) + " |\n|" + "---|" * len(view.columns) + "\n"
    md += "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in view.itertuples(index=False))
    (ROOT / "processed" / "dataset_stats.md").write_text(md + "\n", encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(view.to_string(index=False))
    print(f"\nsaved: {ROOT / 'processed' / 'dataset_stats.csv'}  and  dataset_stats.md")


if __name__ == "__main__":
    main()
