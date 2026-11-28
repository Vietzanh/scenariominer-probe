"""Pre-process (actor-level QA) + detect cut-in / hard braking / pedestrian crossing.

Usage (from d:\\TestDatasets):
    python -m scenario_probe.run --dataset sind
    python -m scenario_probe.run --dataset av2 --limit 1000
Outputs -> processed/<dataset>/ : tracks_clean.parquet, qa_actors.csv, events.csv, summary.json, fig_<event>.png
"""
import argparse, json, re, time, collections
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .loaders import LOADERS
from .qa import clean_log
from .detectors import DETECTORS
from .viz import plot_events


def summarize(rep, ev, n_logs):
    s = {"scenes": n_logs}
    s["actors_raw"] = int(rep.drop_duplicates(["log_id", "track_id"]).shape[0])
    s["actors_out(after split)"] = int((rep.status != "dropped").sum())
    s["actors_dropped"] = int((rep.status == "dropped").sum())
    s["dropped_by_reason"] = dict(collections.Counter(re.sub(r"\(.*", "", r) for r in rep[rep.status == "dropped"].reasons))
    s["tracks_split"] = int(rep[rep.aid.str.contains("#")].drop_duplicates(["log_id", "track_id"]).shape[0])
    fx = collections.Counter()
    for f in rep[rep.status != "dropped"].fixes:
        for item in filter(None, f.split(";")):
            fx[re.sub(r"[ (].*", "", item)] += 1
    s["actors_with_fix"] = dict(fx)
    dropped_logs = rep[rep.status == "dropped"].log_id.unique()
    s["scenes_with_>=1_dropped_actor (scene kept)"] = int(len(dropped_logs))
    usable = rep[(rep.status == "kept")].groupby("log_id").size()
    s["scenes_without_any_usable_actor"] = int(n_logs - len(usable))
    ego = rep[rep.is_ego]
    if len(ego):
        s["ego_actors_dropped"] = int((ego.status == "dropped").sum())
        s["ego_fixes"] = dict(collections.Counter(i for f in ego.fixes for i in filter(None, f.split(";"))))
    s["events"] = {}
    for name in DETECTORS:
        e = ev[ev.event == name] if len(ev) else ev
        d = {"count": int(len(e))}
        if len(e):
            d["scenes_with_event"] = int(e.log_id.nunique())
            d["by_subject_type"] = e.subject_type.value_counts().to_dict()
            if e.other_type.notna().any():
                d["by_other_type"] = e.other_type.value_counts().to_dict()
            s_ego = e.subject_is_ego.eq(True)
            o_ego = e["other_is_ego"].eq(True) if "other_is_ego" in e else pd.Series(False, index=e.index)
            d["subject_is_ego"] = int(s_ego.sum())
            d["other_is_ego"] = int(o_ego.sum())
            d["events_without_ego"] = int((~s_ego & ~o_ego).sum())
            if name == "cut_in":
                d["unique_manoeuvres(cutter,time)"] = int(e.assign(k=e.f_key // 20).drop_duplicates(["log_id", "other", "k"]).shape[0])
            if name == "pedestrian_crossing":
                d["unique_pedestrians"] = int(e.drop_duplicates(["log_id", "other"]).shape[0])
                d["by_category"] = e.category.value_counts().to_dict()
            num = [c for c in ("v_start", "a_min", "dv", "gap_m", "thw_s", "ttc_min_s", "pet_s") if c in e and e[c].notna().any()]
            d["param_median"] = {c: round(float(e[c].median()), 2) for c in num}
        s["events"][name] = d
    return s


def merge(a):
    """combine shard outputs into processed/<dataset> (tracks streamed row group by row group)"""
    base = Path(a.root) / "processed"
    shards = [base / f"{a.dataset}_shard{k}" for k in range(a.merge)]
    missing = [s for s in shards if not (s / "tracks_clean.parquet").exists()]
    if missing:
        raise SystemExit(f"missing shard outputs: {missing}")
    out = base / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    rep = pd.concat([pd.read_csv(s / "qa_actors.csv", dtype={"log_id": str, "track_id": str, "aid": str}) for s in shards], ignore_index=True)
    rep[["reasons", "fixes"]] = rep[["reasons", "fixes"]].fillna("")
    ev = pd.concat([pd.read_csv(s / "events.csv", dtype={"log_id": str, "subject": str, "other": str})
                    for s in shards if (s / "events.csv").stat().st_size > 2], ignore_index=True)
    logs = pd.concat([pd.read_csv(s / "logs.csv", dtype={"log_id": str}) for s in shards], ignore_index=True)
    tmp = out / "tracks_clean.parquet.tmp"
    schema = pq.ParquetFile(shards[0] / "tracks_clean.parquet").schema_arrow
    with pq.ParquetWriter(tmp, schema) as w:
        for s in shards:
            f = pq.ParquetFile(s / "tracks_clean.parquet")
            for g in range(f.num_row_groups):
                w.write_table(f.read_row_group(g).select(schema.names).cast(schema))
    tmp.replace(out / "tracks_clean.parquet")
    rep.to_csv(out / "qa_actors.csv", index=False)
    ev.to_csv(out / "events.csv", index=False)
    logs.to_csv(out / "logs.csv", index=False)
    s = summarize(rep, ev, len(logs))
    s["merged_from_shards"] = a.merge
    json.dump(s, open(out / "summary.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(s["events"], indent=1, ensure_ascii=False, default=str))
    for name in DETECTORS:
        e = ev[ev.event == name]
        if len(e):
            smp = e.sample(min(a.figs, len(e)), random_state=0)
            tracks = pq.read_table(out / "tracks_clean.parquet", filters=[("log_id", "in", sorted(smp.log_id.unique()))]).to_pandas()
            plot_events(smp, tracks, out / f"fig_{name}.png", f"{a.dataset}: {name}")
    print(f"merged {a.merge} shards -> {out}  ({len(logs)} scenes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(LOADERS))
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--figs", type=int, default=6)
    ap.add_argument("--shard", default=None, help="K/N: process every N-th scene starting at K (parallel runs); "
                    "output -> processed/<dataset>_shardK, combine with --merge N")
    ap.add_argument("--merge", type=int, default=None, help="merge processed/<dataset>_shard0..N-1 into processed/<dataset>")
    a = ap.parse_args()
    if a.merge:
        return merge(a)
    sk, sn = (int(x) for x in a.shard.split("/")) if a.shard else (0, 1)
    out = Path(a.out or Path(a.root) / "processed" / (a.dataset + (f"_shard{sk}" if a.shard else "")))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reports, events, cleans, logs, n = [], [], [], [], 0
    pq_path = out / "tracks_clean.parquet"
    tmp_path = out / "tracks_clean.parquet.tmp"
    writer, schema = None, None

    def flush():
        # cleaned tracks are streamed to parquet in batches so a full AV2 run (8k scenes) fits in memory
        nonlocal writer, schema, cleans
        if not cleans:
            return
        tab = pa.Table.from_pandas(pd.concat(cleans, ignore_index=True), preserve_index=False)
        if writer is None:
            schema = tab.schema
            writer = pq.ParquetWriter(tmp_path, schema)
        writer.write_table(tab.select(schema.names).cast(schema))
        cleans = []

    for i, (log_id, df) in enumerate(LOADERS[a.dataset](a.root, a.limit)):
        if i % sn != sk:
            continue
        n += 1
        c, rep = clean_log(df)
        reports += rep
        if len(c):
            c = c.astype({"log_id": str, "track_id": str, "aid": str, "raw_type": str})
            cleans.append(c)
            logs.append(dict(log_id=log_id, f_min=int(c.f.min()), f_max=int(c.f.max())))
        for name, fn in DETECTORS.items():
            events += fn(c, log_id)
        if n % 200 == 0:
            flush()
        if n % 100 == 0:
            print(f"  {n} scenes, {time.time() - t0:.0f}s", flush=True)
    flush()
    if writer is not None:
        writer.close()
        tmp_path.replace(pq_path)
    rep = pd.DataFrame(reports)
    ev = pd.DataFrame(events)
    pd.DataFrame(logs).to_csv(out / "logs.csv", index=False)
    rep.to_csv(out / "qa_actors.csv", index=False)
    ev.to_csv(out / "events.csv", index=False)
    s = summarize(rep, ev, n)
    s["runtime_s"] = round(time.time() - t0, 1)
    json.dump(s, open(out / "summary.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(s, indent=1, ensure_ascii=False, default=str))
    for name in DETECTORS:
        e = ev[ev.event == name] if len(ev) else ev
        if len(e):
            smp = e.sample(min(a.figs, len(e)), random_state=0)
            tracks = pq.read_table(pq_path, filters=[("log_id", "in", sorted(smp.log_id.astype(str).unique()))]).to_pandas()
            plot_events(smp.assign(log_id=smp.log_id.astype(str)), tracks, out / f"fig_{name}.png", f"{a.dataset}: {name}")


if __name__ == "__main__":
    main()
