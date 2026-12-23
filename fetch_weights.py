#!/usr/bin/env python
"""Download trained folds from the Hub and lay them out where celllapse/ expects them.

The published weights live at https://huggingface.co/amwang13/CellLapse under
folds/<time course>/<fold>/. The scoring code reads them from CELLLAPSE_WORK with a
different layout, so they are rearranged here rather than copied verbatim.

    python fetch_weights.py --course blood_vessel --day 5
    python fetch_weights.py --course inner_ear --all
    python fetch_weights.py --list

Writes, for each fold, <work>/runs/<ds>_r1/<fold>/run_meta.json and
<work>/runs/<ds>_r1/<fold>/runs/{adapter_decoder.pt, sde/sde_step######.pt}, and, for a
withheld day, <work>/scores_r1/inner_<ds>_hold<day>.json carrying the SDE step the paper
used. Set I2_TAG=_r1 when running celllapse/paper/interp_score2.py so it looks in those
directories.
"""
import argparse, csv, hashlib, io, json, os, sys, urllib.request

REPO = "amwang13/CellLapse"
RAW = f"https://huggingface.co/{REPO}/raw/main"
RESOLVE = f"https://huggingface.co/{REPO}/resolve/main"
DS = {"blood_vessel": "vasc", "inner_ear": "ie"}   # courses the scorer knows by short name


def get(url, binary=False):
    with urllib.request.urlopen(url) as r:
        b = r.read()
    return b if binary else b.decode()


def folds_index():
    return list(csv.DictReader(io.StringIO(get(f"{RAW}/folds.csv"))))


def selected_steps():
    return {(r["time_course"], int(r["withheld_day"])): int(r["selected_sde_step"])
            for r in csv.DictReader(io.StringIO(get(f"{RAW}/selected_steps.csv")))}


def save(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        return False
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, dest)
    return True


def fetch(row, work, steps_only=None):
    """Place one fold. Returns its local run directory."""
    tc, name = row["path"].split("/")[1], row["path"].split("/")[2]
    short = DS.get(tc, tc)
    tag = "_r1" if tc in DS else ""
    run = os.path.join(work, "runs", short + tag, name)
    save(f"{RESOLVE}/{row['path']}/run_meta.json", os.path.join(run, "run_meta.json"))
    save(f"{RESOLVE}/{row['path']}/adapter_decoder.pt",
         os.path.join(run, "runs", "adapter_decoder.pt"))
    want = steps_only or [2000, 4000, 6000, 10000, 20000, 40000]
    for s in want:
        save(f"{RESOLVE}/{row['path']}/sde/sde_step{s:06d}.pt",
             os.path.join(run, "runs", "sde", f"sde_step{s:06d}.pt"))
    return run


def place_pipeline(work):
    """Copy stack_pipeline.py to <work>/code/, where interp_train_r1.py and interp_score2.py
    check its md5 against PIPE_MD5 before they will run."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "celllapse", "paper", "stack_pipeline.py")
    if not os.path.exists(src):
        print("note: celllapse/paper/stack_pipeline.py not next to this script; skipping "
              "<work>/code/", file=sys.stderr)
        return
    want = None
    try:
        for line in open(os.path.join(here, "celllapse", "paper", "interp_common.py")):
            if line.startswith("PIPE_MD5"):
                want = line.split('"')[1]
                break
    except OSError:
        pass
    blob = open(src, "rb").read()
    got = hashlib.md5(blob).hexdigest()
    if want and got != want:
        raise SystemExit(f"ERROR: celllapse/paper/stack_pipeline.py has md5 {got}, but "
                         f"interp_common.py declares PIPE_MD5 {want}. The scorer asserts "
                         f"they match; the checkout has been modified.")
    dest = os.path.join(work, "code", "stack_pipeline.py")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        f.write(blob)
    print("placed", dest)
    # The paper's scripts set ziln_dir to $CELLLAPSE_DATA/differentiation/scripts.
    data = os.environ.get("CELLLAPSE_DATA")
    zsrc = os.path.join(here, "celllapse", "ziln_calib_model.py")
    if data and os.path.exists(zsrc):
        zdst = os.path.join(data, "differentiation", "scripts", "ziln_calib_model.py")
        if not os.path.exists(zdst):
            os.makedirs(os.path.dirname(zdst), exist_ok=True)
            with open(zdst, "wb") as f:
                f.write(open(zsrc, "rb").read())
            print("placed", zdst)
    elif not data:
        print("note: CELLLAPSE_DATA is not set; before scoring, copy celllapse/ziln_calib_model.py "
              "to $CELLLAPSE_DATA/differentiation/scripts/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", help="blood_vessel, inner_ear, epicardioid, fetal_adrenal, fetal_lung or hesc_endothelium")
    ap.add_argument("--day", type=int, help="withheld day; leave-one-day-out courses only")
    ap.add_argument("--design", help="e0, ex2b or ex2f, for the held-back courses")
    ap.add_argument("--seed", type=int, action="append", help="repeatable; default 42, 43 and 44")
    ap.add_argument("--all", action="store_true", help="every fold of the course")
    ap.add_argument("--all-steps", action="store_true",
                    help="all 20 SDE checkpoints, not only the one the paper used")
    ap.add_argument("--work", default=os.environ.get("CELLLAPSE_WORK", "./work"))
    ap.add_argument("--list", action="store_true", help="print the fold index and exit")
    a = ap.parse_args()

    rows = folds_index()
    if a.list:
        for r in rows:
            print(r["path"], r["design"], "withheld", r["withheld_day"] or "-", "seed", r["seed"])
        return
    if not a.course:
        ap.error("give --course, or --list")
    sel = [r for r in rows if r["time_course"] == a.course]
    if not sel:
        ap.error(f"no folds for {a.course}; run --list")
    if not a.all:
        if a.day is not None:
            sel = [r for r in sel if r["withheld_day"] == str(a.day) and r["role"] == "outer"]
        if a.design:
            sel = [r for r in sel if r["design"] == a.design]
        if a.day is None and not a.design:
            ap.error("give --day, --design or --all")
    seeds = a.seed or [42, 43, 44]
    sel = [r for r in sel if int(r["seed"]) in seeds]
    if not sel:
        ap.error("that combination matches no fold; run --list")

    steps = selected_steps()
    for r in sel:
        only = None
        if not a.all_steps:
            only = [int(r["sde_step"])] if r["sde_step"] else None
        run = fetch(r, a.work, only)
        print("placed", run, flush=True)

    place_pipeline(a.work)

    # the scorer reads the chosen step from scores<I2_TAG>/inner_<ds>_hold<day>.json
    for r in sel:
        if r["role"] != "outer" or not r["withheld_day"] or r["time_course"] not in DS:
            continue
        day = int(r["withheld_day"])
        sd = os.path.join(a.work, "scores_r1")
        os.makedirs(sd, exist_ok=True)
        p = os.path.join(sd, f"inner_{DS[r['time_course']]}_hold{day}.json")
        if not os.path.exists(p):
            json.dump({"ds": DS[r["time_course"]], "hold": day,
                       "selected_step": steps[(r["time_course"], day)],
                       "source": "selected_steps.csv of the weights repository"},
                      open(p, "w"), indent=1)
            print("wrote", p)
    print("\nNow run the scorer with I2_TAG=_r1, for example:\n"
          f"  CELLLAPSE_WORK={a.work} I2_TAG=_r1 python celllapse/paper/interp_score2.py "
          f"{DS.get(a.course, a.course)} {a.day if a.day is not None else '<day>'} outer")


if __name__ == "__main__":
    main()
