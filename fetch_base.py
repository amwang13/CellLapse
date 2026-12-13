#!/usr/bin/env python
"""
Download the frozen Stack-Large base encoder from Hugging Face.

    python fetch_base.py                 # into ./Stack-Large
    python fetch_base.py --dest /path    # somewhere else

Two files are fetched, 2.6 GB in total:

    bc_large.ckpt                     the 217M-parameter base encoder
    basecount_1000per_15000max.pkl    the gene list it was trained with

They are the two paths `stack_ckpt` and `stack_genes` in the pipeline config, and
the two files `encode_modeC.py` reads from $CELLLAPSE_DATA/stack_model/. The model
is published by the Arc Institute under its own licence; this script only downloads
it. Nothing here is redistributed.

Standard library only, so it runs before anything is installed.
"""
import argparse
import os
import sys
import urllib.error
import urllib.request

REPO = "arcinstitute/Stack-Large"
FILES = ["bc_large.ckpt", "basecount_1000per_15000max.pkl"]
BASE = "https://huggingface.co/{repo}/resolve/main/{name}"
UA = "celllapse-fetch-base/1.0"


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        n = r.headers.get("Content-Length")
    return int(n) if n else None


def download(url, dest):
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and sys.stderr.isatty():
                pct = 100.0 * done / total
                sys.stderr.write(f"\r  {os.path.basename(dest)}  {pct:5.1f}%"
                                 f"  {done/1e6:.0f}/{total/1e6:.0f} MB")
                sys.stderr.flush()
    if total and sys.stderr.isatty():
        sys.stderr.write("\n")
    os.replace(tmp, dest)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="./Stack-Large",
                    help="where to put the two files (default ./Stack-Large)")
    ap.add_argument("--force", action="store_true",
                    help="download again even if the file is already the right size")
    a = ap.parse_args()

    os.makedirs(a.dest, exist_ok=True)
    for name in FILES:
        url = BASE.format(repo=REPO, name=name)
        out = os.path.join(a.dest, name)
        try:
            want = remote_size(url)
        except urllib.error.URLError as e:
            raise SystemExit(f"ERROR: cannot reach {url}: {e}")
        if not a.force and os.path.exists(out) and want and os.path.getsize(out) == want:
            print(f"  {name}: already here ({want/1e6:.0f} MB)")
            continue
        print(f"  {name}: downloading {(want or 0)/1e6:.0f} MB")
        got = download(url, out)
        if want and got != want:
            raise SystemExit(f"ERROR: {name} is {got} bytes, expected {want}")

    print(f"\nDone. In your pipeline config:\n"
          f"  stack_ckpt:  {os.path.join(a.dest, FILES[0])}\n"
          f"  stack_genes: {os.path.join(a.dest, FILES[1])}")


if __name__ == "__main__":
    main()
