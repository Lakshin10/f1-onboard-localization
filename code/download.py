"""Download pieces of the competition data from Hugging Face (resumable).

  python download.py list   --data_dir DATA            # layout + sizes, downloads nothing
  python download.py meta   --data_dir DATA            # *.csv and tracks/ (small)
  python download.py videos --data_dir DATA --split validation
  python download.py videos --data_dir DATA --split train --ids val_ids.txt
"""
import argparse
import collections
import time

from huggingface_hub import HfApi, snapshot_download

REPO = "pxndey/csgy6643-p5"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "meta", "videos"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", choices=["train", "validation"])
    ap.add_argument("--ids", default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    if a.cmd == "list":
        files = list(HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True))
        by = collections.defaultdict(lambda: [0, 0])
        for f in files:
            size = getattr(f, "size", None)
            if size is None:
                continue
            top = f.path.split("/")[0] if "/" in f.path else f.path
            by[top][0] += 1
            by[top][1] += size
        tot = 0
        for k, (n, s) in sorted(by.items()):
            print(f"{k:40s} files={n:6d}  {s/1e9:8.2f} GB")
            tot += s
        print(f"TOTAL {tot/1e9:.1f} GB")
        return

    if a.cmd == "meta":
        pats = ["*.csv", "tracks/*", "*.txt", "*.md"]
    elif a.ids:
        ids = [l.strip() for l in open(a.ids) if l.strip()]
        pats = [f"{a.split}/{i}.mp4" for i in ids]
    else:
        pats = [f"{a.split}/*"]
    t0 = time.time()
    print(f"[download] {a.cmd} {a.split or ''}: {len(pats)} pattern(s) -> {a.data_dir}", flush=True)
    snapshot_download(REPO, repo_type="dataset", local_dir=a.data_dir,
                      allow_patterns=pats, max_workers=a.workers)
    print(f"[download] done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
