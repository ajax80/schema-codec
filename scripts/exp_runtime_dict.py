#!/usr/bin/env python3
# Leave-one-out test of Greg's claim #1: a dictionary trained on MANY instances
# of a runtime class beats plain zstd on a HELD-OUT instance of that class.
# Also measures #3 ceiling: extent (whole-stream) vs per-page compression.
import os, sys, time, subprocess, signal
import zstandard as zstd
sys.path.insert(0, os.path.dirname(__file__))
from swap_bench import sample_process_memory, PAGE_SIZE

WORKER = (
    "import random,time,sys\n"
    "random.seed(int(sys.argv[1]))\n"
    "d={}\n"
    "for i in range(90000):\n"
    "    k=('key',i,random.random())\n"
    "    d[k]=[random.randint(0,1<<40),random.randint(0,1<<40),"
    "         'object_%d_status_active'%random.randint(0,9999)]\n"
    "time.sleep(90)\n"
)

def spawn(seed):
    return subprocess.Popen([sys.executable, "-c", WORKER, str(seed)])

def main():
    N = 4
    print(f"[*] spawning {N} python workers (same runtime class, different seeds)...")
    procs = [spawn(1000+i) for i in range(N)]
    time.sleep(6)  # let heaps build
    per = {}
    for p in procs:
        pages = sample_process_memory(p.pid, max_pages=2000)
        per[p.pid] = pages
        print(f"    pid {p.pid}: {len(pages)} pages sampled")
    zc = zstd.ZstdCompressor(level=3)

    print("\n== #1 Runtime-class dictionary (leave-one-out, held-out instance) ==")
    tot_base = tot_dict = tot_raw = 0
    for target in per:
        test = per[target]
        if not test:
            continue
        train = [pg for pid, pgs in per.items() if pid != target for pg in pgs][:3000]
        zd = zstd.ZstdCompressionDict(zstd.train_dictionary(65536, train).as_bytes())
        cd = zstd.ZstdCompressor(level=3, dict_data=zd)
        raw = len(test) * PAGE_SIZE
        base = sum(len(zc.compress(p)) for p in test)
        dic = sum(len(cd.compress(p)) for p in test)
        tot_raw += raw; tot_base += base; tot_dict += dic
        print(f"    held-out pid {target}: baseline {base/raw:.4f} | class-dict {dic/raw:.4f}"
              f" | {(base-dic)/base*100:+.2f}% vs baseline")
    print(f"    ---- TOTAL: baseline {tot_base/tot_raw:.4f} | class-dict {tot_dict/tot_raw:.4f}"
          f" | {(tot_base-tot_dict)/tot_base*100:+.2f}% vs plain zstd ----")

    print("\n== #3 Extent ceiling (whole-stream vs per-page, one instance) ==")
    pages = next(pgs for pgs in per.values() if pgs)
    raw = len(pages) * PAGE_SIZE
    perpage = sum(len(zc.compress(p)) for p in pages)
    extent = len(zc.compress(b"".join(pages)))
    print(f"    per-page {perpage/raw:.4f} | extent {extent/raw:.4f}"
          f" | {(perpage-extent)/perpage*100:+.2f}% (ratio headroom, ignores latency cost)")

    for p in procs:
        p.send_signal(signal.SIGTERM)
    for p in procs:
        try: p.wait(timeout=5)
        except Exception: p.kill()

if __name__ == "__main__":
    main()
