#!/usr/bin/env python3
import sys, os, hashlib, zstandard as zstd
sys.path.insert(0, os.path.dirname(__file__))
from swap_bench import sample_process_memory, transpose_page_8b, PAGE_SIZE

def measure(pages, label):
    raw = len(pages) * PAGE_SIZE
    # DISJOINT split: train on even-index pages, TEST on odd-index pages only
    train = pages[0::2]
    test  = pages[1::2]
    test_raw = len(test) * PAGE_SIZE

    base = zstd.ZstdCompressor(level=3)
    m1 = sum(len(base.compress(p)) for p in test)

    zd = zstd.ZstdCompressionDict(zstd.train_dictionary(32768, train).as_bytes())
    cd = zstd.ZstdCompressor(level=3, dict_data=zd)
    m2 = sum(len(cd.compress(p)) for p in test)

    # dedup alone (baseline compressor, exact-page dedup, 8B ref per dup)
    seen=set(); m_dd=0
    for p in test:
        h=hashlib.blake2b(p,digest_size=8).digest()
        if h in seen: m_dd+=8
        else: seen.add(h); m_dd+=len(base.compress(p))
    # dedup + dict combined
    seen=set(); m_dd_dict=0
    for p in test:
        h=hashlib.blake2b(p,digest_size=8).digest()
        if h in seen: m_dd_dict+=8
        else: seen.add(h); m_dd_dict+=len(cd.compress(p))

    dup = len(test)-len({hashlib.blake2b(p,digest_size=8).digest() for p in test})
    print(f"\n== {label}: {len(test)} TEST pages ({test_raw/1048576:.1f} MB), {dup} dup ({dup/len(test)*100:.1f}%) ==")
    print(f"  baseline zstd     ratio {m1/test_raw:.4f}   (this is the number to beat)")
    print(f"  + dict (HOLDOUT)  ratio {m2/test_raw:.4f}   {(m1-m2)/m1*100:+.2f}% vs baseline")
    print(f"  + dedup alone     ratio {m_dd/test_raw:.4f}   {(m1-m_dd)/m1*100:+.2f}% vs baseline")
    print(f"  + dedup + dict    ratio {m_dd_dict/test_raw:.4f}   {(m1-m_dd_dict)/m1*100:+.2f}% vs baseline")

pid = int(sys.argv[1]) if len(sys.argv)>1 else os.getpid()
pages = sample_process_memory(pid, max_pages=5000)
if not pages:
    print("no pages"); sys.exit(1)
measure(pages, f"PID {pid}")
