#!/usr/bin/env python3
"""
swap_bench.py — Userspace Process Memory & Swap Compression Benchmark

Evaluates memory page compression across 4 modes:
  1. Raw Zstd (Baseline 4KB zram behavior)
  2. Dict Zstd (Pre-trained memory dictionary / Schema prior)
  3. Transposed + Dict Zstd (8-byte pointer transposition filter + dictionary)
  4. Hash Dedup + Dict Zstd (Inline page deduplication + dictionary)

Safe & Read-Only: Samples memory pages from /proc/$PID/mem or /proc/self/mem.
"""

import sys
import os
import re
import hashlib
import time
import zstandard as zstd

PAGE_SIZE = 4096

def transpose_page_8b(page: bytes) -> bytes:
    """Applies an 8-byte transposition filter across 4KB page.
    Groups byte 0s together, byte 1s together... byte 7s together.
    Helps collapse high-order bits of 64-bit pointers.
    """
    if len(page) != PAGE_SIZE:
        return page
    
    # 512 uint64 slots per 4KB page
    num_slots = PAGE_SIZE // 8
    transposed = bytearray(PAGE_SIZE)
    
    for byte_idx in range(8):
        offset_dst = byte_idx * num_slots
        for slot in range(num_slots):
            transposed[offset_dst + slot] = page[slot * 8 + byte_idx]
            
    return bytes(transposed)

def untranspose_page_8b(transposed: bytes) -> bytes:
    """Reverses 8-byte transposition filter."""
    if len(transposed) != PAGE_SIZE:
        return transposed
    
    num_slots = PAGE_SIZE // 8
    original = bytearray(PAGE_SIZE)
    
    for byte_idx in range(8):
        offset_src = byte_idx * num_slots
        for slot in range(num_slots):
            original[slot * 8 + byte_idx] = transposed[offset_src + slot]
            
    return bytes(original)

def sample_process_memory(pid: int, max_pages: int = 5000) -> list[bytes]:
    """Safely extracts readable anonymous memory pages from /proc/$PID/mem."""
    maps_path = f"/proc/{pid}/maps"
    mem_path = f"/proc/{pid}/mem"
    
    if not os.path.exists(maps_path) or not os.path.exists(mem_path):
        print(f"[-] Cannot access {maps_path} or {mem_path}")
        return []
        
    pages = []
    try:
        with open(maps_path, 'r') as maps_file, open(mem_path, 'rb') as mem_file:
            for line in maps_file:
                # Parse readable/writable anonymous mappings (heap/stack/anon)
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                perms = parts[1]
                if not (perms.startswith('r') and perms[1] == 'w'):
                    continue
                
                # Check for shared library file backings (skip code, focus on heap/anon data)
                pathname = parts[-1] if len(parts) >= 6 else ""
                if pathname.startswith('/') and not pathname.startswith('/dev/zero'):
                    if not ('[heap]' in pathname or '[stack]' in pathname):
                        continue
                
                addr_range = parts[0].split('-')
                start_addr = int(addr_range[0], 16)
                end_addr = int(addr_range[1], 16)
                region_len = end_addr - start_addr
                
                # Cap per-region read to avoid huge single-allocation freezes
                read_bytes = min(region_len, 4 * 1024 * 1024) # 4MB per mapping max
                
                try:
                    mem_file.seek(start_addr)
                    chunk = mem_file.read(read_bytes)
                    for i in range(0, len(chunk), PAGE_SIZE):
                        page = chunk[i:i+PAGE_SIZE]
                        if len(page) == PAGE_SIZE:
                            pages.append(page)
                            if len(pages) >= max_pages:
                                return pages
                except OSError:
                    continue
    except PermissionError:
        print(f"[-] Permission denied reading /proc/{pid}/mem")
        
    return pages

def generate_synthetic_process_heap(num_pages: int = 2000) -> list[bytes]:
    """Generates synthetic process heap pages (mixed pointers, structs, UTF8, zeros)."""
    import random
    pages = []
    base_ptr = 0x00007f9800400000
    
    for p in range(num_pages):
        page_type = random.random()
        if page_type < 0.15:
            # Zero-filled page
            pages.append(bytes(PAGE_SIZE))
        elif page_type < 0.35:
            # Pointer array (heap pointers)
            buf = bytearray(PAGE_SIZE)
            for i in range(0, PAGE_SIZE, 8):
                ptr = base_ptr + random.randint(0, 0x100000)
                buf[i:i+8] = ptr.to_bytes(8, 'little')
            pages.append(bytes(buf))
        elif page_type < 0.70:
            # Mixed struct + strings
            buf = bytearray()
            while len(buf) < PAGE_SIZE:
                chunk = f'{{"id": {random.randint(1, 1000)}, "name": "process_object_{random.randint(1, 50)}", "status": "active"}}\n'.encode()
                buf.extend(chunk)
            pages.append(bytes(buf[:PAGE_SIZE]))
        else:
            # Repeated duplicate page
            if pages:
                pages.append(pages[random.randint(0, len(pages)-1)])
            else:
                pages.append(bytes([p % 256] * PAGE_SIZE))
                
    return pages

def run_benchmark(pages: list[bytes]):
    print(f"\n=======================================================")
    print(f" SWAP COMPRESSION BENCHMARK — {len(pages)} Memory Pages ({len(pages)*PAGE_SIZE / (1024*1024):.2f} MB)")
    print(f"=======================================================\n")
    
    total_raw_bytes = len(pages) * PAGE_SIZE
    zero_pages = sum(1 for p in pages if p == bytes(PAGE_SIZE))
    unique_pages_set = set(pages)
    dedup_duplicate_count = len(pages) - len(unique_pages_set)
    
    print(f"Page Structure Statistics:")
    print(f"  • Zero-Filled Pages: {zero_pages} ({zero_pages/len(pages)*100:.1f}%)")
    print(f"  • Unique Pages:      {len(unique_pages_set)} ({len(unique_pages_set)/len(pages)*100:.1f}%)")
    print(f"  • Duplicate Pages:   {dedup_duplicate_count} ({dedup_duplicate_count/len(pages)*100:.1f}%)\n")
    
    # ----------------------------------------------------
    # Mode 1: Raw Zstd (Baseline 4KB zram)
    # ----------------------------------------------------
    cctx_raw = zstd.ZstdCompressor(level=3)
    t0 = time.perf_counter()
    m1_bytes = sum(len(cctx_raw.compress(p)) for p in pages)
    t1 = time.perf_counter()
    m1_time = t1 - t0
    m1_ratio = m1_bytes / total_raw_bytes
    
    print(f"Mode 1: Baseline Raw Zstd (Level 3, No Dictionary)")
    print(f"  • Size:    {m1_bytes / 1024:.1f} KB")
    print(f"  • Ratio:   {m1_ratio:.4f}  ({(1 - m1_ratio)*100:.2f}% space saved)")
    print(f"  • Time:    {m1_time*1000:.1f} ms\n")
    
    # ----------------------------------------------------
    # Train Zstd Dictionary (32KB) on 20% page sample
    # ----------------------------------------------------
    sample_size = min(len(pages), 1000)
    sample_pages = pages[:sample_size]
    print(f"[*] Training 32KB Zstd Dictionary on {sample_size} page samples...")
    dict_data = zstd.train_dictionary(dict_size=32768, samples=sample_pages).as_bytes()
    zdict = zstd.ZstdCompressionDict(dict_data)
    print(f"[+] Dictionary trained successfully ({len(dict_data)} bytes)\n")
    
    # ----------------------------------------------------
    # Mode 2: Dict Zstd (Pre-trained Dictionary)
    # ----------------------------------------------------
    cctx_dict = zstd.ZstdCompressor(level=3, dict_data=zdict)
    t0 = time.perf_counter()
    m2_bytes = sum(len(cctx_dict.compress(p)) for p in pages)
    t1 = time.perf_counter()
    m2_time = t1 - t0
    m2_ratio = m2_bytes / total_raw_bytes
    m2_gain = ((m1_bytes - m2_bytes) / m1_bytes) * 100
    
    print(f"Mode 2: Dictionary Zstd (Pre-trained 32KB Dictionary)")
    print(f"  • Size:    {m2_bytes / 1024:.1f} KB")
    print(f"  • Ratio:   {m2_ratio:.4f}  ({(1 - m2_ratio)*100:.2f}% space saved)")
    print(f"  • vs Raw:  {m2_gain:+.2f}% further reduction vs Mode 1 baseline")
    print(f"  • Time:    {m2_time*1000:.1f} ms\n")
    
    # ----------------------------------------------------
    # Mode 3: Transposed + Dict Zstd
    # ----------------------------------------------------
    # Train dictionary on transposed sample pages
    transposed_samples = [transpose_page_8b(p) for p in sample_pages]
    dict_data_trans = zstd.train_dictionary(dict_size=32768, samples=transposed_samples).as_bytes()
    zdict_trans = zstd.ZstdCompressionDict(dict_data_trans)
    cctx_trans = zstd.ZstdCompressor(level=3, dict_data=zdict_trans)
    
    t0 = time.perf_counter()
    m3_bytes = 0
    for p in pages:
        tp = transpose_page_8b(p)
        m3_bytes += len(cctx_trans.compress(tp))
    t1 = time.perf_counter()
    m3_time = t1 - t0
    m3_ratio = m3_bytes / total_raw_bytes
    m3_gain = ((m1_bytes - m3_bytes) / m1_bytes) * 100
    
    print(f"Mode 3: Pointer Transposition + Dict Zstd")
    print(f"  • Size:    {m3_bytes / 1024:.1f} KB")
    print(f"  • Ratio:   {m3_ratio:.4f}  ({(1 - m3_ratio)*100:.2f}% space saved)")
    print(f"  • vs Raw:  {m3_gain:+.2f}% further reduction vs Mode 1 baseline")
    print(f"  • Time:    {m3_time*1000:.1f} ms\n")
    
    # ----------------------------------------------------
    # Mode 4: Hash Dedup + Dict Zstd
    # ----------------------------------------------------
    t0 = time.perf_counter()
    page_hash_cache = {}
    m4_bytes = 0
    table_overhead = 8  # 8 bytes per duplicate reference pointer
    
    for p in pages:
        h = hashlib.blake2b(p, digest_size=8).digest()
        if h in page_hash_cache:
            m4_bytes += table_overhead
        else:
            compressed = cctx_dict.compress(p)
            page_hash_cache[h] = True
            m4_bytes += len(compressed)
            
    t1 = time.perf_counter()
    m4_time = t1 - t0
    m4_ratio = m4_bytes / total_raw_bytes
    m4_gain = ((m1_bytes - m4_bytes) / m1_bytes) * 100
    
    print(f"Mode 4: Hash Dedup + Dict Zstd")
    print(f"  • Size:    {m4_bytes / 1024:.1f} KB")
    print(f"  • Ratio:   {m4_ratio:.4f}  ({(1 - m4_ratio)*100:.2f}% space saved)")
    print(f"  • vs Raw:  {m4_gain:+.2f}% further reduction vs Mode 1 baseline")
    print(f"  • Time:    {m4_time*1000:.1f} ms\n")
    
    print(f"=======================================================")
    print(f" SUMMARY COMPARISON TABLE")
    print(f"=======================================================")
    print(f" {'Mode':<26} | {'Bytes':<10} | {'Ratio':<8} | {'vs Baseline':<12}")
    print(f" {'-'*26}-+------------+----------+--------------")
    print(f" {'1. Baseline Raw Zstd':<26} | {m1_bytes:<10} | {m1_ratio:<8.4f} | {'Baseline':<12}")
    print(f" {'2. Pre-trained Dict Zstd':<26} | {m2_bytes:<10} | {m2_ratio:<8.4f} | {m2_gain:+6.2f}%")
    print(f" {'3. Transposed + Dict Zstd':<26} | {m3_bytes:<10} | {m3_ratio:<8.4f} | {m3_gain:+6.2f}%")
    print(f" {'4. Hash Dedup + Dict Zstd':<26} | {m4_bytes:<10} | {m4_ratio:<8.4f} | {m4_gain:+6.2f}%")
    print(f"=======================================================\n")

def main():
    target_pid = None
    if len(sys.argv) > 1:
        try:
            target_pid = int(sys.argv[1])
        except ValueError:
            print(f"Usage: {sys.argv[0]} [PID]")
            sys.exit(1)
            
    pages = []
    if target_pid is not None:
        print(f"[*] Attempting to sample memory from PID {target_pid}...")
        pages = sample_process_memory(target_pid)
    else:
        # Try sampling current python process memory
        print(f"[*] Sampling memory from self (PID {os.getpid()})...")
        pages = sample_process_memory(os.getpid())
        
    if not pages:
        print("[!] Could not extract process memory from /proc. Generating synthetic process heap dataset...")
        pages = generate_synthetic_process_heap(num_pages=3000)
        
    run_benchmark(pages)

if __name__ == '__main__':
    main()
