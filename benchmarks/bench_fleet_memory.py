import glob
import os
import random
import sys
import zstandard as zstd
from schema_codec import HybridCoder, PriorStateSchema
from schema_codec.telemetry import loss_metric

MEM_DIR = os.path.expanduser("~/.claude/projects/-/memory")


def make_prior(data: bytes, edits: int = 5) -> bytes:
    lines = data.split(b"\n")
    if len(lines) < 2:
        return data
    rnd = random.Random(1337)
    for _ in range(min(edits, len(lines) // 2)):
        i = rnd.randrange(len(lines))
        lines[i] = lines[i] + b"  # prior-only edit"
    return b"\n".join(lines)


def main():
    paths = sorted(glob.glob(os.path.join(MEM_DIR, "*.md")))
    if not paths:
        print(f"no .md files under {MEM_DIR}")
        sys.exit(1)
    c = HybridCoder()
    zc = zstd.ZstdCompressor(level=3)
    tot_raw = tot_zstd = tot_codec = 0
    print(f"{'file':<34} {'raw':>8} {'zstd':>8} {'codec':>8} {'codec/zstd':>10}")
    for p in paths:
        data = open(p, "rb").read()
        if not data:
            continue
        prior = make_prior(data)
        frame = c.encode(data, PriorStateSchema(prior))
        z = len(zc.compress(data))
        tot_raw += len(data)
        tot_zstd += z
        tot_codec += len(frame)
        assert c.decode(frame, PriorStateSchema(prior)) == data
        print(f"{os.path.basename(p):<34} {len(data):>8} {z:>8} {len(frame):>8} {len(frame)/z:>10.3f}")
    print("-" * 72)
    print(f"{'TOTAL':<34} {tot_raw:>8} {tot_zstd:>8} {tot_codec:>8} {tot_codec/tot_zstd:>10.3f}")
    m = loss_metric(tot_raw, tot_codec)
    print(f"\nschema-codec vs raw: {m.ratio:.4f}  ({(1-m.ratio)*100:.2f}% saved)  drift={m.drift}")
    print(f"schema-codec vs zstd: {tot_codec/tot_zstd:.4f}  "
          f"({(1-tot_codec/tot_zstd)*100:+.2f}% vs plain zstd)")


if __name__ == "__main__":
    main()
