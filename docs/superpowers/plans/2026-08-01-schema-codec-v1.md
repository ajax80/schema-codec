# schema-codec v1 (Python prototype) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove the schema-as-loss-function thesis in Python — a codec where a shared prior (schema) predicts the data and only the residual is stored, never worse than plain zstd — validated on real fleet-memory files.

**Architecture:** A `Schema` predicts an `Expectation` for the data; a residual engine (Bitwise/SequenceDelta/Probabilistic) computes what the schema failed to predict; a `HybridCoder` zstd-compresses the residual but always emits the smallest of three candidates (`zstd(residual)`, `zstd(raw)`, `raw`) behind an 11-byte header, so output can never exceed plain zstd of the original. A schema-hash handshake in the header rejects mismatched priors.

**Tech Stack:** Python 3.10+, `zstandard` (installed, 0.25.0), `pytest`, `hypothesis` (property/fuzz), stdlib `difflib`/`struct`/`zlib`.

## Global Constraints

- Python 3.10+ (`match`/`X | Y` typing allowed).
- Header is **exactly 11 bytes**, `struct` format `>HBII` = Magic(u16=`0x5343`) · Flags(u8) · SchemaID(u32) · SchemaHash(u32). No pad byte.
- Flags bitmask: `RAW_PASSTHROUGH = 0x01`, `NULL_SCHEMA = 0x02`.
- **Floor guarantee (§1.2):** `encode` output ≤ `min(len(zstd(raw)), len(raw)) + 11`. `zstd(raw)` is always a candidate; a mispredicting schema can never beat plain zstd.
- **Causality (§1.4):** `Schema.predict(context)` sees only already-decoded bytes or pre-shared state `S_0`. v1 schemas are whole-object (`context = b""`, prior supplied at construction).
- **Lossless round-trip:** `decode(encode(x, S), S) == x` for all `x` and any valid `S`, including a null/identity schema.
- `schema_hash` is CRC32 (`zlib.crc32`) over the schema's canonical prior state — accidental-skew detection only, **never** a cryptographic check.
- zstd level 3 everywhere (matches the swap benchmark baseline).
- No docstrings/comments beyond what a step's code block shows (house style).

**Package layout:**
```
schema_codec/
  __init__.py        # public exports
  header.py          # Task 1 — pack/unpack, Flags, MAGIC, HEADER_LEN, BadHeader
  schema.py          # Task 2 — PredictorKind, Cdf, Expectation, Schema, SchemaMismatch
  residual/
    __init__.py
    varint.py        # Task 4 — LEB128 uvarint helpers
    bitwise.py       # Task 3 — BitwiseResidual
    sequence.py      # Task 4 — SequenceDeltaResidual
    probabilistic.py # Task 9 (stretch) — order-0 range coder
  coder.py           # Task 5 — HybridCoder (encode/decode, 3-candidate floor)
  schemas/
    __init__.py
    prior_state.py   # Task 6 — PriorStateSchema, NullSchema
  telemetry.py       # Task 7 — LossMetric, loss_metric()
tests/
  test_header.py test_bitwise.py test_sequence.py test_coder.py
  test_property.py test_telemetry.py test_probabilistic.py
benchmarks/
  bench_fleet_memory.py  # Task 10
```

**Scope note — Probabilistic engine (Task 9) is a stretch.** The fleet-memory thesis is proven by SequenceDelta (Task 4) + HybridCoder (Task 5) + benchmark (Task 10). Task 9 exists so all three residual engines named in the spec exist; it can be skipped without blocking the thesis. Neural/LLM predictors and CompositeSchema remain deferred per spec §5.

---

### Task 0: Project scaffold + dependencies

**Files:**
- Create: `pyproject.toml`, `schema_codec/__init__.py`, `schema_codec/residual/__init__.py`, `schema_codec/schemas/__init__.py`, `tests/__init__.py`

**Interfaces:**
- Produces: importable `schema_codec` package; `pytest` runnable.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "schema-codec"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["zstandard>=0.22"]

[project.optional-dependencies]
dev = ["pytest>=7", "hypothesis>=6"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create empty package files**

```bash
mkdir -p schema_codec/residual schema_codec/schemas tests benchmarks
touch schema_codec/__init__.py schema_codec/residual/__init__.py schema_codec/schemas/__init__.py tests/__init__.py
```

- [ ] **Step 3: Install dev deps**

Run: `python3 -m pip install --user pytest hypothesis zstandard`
Expected: all satisfied/installed (zstandard already present).

- [ ] **Step 4: Verify pytest collects nothing yet**

Run: `python3 -m pytest -q`
Expected: `no tests ran` (exit 5) — confirms discovery works.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml schema_codec tests benchmarks
git commit -m "chore: scaffold schema_codec package"
```

---

### Task 1: Frame header (pack/unpack + handshake fields)

**Files:**
- Create: `schema_codec/header.py`
- Test: `tests/test_header.py`

**Interfaces:**
- Produces:
  - `MAGIC = 0x5343`, `HEADER_LEN = 11`
  - `FLAG_RAW_PASSTHROUGH = 0x01`, `FLAG_NULL_SCHEMA = 0x02`
  - `class BadHeader(Exception)`
  - `pack_header(flags: int, schema_id: int, schema_hash: int) -> bytes`
  - `unpack_header(buf: bytes) -> tuple[int, int, int]` returning `(flags, schema_id, schema_hash)`, raising `BadHeader` on wrong magic or short buffer.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_header.py
import pytest
from schema_codec.header import (
    pack_header, unpack_header, BadHeader,
    MAGIC, HEADER_LEN, FLAG_RAW_PASSTHROUGH, FLAG_NULL_SCHEMA,
)

def test_pack_len_is_11():
    assert len(pack_header(0, 1, 2)) == HEADER_LEN == 11

def test_roundtrip():
    h = pack_header(FLAG_NULL_SCHEMA, 0xAABBCCDD, 0x11223344)
    assert unpack_header(h) == (FLAG_NULL_SCHEMA, 0xAABBCCDD, 0x11223344)

def test_flags_distinct():
    assert FLAG_RAW_PASSTHROUGH != FLAG_NULL_SCHEMA

def test_bad_magic_raises():
    bad = b"\x00\x00" + pack_header(0, 1, 2)[2:]
    with pytest.raises(BadHeader):
        unpack_header(bad)

def test_short_buffer_raises():
    with pytest.raises(BadHeader):
        unpack_header(b"\x53\x43\x00")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_header.py -q`
Expected: FAIL (ModuleNotFoundError: schema_codec.header).

- [ ] **Step 3: Write minimal implementation**

```python
# schema_codec/header.py
import struct

MAGIC = 0x5343
HEADER_LEN = 11
FLAG_RAW_PASSTHROUGH = 0x01
FLAG_NULL_SCHEMA = 0x02

_H = struct.Struct(">HBII")

class BadHeader(Exception):
    pass

def pack_header(flags: int, schema_id: int, schema_hash: int) -> bytes:
    return _H.pack(MAGIC, flags & 0xFF, schema_id & 0xFFFFFFFF, schema_hash & 0xFFFFFFFF)

def unpack_header(buf: bytes) -> tuple[int, int, int]:
    if len(buf) < HEADER_LEN:
        raise BadHeader("buffer shorter than header")
    magic, flags, schema_id, schema_hash = _H.unpack(buf[:HEADER_LEN])
    if magic != MAGIC:
        raise BadHeader(f"bad magic {magic:#06x}")
    return flags, schema_id, schema_hash
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_header.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add schema_codec/header.py tests/test_header.py
git commit -m "feat: 11-byte frame header with handshake fields"
```

---

### Task 2: Schema interface, PredictorKind, Expectation

**Files:**
- Create: `schema_codec/schema.py`
- Test: `tests/test_property.py` (kind mapping only for now — grows in Task 8)

**Interfaces:**
- Produces:
  - `class PredictorKind(Enum)`: `BITWISE=1`, `SEQUENCE_DELTA=2`, `PROBABILISTIC=3`
  - `@dataclass class Cdf`: `cum_freqs: list[int]`, `total: int` (used only by Probabilistic)
  - `Expectation = bytes | Cdf`
  - `class Schema(Protocol)`: `schema_id() -> int`, `schema_hash() -> int`, `predictor_kind() -> PredictorKind`, `predict(context: bytes) -> Expectation`
  - `class SchemaMismatch(Exception)`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_property.py
from schema_codec.schema import PredictorKind, Cdf, SchemaMismatch

def test_predictor_kinds():
    assert {k.name for k in PredictorKind} == {"BITWISE", "SEQUENCE_DELTA", "PROBABILISTIC"}

def test_cdf_shape():
    c = Cdf(cum_freqs=[0, 3, 5], total=5)
    assert c.total == 5 and c.cum_freqs[-1] == 5

def test_mismatch_is_exception():
    assert issubclass(SchemaMismatch, Exception)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_property.py -q`
Expected: FAIL (ModuleNotFoundError: schema_codec.schema).

- [ ] **Step 3: Write minimal implementation**

```python
# schema_codec/schema.py
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Union, runtime_checkable

class PredictorKind(Enum):
    BITWISE = 1
    SEQUENCE_DELTA = 2
    PROBABILISTIC = 3

@dataclass
class Cdf:
    cum_freqs: list[int]
    total: int

Expectation = Union[bytes, Cdf]

class SchemaMismatch(Exception):
    pass

@runtime_checkable
class Schema(Protocol):
    def schema_id(self) -> int: ...
    def schema_hash(self) -> int: ...
    def predictor_kind(self) -> PredictorKind: ...
    def predict(self, context: bytes) -> Expectation: ...
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_property.py -q`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add schema_codec/schema.py tests/test_property.py
git commit -m "feat: Schema protocol, PredictorKind, Expectation types"
```

---

### Task 3: BitwiseResidual engine

**Files:**
- Create: `schema_codec/residual/bitwise.py`
- Test: `tests/test_bitwise.py`

**Interfaces:**
- Consumes: nothing from prior tasks.
- Produces: `class BitwiseResidual` with static `encode(data: bytes, expectation: bytes) -> bytes` and `decode(residual: bytes, expectation: bytes) -> bytes`. Expectation is fit to the data length (truncate or zero-extend). `len(residual) == len(data)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bitwise.py
from schema_codec.residual.bitwise import BitwiseResidual

def test_roundtrip_equal_len():
    data = bytes(range(256))
    exp = bytes((b + 7) % 256 for b in range(256))
    r = BitwiseResidual.encode(data, exp)
    assert BitwiseResidual.decode(r, exp) == data

def test_perfect_prediction_is_zeros():
    data = b"identical bytes"
    r = BitwiseResidual.encode(data, data)
    assert r == bytes(len(data))
    assert BitwiseResidual.decode(r, data) == data

def test_short_expectation_zero_extended():
    data = b"abcdef"
    exp = b"ab"
    r = BitwiseResidual.encode(data, exp)
    assert len(r) == len(data)
    assert BitwiseResidual.decode(r, exp) == data

def test_long_expectation_truncated():
    data = b"xy"
    exp = b"xyzzzz"
    assert BitwiseResidual.decode(BitwiseResidual.encode(data, exp), exp) == data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_bitwise.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Write minimal implementation**

```python
# schema_codec/residual/bitwise.py
class BitwiseResidual:
    @staticmethod
    def _fit(exp: bytes, n: int) -> bytes:
        if len(exp) >= n:
            return exp[:n]
        return exp + bytes(n - len(exp))

    @staticmethod
    def encode(data: bytes, expectation: bytes) -> bytes:
        e = BitwiseResidual._fit(expectation, len(data))
        return bytes(d ^ x for d, x in zip(data, e))

    @staticmethod
    def decode(residual: bytes, expectation: bytes) -> bytes:
        e = BitwiseResidual._fit(expectation, len(residual))
        return bytes(r ^ x for r, x in zip(residual, e))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_bitwise.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add schema_codec/residual/bitwise.py tests/test_bitwise.py
git commit -m "feat: BitwiseResidual (XOR) engine"
```

---

### Task 4: SequenceDeltaResidual engine (+ varint helpers)

**Files:**
- Create: `schema_codec/residual/varint.py`, `schema_codec/residual/sequence.py`
- Test: `tests/test_sequence.py`

**Interfaces:**
- Produces:
  - `write_uvarint(n: int) -> bytes`, `read_uvarint(buf: bytes, pos: int) -> tuple[int, int]` (LEB128).
  - `class SequenceDeltaResidual` with static `encode(data: bytes, reference: bytes) -> bytes` and `decode(residual: bytes, reference: bytes) -> bytes`.
  - Binary op stream: `COPY` = tag `0x00` + uvarint `ref_offset` + uvarint `length`; `INSERT` = tag `0x01` + uvarint `length` + `length` literal bytes.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sequence.py
from schema_codec.residual.varint import write_uvarint, read_uvarint
from schema_codec.residual.sequence import SequenceDeltaResidual as SD

def test_varint_roundtrip():
    for n in [0, 1, 127, 128, 300, 16384, 2**31]:
        buf = write_uvarint(n)
        val, pos = read_uvarint(buf, 0)
        assert val == n and pos == len(buf)

def test_identical_reference_is_tiny():
    ref = b"the quick brown fox jumps over the lazy dog" * 4
    r = SD.encode(ref, ref)
    assert SD.decode(r, ref) == ref
    assert len(r) < len(ref)  # one COPY op, far smaller than the data

def test_small_edit_small_residual():
    ref = b"config:\n  swappiness: 60\n  zram: on\n" * 8
    data = ref.replace(b"60", b"100", 1)
    r = SD.encode(data, ref)
    assert SD.decode(r, ref) == data
    assert len(r) < len(data)

def test_disjoint_reference_roundtrips():
    ref = b"totally unrelated prior content here"
    data = b"brand new bytes with nothing in common!!"
    r = SD.encode(data, ref)
    assert SD.decode(r, ref) == data

def test_empty_reference():
    data = b"no prior at all"
    assert SD.decode(SD.encode(data, b""), b"") == data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_sequence.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3a: Implement varint**

```python
# schema_codec/residual/varint.py
def write_uvarint(n: int) -> bytes:
    if n < 0:
        raise ValueError("uvarint is unsigned")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)

def read_uvarint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
```

- [ ] **Step 3b: Implement SequenceDeltaResidual**

```python
# schema_codec/residual/sequence.py
import difflib
from schema_codec.residual.varint import write_uvarint, read_uvarint

_COPY = 0x00
_INSERT = 0x01

class SequenceDeltaResidual:
    @staticmethod
    def encode(data: bytes, reference: bytes) -> bytes:
        sm = difflib.SequenceMatcher(None, reference, data, autojunk=False)
        out = bytearray()
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                out.append(_COPY)
                out += write_uvarint(i1)
                out += write_uvarint(i2 - i1)
            elif tag in ("replace", "insert"):
                chunk = data[j1:j2]
                out.append(_INSERT)
                out += write_uvarint(len(chunk))
                out += chunk
            # "delete": reference-only region, emit nothing
        return bytes(out)

    @staticmethod
    def decode(residual: bytes, reference: bytes) -> bytes:
        out = bytearray()
        pos = 0
        n = len(residual)
        while pos < n:
            tag = residual[pos]
            pos += 1
            if tag == _COPY:
                off, pos = read_uvarint(residual, pos)
                length, pos = read_uvarint(residual, pos)
                out += reference[off:off + length]
            elif tag == _INSERT:
                length, pos = read_uvarint(residual, pos)
                out += residual[pos:pos + length]
                pos += length
            else:
                raise ValueError(f"bad op tag {tag}")
        return bytes(out)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_sequence.py -q`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add schema_codec/residual/varint.py schema_codec/residual/sequence.py tests/test_sequence.py
git commit -m "feat: SequenceDeltaResidual (difflib edit script) + uvarint"
```

---

### Task 5: HybridCoder (encode/decode with 3-candidate floor)

**Files:**
- Create: `schema_codec/coder.py`
- Test: `tests/test_coder.py`

**Interfaces:**
- Consumes: `header.*`, `schema.PredictorKind/Schema/SchemaMismatch`, `residual.bitwise.BitwiseResidual`, `residual.sequence.SequenceDeltaResidual`.
- Produces:
  - `class HybridCoder`:
    - `__init__(self, level: int = 3)`
    - `encode(self, data: bytes, schema: Schema) -> bytes`
    - `decode(self, frame: bytes, schema: Schema) -> bytes` (raises `SchemaMismatch` if header hash ≠ `schema.schema_hash()`)
  - Routing: `PredictorKind.BITWISE`/`SEQUENCE_DELTA` use their engines with `expectation = schema.predict(b"")` (bytes). `PROBABILISTIC` support arrives in Task 9; until then routing raises `NotImplementedError` for it.

- [ ] **Step 1: Write the failing test** (uses two tiny inline schemas)

```python
# tests/test_coder.py
import zlib
import pytest
from schema_codec.coder import HybridCoder
from schema_codec.schema import PredictorKind, SchemaMismatch
from schema_codec.header import unpack_header, FLAG_RAW_PASSTHROUGH, FLAG_NULL_SCHEMA

class PriorSeq:
    def __init__(self, prior: bytes, sid: int = 1):
        self._p = prior; self._sid = sid
    def schema_id(self): return self._sid
    def schema_hash(self): return zlib.crc32(self._p)
    def predictor_kind(self): return PredictorKind.SEQUENCE_DELTA
    def predict(self, context): return self._p

class Null:
    def schema_id(self): return 0
    def schema_hash(self): return 0
    def predictor_kind(self): return PredictorKind.SEQUENCE_DELTA
    def predict(self, context): return b""

def test_roundtrip_strong_prior():
    c = HybridCoder()
    prior = b"line one\nline two\nline three\n" * 20
    data = prior.replace(b"two", b"TWO", 1)
    frame = c.encode(data, PriorSeq(prior))
    assert c.decode(frame, PriorSeq(prior)) == data

def test_strong_prior_beats_plain_zstd():
    import zstandard as zstd
    c = HybridCoder()
    prior = b"alpha beta gamma delta\n" * 50
    data = prior + b"one new appended line\n"
    frame = c.encode(data, PriorSeq(prior))
    plain = len(zstd.ZstdCompressor(level=3).compress(data))
    assert len(frame) < plain  # residual path wins

def test_floor_never_worse_than_zstd_on_bad_schema():
    import os, zstandard as zstd
    c = HybridCoder()
    data = (b"compressible " * 200)
    bad_prior = os.urandom(4096)  # useless prior
    frame = c.encode(data, PriorSeq(bad_prior))
    plain = len(zstd.ZstdCompressor(level=3).compress(data))
    assert len(frame) <= plain + 11
    flags, _, _ = unpack_header(frame)
    assert flags in (FLAG_NULL_SCHEMA, FLAG_RAW_PASSTHROUGH, 0)
    assert c.decode(frame, PriorSeq(bad_prior)) == data

def test_incompressible_triggers_raw_passthrough():
    import os
    c = HybridCoder()
    data = os.urandom(2000)
    frame = c.encode(data, Null())
    flags, _, _ = unpack_header(frame)
    assert flags == FLAG_RAW_PASSTHROUGH
    assert len(frame) <= len(data) + 11
    assert c.decode(frame, Null()) == data

def test_schema_hash_mismatch_rejected():
    c = HybridCoder()
    prior = b"the prior state" * 10
    frame = c.encode(b"some data here" * 10, PriorSeq(prior))
    with pytest.raises(SchemaMismatch):
        c.decode(frame, PriorSeq(b"a DIFFERENT prior"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_coder.py -q`
Expected: FAIL (ModuleNotFoundError: schema_codec.coder).

- [ ] **Step 3: Write minimal implementation**

```python
# schema_codec/coder.py
import zstandard as zstd
from schema_codec.header import (
    pack_header, unpack_header, HEADER_LEN,
    FLAG_RAW_PASSTHROUGH, FLAG_NULL_SCHEMA,
)
from schema_codec.schema import PredictorKind, Schema, SchemaMismatch
from schema_codec.residual.bitwise import BitwiseResidual
from schema_codec.residual.sequence import SequenceDeltaResidual

class HybridCoder:
    def __init__(self, level: int = 3):
        self._c = zstd.ZstdCompressor(level=level)
        self._d = zstd.ZstdDecompressor()

    def _residual(self, kind: PredictorKind, data: bytes, expectation) -> bytes:
        if kind is PredictorKind.BITWISE:
            return BitwiseResidual.encode(data, expectation)
        if kind is PredictorKind.SEQUENCE_DELTA:
            return SequenceDeltaResidual.encode(data, expectation)
        raise NotImplementedError(f"{kind} not supported in v1 coder")

    def _unresidual(self, kind: PredictorKind, residual: bytes, expectation) -> bytes:
        if kind is PredictorKind.BITWISE:
            return BitwiseResidual.decode(residual, expectation)
        if kind is PredictorKind.SEQUENCE_DELTA:
            return SequenceDeltaResidual.decode(residual, expectation)
        raise NotImplementedError(f"{kind} not supported in v1 coder")

    def encode(self, data: bytes, schema: Schema) -> bytes:
        kind = schema.predictor_kind()
        expectation = schema.predict(b"")
        residual = self._residual(kind, data, expectation)
        cand = [
            (0, self._c.compress(residual)),
            (FLAG_NULL_SCHEMA, self._c.compress(data)),
            (FLAG_RAW_PASSTHROUGH, data),
        ]
        flags, body = min(cand, key=lambda t: len(t[1]))
        return pack_header(flags, schema.schema_id(), schema.schema_hash()) + body

    def decode(self, frame: bytes, schema: Schema) -> bytes:
        flags, _sid, shash = unpack_header(frame)
        if shash != (schema.schema_hash() & 0xFFFFFFFF):
            raise SchemaMismatch("header schema_hash != local schema")
        body = frame[HEADER_LEN:]
        if flags & FLAG_RAW_PASSTHROUGH:
            return body
        if flags & FLAG_NULL_SCHEMA:
            return self._d.decompress(body)
        residual = self._d.decompress(body)
        expectation = schema.predict(b"")
        return self._unresidual(schema.predictor_kind(), residual, expectation)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_coder.py -q`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add schema_codec/coder.py tests/test_coder.py
git commit -m "feat: HybridCoder with 3-candidate floor + handshake"
```

---

### Task 6: Concrete schemas (PriorStateSchema, NullSchema)

**Files:**
- Create: `schema_codec/schemas/prior_state.py`
- Modify: `schema_codec/__init__.py` (export public API)
- Test: `tests/test_coder.py` (add cases using the real schema classes)

**Interfaces:**
- Consumes: `schema.PredictorKind`, `zlib.crc32`.
- Produces:
  - `class PriorStateSchema`: `__init__(self, prior: bytes, schema_id: int = 1)`; `predict(context) -> bytes` returns `prior`; `predictor_kind() -> SEQUENCE_DELTA`; `schema_hash() -> zlib.crc32(prior)`.
  - `class NullSchema`: `predict -> b""`, `SEQUENCE_DELTA`, `schema_id() -> 0`, `schema_hash() -> 0`. Encoding through it must equal plain-zstd/raw (identity prior).
  - `schema_codec.__init__` exports: `HybridCoder`, `PriorStateSchema`, `NullSchema`, `PredictorKind`, `SchemaMismatch`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_coder.py
from schema_codec import HybridCoder as HC2, PriorStateSchema, NullSchema

def test_prior_state_schema_roundtrip():
    c = HC2()
    prior = b"# NOW\nstate line\n" * 30
    data = prior.replace(b"state", b"STATE", 2)
    s = PriorStateSchema(prior)
    assert c.decode(c.encode(data, s), s) == data

def test_null_schema_equals_zstd_or_raw():
    import zstandard as zstd
    c = HC2()
    data = b"hello world " * 100
    frame = c.encode(data, NullSchema())
    plain = len(zstd.ZstdCompressor(level=3).compress(data))
    assert len(frame) <= plain + 11
    assert c.decode(frame, NullSchema()) == data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_coder.py -q`
Expected: FAIL (ImportError: cannot import name 'PriorStateSchema').

- [ ] **Step 3: Write implementation + exports**

```python
# schema_codec/schemas/prior_state.py
import zlib
from schema_codec.schema import PredictorKind

class PriorStateSchema:
    def __init__(self, prior: bytes, schema_id: int = 1):
        self._prior = prior
        self._sid = schema_id
    def schema_id(self) -> int:
        return self._sid
    def schema_hash(self) -> int:
        return zlib.crc32(self._prior)
    def predictor_kind(self) -> PredictorKind:
        return PredictorKind.SEQUENCE_DELTA
    def predict(self, context: bytes) -> bytes:
        return self._prior

class NullSchema:
    def schema_id(self) -> int:
        return 0
    def schema_hash(self) -> int:
        return 0
    def predictor_kind(self) -> PredictorKind:
        return PredictorKind.SEQUENCE_DELTA
    def predict(self, context: bytes) -> bytes:
        return b""
```

```python
# schema_codec/__init__.py
from schema_codec.coder import HybridCoder
from schema_codec.schema import PredictorKind, SchemaMismatch
from schema_codec.schemas.prior_state import PriorStateSchema, NullSchema

__all__ = [
    "HybridCoder", "PredictorKind", "SchemaMismatch",
    "PriorStateSchema", "NullSchema",
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_coder.py -q`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add schema_codec/schemas/prior_state.py schema_codec/__init__.py tests/test_coder.py
git commit -m "feat: PriorStateSchema + NullSchema + public exports"
```

---

### Task 7: Loss telemetry & drift detection

**Files:**
- Create: `schema_codec/telemetry.py`
- Modify: `schema_codec/__init__.py` (export `LossMetric`, `loss_metric`)
- Test: `tests/test_telemetry.py`

**Interfaces:**
- Produces:
  - `@dataclass class LossMetric`: `raw_size: int`, `frame_size: int`, `ratio: float`, `bits_per_symbol: float`, `drift: bool`
  - `loss_metric(raw_size: int, frame_size: int, drift_threshold: float = 0.95) -> LossMetric`. `ratio = frame_size / raw_size` (guard `raw_size == 0` → ratio 0.0). `bits_per_symbol = 8 * ratio`. `drift = ratio >= drift_threshold`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_telemetry.py
from schema_codec.telemetry import loss_metric, LossMetric

def test_ratio_and_bps():
    m = loss_metric(raw_size=1000, frame_size=100)
    assert abs(m.ratio - 0.1) < 1e-9
    assert abs(m.bits_per_symbol - 0.8) < 1e-9
    assert m.drift is False

def test_drift_flag():
    assert loss_metric(1000, 980).drift is True
    assert loss_metric(1000, 949).drift is False

def test_zero_raw_guarded():
    m = loss_metric(0, 11)
    assert m.ratio == 0.0 and m.drift is False

def test_is_dataclass_instance():
    assert isinstance(loss_metric(10, 5), LossMetric)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_telemetry.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Write minimal implementation**

```python
# schema_codec/telemetry.py
from dataclasses import dataclass

@dataclass
class LossMetric:
    raw_size: int
    frame_size: int
    ratio: float
    bits_per_symbol: float
    drift: bool

def loss_metric(raw_size: int, frame_size: int, drift_threshold: float = 0.95) -> LossMetric:
    ratio = 0.0 if raw_size == 0 else frame_size / raw_size
    return LossMetric(
        raw_size=raw_size,
        frame_size=frame_size,
        ratio=ratio,
        bits_per_symbol=8 * ratio,
        drift=ratio >= drift_threshold,
    )
```

Add to `schema_codec/__init__.py`:

```python
from schema_codec.telemetry import LossMetric, loss_metric
```
and append `"LossMetric", "loss_metric"` to `__all__`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_telemetry.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add schema_codec/telemetry.py schema_codec/__init__.py tests/test_telemetry.py
git commit -m "feat: LossMetric + drift detection"
```

---

### Task 8: Property & fault-injection tests (the correctness spine)

**Files:**
- Modify: `tests/test_property.py`

**Interfaces:**
- Consumes: `HybridCoder`, `PriorStateSchema`, `NullSchema`, `BitwiseResidual`, `SequenceDeltaResidual`, `SchemaMismatch`.
- Produces: no new source — this task hardens existing components with Hypothesis.

- [ ] **Step 1: Write the failing/again-passing property tests**

```python
# append to tests/test_property.py
import os
import zlib
import zstandard as zstd
from hypothesis import given, strategies as st
from schema_codec import HybridCoder, PriorStateSchema, NullSchema, SchemaMismatch
from schema_codec.residual.bitwise import BitwiseResidual
from schema_codec.residual.sequence import SequenceDeltaResidual

blobs = st.binary(min_size=0, max_size=4096)

@given(data=blobs, prior=blobs)
def test_prop_roundtrip_prior_state(data, prior):
    c = HybridCoder()
    s = PriorStateSchema(prior)
    assert c.decode(c.encode(data, s), s) == data

@given(data=blobs)
def test_prop_roundtrip_null(data):
    c = HybridCoder()
    assert c.decode(c.encode(data, NullSchema()), NullSchema()) == data

@given(data=blobs, prior=blobs)
def test_prop_floor_vs_zstd(data, prior):
    c = HybridCoder()
    frame = c.encode(data, PriorStateSchema(prior))
    plain = len(zstd.ZstdCompressor(level=3).compress(data))
    assert len(frame) <= plain + 11

@given(data=blobs, exp=blobs)
def test_prop_bitwise_roundtrip(data, exp):
    assert BitwiseResidual.decode(BitwiseResidual.encode(data, exp), exp) == data

@given(data=blobs, ref=blobs)
def test_prop_sequence_roundtrip(data, ref):
    assert SequenceDeltaResidual.decode(SequenceDeltaResidual.encode(data, ref), ref) == data

@given(data=st.binary(min_size=1, max_size=1024), p1=blobs, p2=blobs)
def test_prop_mismatch_rejected(data, p1, p2):
    if zlib.crc32(p1) == zlib.crc32(p2):
        return
    c = HybridCoder()
    frame = c.encode(data, PriorStateSchema(p1))
    try:
        c.decode(frame, PriorStateSchema(p2))
        assert False, "expected SchemaMismatch"
    except SchemaMismatch:
        pass
```

- [ ] **Step 2: Run the property suite**

Run: `python3 -m pytest tests/test_property.py -q`
Expected: all pass. If `test_prop_floor_vs_zstd` fails, the Task 5 floor is wrong — fix the coder, do not weaken the test.

- [ ] **Step 3: Run the whole suite**

Run: `python3 -m pytest -q`
Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add tests/test_property.py
git commit -m "test: hypothesis round-trip, floor, and handshake properties"
```

---

### Task 9 (stretch): Probabilistic residual — order-0 static range coder

**Files:**
- Create: `schema_codec/residual/probabilistic.py`
- Modify: `schema_codec/coder.py` (route `PROBABILISTIC`)
- Test: `tests/test_probabilistic.py`

**Interfaces:**
- Consumes: `schema.Cdf`.
- Produces: `class ProbabilisticResidual` with `encode(data: bytes, cdf: Cdf) -> bytes` and `decode(residual: bytes, cdf: Cdf, out_len: int) -> bytes` using a 32-bit integer range coder over a static 256-symbol CDF. Because decode needs the length, `HybridCoder` prepends a uvarint `len(data)` to the probabilistic residual body before zstd.

> Skip if time-boxed — not required for the fleet-memory thesis. If skipped, leave `PROBABILISTIC` raising `NotImplementedError` in the coder (already the case) and mark this task `[skipped]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_probabilistic.py
from schema_codec.schema import Cdf
from schema_codec.residual.probabilistic import ProbabilisticResidual as PR

def _uniform_cdf():
    cum = [i for i in range(257)]  # freq 1 per symbol, total 256
    return Cdf(cum_freqs=cum, total=256)

def test_roundtrip_uniform():
    data = bytes([3, 3, 7, 200, 0, 255, 128])
    cdf = _uniform_cdf()
    r = PR.encode(data, cdf)
    assert PR.decode(r, cdf, len(data)) == data

def test_roundtrip_skewed():
    cum = [0]
    for s in range(256):
        cum.append(cum[-1] + (100 if s == ord("a") else 1))
    cdf = Cdf(cum_freqs=cum, total=cum[-1])
    data = b"aaaaaaaaaabaaaa"
    r = PR.encode(data, cdf)
    assert PR.decode(r, cdf, len(data)) == data
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_probabilistic.py -q`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement the range coder**

```python
# schema_codec/residual/probabilistic.py
from schema_codec.schema import Cdf

_TOP = 1 << 24
_BOT = 1 << 16
_MASK = (1 << 32) - 1

class ProbabilisticResidual:
    @staticmethod
    def encode(data: bytes, cdf: Cdf) -> bytes:
        low = 0
        rng = _MASK
        out = bytearray()
        cum = cdf.cum_freqs
        total = cdf.total
        for sym in data:
            rng //= total
            low = (low + cum[sym] * rng) & _MASK
            rng *= (cum[sym + 1] - cum[sym])
            while (low ^ (low + rng)) < _TOP or (rng < _BOT and ((rng := (-low) & (_BOT - 1)) or True)):
                out.append((low >> 24) & 0xFF)
                low = (low << 8) & _MASK
                rng = (rng << 8) & _MASK
        for _ in range(4):
            out.append((low >> 24) & 0xFF)
            low = (low << 8) & _MASK
        return bytes(out)

    @staticmethod
    def decode(residual: bytes, cdf: Cdf, out_len: int) -> bytes:
        cum = cdf.cum_freqs
        total = cdf.total
        pos = 0
        code = 0
        for _ in range(4):
            code = ((code << 8) | (residual[pos] if pos < len(residual) else 0)) & _MASK
            pos += 1
        low = 0
        rng = _MASK
        out = bytearray()
        for _ in range(out_len):
            rng //= total
            val = ((code - low) & _MASK) // rng
            sym = ProbabilisticResidual._find(cum, val)
            low = (low + cum[sym] * rng) & _MASK
            rng *= (cum[sym + 1] - cum[sym])
            out.append(sym)
            while (low ^ (low + rng)) < _TOP or (rng < _BOT and ((rng := (-low) & (_BOT - 1)) or True)):
                code = ((code << 8) | (residual[pos] if pos < len(residual) else 0)) & _MASK
                pos += 1
                low = (low << 8) & _MASK
                rng = (rng << 8) & _MASK
        return bytes(out)

    @staticmethod
    def _find(cum: list[int], val: int) -> int:
        lo, hi = 0, len(cum) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if cum[mid] <= val:
                lo = mid
            else:
                hi = mid
        return lo
```

> Note for the implementer: range coders are fiddly. If the two tests do not pass after one debugging pass, mark Task 9 `[skipped]`, revert this file, and proceed — the thesis does not depend on it. Do not spend more than one cycle here.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_probabilistic.py -q`
Expected: 2 passed (or task skipped per note).

- [ ] **Step 5: Commit**

```bash
git add schema_codec/residual/probabilistic.py tests/test_probabilistic.py
git commit -m "feat: ProbabilisticResidual order-0 range coder (stretch)"
```

---

### Task 10: Fleet-memory benchmark (the thesis proof)

**Files:**
- Create: `benchmarks/bench_fleet_memory.py`

**Interfaces:**
- Consumes: `HybridCoder`, `PriorStateSchema`, `loss_metric`.
- Produces: a runnable script that measures schema-codec vs plain zstd on real memory files, simulating the delta-sync scenario (prior = an earlier version of each file).

- [ ] **Step 1: Write the benchmark**

```python
# benchmarks/bench_fleet_memory.py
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
        print(f"no .md files under {MEM_DIR}"); sys.exit(1)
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
        tot_raw += len(data); tot_zstd += z; tot_codec += len(frame)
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
```

- [ ] **Step 2: Run the benchmark**

Run: `python3 benchmarks/bench_fleet_memory.py`
Expected: a per-file table; the `codec/zstd` column well below 1.0 (residual crushes zstd when the prior is close). All round-trip asserts pass. This is the thesis result.

- [ ] **Step 3: Commit**

```bash
git add benchmarks/bench_fleet_memory.py
git commit -m "bench: fleet-memory delta-sync — schema-codec vs plain zstd"
```

- [ ] **Step 4: Full suite green**

Run: `python3 -m pytest -q`
Expected: all pass.

---

## Notes for the implementer

- The benchmark **simulates** the prior (a lightly-edited copy) because we don't have historical versions committed. It honestly demonstrates the delta-sync win when the receiver holds a close prior; it is not a claim about arbitrary data. A future harness can replace `make_prior` with real consecutive git versions of `INDEX.md`/`NOW.claire.md`.
- Do not weaken any floor or round-trip assertion to make it pass — those encode the spec's core guarantees. A failing floor test means the coder is wrong, not the test.
- Probabilistic (Task 9) is explicitly optional; skip it rather than sink time into range-coder debugging.
