# schema-codec — Architecture & Design Specification

**Status:** Draft — Python Prototype (thesis-validation) before any native port  
**Scope:** Core Coder Library + LAN Memory Sync Proof Target  
**Repository Home:** `~/projects/schema-codec/`  
**Implementation Language:** Python 3 + `zstandard` for v1 (prove schema-as-loss on real corpora). Native port to Rust or C (armv6-clean for Pi Zero fleet nodes) is a v2 decision, made only after v1 ratios justify it.

---

## 1. Executive Summary & Core Invariants

`schema-codec` is a domain-conditioned compression library based on the Minimum Description Length (MDL) principle: **compression is prediction, and compression ratio is the loss function of a schema model**.

### Core Operations
$$\text{encode}(\text{data}, \mathcal{S}) \longrightarrow \text{residual}$$
$$\text{decode}(\text{residual}, \mathcal{S}) \longrightarrow \text{data}$$

Where $\mathcal{S}$ is a shared prior (schema, grammar, snapshot, or pre-trained memory dictionary) held by both encoder and decoder.

### Core Invariants & Guarantees
1. **Mathematical Loss Measuring:** The codec measures prediction accuracy via residual size.
2. **Strict Floor Guarantee (never worse than plain zstd):** The `HybridCoder` computes **three** candidate encodings and emits the smallest, recording the winner in `Flags`:
   $$\text{output} = \min\big(\; \text{zstd}(\text{residual}),\;\; \text{zstd}(\text{raw}),\;\; \text{raw}\;\big) + \text{Header}$$
   The `zstd(raw)` candidate is schema-independent, so even a fully mispredicting or drifted schema can never produce output larger than plain zstd of the original. Bound:
   $$\text{size}(\text{output}) \le \min(\text{size}(\text{zstd}(\text{raw})),\ \text{size}(\text{raw})) + 11 \text{ bytes (Header)}$$
   `Flags.RAW_PASSTHROUGH = 1` marks the uncompressed-raw winner; `Flags.NULL_SCHEMA = 1` marks the plain-`zstd(raw)` winner.
3. **Lossless Round-Trip:** $\text{decode}(\text{encode}(x, \mathcal{S}), \mathcal{S}) \equiv x$ for all $x$ and any valid schema $\mathcal{S}$.
4. **Causality Invariant (Streaming Non-Lookahead):** For streaming schemas, $\mathcal{S}.\text{predict}(\text{context}_i)$ MUST depend strictly on prior decoded symbols $x_{<i}$ or pre-shared state $\mathcal{S}_0$. Lookahead into future symbols $x_{\ge i}$ during encoding is strictly illegal to guarantee deterministic decoding.

---

## 2. System Architecture

The architecture is partitioned into four distinct, testable layers:

```
+-------------------------------------------------------------+
|              Caller (Fleet LAN Sync / Swap-Codec)           |
+-------------------------------------------------------------+
                              |
+-------------------------------------------------------------+
| Layer 1: Predictor Interface (Schema)                       |
|   - Predicts expectation given context                      |
|   - Declares PredictorKind (Bitwise | Sequence | Prob)     |
+-------------------------------------------------------------+
                              |
+-------------------------------------------------------------+
| Layer 2: Prior Header & Handshake                           |
|   - [Magic (2B) | Flags (1B) | SchemaID (4B) | SchemaHash (4B)]|
|   - Enforces schema parity; rejects mismatch to zstd        |
+-------------------------------------------------------------+
                              |
+-------------------------------------------------------------+
| Layer 3: Polymorphic Residual Engine                        |
|   - Bitwise (XOR mask)                                      |
|   - SequenceDelta (VCDIFF / Edit Script)                    |
|   - Probabilistic (ANS / Arithmetic Coder)                  |
+-------------------------------------------------------------+
                              |
+-------------------------------------------------------------+
| Layer 4: Hybrid Coder & Passthrough Floor                   |
|   - Runs residual through zstd entropy encoder              |
|   - Bounded by RAW_PASSTHROUGH floor guarantee              |
+-------------------------------------------------------------+
```

---

## 3. Detailed Component Specifications

### 3.1. Layer 1: Predictor Interface (`Schema`)
Callers implement a unified `Schema` interface (Python v1; a Rust `trait` in the v2 port):

```python
from enum import Enum
from typing import Protocol, Union

class PredictorKind(Enum):
    BITWISE = 1        # Expectation = bytes (per-position expected value)
    SEQUENCE_DELTA = 2 # Expectation = bytes (a reference buffer to diff against)
    PROBABILISTIC = 3  # Expectation = a CDF/PMF over the next symbol

# Expectation is polymorphic on PredictorKind:
#   BITWISE / SEQUENCE_DELTA -> bytes
#   PROBABILISTIC            -> Cdf  (cumulative distribution, e.g. list[int] cumfreqs + total)
Expectation = Union[bytes, "Cdf"]

class Schema(Protocol):
    def schema_id(self) -> int: ...          # u32
    def schema_hash(self) -> int: ...        # u32 — CRC32 over the canonical schema state (accidental-skew check ONLY, not crypto)
    def predictor_kind(self) -> PredictorKind: ...
    def predict(self, context: bytes) -> Expectation: ...  # context = already-decoded x_<i (see §1.4 causality invariant)
```

The `Expectation` type returned by `predict()` MUST match the declared `predictor_kind()`; the matching residual engine (§3.3) consumes it.

### 3.2. Layer 2: Prior Header & Handshake
Every frame begins with a tiny 11-byte header:

```
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|          Magic (0x5343)       |  Flags (1B)   |  Pad (1B)     |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                          Schema ID                            |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                         Schema Hash                           |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

* **Flags Bitmask:**
  * `0x01`: `RAW_PASSTHROUGH` — uncompressed-raw candidate won the floor (§1.2).
  * `0x02`: `NULL_SCHEMA` — plain-`zstd(raw)` candidate won the floor (schema gave no gain).
  * (Residual-engine mode is derived from the schema's `predictor_kind()`, not stored per-frame.)
* **Version Skew Protection:** If the decoder's local `SchemaHash` does not match the header's, decoding rejects the residual and falls back to a baseline sync / plain-`zstd` decode — it MUST NOT attempt to decode a residual against a mismatched schema.

### 3.3. Layer 3: Polymorphic Residual Engine
The residual calculation depends on `PredictorKind` to avoid entropy explosion caused by byte-alignment shifts:

1. **`BitwiseResidual` (XOR Mask):**
   * Target: Fixed-stride binary structures, fixed hardware telemetry.
   * Operation: $R_i = D_i \oplus E_i$. Zero CPU overhead, fast byte-wise alignment.
2. **`SequenceDeltaResidual` (Edit Script / VCDIFF):**
   * Target: Text, Markdown frontmatter, versioned memory nodes, source code.
   * Operation: Produces an edit script (copy/insert operations) relative to expectation $E$. Inserts byte-offset resilience.
3. **`ProbabilisticResidual` (ANS / Arithmetic Coder):**
   * Target: Statistical language models, n-gram tables, LLM probability logits.
   * Operation: Encodes symbols directly against predicted cumulative distribution functions (CDF).

### 3.4. Layer 4: Hybrid Coder & Passthrough Floor
The `HybridCoder` is the component that enforces the Strict Floor Guarantee (§1.2). For each frame it evaluates all candidate encodings and emits the smallest:

```
candidates = {
    (flags=0,               body = zstd(residual)),   # schema path
    (flags=NULL_SCHEMA,     body = zstd(raw)),         # schema-independent fallback
    (flags=RAW_PASSTHROUGH, body = raw),               # incompressible fallback
}
emit = header(flags of winner) + min(candidates by len(body))
```

Because `zstd(raw)` is always a candidate and is schema-independent, output can never exceed plain zstd of the original by more than the 11-byte header — regardless of how badly the schema mispredicts. Decoding branches on `Flags`: reverse the residual against the schema, plain-`zstd`-decode, or copy raw.

### 3.5. Loss Telemetry & Drift Detection
The codec outputs runtime metrics measuring schema quality:

$$\text{Compression Ratio} = \frac{\text{size}(\text{residual})}{\text{size}(\text{raw data})}$$
$$\text{Bits Per Symbol} = 8 \times \text{Compression Ratio}$$

* **Drift Alert:** If $\text{Compression Ratio} \ge 0.95$, the system flags **Schema Drift**, signaling that the schema model is out-of-domain and requires dictionary re-training or synchronization.

---

## 4. Security Considerations & Anti-Patterns

> [!CAUTION]
> **Compression Is Not Encryption**
> 
> Although residual payloads are opaque without the exact `Schema`, this is **obfuscation**, not confidentiality.
> 
> * **Do NOT** treat the schema as a cryptographic secret key.
> * Compression conditioned on secrets is vulnerable to side-channel leakage (e.g., CRIME / BREACH attacks).
> * **Requirement:** Confidentiality over untrusted networks must always be handled by standard cryptographic protocols (e.g., WireGuard, TLS 1.3, or `age` encryption) wrapped around the codec payload.

---

## 5. Future Extensions & Non-Goals (v1 Out of Scope)

The following design concepts are explicitly **deferred** to preserve v1 focus:

1. **`CompositeSchema` (Layered Priors):**
   * *Concept:* Stacking structural $\rightarrow$ corpus dictionary $\rightarrow$ temporal priors.
   * *Status:* Defer. The `Schema` interface remains composable by design, but v1 focuses strictly on proving single-schema performance over baseline `zstd`.
2. **Neural Predictors (LLM Coder):**
   * *Concept:* Plugging local Qwen/Ollama models into the `ProbabilisticResidual` engine.
   * *Status:* Defer to cold-storage archival benchmarking in v2.
3. **Kernel `zram` Driver / `prctl` ABI:**
   * *Status:* Deferred to v3. The `swap-codec` acts as a userspace benchmark and caller first.

---

## 6. Verification & Experiment Plan

### Success Metrics (The Benchmark Science)
The v1 thesis — *a strong shared prior beats blind zstd* — is validated where the prior is exact:
1. **Fleet Memory Files:** Prior = receiver's exact prior state. Expectation: crushes baseline `zstd`. **(primary target)**
2. **Mishmaath Corpus Sample:** Prior = domain grammar/dictionary. Expectation: crushes baseline `zstd`.
3. **Random Control Bytes:** Expectation: ties baseline `zstd` within the 11-byte header margin (proves the floor, §1.2).

### Closed: Swap / Process-Memory Benchmark (measured, thin)
Run on **live** memory (`scripts/swap_bench.py`, `scripts/swap_bench_verify.py`) with a **disjoint train/test split**. Verdict: the prior is too weak for a big win.
* Generic per-process **dictionary** gain collapses under an honest holdout: **+1.5% to −0.3%** (Greg's original +3.3% was train-on-test leakage).
* **Dedup** is the only consistent winner and is modest — **+0.4% to +3.7%**, scaling with real dup rate (duplicates are mostly zero/near-zero pages zstd already crushes). The "+22%" was synthetic dup-heavy data.
* Blind **transposition**: **−33%**, dead. Reproduced twice.
* **Total realistic ceiling over current zram ≈ 2–4%, dedup-dominated.** Swap-codec deferred to v3 (§5); not a v1 target.

### Test Harness Strategy
* **Property-Based Testing:** Round-trip validation ($\text{decode}(\text{encode}(X)) == X$) over fuzzed inputs across all 3 residual engines, **including a null/identity schema** (must equal plain `zstd(raw)`).
* **Floor Test:** For adversarial/mispredicting schemas on compressible data, output MUST be ≤ `zstd(raw) + 11B` (validates §1.2 three-candidate min).
* **Deterministic Fault Injection:** Mismatched `SchemaHash` headers MUST trigger immediate clean rejection (fallback to baseline/plain-`zstd`) without panic or corruption.
