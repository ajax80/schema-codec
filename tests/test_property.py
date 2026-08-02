from schema_codec.schema import PredictorKind, Cdf, SchemaMismatch


def test_predictor_kinds():
    assert {k.name for k in PredictorKind} == {"BITWISE", "SEQUENCE_DELTA", "PROBABILISTIC"}


def test_cdf_shape():
    c = Cdf(cum_freqs=[0, 3, 5], total=5)
    assert c.total == 5 and c.cum_freqs[-1] == 5


def test_mismatch_is_exception():
    assert issubclass(SchemaMismatch, Exception)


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
