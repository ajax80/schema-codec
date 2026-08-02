import zlib
import pytest
from schema_codec.coder import HybridCoder
from schema_codec.schema import PredictorKind, SchemaMismatch
from schema_codec.header import unpack_header, FLAG_RAW_PASSTHROUGH, FLAG_NULL_SCHEMA


class PriorSeq:
    def __init__(self, prior: bytes, sid: int = 1):
        self._p = prior
        self._sid = sid

    def schema_id(self):
        return self._sid

    def schema_hash(self):
        return zlib.crc32(self._p)

    def predictor_kind(self):
        return PredictorKind.SEQUENCE_DELTA

    def predict(self, context):
        return self._p


class Null:
    def schema_id(self):
        return 0

    def schema_hash(self):
        return 0

    def predictor_kind(self):
        return PredictorKind.SEQUENCE_DELTA

    def predict(self, context):
        return b""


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
    assert len(frame) < plain


def test_floor_never_worse_than_zstd_on_bad_schema():
    import os
    import zstandard as zstd
    c = HybridCoder()
    data = (b"compressible " * 200)
    bad_prior = os.urandom(4096)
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
