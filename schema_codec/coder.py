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
