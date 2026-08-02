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
