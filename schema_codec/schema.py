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
