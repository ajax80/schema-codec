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
