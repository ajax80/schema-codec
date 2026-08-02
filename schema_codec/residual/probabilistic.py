from schema_codec.schema import Cdf

_MASK = 0xFFFFFFFF
_TOP = 1 << 24
_BOT = 1 << 16


class _Enc:
    def __init__(self):
        self.low = 0
        self.rng = _MASK
        self.out = bytearray()

    def _renorm(self):
        while True:
            if ((self.low ^ (self.low + self.rng)) & _MASK) < _TOP:
                pass
            elif self.rng < _BOT:
                self.rng = (-self.low) & (_BOT - 1)
            else:
                break
            self.out.append((self.low >> 24) & 0xFF)
            self.low = (self.low << 8) & _MASK
            self.rng = (self.rng << 8) & _MASK

    def encode(self, cum, freq, tot):
        self.rng //= tot
        self.low = (self.low + cum * self.rng) & _MASK
        self.rng = (self.rng * freq) & _MASK
        self._renorm()

    def finish(self):
        for _ in range(4):
            self.out.append((self.low >> 24) & 0xFF)
            self.low = (self.low << 8) & _MASK
        return bytes(self.out)


class _Dec:
    def __init__(self, data):
        self.data = data
        self.pos = 0
        self.low = 0
        self.rng = _MASK
        self.code = 0
        for _ in range(4):
            self.code = ((self.code << 8) | self._byte()) & _MASK

    def _byte(self):
        b = self.data[self.pos] if self.pos < len(self.data) else 0
        self.pos += 1
        return b

    def get_freq(self, tot):
        self.rng //= tot
        return ((self.code - self.low) & _MASK) // self.rng

    def decode(self, cum, freq, tot):
        self.low = (self.low + cum * self.rng) & _MASK
        self.rng = (self.rng * freq) & _MASK
        while True:
            if ((self.low ^ (self.low + self.rng)) & _MASK) < _TOP:
                pass
            elif self.rng < _BOT:
                self.rng = (-self.low) & (_BOT - 1)
            else:
                break
            self.code = ((self.code << 8) | self._byte()) & _MASK
            self.low = (self.low << 8) & _MASK
            self.rng = (self.rng << 8) & _MASK


def _find(cum: list[int], val: int) -> int:
    lo, hi = 0, len(cum) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cum[mid] <= val:
            lo = mid
        else:
            hi = mid
    return lo


class ProbabilisticResidual:
    @staticmethod
    def encode(data: bytes, cdf: Cdf) -> bytes:
        enc = _Enc()
        cum = cdf.cum_freqs
        tot = cdf.total
        for sym in data:
            enc.encode(cum[sym], cum[sym + 1] - cum[sym], tot)
        return enc.finish()

    @staticmethod
    def decode(residual: bytes, cdf: Cdf, out_len: int) -> bytes:
        dec = _Dec(residual)
        cum = cdf.cum_freqs
        tot = cdf.total
        out = bytearray()
        for _ in range(out_len):
            val = dec.get_freq(tot)
            sym = _find(cum, val)
            dec.decode(cum[sym], cum[sym + 1] - cum[sym], tot)
            out.append(sym)
        return bytes(out)
