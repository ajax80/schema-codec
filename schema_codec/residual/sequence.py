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
