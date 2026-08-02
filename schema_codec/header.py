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
