#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Dict, List, Tuple, Optional

GBA_BASE = 0x08000000
ROM_MAX = 0x02000000  # 32MB visible in 08/09 ROM area

RAW_TABLE_START = 0x06BCE8
RAW_TABLE_END = 0x06D4E0

ORIG_COMP_TABLE_START = 0x7B5B64
COMP_BANK_COUNT = 7
COMP_TABLE_LITERAL_OFF = 0x0123CC  # contains 0x087B5B64 in clean ROM

# -----------------------------
# JCALG1 Buu-style decompressor
# -----------------------------
BLOCK_SIZE = 256
ONEBYTE_PHRASE_BITS = 4
SHORT_BITS = 7
LITERAL_BITSIZE = 1
INITIAL_BASE = 8
SHORT_RANGE = 0b1111111
DecrementIndex1 = 0x27F
DecrementIndex2 = 0x37FF
DecrementIndex3 = 0x10000

class DecodeError(Exception):
    pass

class BitReader:
    def __init__(self, data: bytes, pos: int):
        self.data = data
        self.pos = pos
        self.edx = 0x80000000

    def getbit(self) -> int:
        old = self.edx
        carry = (old >> 31) & 1
        self.edx = (old << 1) & 0xFFFFFFFF
        if self.edx:
            return carry
        if self.pos + 4 > len(self.data):
            raise DecodeError(f"Unexpected EOF at ROM offset 0x{self.pos:X}")
        word = struct.unpack_from('<I', self.data, self.pos)[0]
        self.pos += 4
        carry = (word >> 31) & 1
        self.edx = ((word << 1) & 0xFFFFFFFF) | 1
        return carry

    def getbits(self, n: int) -> int:
        v = 0
        for _ in range(n):
            v = (v << 1) | self.getbit()
        return v

    def getbyte(self) -> int:
        return self.getbits(8)

    def getgamma(self) -> int:
        v = 1
        while True:
            v = (v << 1) | self.getbit()
            if self.getbit() == 0:
                return v

def jcalg1_decompress_stream(data: bytes, stream_off: int, out_size: int, max_output: int = 1 << 24) -> bytes:
    br = BitReader(data, stream_off)
    out = bytearray()
    index_base = INITIAL_BASE
    literal_bits = 8
    min_literal = 0
    last_index = 1

    def copy_from_back(index: int, length: int):
        if index <= 0:
            raise DecodeError(f"Invalid back-reference index {index} at output 0x{len(out):X}")
        src = len(out) - index
        if src < 0:
            raise DecodeError(f"Back-reference before start: index={index}, length={length}, out=0x{len(out):X}")
        for _ in range(length):
            out.append(out[src])
            src += 1
            if len(out) > max_output:
                raise DecodeError("Output exceeds safety limit")

    while True:
        if len(out) > out_size:
            raise DecodeError(f"Decoded past expected size: got 0x{len(out):X}, expected 0x{out_size:X}")

        if br.getbit():
            out.append((br.getbits(literal_bits) + min_literal) & 0xFF)
            continue

        if br.getbit():
            g = br.getgamma()
            if g == 2:
                index = last_index
                length = br.getgamma()
            else:
                high = g - 3
                if high < 0:
                    raise DecodeError(f"Bad gamma code {g} at output 0x{len(out):X}")
                index = (high << index_base) | br.getbits(index_base)
                last_index = index
                length = br.getgamma()
                if index >= DecrementIndex3:
                    length += 3
                elif index >= DecrementIndex2:
                    length += 2
                elif index >= DecrementIndex1:
                    length += 1
                elif index <= SHORT_RANGE:
                    length += 4
            copy_from_back(index, length)
            continue

        if br.getbit() == 0:
            index = br.getbits(SHORT_BITS)
            length = br.getbits(2) + 2
            if index == 0:
                if length == 2:
                    break
                nbits = length + 1
                index_base = br.getbits(nbits)
                continue
            last_index = index
            copy_from_back(index, length)
            continue

        val = br.getbits(ONEBYTE_PHRASE_BITS) - 1
        if val == 0:
            out.append(0)
            continue
        if val > 0:
            copy_from_back(val, 1)
            continue

        if br.getbit():
            while True:
                for _ in range(BLOCK_SIZE):
                    out.append(br.getbyte())
                    if len(out) > max_output:
                        raise DecodeError("Output exceeds safety limit")
                if br.getbit() == 0:
                    break
        else:
            literal_bits = br.getbits(LITERAL_BITSIZE) + 7
            min_literal = 0
            if literal_bits != 8:
                min_literal = br.getbyte()

    if len(out) != out_size:
        raise DecodeError(f"Decoded size mismatch: got 0x{len(out):X}, expected 0x{out_size:X}")
    return bytes(out)

def decode_buus_jcalg1_block(rom: bytes, block_off: int) -> bytes:
    if block_off < 0 or block_off + 8 > len(rom):
        raise DecodeError(f"Block offset out of range: 0x{block_off:X}")
    if rom[block_off:block_off + 4] != b'\x01\x00\x00\x00':
        raise DecodeError(f"Missing Buu JCALG1 wrapper at 0x{block_off:X}")
    out_size = struct.unpack_from('<I', rom, block_off + 4)[0]
    return jcalg1_decompress_stream(rom, block_off + 8, out_size)

# -----------------------------
# JCALG1 compressor: raw 256-byte chunks + literals
# -----------------------------
class BitWriter:
    def __init__(self):
        self.words: List[int] = []
        self.word = 0
        self.count = 0

    def bit(self, b: int):
        if b:
            self.word |= 1 << (31 - self.count)
        self.count += 1
        if self.count == 32:
            self.words.append(self.word & 0xFFFFFFFF)
            self.word = 0
            self.count = 0

    def bits(self, value: int, n: int):
        for i in range(n - 1, -1, -1):
            self.bit((value >> i) & 1)

    def finish(self) -> bytes:
        if self.count:
            self.words.append(self.word & 0xFFFFFFFF)
            self.word = 0
            self.count = 0
        return b''.join(struct.pack('<I', w) for w in self.words)

def _write_end_code(bw: BitWriter):
    # End code in the short-phrase branch:
    # 0,0,0 then index=0 and length_bits=0 -> length == 2 -> break
    bw.bit(0); bw.bit(0); bw.bit(0)
    bw.bits(0, 7)
    bw.bits(0, 2)

def encode_buus_jcalg1_raw(data: bytes) -> bytes:
    """Encode a valid Buu-style JCALG1 block.

    This deliberately avoids clever backrefs. It uses the JCALG1 raw-copy
    command for each full 256-byte page, then literal bytes for the tail.
    It is larger than the original blocks, but much safer than the previous
    all-literal stream for this ROM.
    """
    bw = BitWriter()
    full = len(data) // BLOCK_SIZE
    rem_start = full * BLOCK_SIZE

    if full:
        # Special command path: 0,0,1, val=-1 encoded as 0000, then raw-block flag 1.
        bw.bit(0); bw.bit(0); bw.bit(1)
        bw.bits(0, ONEBYTE_PHRASE_BITS)
        bw.bit(1)
        for chunk_index in range(full):
            chunk = data[chunk_index * BLOCK_SIZE:(chunk_index + 1) * BLOCK_SIZE]
            for b in chunk:
                bw.bits(b, 8)
            # 1 = more raw 256-byte pages, 0 = stop raw mode.
            bw.bit(1 if chunk_index + 1 < full else 0)

    for b in data[rem_start:]:
        bw.bit(1)
        bw.bits(b, 8)

    _write_end_code(bw)
    stream = bw.finish()
    return b'\x01\x00\x00\x00' + struct.pack('<I', len(data)) + stream

# compatibility name used by older functions
def encode_buus_jcalg1_literal(data: bytes) -> bytes:
    return encode_buus_jcalg1_raw(data)

# -----------------------------
# Text helpers
# -----------------------------
_HEX2 = re.compile(r'^[0-9A-Fa-f]{2}$')
_HEX4 = re.compile(r'^[0-9A-Fa-f]{4}$')
_UHEX = re.compile(r'^[Uu]\+([0-9A-Fa-f]{1,6})$')

def render_units(units: List[int]) -> str:
    out: List[str] = []
    for u in units:
        if u == 0x09:
            out.append(r'\t')
        elif u == 0x0A:
            out.append(r'\n')
        elif u == 0x0D:
            out.append(r'\r')
        elif u == 0x5C:
            out.append(r'\\')
        elif 0x20 <= u <= 0x7E:
            out.append(chr(u))
        elif 0 <= u <= 0xFF:
            out.append(f'<{u:02X}>')
        else:
            out.append(f'<U+{u:04X}>')
    return ''.join(out)

def parse_rendered_text(s: str) -> List[int]:
    units: List[int] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == '\\':
            if i + 1 >= len(s):
                units.append(ord('\\')); i += 1; continue
            nxt = s[i + 1]
            if nxt == 'n': units.append(0x0A)
            elif nxt == 'r': units.append(0x0D)
            elif nxt == 't': units.append(0x09)
            elif nxt == '\\': units.append(0x5C)
            else: units.append(ord(nxt))
            i += 2
            continue
        if ch == '<':
            j = s.find('>', i + 1)
            if j != -1:
                token = s[i + 1:j]
                m = _UHEX.match(token)
                if _HEX2.match(token) or _HEX4.match(token):
                    units.append(int(token, 16)); i = j + 1; continue
                if m:
                    v = int(m.group(1), 16)
                    if not (0 <= v <= 0xFFFF):
                        raise ValueError(f"Code unit out of UTF-16 range: <{token}>")
                    units.append(v); i = j + 1; continue
            units.append(ord('<')); i += 1; continue
        u = ord(ch)
        if u > 0xFFFF:
            raise ValueError(f"Unsupported character outside BMP: {ch!r}")
        units.append(u)
        i += 1
    return units

def units_to_utf16le(units: List[int], add_terminator: bool = False) -> bytes:
    b = bytearray()
    for u in units:
        if not (0 <= u <= 0xFFFF):
            raise ValueError(f"Invalid UTF-16 code unit: {u}")
        b += struct.pack('<H', u)
    if add_terminator:
        b += b'\x00\x00'
    return bytes(b)

def utf16le_bytes_to_units(data: bytes) -> List[int]:
    if len(data) % 2:
        data = data[:-1]
    return [struct.unpack_from('<H', data, i)[0] for i in range(0, len(data), 2)]

def read_zero_terminated_units(data: bytes, off: int) -> Tuple[List[int], int]:
    units: List[int] = []
    i = off
    n = len(data)
    while i + 1 < n:
        u = struct.unpack_from('<H', data, i)[0]
        i += 2
        if u == 0:
            return units, i
        units.append(u)
    return units, i

def split_bank_units(units: List[int]) -> List[Dict]:
    rows: List[Dict] = []
    start = 0
    entry = 0
    for i, u in enumerate(units):
        if u == 0x21:  # '!'
            rows.append({'entry': entry, 'start_unit': start, 'text_units': units[start:i], 'sep': 0x21})
            entry += 1
            start = i + 1
    rows.append({'entry': entry, 'start_unit': start, 'text_units': units[start:], 'sep': None})
    return rows

# -----------------------------
# ROM helpers
# -----------------------------
def align4(n: int) -> int:
    return (n + 3) & ~3

def append_aligned(rom: bytearray, blob: bytes, fill: int = 0xFF) -> int:
    off = align4(len(rom))
    if off > len(rom):
        rom.extend(bytes([fill]) * (off - len(rom)))
    rom.extend(blob)
    return off

def gba_to_off(ptr: int) -> int:
    return ptr - GBA_BASE

def looks_like_comp_table(rom: bytes, table_off: int) -> bool:
    if table_off < 0 or table_off + COMP_BANK_COUNT * 4 > len(rom):
        return False
    prev = -1
    for i in range(COMP_BANK_COUNT):
        ptr = struct.unpack_from('<I', rom, table_off + i * 4)[0]
        off = gba_to_off(ptr)
        if not (0 <= off + 8 <= len(rom)):
            return False
        if rom[off:off+4] != b'\x01\x00\x00\x00':
            return False
        if off <= prev:
            return False
        prev = off
    return True

def get_active_comp_table_off(rom: bytes) -> int:
    if COMP_TABLE_LITERAL_OFF + 4 <= len(rom):
        ptr = struct.unpack_from('<I', rom, COMP_TABLE_LITERAL_OFF)[0]
        off = gba_to_off(ptr)
        if looks_like_comp_table(rom, off):
            return off
    return ORIG_COMP_TABLE_START

def get_comp_bank_info(rom: bytes) -> List[Dict]:
    table_off_base = get_active_comp_table_off(rom)
    banks = []
    for bank in range(COMP_BANK_COUNT):
        table_off = table_off_base + bank * 4
        ptr = struct.unpack_from('<I', rom, table_off)[0]
        comp_off = gba_to_off(ptr)
        if bank + 1 < COMP_BANK_COUNT:
            next_ptr = struct.unpack_from('<I', rom, table_off + 4)[0]
            next_off = gba_to_off(next_ptr)
        else:
            next_off = table_off_base
        span = next_off - comp_off if next_off > comp_off else 0
        dec = decode_buus_jcalg1_block(rom, comp_off)
        banks.append({
            'bank': bank,
            'table_off': table_off,
            'ptr': ptr,
            'comp_off': comp_off,
            'span': span,
            'dec': dec,
            'units': utf16le_bytes_to_units(dec),
        })
    return banks

# -----------------------------
# Export
# -----------------------------
def export_txt(gba_path: Path) -> Path:
    rom = gba_path.read_bytes()
    out_path = gba_path.with_suffix('.txt')
    comp_table = get_active_comp_table_off(rom)

    with out_path.open('w', encoding='utf-8', newline='\n') as f:
        f.write('# Dragon Ball Z - Buu\'s Fury (USA) TXT export/import\n')
        f.write('# Sửa nội dung sau TEXT=. Không sửa index/table/bank/entry/dec_off nếu không cần.\n')
        f.write('# Control code: <08>, <05>, <U+1234>. Backslash: \\, newline code: \\n.\n')
        f.write('# Text nén JCALG1 tách theo dấu !; dấu ! gốc được giữ bằng field sep=21.\n')
        f.write(f'# Active compressed bank table: 0x{comp_table:06X}\n\n')

        f.write('[RAW_TEXT]\n')
        count = 0
        for idx, table_off in enumerate(range(RAW_TABLE_START, RAW_TABLE_END, 4)):
            ptr = struct.unpack_from('<I', rom, table_off)[0]
            text_off = gba_to_off(ptr)
            if 0 <= text_off < len(rom):
                units, end = read_zero_terminated_units(rom, text_off)
            else:
                units, end = [], text_off
            old_len = max(0, end - text_off) if end >= text_off else 0
            f.write(
                f'RAW index={idx:04d} table=0x{table_off:06X} ptr=0x{ptr:08X} '
                f'off=0x{text_off:06X} old_len=0x{old_len:X} TEXT={render_units(units)}\n'
            )
            count += 1
        f.write('[/RAW_TEXT]\n\n')

        f.write('[JCALG1_TEXT_BANKS]\n')
        comp_count = 0
        for b in get_comp_bank_info(rom):
            bank = b['bank']
            f.write(
                f'BANK bank={bank} table=0x{b["table_off"]:06X} ptr=0x{b["ptr"]:08X} '
                f'comp_off=0x{b["comp_off"]:06X} span=0x{b["span"]:X} dec_size=0x{len(b["dec"]):X}\n'
            )
            for row in split_bank_units(b['units']):
                sep = '' if row['sep'] is None else f'{row["sep"]:02X}'
                f.write(
                    f'COMP bank={bank} entry={row["entry"]:04d} dec_off=0x{row["start_unit"] * 2:04X} '
                    f'old_units=0x{len(row["text_units"]):X} sep={sep} TEXT={render_units(row["text_units"])}\n'
                )
                comp_count += 1
            f.write(f'END_BANK bank={bank}\n')
        f.write('[/JCALG1_TEXT_BANKS]\n')

    print(f'Đã xuất TXT: {out_path}')
    print(f'RAW entries: {count}')
    print(f'Compressed entries: {comp_count}')
    return out_path

# -----------------------------
# Import
# -----------------------------
_RAW_RE = re.compile(r'^RAW\s+.*?index=(\d+)\s+.*?table=(0x[0-9A-Fa-f]+)\s+.*?old_len=(0x[0-9A-Fa-f]+|\d+)\s+TEXT=(.*)$')
_COMP_RE = re.compile(r'^COMP\s+.*?bank=(\d+)\s+.*?entry=(\d+)\s+.*?dec_off=(0x[0-9A-Fa-f]+|\d+)\s+.*?sep=([^\s]*)\s+TEXT=(.*)$')

def parse_txt_edits(txt_path: Path) -> Tuple[Dict[int, Tuple[int, int, List[int]]], Dict[Tuple[int, int], Tuple[int, List[int], str]]]:
    raw_edits: Dict[int, Tuple[int, int, List[int]]] = {}
    comp_edits: Dict[Tuple[int, int], Tuple[int, List[int], str]] = {}
    with txt_path.open('r', encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip('\n').rstrip('\r')
            if not line or line.startswith('#'):
                continue
            m = _RAW_RE.match(line)
            if m:
                idx = int(m.group(1))
                table_off = int(m.group(2), 0)
                old_len = int(m.group(3), 0)
                try:
                    units = parse_rendered_text(m.group(4))
                except Exception as e:
                    raise ValueError(f'Lỗi parse RAW ở dòng {line_no}: {e}')
                raw_edits[idx] = (table_off, old_len, units)
                continue
            m = _COMP_RE.match(line)
            if m:
                bank = int(m.group(1))
                entry = int(m.group(2))
                dec_off = int(m.group(3), 0)
                sep_text = m.group(4)
                try:
                    units = parse_rendered_text(m.group(5))
                except Exception as e:
                    raise ValueError(f'Lỗi parse COMP ở dòng {line_no}: {e}')
                comp_edits[(bank, entry)] = (dec_off, units, sep_text)
                continue
    return raw_edits, comp_edits

def make_segment_blob(units: List[int], sep_text: str, default_sep: Optional[int]) -> bytes:
    final_units = list(units)
    if sep_text == '':
        sep = default_sep
    else:
        try:
            sep = int(sep_text, 16)
        except ValueError:
            sep = default_sep
    if sep is not None:
        final_units.append(sep)
    return units_to_utf16le(final_units, add_terminator=False)

def text_ref_value(bank: int, dec_off: int) -> int:
    """Compressed-text reference format used by the script data found so far."""
    if dec_off % 2:
        raise ValueError('dec_off must be even')
    return ((dec_off // 2) << 6) | (bank & 0x3F)

def collect_jcalg1_pointer_targets(rom: bytes, max_out_size: int = 0x20000) -> Dict[int, List[int]]:
    """Return {compressed_block_offset: [rom offsets of pointers to it]}.

    v2 scanned the whole ROM for bit-pattern matches and corrupted random
    compressed data. v3 only edits exact refs inside decompressed JCALG1 blocks
    that are actually referenced by a GBA pointer.
    """
    targets: Dict[int, List[int]] = {}
    n = len(rom)
    for ptr_off in range(0, n - 3, 4):
        ptr = struct.unpack_from('<I', rom, ptr_off)[0]
        if ptr < GBA_BASE:
            continue
        off = ptr - GBA_BASE
        if off < 0 or off + 8 > n:
            continue
        if rom[off:off + 4] != b'\x01\x00\x00\x00':
            continue
        out_size = struct.unpack_from('<I', rom, off + 4)[0]
        if not (0 < out_size <= max_out_size):
            continue
        # Do not decode here; many pointers can target the same block.
        # Decode each unique block later only when searching for an exact ref.
        targets.setdefault(off, []).append(ptr_off)
    return targets

def patch_text_refs_in_jcalg1_blocks(
    rom: bytearray,
    bank: int,
    old_dec_off: int,
    new_dec_off: int,
    exclude_block_offsets: Optional[set] = None,
) -> int:
    """Patch exact 32-bit text refs found inside decompressed, pointer-referenced JCALG1 blocks.

    This avoids corrupting random byte patterns in the ROM. If the changed
    block grows, it is appended to the ROM and every pointer to the old block
    is repointed.
    """
    if new_dec_off % 2:
        raise ValueError('new_dec_off must be even')
    if new_dec_off > 0xFFFE:
        raise ValueError(f'Compressed text dec_off 0x{new_dec_off:X} vượt giới hạn encode 0xFFFE')
    exclude_block_offsets = exclude_block_offsets or set()
    old_ref = text_ref_value(bank, old_dec_off)
    new_ref = text_ref_value(bank, new_dec_off)
    old_pat = struct.pack('<I', old_ref)
    new_pat = struct.pack('<I', new_ref)

    patched_refs = 0
    # Re-scan because earlier patched blocks may have been appended/repointed.
    targets = collect_jcalg1_pointer_targets(bytes(rom))
    for block_off, ptr_offsets in sorted(targets.items()):
        if block_off in exclude_block_offsets:
            continue
        try:
            dec = bytearray(decode_buus_jcalg1_block(bytes(rom), block_off))
        except Exception:
            continue
        positions: List[int] = []
        pos = dec.find(old_pat)
        while pos != -1:
            positions.append(pos)
            pos = dec.find(old_pat, pos + 4)
        if not positions:
            continue
        for pos in positions:
            dec[pos:pos + 4] = new_pat
        patched_refs += len(positions)
        new_comp = encode_buus_jcalg1_literal(bytes(dec))
        new_block_off = append_aligned(rom, new_comp)
        for ptr_off in ptr_offsets:
            if ptr_off + 4 <= len(rom):
                struct.pack_into('<I', rom, ptr_off, GBA_BASE + new_block_off)
    return patched_refs

def repack_changed_comp_banks_in_original_table(
    rom: bytearray,
    changed_bank_decs: Dict[int, bytes],
) -> Dict[int, int]:
    """Append only changed compressed text banks and patch the original bank table.

    v2/v3 relocated the whole bank table, which made debugging harder.
    v4 keeps the original table at 0x7B5B64 and only changes the pointer(s)
    for banks whose decompressed content changed.
    """
    new_offsets: Dict[int, int] = {}
    for bank in sorted(changed_bank_decs):
        comp = encode_buus_jcalg1_raw(changed_bank_decs[bank])
        off = append_aligned(rom, comp)
        new_offsets[bank] = off
        struct.pack_into('<I', rom, ORIG_COMP_TABLE_START + bank * 4, GBA_BASE + off)
    return new_offsets

def find_consumed_end(data: bytes, block_off: int) -> int:
    """Return end offset of a valid Buu-style JCALG1 block.

    Same decoder as decode_buus_jcalg1_block, but exposes the bit reader
    position after the end code. Used only for diagnostics/filtering.
    """
    if data[block_off:block_off + 4] != b'\x01\x00\x00\x00':
        raise DecodeError('missing wrapper')
    out_size = struct.unpack_from('<I', data, block_off + 4)[0]
    br = BitReader(data, block_off + 8)
    out = bytearray()
    index_base = INITIAL_BASE
    literal_bits = 8
    min_literal = 0
    last_index = 1

    def copy_from_back(index: int, length: int):
        src = len(out) - index
        if index <= 0 or src < 0:
            raise DecodeError('bad backref')
        for _ in range(length):
            out.append(out[src]); src += 1

    while True:
        if len(out) > out_size:
            raise DecodeError('decoded past expected size')
        if br.getbit():
            out.append((br.getbits(literal_bits) + min_literal) & 0xFF); continue
        if br.getbit():
            g = br.getgamma()
            if g == 2:
                index = last_index; length = br.getgamma()
            else:
                high = g - 3
                if high < 0: raise DecodeError('bad gamma')
                index = (high << index_base) | br.getbits(index_base)
                last_index = index
                length = br.getgamma()
                if index >= DecrementIndex3: length += 3
                elif index >= DecrementIndex2: length += 2
                elif index >= DecrementIndex1: length += 1
                elif index <= SHORT_RANGE: length += 4
            copy_from_back(index, length); continue
        if br.getbit() == 0:
            index = br.getbits(SHORT_BITS); length = br.getbits(2) + 2
            if index == 0:
                if length == 2: break
                index_base = br.getbits(length + 1); continue
            last_index = index
            copy_from_back(index, length); continue
        val = br.getbits(ONEBYTE_PHRASE_BITS) - 1
        if val == 0:
            out.append(0); continue
        if val > 0:
            copy_from_back(val, 1); continue
        if br.getbit():
            while True:
                for _ in range(BLOCK_SIZE): out.append(br.getbyte())
                if br.getbit() == 0: break
        else:
            literal_bits = br.getbits(LITERAL_BITSIZE) + 7
            min_literal = 0
            if literal_bits != 8: min_literal = br.getbyte()
    if len(out) != out_size:
        raise DecodeError('size mismatch')
    return br.pos

def find_clear_pointer_offsets_to_block(rom: bytes, block_off: int) -> List[int]:
    """Find clear ROM pointer-table entries pointing to a compressed block.

    This scans for the exact GBA pointer and filters out occurrences that are
    inside the compressed block itself. It intentionally does not try to patch
    arbitrary bit patterns.
    """
    pat = struct.pack('<I', GBA_BASE + block_off)
    offsets: List[int] = []
    p = rom.find(pat)
    while p != -1:
        # For this ROM, real block pointers are 4-byte aligned.
        if p % 4 == 0:
            offsets.append(p)
        p = rom.find(pat, p + 1)
    return offsets

def patch_text_refs_in_jcalg1_blocks_minimal(
    rom: bytearray,
    original_rom: bytes,
    bank: int,
    old_dec_off: int,
    new_dec_off: int,
    exclude_block_offsets: Optional[set] = None,
) -> int:
    """Patch text refs by repacking only script blocks that actually contain the ref.

    The changed script block is appended and clear pointer-table entries to
    that block are repointed. No raw byte patching is done inside compressed
    data.
    """
    exclude_block_offsets = exclude_block_offsets or set()
    old_ref = text_ref_value(bank, old_dec_off)
    new_ref = text_ref_value(bank, new_dec_off)
    old_pat = struct.pack('<I', old_ref)
    new_pat = struct.pack('<I', new_ref)

    patched_refs = 0
    # Search real-looking JCALG1 wrappers in original ROM. A candidate must decode
    # correctly and contain the exact old text ref in its decompressed payload.
    pos = original_rom.find(b'\x01\x00\x00\x00')
    visited = set()
    while pos != -1:
        if pos not in visited and pos not in exclude_block_offsets and pos + 8 <= len(original_rom):
            visited.add(pos)
            out_size = struct.unpack_from('<I', original_rom, pos + 4)[0]
            if 0 < out_size <= 0x20000:
                try:
                    dec = bytearray(decode_buus_jcalg1_block(original_rom, pos))
                except Exception:
                    dec = None
                if dec is not None and old_pat in dec:
                    ptr_offsets = find_clear_pointer_offsets_to_block(original_rom, pos)
                    # If no clear pointer exists, skip; this avoids orphan/false blocks.
                    if ptr_offsets:
                        start = 0
                        while True:
                            at = dec.find(old_pat, start)
                            if at == -1:
                                break
                            dec[at:at + 4] = new_pat
                            patched_refs += 1
                            start = at + 4
                        comp = encode_buus_jcalg1_raw(bytes(dec))
                        new_block_off = append_aligned(rom, comp)
                        for ptr_off in ptr_offsets:
                            struct.pack_into('<I', rom, ptr_off, GBA_BASE + new_block_off)
        pos = original_rom.find(b'\x01\x00\x00\x00', pos + 1)
    return patched_refs

def import_txt(gba_path: Path, txt_path: Path) -> Path:
    original = gba_path.read_bytes()
    rom = bytearray(original)
    raw_edits, comp_edits = parse_txt_edits(txt_path)

    raw_changed = raw_inplace = raw_repointed = 0

    for idx, (table_off, old_len, units) in sorted(raw_edits.items()):
        if not (RAW_TABLE_START <= table_off < RAW_TABLE_END) or (table_off - RAW_TABLE_START) % 4 != 0:
            continue
        old_ptr = struct.unpack_from('<I', rom, table_off)[0]
        old_off = gba_to_off(old_ptr)
        if not (0 <= old_off < len(original)):
            continue
        old_units, old_end = read_zero_terminated_units(original, old_off)
        if units == old_units:
            continue
        new_blob = units_to_utf16le(units, add_terminator=True)
        cap = max(old_len, old_end - old_off)
        if len(new_blob) <= cap:
            rom[old_off:old_off + len(new_blob)] = new_blob
            if len(new_blob) < cap:
                rom[old_off + len(new_blob):old_off + cap] = b'\x00' * (cap - len(new_blob))
            raw_inplace += 1
        else:
            new_off = append_aligned(rom, new_blob)
            struct.pack_into('<I', rom, table_off, GBA_BASE + new_off)
            raw_repointed += 1
        raw_changed += 1

    banks = get_comp_bank_info(original)
    bank_by_id = {b['bank']: b for b in banks}
    new_bank_decs: Dict[int, bytes] = {b['bank']: bytearray(b['dec']) for b in banks}  # type: ignore

    comp_entries_changed = 0
    comp_inplace = 0
    comp_entry_repointed = 0
    comp_ref_patched = 0
    comp_ref_missing: List[str] = []

    for b in banks:
        bank = b['bank']
        dec_arr = new_bank_decs[bank]
        segments = split_bank_units(b['units'])
        seg_by_entry = {seg['entry']: seg for seg in segments}
        for (edit_bank, entry), (dec_off_from_txt, edited_units, sep_text) in sorted(comp_edits.items()):
            if edit_bank != bank or entry not in seg_by_entry:
                continue
            seg = seg_by_entry[entry]
            old_units = seg['text_units']
            old_dec_off = seg['start_unit'] * 2
            if dec_off_from_txt != old_dec_off:
                # Trust actual bank split, not edited metadata.
                old_dec_off = seg['start_unit'] * 2
            default_sep = seg['sep']
            old_segment_len = (len(old_units) + (1 if default_sep is not None else 0)) * 2
            old_blob = make_segment_blob(old_units, '' if default_sep is None else f'{default_sep:02X}', default_sep)
            new_blob = make_segment_blob(edited_units, sep_text, default_sep)
            if new_blob == old_blob:
                continue
            comp_entries_changed += 1
            if len(new_blob) <= old_segment_len:
                dec_arr[old_dec_off:old_dec_off + len(new_blob)] = new_blob
                if len(new_blob) < old_segment_len:
                    dec_arr[old_dec_off + len(new_blob):old_dec_off + old_segment_len] = b'\x00' * (old_segment_len - len(new_blob))
                comp_inplace += 1
            else:
                new_dec_off = align4(len(dec_arr))
                if new_dec_off > len(dec_arr):
                    dec_arr.extend(b'\x00' * (new_dec_off - len(dec_arr)))
                if new_dec_off + len(new_blob) > 0x10000:
                    raise ValueError(
                        f'Bank {bank} entry {entry} dài quá: append tới 0x{new_dec_off + len(new_blob):X}, '
                        f'vượt giới hạn dec_off 0x10000. Hãy rút ngắn text hoặc chia câu.'
                    )
                dec_arr.extend(new_blob)
                refs = patch_text_refs_in_jcalg1_blocks_minimal(rom, original, bank, old_dec_off, new_dec_off, exclude_block_offsets={bi['comp_off'] for bi in banks})
                if refs == 0:
                    comp_ref_missing.append(f'bank={bank} entry={entry} old_dec_off=0x{old_dec_off:04X}')
                comp_ref_patched += refs
                comp_entry_repointed += 1

    # Repack only compressed text banks whose decompressed content changed.
    changed_bank_decs: Dict[int, bytes] = {}
    if comp_entries_changed:
        for b in banks:
            bank_id = b['bank']
            new_dec = bytes(new_bank_decs[bank_id])
            if new_dec != b['dec']:
                changed_bank_decs[bank_id] = new_dec
        changed_bank_offsets = repack_changed_comp_banks_in_original_table(rom, changed_bank_decs)
    else:
        changed_bank_offsets = {}

    if len(rom) > ROM_MAX:
        raise ValueError(f'ROM vượt 32MB: 0x{len(rom):X}')

    out_path = gba_path.with_name(gba_path.stem + '_new' + gba_path.suffix)
    out_path.write_bytes(bytes(rom))

    print(f'Đã nhập TXT và xuất ROM mới: {out_path}')
    print(f'RAW changed: {raw_changed} | in-place: {raw_inplace} | repointed: {raw_repointed}')
    print(f'JCALG1 entries changed: {comp_entries_changed} | in-place: {comp_inplace} | entry repointed: {comp_entry_repointed}')
    print(f'JCALG1 refs patched inside compressed script blocks: {comp_ref_patched}')
    if changed_bank_offsets:
        for bank_id, off in sorted(changed_bank_offsets.items()):
            print(f'Đã append/repoint JCALG1 text bank {bank_id}: 0x{off:06X}')
    if comp_ref_missing:
        print('Cảnh báo: không tìm thấy script reference cho các entry sau:')
        for x in comp_ref_missing[:20]:
            print('  - ' + x)
        if len(comp_ref_missing) > 20:
            print(f'  ... và {len(comp_ref_missing) - 20} entry khác')
    return out_path

# -----------------------------
# Interactive UI
# -----------------------------
def ask_path(prompt: str) -> Path:
    while True:
        s = input(prompt).strip().strip('"')
        if not s:
            print('Đường dẫn rỗng.')
            continue
        p = Path(s)
        if not p.exists():
            print(f'Không tìm thấy: {p}')
            continue
        return p

def main():
    print("Buu's Fury TXT Tool")
    print('1. Xuất text ra TXT cùng tên ROM')
    print('2. Nhập TXT vào ROM, xuất *_new.gba')
    choice = input('Chọn 1 hoặc 2: ').strip()

    if choice == '1':
        gba = ask_path('Nhập đường dẫn file .gba: ')
        export_txt(gba)
    elif choice == '2':
        gba = ask_path('Nhập đường dẫn file .gba gốc: ')
        txt = ask_path('Nhập đường dẫn file .txt đã sửa: ')
        import_txt(gba, txt)
    else:
        print('Lựa chọn không hợp lệ.')

if __name__ == '__main__':
    main()
