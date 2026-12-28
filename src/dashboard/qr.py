"""A small QR code maker (byte mode, error correction L, versions 1 to 5: up to 106 characters), so that
the phone link can be scanned without the internet or another package."""

from __future__ import annotations

from typing import List

Grid = List[List[int]]
_SIZES = {1: (19, 7), 2: (34, 10), 3: (55, 15), 4: (80, 20), 5: (108, 26)}  # version: (data, check) bytes
_MASKS = [lambda r, c: (r + c) % 2, lambda r, c: r % 2, lambda r, c: c % 3, lambda r, c: (r + c) % 3,
          lambda r, c: (r // 2 + c // 3) % 2, lambda r, c: r * c % 2 + r * c % 3,
          lambda r, c: (r * c % 2 + r * c % 3) % 2, lambda r, c: ((r + c) % 2 + r * c % 3) % 2]  # 0 = flip


def _times(a: int, b: int) -> int:
    """Multiplication in GF(256), the arithmetic of the check bytes."""
    out = 0
    while b:
        if b & 1:
            out ^= a
        a = (a << 1) ^ (0x11D if a & 0x80 else 0)
        b >>= 1
    return out


def _check_bytes(data: List[int], count: int) -> List[int]:
    """Reed-Solomon: the remainder of ``data`` divided by the generator polynomial."""
    generator, root = [1], 1
    for _ in range(count):
        generator = [a ^ _times(b, root) for a, b in zip(generator + [0], [0] + generator)]
        root = _times(root, 2)
    rest = data + [0] * count
    for i in range(len(data)):
        for j, g in enumerate(generator[1:], i + 1):
            rest[j] ^= _times(g, rest[i])
    return rest[len(data):]


def _codewords(text: bytes, version: int) -> List[int]:
    size, check = _SIZES[version]
    bits = "0100" + f"{len(text):08b}" + "".join(f"{b:08b}" for b in text)
    bits += "0" * min(4, size * 8 - len(bits))
    bits += "0" * (-len(bits) % 8)
    data = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    data += [(0xEC, 0x11)[i % 2] for i in range(size - len(data))]
    return data + _check_bytes(data, check)


def _frame(version: int) -> Grid:
    """The fixed patterns; -1 where data goes."""
    n = 17 + 4 * version
    grid = [[-1] * n for _ in range(n)]
    for top, left in ((0, 0), (0, n - 7), (n - 7, 0)):  # the three corner squares with their white rim
        for r in range(max(0, top - 1), min(n, top + 8)):
            for c in range(max(0, left - 1), min(n, left + 8)):
                ring = max(abs(r - top - 3), abs(c - left - 3))
                grid[r][c] = int(ring in (0, 1, 3))
    if version > 1:
        for r in range(n - 9, n - 4):
            for c in range(n - 9, n - 4):
                grid[r][c] = int(max(abs(r - n + 7), abs(c - n + 7)) != 1)
    for i in range(8, n - 8):  # the dotted lines between the corners
        grid[6][i] = grid[i][6] = 1 - i % 2
    return grid


def _write_format(grid: Grid, mask: int) -> None:
    n, value = len(grid), (0b01 << 3 | mask) << 10
    rest = value
    for shift in range(4, -1, -1):
        if rest >> (shift + 10) & 1:
            rest ^= 0x537 << shift
    code = (value | rest) ^ 0x5412
    for i in range(15):
        row = i if i < 6 else i + 1 if i < 8 else n - 15 + i
        col = n - 1 - i if i < 8 else 7 if i == 8 else 14 - i
        grid[row][8] = grid[8][col] = code >> i & 1
    grid[n - 8][8] = 1


def _penalty(grid: Grid) -> int:
    """How hard a code is to read (long runs, blocks, false corners, too dark or bright)."""
    n, total = len(grid), 0
    for line in grid + [list(c) for c in zip(*grid)]:
        text = "".join(map(str, line))
        total += sum(len(run) - 2 for run in text.replace("01", "0 1").replace("10", "1 0").split() if len(run) >= 5)
        total += 40 * sum(text[i:i + 11] in ("10111010000", "00001011101") for i in range(n - 10))
    total += 3 * sum(grid[r][c] == grid[r][c + 1] == grid[r + 1][c] == grid[r + 1][c + 1]
                     for r in range(n - 1) for c in range(n - 1))
    dark = sum(map(sum, grid)) * 100 / n ** 2
    return total + 10 * int(abs(dark - 50) // 5)


def matrix(text: str) -> Grid:
    """The code as rows of 0 (white) and 1 (black), without the white border."""
    raw = text.encode("utf-8")
    version = next((v for v, (size, _) in _SIZES.items() if len(raw) + 2 <= size), None)
    if version is None:
        raise ValueError("too long for this QR code")
    frame = _frame(version)
    _write_format(frame, 0)  # reserves these cells
    n = len(frame)
    bits = "".join(f"{b:08b}" for b in _codewords(raw, version))
    cells = []
    for k, right in enumerate([*range(n - 1, 6, -2), 5, 3, 1]):  # two columns at a time, up then down
        for r in (range(n) if k % 2 else range(n - 1, -1, -1)):
            cells += [(r, c) for c in (right, right - 1) if frame[r][c] < 0]
    best = None
    for mask, flip in enumerate(_MASKS):
        grid = [row[:] for row in frame]
        for i, (r, c) in enumerate(cells):
            grid[r][c] = (int(bits[i]) if i < len(bits) else 0) ^ (flip(r, c) == 0)
        _write_format(grid, mask)
        score = _penalty(grid)
        if best is None or score < best[0]:
            best = score, grid
    return best[1]


def svg(text: str, border: int = 4) -> str:
    grid = matrix(text)
    size = len(grid) + 2 * border
    path = "".join(f"M{c + border} {r + border}h1v1h-1z" for r, row in enumerate(grid) for c, v in enumerate(row) if v)
    return (f'<svg viewBox="0 0 {size} {size}" role="img" aria-label="QR code" shape-rendering="crispEdges">'
            f'<path fill="#fff" d="M0 0h{size}v{size}H0z"/><path fill="#000" d="{path}"/></svg>')
