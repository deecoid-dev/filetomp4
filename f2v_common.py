"""Общие функции и формат данных для File-to-Video (F2V).

Формат кадра
------------
Видео: 1920x1080, 60 fps, H.264 (yuv420p), MP4.
Кадр данных — сетка 240x135 клеток по 8x8 пикселей (белая = 1, чёрная = 0).
Биты кадра упакованы в 4050 байт; из них 4048 байт используются для
16 блоков Reed-Solomon (253 байта на блок, 48 проверочных байт).
Блоки перемешаны (interleaving), чтобы ошибки кодека распределялись по всем
блокам. В начале кадра лежит заголовок с номером кадра и CRC32.

Поток данных
------------
Полезная нагрузка всех кадров склеивается в один архив:
    "F2VARCH1" | метод сжатия | размер файла | размер сжатых данных |
    SHA-256 файла | длина имени | имя файла (UTF-8) | zlib(файл)
Поэтому для восстановления нужен только видеоролик.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------
# Параметры видео и сетки
# --------------------------------------------------------------------------
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
CELL_SIZE = 8
GRID_COLS = VIDEO_WIDTH // CELL_SIZE      # 240
GRID_ROWS = VIDEO_HEIGHT // CELL_SIZE     # 135
ROW_BYTES = GRID_COLS // 8                # 30
RAW_BYTES = ROW_BYTES * GRID_ROWS         # 4050
FRAME_PIXELS = VIDEO_WIDTH * VIDEO_HEIGHT

FPS = 60
DEFAULT_INTERVAL = 0.5
MIN_INTERVAL = 0.005
MAX_INTERVAL = 10.0
MAX_VIDEO_FRAMES = 100_000  # защита от многочасового кодирования

# --------------------------------------------------------------------------
# Параметры помехоустойчивого кодирования
# --------------------------------------------------------------------------
RS_BLOCKS = 16
RS_NSIZE = 253                            # укороченный код RS(253, 205)
RS_NSYM = 48                              # 48 проверочных байт => до 24 ошибок в блоке
RS_MSG_PER_BLOCK = RS_NSIZE - RS_NSYM     # 205
FRAME_DATA_BYTES = RS_BLOCKS * RS_MSG_PER_BLOCK   # 3280
CODE_BYTES = RS_BLOCKS * RS_NSIZE         # 4048

FRAME_MAGIC = b"F2V1"
_FRAME_PREFIX = struct.Struct(">4sIIH")   # magic, index, total, payload_len
_U32 = struct.Struct(">I")
FRAME_CRC_OFFSET = _FRAME_PREFIX.size     # 14
FRAME_HEADER_SIZE = FRAME_CRC_OFFSET + 4  # 18
FRAME_CHUNK_SIZE = FRAME_DATA_BYTES - FRAME_HEADER_SIZE  # 3262

assert len(FRAME_MAGIC) == 4
assert CODE_BYTES <= RAW_BYTES

# --------------------------------------------------------------------------
# Формат архива (метаданные + сжатый файл)
# --------------------------------------------------------------------------
ARCHIVE_MAGIC = b"F2VARCH1"
ARCHIVE_HEADER = struct.Struct(">8sBQQ32sH")
# magic, method, original_size, stored_size, sha256, filename_len
COMPRESSION_ZLIB = 1
MAX_FILENAME_BYTES = 0xFFFF


class F2VError(Exception):
    """Понятная пользователю ошибка."""


# --------------------------------------------------------------------------
# Вспомогательные утилиты
# --------------------------------------------------------------------------
def get_ffmpeg_exe() -> str:
    """Возвращает путь к ffmpeg из пакета imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise F2VError(
            "Не установлена библиотека imageio-ffmpeg.\n"
            "Установите зависимости командой: python -m pip install -r requirements.txt"
        ) from exc
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - зависит от окружения
        raise F2VError(f"Не удалось найти ffmpeg: {exc}") from exc


def no_window_kwargs() -> dict:
    """Не показывать отдельное окно консоли для ffmpeg в Windows."""
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def setup_console() -> None:
    """Чтобы русский текст не падал в консоли с не-UTF-8 кодировкой."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def human_size(size: int) -> str:
    """Размер в удобных единицах."""
    if size < 1024:
        return f"{size} Б"
    value = float(size)
    for unit in ("КБ", "МБ", "ГБ", "ТБ"):
        value /= 1024.0
        if value < 1024.0 or unit == "ТБ":
            return f"{value:.1f} {unit}".replace(".", ",")
    return f"{size} Б"


def format_duration(seconds: float) -> str:
    """Длительность в формате ЧЧ:ММ:СС или ММ:СС."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_number(value: float, digits: int = 4) -> str:
    """Число без лишних нулей и с запятой как десятичным разделителем."""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return text.replace(".", ",") if text else "0"


def validate_interval(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise F2VError("Интервал должен быть положительным числом.")
    if value < MIN_INTERVAL or value > MAX_INTERVAL:
        raise F2VError(
            f"Допустимый интервал: от {format_number(MIN_INTERVAL)} "
            f"до {format_number(MAX_INTERVAL)} секунд."
        )
    return value


def interval_to_reps(interval: float) -> int:
    """Сколько кадров видео (60 fps) длится один кадр данных."""
    return max(1, int(interval * FPS + 0.5))


def unique_path(path: Path) -> Path:
    """Если файл существует, подобрать имя 'имя (1).расширение'."""
    if not path.exists():
        return path
    parent = path.parent
    stem = path.stem
    suffix = path.suffix
    for number in range(1, 100_000):
        candidate = parent / f"{stem} ({number}){suffix}"
        if not candidate.exists():
            return candidate
    raise F2VError(f"Не удалось подобрать свободное имя рядом с {path}")


def ensure_mp4_suffix(path: Path) -> Path:
    """Видео всегда сохраняется в MP4."""
    if path.suffix.lower() == ".mp4":
        return path
    return path.with_name(path.name + ".mp4")


_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_filename(name: str, fallback: str = "recovered.bin") -> str:
    """Безопасное имя файла без каталогов (кроссплатформенно)."""
    name = name.replace("\\", "/").split("/")[-1]
    name = _INVALID_FILENAME_CHARS.sub("_", name)
    name = name.strip().rstrip(" .")
    if not name or name in (".", ".."):
        return fallback
    if name.split(".")[0].upper() in _WINDOWS_RESERVED:
        name = "_" + name
    if len(name.encode("utf-8")) > 240:
        base, dot, ext = name.rpartition(".")
        if dot and len(ext) <= 20:
            stem, suffix = base, "." + ext
        else:
            stem, suffix = name, ""
        while len((stem + suffix).encode("utf-8")) > 240 and stem:
            stem = stem[:-1]
        name = (stem or "file") + suffix
    return name or fallback


class Progress:
    """Однострочный прогресс в stderr (только если это терминал)."""

    def __init__(self, label: str, enabled: bool = True) -> None:
        self.label = label
        self.stream = sys.stderr
        if enabled:
            try:
                enabled = self.stream.isatty()
            except Exception:
                enabled = False
        self.enabled = bool(enabled)
        self._last_time = 0.0
        self._last_text = ""
        self._wrote = False

    def update(self, current: int, total: Optional[int] = None, force: bool = False) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        finished = total is not None and current >= total
        if not force and not finished and now - self._last_time < 0.12:
            return
        if total:
            percent = min(100, int(current * 100 / total))
            text = f"{self.label}: {current}/{total} ({percent}%)"
        else:
            text = f"{self.label}: {current}"
        if text == self._last_text and not force:
            return
        self._last_time = now
        self._last_text = text
        width = max(len(self._last_text), len(text))
        self.stream.write("\r" + text.ljust(width))
        self.stream.flush()
        self._wrote = True

    def finish(self) -> None:
        if self.enabled and self._wrote:
            self.stream.write("\n")
            self.stream.flush()
            self._wrote = False
            self._last_text = ""


# --------------------------------------------------------------------------
# Reed-Solomon (ленивая загрузка reedsolo, чтобы понятно сообщать об ошибке)
# --------------------------------------------------------------------------
_RS_CODEC = None
_RS_ERROR = None


def _get_rs_codec():
    global _RS_CODEC, _RS_ERROR
    if _RS_CODEC is None:
        try:
            from reedsolo import RSCodec, ReedSolomonError
        except ImportError as exc:
            raise F2VError(
                "Не установлена библиотека reedsolo.\n"
                "Установите зависимости командой: python -m pip install -r requirements.txt"
            ) from exc
        _RS_CODEC = RSCodec(RS_NSYM, nsize=RS_NSIZE)
        _RS_ERROR = ReedSolomonError
    return _RS_CODEC, _RS_ERROR


def _rs_encode(data: bytes) -> bytes:
    codec, _ = _get_rs_codec()
    encoded = bytes(codec.encode(data))
    if len(encoded) != CODE_BYTES:
        raise F2VError(f"Внутренняя ошибка RS: получено {len(encoded)} байт вместо {CODE_BYTES}.")
    return encoded


def _rs_decode(codeword: bytes) -> Optional[bytes]:
    codec, error_cls = _get_rs_codec()
    try:
        result = codec.decode(codeword)
    except error_cls:
        return None
    message = bytes(result[0])
    if len(message) != FRAME_DATA_BYTES:
        return None
    return message


def interleave_codeword(codeword: bytes) -> bytes:
    """Блоки RS перемешиваются побайтово: cw[block*253 + j] -> out[j*16 + block]."""
    if len(codeword) != CODE_BYTES:
        raise ValueError("Неверная длина кодового слова")
    out = bytearray(CODE_BYTES)
    for block in range(RS_BLOCKS):
        out[block::RS_BLOCKS] = codeword[block * RS_NSIZE:(block + 1) * RS_NSIZE]
    return bytes(out)


def deinterleave_codeword(data: bytes) -> bytes:
    """Обратное перемешивание."""
    if len(data) != CODE_BYTES:
        raise ValueError("Неверная длина перемешанных данных")
    return b"".join(data[block::RS_BLOCKS] for block in range(RS_BLOCKS))


def _message_from_codeword(codeword: bytes) -> bytes:
    """Выделяет информационные байты из блоков (без проверочных)."""
    return b"".join(
        codeword[block * RS_NSIZE:block * RS_NSIZE + RS_MSG_PER_BLOCK]
        for block in range(RS_BLOCKS)
    )


# --------------------------------------------------------------------------
# Кадр: сборка/разбор полезной нагрузки
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FrameInfo:
    index: int
    total: int
    payload: bytes


def _frame_crc(data: bytes) -> int:
    """CRC32 данных кадра, где поле CRC (4 байта) считается нулевым."""
    crc = zlib.crc32(data[:FRAME_CRC_OFFSET])
    crc = zlib.crc32(b"\x00\x00\x00\x00", crc)
    crc = zlib.crc32(data[FRAME_HEADER_SIZE:], crc)
    return crc & 0xFFFFFFFF


def build_frame_data(index: int, total: int, chunk: bytes) -> bytes:
    if not (0 <= index < total):
        raise ValueError("Неверный номер кадра")
    if len(chunk) > FRAME_CHUNK_SIZE:
        raise ValueError("Слишком большой блок данных для кадра")
    prefix = _FRAME_PREFIX.pack(FRAME_MAGIC, index, total, len(chunk))
    padding = b"\x00" * (FRAME_DATA_BYTES - FRAME_HEADER_SIZE - len(chunk))
    body = prefix + b"\x00\x00\x00\x00" + chunk + padding
    return prefix + _U32.pack(_frame_crc(body)) + chunk + padding


def parse_frame_data(data: bytes) -> Optional[FrameInfo]:
    """Проверяет заголовок и CRC32. None — данные повреждены/не подходят."""
    if len(data) != FRAME_DATA_BYTES:
        return None
    magic, index, total, payload_len = _FRAME_PREFIX.unpack_from(data, 0)
    if (
        magic != FRAME_MAGIC
        or not (0 < total <= MAX_VIDEO_FRAMES)
        or index >= total
        or payload_len > FRAME_CHUNK_SIZE
    ):
        return None
    stored_crc = _U32.unpack_from(data, FRAME_CRC_OFFSET)[0]
    if _frame_crc(data) != stored_crc:
        return None
    start = FRAME_HEADER_SIZE
    return FrameInfo(index=index, total=total, payload=data[start:start + payload_len])


def encode_frame(index: int, total: int, chunk: bytes) -> bytes:
    """Блок данных -> 4050 байт сетки (4048 байт RS + 2 нулевых байта)."""
    data = build_frame_data(index, total, chunk)
    codeword = _rs_encode(data)
    interleaved = interleave_codeword(codeword)
    return interleaved + b"\x00" * (RAW_BYTES - CODE_BYTES)


def decode_frame(raw_grid: bytes) -> tuple[Optional[FrameInfo], bool]:
    """4050 байт сетки -> FrameInfo.

    Возвращает (info, corrected). Сначала проверяется CRC32: если данные целы,
    тяжёлое декодирование Reed-Solomon не запускается. Если CRC не сошёлся,
    пробуем исправить ошибки RS и снова проверяем CRC32.
    """
    if len(raw_grid) < CODE_BYTES:
        return None, False
    interleaved = raw_grid[:CODE_BYTES]
    codeword = deinterleave_codeword(interleaved)

    info = parse_frame_data(_message_from_codeword(codeword))
    if info is not None:
        return info, False

    corrected = _rs_decode(codeword)
    if corrected is None:
        return None, False
    info = parse_frame_data(corrected)
    if info is None:
        return None, False
    return info, True


# --------------------------------------------------------------------------
# Отрисовка кадра в пиксели и обратное считывание
# --------------------------------------------------------------------------
def _make_pixel_lut() -> tuple[bytes, ...]:
    """LUT: байт -> 8 клеток по 8 пикселей (64 пикселя)."""
    table = []
    for value in range(256):
        parts = []
        for bit in range(7, -1, -1):
            parts.append((b"\xff" if (value >> bit) & 1 else b"\x00") * CELL_SIZE)
        table.append(b"".join(parts))
    return tuple(table)


_PIXEL_LUT = _make_pixel_lut()


def render_frame(raw_grid: bytes) -> bytes:
    """4050 байт -> 1920x1080 оттенков серого (2 073 600 байт)."""
    if len(raw_grid) != RAW_BYTES:
        raise ValueError("Неверный размер сетки кадра")
    frame = bytearray(FRAME_PIXELS)
    row_span = CELL_SIZE * VIDEO_WIDTH
    for cy in range(GRID_ROWS):
        start = cy * ROW_BYTES
        row = raw_grid[start:start + ROW_BYTES]
        pixels = b"".join(_PIXEL_LUT[b] for b in row)  # 1920 пикселей
        y0 = cy * row_span
        frame[y0:y0 + row_span] = pixels * CELL_SIZE
    return bytes(frame)


def sample_frame(frame: bytes) -> bytes:
    """1920x1080 оттенков серого -> 4050 байт сетки.

    В центре каждой клетки 8x8 усредняется квадрат 2x2 пикселя; порог — 128.
    """
    if len(frame) != FRAME_PIXELS:
        raise ValueError("Неверный размер кадра")
    out = bytearray(RAW_BYTES)
    pos = 0
    center = CELL_SIZE // 2 - 1  # 3
    cell_stride = CELL_SIZE
    byte_span = 8 * CELL_SIZE    # 64 пикселя на байт
    width = VIDEO_WIDTH
    for cy in range(GRID_ROWS):
        top = cy * CELL_SIZE + center
        base1 = top * width + center
        base2 = base1 + width
        for bx in range(ROW_BYTES):
            p1 = base1 + bx * byte_span
            p2 = base2 + bx * byte_span
            value = 0
            for bit in range(8):
                off = bit * cell_stride
                total = (
                    frame[p1 + off] + frame[p1 + off + 1]
                    + frame[p2 + off] + frame[p2 + off + 1]
                )
                value = (value << 1) | (1 if total >= 512 else 0)
            out[pos] = value
            pos += 1
    return bytes(out)


# --------------------------------------------------------------------------
# Архив: метаданные + сжатый файл
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ArchiveInfo:
    filename: str
    data: bytes
    sha256: str
    stored_size: int


def _archive_name_bytes(filename: str) -> bytes:
    name = filename.replace("\\", "/").split("/")[-1] or "file.bin"
    name_bytes = name.encode("utf-8", errors="replace")
    if len(name_bytes) > MAX_FILENAME_BYTES:
        raise F2VError("Слишком длинное имя файла (больше 65535 байт в UTF-8).")
    return name_bytes


def build_archive(data: bytes, filename: str) -> bytes:
    """Упаковывает файл и его имя в один поток байт (целиком в памяти)."""
    name_bytes = _archive_name_bytes(filename)
    compressed = zlib.compress(data, 9)
    digest = hashlib.sha256(data).digest()
    header = ARCHIVE_HEADER.pack(
        ARCHIVE_MAGIC,
        COMPRESSION_ZLIB,
        len(data),
        len(compressed),
        digest,
        len(name_bytes),
    )
    return header + name_bytes + compressed


class ArchiveStream:
    """Потоковая упаковка файла: zlib + SHA-256 во временный файл.

    Исходный файл читается блоками по 1 МиБ; в памяти не держатся ни он сам,
    ни сжатый архив. Метод read() выдаёт готовый поток архива
    (заголовок + имя + сжатые данные) по мере сборки кадров, поэтому расход
    ОЗУ при кодировании не зависит от размера исходного файла.
    """

    READ_BLOCK = 1024 * 1024

    def __init__(self, input_path: Path, compresslevel: int = 9) -> None:
        self.input_path = input_path
        self._name_bytes = _archive_name_bytes(input_path.name)
        self.filename = self._name_bytes.decode("utf-8", errors="replace")

        self._temp = tempfile.TemporaryFile()
        self._prefix = b""
        self._prefix_pos = 0
        self.original_size = 0
        self.compressed_size = 0
        self.sha256 = ""
        self.total_size = 0

        try:
            self._compress(compresslevel)
            header = ARCHIVE_HEADER.pack(
                ARCHIVE_MAGIC,
                COMPRESSION_ZLIB,
                self.original_size,
                self.compressed_size,
                bytes.fromhex(self.sha256),
                len(self._name_bytes),
            )
            self._prefix = header + self._name_bytes
            self.total_size = len(self._prefix) + self.compressed_size
            self._temp.seek(0)
        except BaseException:
            self._temp.close()
            raise

    def _compress(self, level: int) -> None:
        compressor = zlib.compressobj(level)
        hasher = hashlib.sha256()
        temp = self._temp
        try:
            with open(self.input_path, "rb") as source:
                while True:
                    block = source.read(self.READ_BLOCK)
                    if not block:
                        break
                    hasher.update(block)
                    self.original_size += len(block)
                    out = compressor.compress(block)
                    if out:
                        temp.write(out)
                        self.compressed_size += len(out)
            tail = compressor.flush()
            if tail:
                temp.write(tail)
                self.compressed_size += len(tail)
        except OSError as exc:
            raise F2VError(
                f"Не удалось прочитать или сжать файл {self.input_path}: {exc}"
            ) from exc
        self.sha256 = hasher.hexdigest()

    def read(self, size: int) -> bytes:
        """Возвращает следующие size байт архива (в конце — сколько осталось)."""
        if size < 0:
            raise ValueError("size не может быть отрицательным")
        parts: list[bytes] = []
        remaining = size
        if remaining and self._prefix_pos < len(self._prefix):
            take = min(remaining, len(self._prefix) - self._prefix_pos)
            parts.append(self._prefix[self._prefix_pos:self._prefix_pos + take])
            self._prefix_pos += take
            remaining -= take
        while remaining > 0:
            data = self._temp.read(remaining)
            if not data:
                break
            parts.append(data)
            remaining -= len(data)
        return b"".join(parts)

    def close(self) -> None:
        self._temp.close()

    def __enter__(self) -> "ArchiveStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def parse_archive(blob: bytes) -> ArchiveInfo:
    """Распаковывает архив и проверяет целостность (SHA-256)."""
    if len(blob) < ARCHIVE_HEADER.size:
        raise F2VError("Архив повреждён: слишком короткий заголовок.")
    magic, method, original_size, stored_size, digest, name_len = ARCHIVE_HEADER.unpack_from(blob, 0)
    if magic != ARCHIVE_MAGIC:
        raise F2VError("Архив повреждён: неверная сигнатура.")
    if method != COMPRESSION_ZLIB:
        raise F2VError(f"Неизвестный метод сжатия: {method}.")
    offset = ARCHIVE_HEADER.size
    end_name = offset + name_len
    end_data = end_name + stored_size
    if len(blob) < end_data:
        raise F2VError("Архив повреждён: данные обрезаны.")
    try:
        filename = blob[offset:end_name].decode("utf-8")
    except UnicodeDecodeError:
        filename = "recovered.bin"
    compressed = blob[end_name:end_data]
    try:
        data = zlib.decompress(compressed)
    except zlib.error as exc:
        raise F2VError("Не удалось распаковать данные: поток zlib повреждён.") from exc
    if len(data) != original_size:
        raise F2VError(
            f"Размер восстановленных данных не совпал: {len(data)} вместо {original_size} байт."
        )
    if hashlib.sha256(data).digest() != digest:
        raise F2VError("Контрольная сумма SHA-256 не совпала: данные повреждены.")
    return ArchiveInfo(
        filename=filename or "recovered.bin",
        data=data,
        sha256=digest.hex(),
        stored_size=stored_size,
    )
