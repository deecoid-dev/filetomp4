#!/usr/bin/env python3
"""Кодировщик File-to-Video: превращает любой файл в MP4-видео.

Запуск без аргументов (интерактивно):
    python encode.py

Или через аргументы командной строки:
    python encode.py file.pdf -t 0.5 -o file.mp4
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Sequence

from f2v_common import (
    ArchiveStream,
    CELL_SIZE,
    DEFAULT_INTERVAL,
    F2VError,
    FPS,
    FRAME_CHUNK_SIZE,
    GRID_COLS,
    GRID_ROWS,
    MAX_VIDEO_FRAMES,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    Progress,
    encode_frame,
    ensure_mp4_suffix,
    format_duration,
    format_number,
    get_ffmpeg_exe,
    human_size,
    interval_to_reps,
    no_window_kwargs,
    render_frame,
    setup_console,
    unique_path,
    validate_interval,
)


def parse_interval(raw: str, default: float = DEFAULT_INTERVAL) -> float:
    text = raw.strip().replace(",", ".")
    if not text:
        return validate_interval(default)
    try:
        value = float(text)
    except ValueError as exc:
        raise F2VError("Интервал должен быть числом, например 0,5 или 1.") from exc
    return validate_interval(value)


def ask_input_file() -> Path:
    while True:
        try:
            raw = input("Файл для кодирования: ").strip()
        except EOFError as exc:
            raise F2VError("Ввод отменён.") from exc
        raw = raw.strip('"').strip("'")
        if not raw:
            print("Путь не указан, попробуйте ещё раз.")
            continue
        path = Path(raw).expanduser()
        if path.is_file():
            return path
        if path.exists():
            print(f"Это не файл: {path}")
        else:
            print(f"Файл не найден: {path}")


def ask_interval() -> float:
    while True:
        try:
            raw = input(f"Интервал смены кадра, сек [{format_number(DEFAULT_INTERVAL)}]: ")
        except EOFError as exc:
            raise F2VError("Ввод отменён.") from exc
        try:
            return parse_interval(raw, DEFAULT_INTERVAL)
        except F2VError as exc:
            print(f"Ошибка: {exc}")


def build_ffmpeg_command(ffmpeg: str, output_path: Path, reps: int) -> list[str]:
    """Команда кодирования: один кадр данных -> reps кадров видео (60 fps)."""
    return [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        # Вход: уникальные кадры данных с частотой 60/reps кадров в секунду.
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "-s", f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-framerate", f"{FPS}/{reps}",
        "-i", "pipe:0",
        # Выход: ровно 60 fps; каждый кадр данных удерживается reps кадров.
        "-vf", f"fps={FPS}",
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        # Каждый кадр данных — ключевой (IDR), чтобы декодер читал только их.
        "-g", str(reps),
        "-keyint_min", str(reps),
        "-sc_threshold", "0",
        # bframes=0, mbtree=0, aq-mode=0: дублирующиеся кадры становятся
        # точными P-skip копиями ключевого кадра (маленький размер файла).
        "-x264-params", "mbtree=0:aq-mode=0:bframes=0:open-gop=0",
        "-movflags", "+faststart",
        "-f", "mp4",
        str(output_path),
    ]


def encode_to_video(
    input_path: Path,
    output_path: Path,
    interval: float,
    verbose: bool = True,
) -> dict:
    """Кодирует файл в видео. Возвращает статистику для итогового сообщения.

    Файл читается и сжимается потоково (через ArchiveStream), поэтому размер
    исходного файла не влияет на потребление ОЗУ этим процессом.
    """
    interval = validate_interval(interval)
    reps = interval_to_reps(interval)
    actual_interval = reps / FPS

    if verbose:
        print(f"Файл: {input_path}")
        print("  Сжатие zlib и SHA-256 (потоково, без загрузки файла в ОЗУ)...")

    with ArchiveStream(input_path) as archive:
        file_size = archive.original_size
        compressed_size = archive.compressed_size
        total_frames = max(1, math.ceil(archive.total_size / FRAME_CHUNK_SIZE))
        total_video_frames = total_frames * reps
        duration = total_video_frames / FPS

        if total_video_frames > MAX_VIDEO_FRAMES:
            raise F2VError(
                f"Получится слишком длинное видео: {total_video_frames} кадров "
                f"({format_duration(duration)}) при лимите {MAX_VIDEO_FRAMES} кадров "
                f"({format_duration(MAX_VIDEO_FRAMES / FPS)}).\n"
                "Уменьшите интервал смены кадра или разбейте файл на части."
            )

        if verbose:
            print(f"  Размер: {human_size(file_size)}; после zlib: {human_size(compressed_size)}")
            print(f"Видео: {output_path}")
            print(
                f"  {VIDEO_WIDTH}x{VIDEO_HEIGHT}, H.264/MP4, {FPS} fps; "
                f"сетка {GRID_COLS}x{GRID_ROWS} клеток по {CELL_SIZE} px (чёрное/белое)"
            )
            print(
                f"  Кадров с данными: {total_frames}; кадров видео: {total_video_frames} "
                f"(длительность {format_duration(duration)})"
            )
            print(
                f"  Интервал смены кадра: {format_number(actual_interval)} с "
                f"({reps} кадр. видео на кадр данных)"
            )
            if abs(actual_interval - interval) > 1e-9:
                print(
                    f"  Запрошено {format_number(interval, 6)} с; при 60 fps интервал "
                    f"округлён до {format_number(actual_interval, 6)} с."
                )
            if total_video_frames > 20_000:
                print(
                    f"  Внимание: видео длинное ({format_duration(duration)}, "
                    f"{total_video_frames} кадров) — кодирование может занять много времени."
                )
            print()

        ffmpeg = get_ffmpeg_exe()
        cmd = build_ffmpeg_command(ffmpeg, output_path, reps)
        progress = Progress("Кодирование", enabled=verbose)

        started = time.monotonic()
        written = 0
        stderr_text = ""
        return_code: Optional[int] = None
        error: Optional[BaseException] = None

        with tempfile.TemporaryFile() as errfile:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=errfile,
                    **no_window_kwargs(),
                )
            except OSError as exc:
                raise F2VError(
                    f"Не удалось запустить ffmpeg ({ffmpeg}): {exc}"
                ) from exc

            try:
                progress.update(0, total_frames, force=True)
                for index in range(total_frames):
                    if proc.poll() is not None:
                        raise BrokenPipeError("ffmpeg завершился раньше времени")
                    chunk = archive.read(FRAME_CHUNK_SIZE)
                    raw_grid = encode_frame(index, total_frames, chunk)
                    frame = render_frame(raw_grid)
                    assert proc.stdin is not None
                    proc.stdin.write(frame)
                    written += 1
                    progress.update(written, total_frames)
            except BrokenPipeError:
                pass
            except KeyboardInterrupt as exc:
                error = exc
            except BaseException as exc:  # noqa: BLE001 - очищаем ресурсы и выходим
                error = exc
            finally:
                progress.finish()
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                if error is not None and proc.poll() is None:
                    proc.kill()
                return_code = proc.wait()
                errfile.seek(0)
                stderr_text = errfile.read().decode("utf-8", errors="replace").strip()

        if isinstance(error, KeyboardInterrupt):
            _remove_partial(output_path)
            raise error
        if error is not None:
            _remove_partial(output_path)
            if isinstance(error, F2VError):
                raise error
            raise F2VError(f"Ошибка при кодировании: {error}") from error

        if return_code != 0 or written != total_frames:
            _remove_partial(output_path)
            details = stderr_text or "без подробностей"
            raise F2VError(
                "ffmpeg не смог создать видео"
                + (f" (код {return_code})" if return_code else "")
                + f":\n{details}"
            )

        elapsed = time.monotonic() - started
        video_size = output_path.stat().st_size
        stats = {
            "input_size": file_size,
            "compressed_size": compressed_size,
            "video_size": video_size,
            "frames": total_frames,
            "video_frames": total_video_frames,
            "reps": reps,
            "actual_interval": actual_interval,
            "duration": duration,
            "elapsed": elapsed,
        }

    if verbose:
        print("Готово!")
        print(f"  Видео: {output_path}")
        print(f"  Размер видео: {human_size(video_size)}")
        print(f"  Кадров данных: {total_frames}; длительность: {format_duration(duration)}")
        print(f"  Затрачено времени: {format_duration(elapsed)}")
        print("  Внутри видео: имя файла, размер, SHA-256 и данные (zlib + Reed-Solomon).")
    return stats


def _remove_partial(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Превращает файл в MP4-видео из чёрно-белых пикселей.",
        epilog=(
            "Без аргументов скрипт спросит файл и интервал. "
            "Восстановление: python decode.py video.mp4"
        ),
    )
    parser.add_argument("file", nargs="?", help="файл для кодирования")
    parser.add_argument(
        "-t", "--interval", metavar="СЕК",
        help=f"интервал смены кадра в секундах (по умолчанию {DEFAULT_INTERVAL:g})",
    )
    parser.add_argument(
        "-o", "--output", metavar="MP4",
        help="путь к выходному MP4 (по умолчанию новый файл в текущей папке)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="перезаписать существующий выходной файл",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    setup_console()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.file is None:
            input_path = ask_input_file()
        else:
            raw_path = args.file.strip().strip('"').strip("'")
            input_path = Path(raw_path).expanduser()
            if not input_path.is_file():
                raise F2VError(f"Файл не найден: {input_path}")

        if args.interval is not None:
            interval = parse_interval(args.interval)
        elif sys.stdin is not None and sys.stdin.isatty():
            interval = ask_interval()
        else:
            interval = DEFAULT_INTERVAL

        if args.output is not None:
            raw_out = args.output.strip().strip('"').strip("'")
            output_path = Path(raw_out).expanduser()
            if output_path.exists() and output_path.is_dir():
                raise F2VError("В -o нужно указать путь к файлу .mp4, а не к папке.")
            output_path = ensure_mp4_suffix(output_path)
            try:
                same_file = input_path.resolve() == output_path.resolve()
            except OSError:
                same_file = False
            if same_file:
                raise F2VError("Путь видео совпадает с исходным файлом. Выберите другое имя через -o.")
            if output_path.exists() and not args.force:
                raise F2VError(
                    f"Видео уже существует: {output_path}\n"
                    "Укажите другое имя через -o или добавьте --force."
                )
        else:
            output_path = unique_path(Path.cwd() / (input_path.stem + ".mp4"))

        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise F2VError(f"Не удалось создать папку для видео: {exc}") from exc

        encode_to_video(input_path, output_path, interval, verbose=True)
        return 0
    except F2VError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nОтменено пользователем.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
