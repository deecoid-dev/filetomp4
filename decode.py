#!/usr/bin/env python3
"""Декодер File-to-Video: восстанавливает файл только из MP4-видео.

Запуск:
    python decode.py video.mp4
    python decode.py video.mp4 -o C:\\папка\\для_результата

Если запустить без аргументов, скрипт спросит путь к видео.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from f2v_common import (
    F2VError,
    FRAME_PIXELS,
    Progress,
    decode_frame,
    get_ffmpeg_exe,
    human_size,
    no_window_kwargs,
    parse_archive,
    sample_frame,
    sanitize_filename,
    setup_console,
    unique_path,
)


@dataclass
class RecoveryState:
    frames: dict[int, bytes] = field(default_factory=dict)
    total: Optional[int] = None

    @property
    def completed(self) -> bool:
        return self.total is not None and len(self.frames) >= self.total


def _read_exact(stream, size: int) -> bytes:
    """Читает ровно size байт или меньше, если поток закончился."""
    data = stream.read(size)
    while len(data) < size:
        more = stream.read(size - len(data))
        if not more:
            break
        data += more
    return data


def decode_pass(
    video_path: Path,
    keyframes_only: bool,
    state: RecoveryState,
    progress: Progress,
) -> dict:
    """Один проход декодирования видео через ffmpeg.

    keyframes_only=True читает только ключевые кадры (очень быстро для наших
    видео). Если каких-то кадров не хватает, вызывающий код запускает полный
    проход по всем кадрам.
    """
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if keyframes_only:
        cmd += ["-skip_frame", "nokey"]
    cmd += [
        "-i", str(video_path),
        "-fps_mode", "passthrough",
        "-an",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "pipe:1",
    ]

    frames_read = 0
    bad_frames = 0
    corrected_frames = 0
    prev_grid: Optional[bytes] = None
    completed = False
    stderr_text = ""

    with tempfile.TemporaryFile() as errfile:
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errfile,
                **no_window_kwargs(),
            )
        except OSError as exc:
            raise F2VError(f"Не удалось запустить ffmpeg ({ffmpeg}): {exc}") from exc

        try:
            assert proc.stdout is not None
            while True:
                raw_frame = _read_exact(proc.stdout, FRAME_PIXELS)
                if len(raw_frame) < FRAME_PIXELS:
                    break
                frames_read += 1
                if frames_read == 1:
                    progress.update(len(state.frames), state.total, force=True)

                grid = sample_frame(raw_frame)
                # Одинаковые подряд кадры (дубли) или повторно встреченный
                # ключевой кадр не нужно декодировать ещё раз.
                if grid == prev_grid:
                    continue
                prev_grid = grid

                info, was_corrected = decode_frame(grid)
                if info is None:
                    bad_frames += 1
                    continue
                if state.total is None:
                    state.total = info.total
                if info.total != state.total:
                    bad_frames += 1
                    continue
                if info.index not in state.frames:
                    state.frames[info.index] = info.payload
                    if was_corrected:
                        corrected_frames += 1
                    progress.update(len(state.frames), state.total)
                    if state.completed:
                        completed = True
                        break
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            if completed and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            else:
                proc.wait()
            errfile.seek(0)
            stderr_text = errfile.read().decode("utf-8", errors="replace").strip()

    return {
        "frames_read": frames_read,
        "bad_frames": bad_frames,
        "corrected_frames": corrected_frames,
        "completed": completed,
        "ffmpeg_rc": proc.returncode,
        "stderr": stderr_text,
    }


def _format_missing(missing: list[int], limit: int = 12) -> str:
    shown = ", ".join(str(i) for i in missing[:limit])
    if len(missing) > limit:
        shown += f", ... (всего {len(missing)})"
    return shown


def recover_from_video(video_path: Path, verbose: bool = True) -> dict:
    """Извлекает архив из видео и возвращает метаданные + содержимое файла."""
    state = RecoveryState()
    stats_all = {"frames_read": 0, "bad_frames": 0, "corrected_frames": 0}
    last_stderr = ""

    progress = Progress("Декодирование", enabled=verbose)
    stats = decode_pass(video_path, True, state, progress)
    progress.finish()
    for key in stats_all:
        stats_all[key] += stats[key]
    last_stderr = stats["stderr"] or last_stderr

    total_before = state.total
    if not state.completed:
        if verbose and stats["frames_read"] > 0:
            found = len(state.frames)
            total_txt = f" из {state.total}" if state.total else ""
            print(
                f"Найдено {found}{total_txt} кадров среди ключевых; "
                "перечитываю все кадры видео...",
                file=sys.stderr,
            )
        progress_full = Progress("Декодирование", enabled=verbose)
        stats_full = decode_pass(video_path, False, state, progress_full)
        progress_full.finish()
        for key in stats_all:
            stats_all[key] += stats_full[key]
        last_stderr = stats_full["stderr"] or last_stderr

    if state.total is None:
        details = f"\nffmpeg: {last_stderr}" if last_stderr else ""
        raise F2VError(
            "В этом видео не найдено данных File-to-Video. "
            "Убедитесь, что выбран правильный файл и он не повреждён." + details
        )

    if not state.completed:
        missing = [i for i in range(state.total) if i not in state.frames]
        raise F2VError(
            f"Видео повреждено: не хватает или не читается кадров данных "
            f"{len(missing)} из {state.total} (номера: {_format_missing(missing)}).\n"
            "Файл невозможно собрать полностью. Попробуйте исходное видео без "
            "пережатия/обрезки."
        )

    archive = b"".join(state.frames[i] for i in range(state.total))
    info = parse_archive(archive)

    stats_result = {
        "filename": info.filename,
        "data": info.data,
        "sha256": info.sha256,
        "frames": state.total,
        "frames_read": stats_all["frames_read"],
        "bad_frames": stats_all["bad_frames"],
        "corrected_frames": stats_all["corrected_frames"],
        "used_fallback": total_before != state.total,
    }
    return stats_result


def ask_video_file() -> Path:
    while True:
        try:
            raw = input("Видео для декодирования: ").strip()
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


def resolve_target(video_path: Path, output_arg: Optional[str], filename: str, force: bool) -> Path:
    safe_name = sanitize_filename(filename)
    if output_arg is None:
        target = Path.cwd() / safe_name
    else:
        raw = output_arg.strip().strip('"').strip("'")
        path = Path(raw).expanduser()
        looks_like_dir = raw.endswith(("/", "\\"))
        if (path.exists() and path.is_dir()) or looks_like_dir:
            target = path / safe_name
        else:
            target = path

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise F2VError(f"Не удалось создать папку для результата: {exc}") from exc

    if target.exists() and target.is_dir():
        raise F2VError(f"Нельзя сохранить файл по пути {target}: это папка.")
    try:
        same_as_video = target.resolve() == video_path.resolve()
    except OSError:
        same_as_video = False
    if same_as_video:
        raise F2VError(
            "Имя восстановленного файла совпадает с именем видео. "
            "Укажите другое имя или папку через -o."
        )
    if target.exists() and not force:
        target = unique_path(target)
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Восстанавливает файл из видео, созданного encode.py.",
    )
    parser.add_argument("video", nargs="?", help="видео для декодирования")
    parser.add_argument(
        "-o", "--output", metavar="ПУТЬ",
        help=(
            "куда сохранить файл: папка или путь к файлу "
            "(по умолчанию — текущая папка с исходным именем)"
        ),
    )
    parser.add_argument(
        "--force", action="store_true",
        help="перезаписать существующий файл результата",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    setup_console()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.video is None:
            video_path = ask_video_file()
        else:
            raw_path = args.video.strip().strip('"').strip("'")
            video_path = Path(raw_path).expanduser()
            if not video_path.is_file():
                raise F2VError(f"Видео не найдено: {video_path}")

        print(f"Видео: {video_path}")
        result = recover_from_video(video_path, verbose=True)

        target = resolve_target(video_path, args.output, result["filename"], args.force)
        try:
            target.write_bytes(result["data"])
        except OSError as exc:
            raise F2VError(f"Не удалось сохранить файл {target}: {exc}") from exc

        print("Готово!")
        print(f"  Имя из видео: {result['filename']}")
        print(f"  Сохранено: {target}")
        print(f"  Размер: {human_size(len(result['data']))}")
        print(f"  Кадров данных: {result['frames']}")
        if result["corrected_frames"]:
            print(
                f"  Reed-Solomon исправил ошибки в {result['corrected_frames']} "
                "кадр(ах)."
            )
        print(f"  SHA-256 проверен: {result['sha256']}")
        return 0
    except F2VError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nОтменено пользователем.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
