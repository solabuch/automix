"""Завантаження аудіо з YouTube / YT Music через yt-dlp.

Максимально безпечно: АНОНІМНО (без Google-акаунту й cookies — акаунт не задіяний,
бан неможливий; лише публічний контент), із rate-limit проти тротлінгу. Усе локально.

Важливо: завантаження порушує ToS YouTube незалежно від інструменту. Для приватного
використання. Не поширювати ні завантажене, ні похідні ремікси.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# Помірні паузи між завантаженнями — не «довбимо» сервіс.
_SLEEP_INTERVAL = 2      # мін. секунд між запитами
_MAX_SLEEP = 6           # верхня межа рандомної паузи


@dataclass
class SearchResult:
    """Кандидат із пошуку — показуємо користувачу перед завантаженням."""

    title: str
    uploader: str
    duration: int          # секунд
    url: str


def is_url(text: str) -> bool:
    return bool(_URL_RE.match(text.strip()))


def sanitize_filename(name: str) -> str:
    """Прибрати небезпечні для файлової системи символи."""
    cleaned = _UNSAFE_CHARS.sub("_", name).strip(" .")
    return cleaned[:180] or "track"


def _base_opts(out_dir: Path) -> dict:
    """Спільні опції yt-dlp: анонімно, аудіо, безпечні дефолти."""
    return {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "%(title)s [%(id)s].%(ext)s"),
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "wav"},
        ],
        "noplaylist": False,           # дозволяємо плейлисти за URL
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,          # один поганий трек не валить весь плейлист
        "cookiesfrombrowser": None,    # ЖОДНИХ cookies — анонімно
        "cookiefile": None,
        "sleep_interval": _SLEEP_INTERVAL,
        "max_sleep_interval": _MAX_SLEEP,
        "sleep_interval_requests": 1,
        "restrictfilenames": True,
        "windowsfilenames": True,
        "retries": 3,
    }


def search(query: str, limit: int = 5) -> list[SearchResult]:
    """Пошук на YouTube за назвою. Нічого не завантажує — лише метадані кандидатів."""
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "extract_flat": True,
            "cookiefile": None}
    results: list[SearchResult] = []
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
        for entry in (info or {}).get("entries", []) or []:
            if not entry:
                continue
            results.append(SearchResult(
                title=entry.get("title", "?"),
                uploader=entry.get("uploader") or entry.get("channel") or "?",
                duration=int(entry.get("duration") or 0),
                url=entry.get("url") or entry.get("id", ""),
            ))
    logger.info("Пошук '%s': %d кандидатів", query, len(results))
    return results


def download(
    url_or_query: str,
    out_dir: str | Path,
    progress: Callable[[str], None] | None = None,
) -> list[Path]:
    """Завантажити трек/плейлист за URL або перший результат пошуку за назвою.

    Повертає список шляхів до завантажених wav-файлів.
    """
    import yt_dlp

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target = url_or_query.strip()
    if not is_url(target):
        target = f"ytsearch1:{target}"   # пошук → беремо перший збіг

    downloaded: list[Path] = []

    def hook(d: dict) -> None:
        if d.get("status") == "finished" and progress:
            progress(f"Завантажено: {Path(d.get('filename', '')).name}")

    opts = _base_opts(out_dir)
    opts["progress_hooks"] = [hook]

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(target, download=True)
        entries = info.get("entries") if info and "entries" in info else [info]
        for entry in entries or []:
            if not entry:
                continue
            final = ydl.prepare_filename(entry)
            wav = Path(final).with_suffix(".wav")
            if wav.exists():
                downloaded.append(wav)

    logger.info("Завантажено %d файл(ів) у %s", len(downloaded), out_dir)
    return downloaded
