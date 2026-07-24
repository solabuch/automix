"""CLI-харнес: аналіз теки і генерація міксу без GUI (для розробки/тестів)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .core import audio_io, engine, library, planner, presets
from .ingest import youtube

logger = logging.getLogger("automix")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def cmd_analyze(args: argparse.Namespace) -> int:
    tracks = library.scan_folder(args.folder)
    if not tracks:
        logger.error("Аудіофайли не знайдено у %s", args.folder)
        return 1

    def progress(done: int, total: int, track) -> None:
        logger.info("[%d/%d] %s", done, total, track.title)

    library.analyze_all(tracks, use_cache=not args.no_cache, progress=progress)

    print(f"\n{'Трек':<32} {'BPM':>6} {'Key':>10} {'Camelot':>8} {'Energy':>7}  Drop")
    print("-" * 78)
    for t in tracks:
        a = t.analysis
        if not a:
            continue
        drop = f"{a.drop_time:.1f}s" if a.drop_time is not None else "-"
        print(f"{t.title[:32]:<32} {a.bpm:>6.1f} {a.key:>10} {a.camelot:>8} "
              f"{a.energy_mean:>7.2f}  {drop}")
    return 0


def cmd_mix(args: argparse.Namespace) -> int:
    source = args.folder
    if args.remix:
        remix_dir = args.folder / "_hardstyle"
        logger.info("Ремікс усіх треків у хардстайл перед зведенням…")
        _remix_folder(args.folder, remix_dir, not args.no_cache)
        source = remix_dir

    tracks = library.scan_folder(source)
    if not tracks:
        logger.error("Аудіофайли не знайдено у %s", source)
        return 1

    def progress(done: int, total: int, track) -> None:
        logger.info("Аналіз [%d/%d] %s", done, total, track.title)

    library.analyze_all(tracks, use_cache=not args.no_cache, progress=progress)
    tracks = [t for t in tracks if t.analysis is not None]

    preset = presets.load_preset(args.preset)

    if args.no_plan:
        ordered = tracks
    else:
        ordered = planner.plan_order(tracks)

    def render_progress(msg: str, frac: float) -> None:
        logger.info("Рендер %3.0f%% — %s", frac * 100, msg)

    master, sr = engine.render_mix(ordered, preset, progress=render_progress)
    out = audio_io.save_master(master, sr, args.output)
    logger.info("Збережено: %s (%.1f с)", out, len(master) / sr)
    print(f"\nМікс готовий: {out}")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    query = " ".join(args.query)
    if args.search_only:
        results = youtube.search(query, limit=args.limit)
        if not results:
            print("Нічого не знайдено.")
            return 1
        print(f"\nРезультати для «{query}»:")
        for i, r in enumerate(results, 1):
            mins = r.duration // 60
            print(f"  {i}. {r.title[:60]} — {r.uploader}  ({mins}:{r.duration % 60:02d})")
            print(f"     {r.url}")
        return 0

    def progress(msg: str) -> None:
        logger.info("%s", msg)

    files = youtube.download(query, args.output, progress=progress)
    if not files:
        logger.error("Нічого не завантажено.")
        return 1
    print(f"\nЗавантажено {len(files)} файл(ів) у {args.output}:")
    for f in files:
        print(f"  {f.name}")
    return 0


def _remix_folder(folder: Path, out_dir: Path, use_cache: bool) -> list[Path]:
    """Проаналізувати й реміксувати всі треки теки у хардстайл-версії (WAV)."""
    from .core.remix.hardstyle import RemixSettings, remix_to_file

    tracks = library.scan_folder(folder)
    library.analyze_all(tracks, use_cache=use_cache)
    tracks = [t for t in tracks if t.analysis is not None]

    settings = RemixSettings.load()
    outputs: list[Path] = []
    for i, t in enumerate(tracks, 1):
        logger.info("Ремікс [%d/%d] %s", i, len(tracks), t.title)

        def progress(msg: str, frac: float, title=t.title) -> None:
            logger.info("  %s — %.0f%%", msg, frac * 100)

        outputs.append(remix_to_file(t, out_dir, settings, progress=progress))
    return outputs


def cmd_remix(args: argparse.Namespace) -> int:
    tracks = library.scan_folder(args.folder)
    if not tracks:
        logger.error("Аудіофайли не знайдено у %s", args.folder)
        return 1
    outputs = _remix_folder(args.folder, args.output, not args.no_cache)
    print(f"\nХардстайл-версії ({len(outputs)}) у {args.output}:")
    for o in outputs:
        print(f"  {o.name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="automix", description="Генератор DJ-міксу")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--no-cache", action="store_true", help="ігнорувати кеш аналізу")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="проаналізувати теку і вивести таблицю")
    a.add_argument("folder", type=Path)
    a.set_defaults(func=cmd_analyze)

    m = sub.add_parser("mix", help="згенерувати безперервний мікс")
    m.add_argument("folder", type=Path)
    m.add_argument("-o", "--output", type=Path, default=Path("mix.mp3"))
    m.add_argument("-p", "--preset", default="hardstyle")
    m.add_argument("--no-plan", action="store_true", help="не сортувати, порядок як є")
    m.add_argument("--remix", action="store_true",
                   help="спершу реміксувати всі треки у хардстайл, тоді зводити")
    m.set_defaults(func=cmd_mix)

    r = sub.add_parser("remix", help="перетворити треки теки у хардстайл-версії")
    r.add_argument("folder", type=Path)
    r.add_argument("-o", "--output", type=Path, default=Path("hardstyle_out"))
    r.set_defaults(func=cmd_remix)

    f = sub.add_parser("fetch", help="завантажити трек/плейлист з YouTube (анонімно)")
    f.add_argument("query", nargs="+", help="URL або пошуковий запит «виконавець назва»")
    f.add_argument("-o", "--output", type=Path, default=Path("downloads"))
    f.add_argument("--search-only", action="store_true", help="лише показати кандидатів")
    f.add_argument("-n", "--limit", type=int, default=5, help="к-ть результатів пошуку")
    f.set_defaults(func=cmd_fetch)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
