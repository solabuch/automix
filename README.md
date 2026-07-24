# AutoMix

Десктоп-генератор безперервного стилізованого DJ-міксу з локальних треків.
Аналізує BPM / тональність (Camelot) / енергію, сам вибудовує порядок сету
(з ручним коригуванням) і зводить переходи за жанровим пресетом у безперервний мікс.

## Встановлення

```bash
uv venv --python 3.12
uv pip install librosa "numpy<2.1" scipy soundfile pyyaml PySide6 pytest
uv pip install yt-dlp                                    # завантаження з YouTube
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install demucs                                    # реміксер (stem-розділення)
```

Потрібен **ffmpeg** у PATH (декод mp3/m4a, завантаження, енкод результату).

## Запуск

GUI:
```bash
python -m automix
```

CLI (для розробки/тестів):
```bash
python -m automix.cli fetch "виконавець назва" -o downloads/   # завантажити (анонімно)
python -m automix.cli fetch <URL> --search-only                # лише показати кандидатів
python -m automix.cli analyze <тека>                           # таблиця BPM/key/energy
python -m automix.cli mix <тека> -p hardstyle -o mix.mp3       # безперервний мікс
python -m automix.cli remix <тека> -o hardstyle_out/           # перетворити У хардстайл
python -m automix.cli mix <тека> --remix -o hs_set.mp3         # ремікс + мікс одним махом
```

## Завантаження з YouTube (безпека)

Анонімно, **без Google-акаунту й cookies** — акаунт не задіяний, бан неможливий; лише
публічний контент; rate-limit проти тротлінгу; усе локально в `downloads/`.
**Юридично:** завантаження порушує ToS YouTube незалежно від інструменту. Для приватного
використання. **Не поширювати** ні завантажене, ні похідні ремікси (авторські права).

## Реміксер у хардстайл

`core/remix/` перетворює будь-який трек У хардстайл: Demucs розділяє на стеми → лишаємо
вокал+мелодію → розтяг до 150 BPM → процедурний хардстайл-кік (затюнений у тональність) на
кожен біт + reverse-bass на офбітах + sidechain-памп + bus-сатурація. Далі наявний мікшер
зводить хардстайл-версії у сет. **Якість — рівень «бутлег»**, не реліз. Параметри —
`presets/hardstyle_remix.yaml`. На CPU повільно (~хвилини/трек); GPU (CUDA) підхопиться авто.

## Як воно працює

- `core/analyzer.py` — BPM (librosa), тональність (Krumhansl-Schmuckler → Camelot),
  RMS-енергія, межі інтро/аутро, детекція дропу. Результат кешується в `.automix_cache/`.
- `core/planner.py` — авто-порядок: вартість переходу = BPM + гармонія (Camelot) + енерго-дуга.
  Поважає зафіксовані позиції (`locked_position`).
- `core/presets.py` + `presets/*.yaml` — жанрові правила зведення (не нейронка, а параметри).
- `core/engine.py` — стретч до цільового BPM, обрізка по фразах, beat-aligned crossfade,
  bass-swap на переходах, пік-нормалізація → майстер.

## Пресети

`presets/hardstyle.yaml`, `presets/default.yaml`. Ключі: `crossfade_beats`, `transition`
(`blend` | `cut_on_drop`), `bass_swap`, `target_bpm` (`median`|`first`|число), `max_stretch`.

## Тести

```bash
python -m pytest tests -q
```

## Поза MVP (наступні фази)

- Імпорт зі Spotify / YouTube Music / SoundCloud.
- Відео-візуалізація (формат «Радіо Цибуля»).
- Rubberband для якіснішого стретчу; live real-time пульт.
