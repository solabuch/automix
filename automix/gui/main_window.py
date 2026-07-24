"""Головне вікно AutoMix: бібліотека, порядок сету, пресет, генерація міксу."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ..core import presets
from ..core.planner import plan_order
from ..core.track import Track
from .workers import AnalyzeWorker, FetchWorker, RenderWorker

logger = logging.getLogger(__name__)

COLS = ["✓", "Трек", "BPM", "Key", "Camelot", "Energy", "Трив."]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AutoMix — DJ-мікс генератор")
        self.resize(820, 560)

        self.tracks: list[Track] = []
        self._analyze_worker: AnalyzeWorker | None = None
        self._render_worker: RenderWorker | None = None

        self._build_ui()

    # ---------- UI ----------
    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        # Панель завантаження з YouTube (анонімно, лише публічне).
        fetch = QHBoxLayout()
        fetch.addWidget(QLabel("YouTube URL / пошук:"))
        self.edit_fetch = QLineEdit()
        self.edit_fetch.setPlaceholderText("посилання або «виконавець — назва»")
        self.edit_fetch.returnPressed.connect(self.on_fetch)
        fetch.addWidget(self.edit_fetch, 1)
        self.btn_fetch = QPushButton("⬇ Завантажити")
        self.btn_fetch.clicked.connect(self.on_fetch)
        fetch.addWidget(self.btn_fetch)
        root.addLayout(fetch)

        # Верхня панель: тека + пресет + параметри.
        top = QHBoxLayout()
        self.btn_folder = QPushButton("Відкрити теку…")
        self.btn_folder.clicked.connect(self.on_open_folder)
        top.addWidget(self.btn_folder)

        top.addWidget(QLabel("Пресет:"))
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItems(presets.available_presets() or ["hardstyle", "default"])
        self.cmb_preset.currentTextChanged.connect(self._sync_preset_fields)
        top.addWidget(self.cmb_preset)

        top.addWidget(QLabel("Crossfade (біти):"))
        self.spin_cf = QSpinBox()
        self.spin_cf.setRange(1, 128)
        self.spin_cf.setValue(8)
        top.addWidget(self.spin_cf)

        top.addWidget(QLabel("Target BPM (0=авто):"))
        self.spin_bpm = QDoubleSpinBox()
        self.spin_bpm.setRange(0, 220)
        self.spin_bpm.setValue(0)
        top.addWidget(self.spin_bpm)

        top.addStretch()
        root.addLayout(top)

        # Таблиця треків.
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        for c in (0, 2, 3, 4, 5, 6):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        root.addWidget(self.table)

        # Панель дій із порядком.
        actions = QHBoxLayout()
        self.btn_up = QPushButton("↑ Вгору")
        self.btn_up.clicked.connect(lambda: self.move_row(-1))
        self.btn_down = QPushButton("↓ Вниз")
        self.btn_down.clicked.connect(lambda: self.move_row(1))
        self.btn_auto = QPushButton("Авто-порядок")
        self.btn_auto.clicked.connect(self.on_auto_order)
        actions.addWidget(self.btn_up)
        actions.addWidget(self.btn_down)
        actions.addWidget(self.btn_auto)
        actions.addStretch()
        self.chk_remix = QCheckBox("Реміксити у хардстайл")
        self.chk_remix.setToolTip("Demucs + синтез: перетворити треки у хардстайл (повільно на CPU)")
        actions.addWidget(self.chk_remix)
        self.btn_generate = QPushButton("🎛  Згенерувати мікс")
        self.btn_generate.setStyleSheet("font-weight:bold; padding:6px 14px;")
        self.btn_generate.clicked.connect(self.on_generate)
        actions.addWidget(self.btn_generate)
        root.addLayout(actions)

        # Статус + прогрес + play.
        bottom = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setValue(0)
        bottom.addWidget(self.progress, 1)
        self.btn_play = QPushButton("▶ Відкрити результат")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.on_play)
        bottom.addWidget(self.btn_play)
        root.addLayout(bottom)

        self.status = QLabel("Готово. Відкрий теку з треками.")
        root.addWidget(self.status)

        self.setCentralWidget(central)
        self._last_output: str | None = None
        self._sync_preset_fields(self.cmb_preset.currentText())

    def _sync_preset_fields(self, name: str) -> None:
        """Підтягнути дефолти пресету у поля crossfade/target."""
        try:
            p = presets.load_preset(name)
        except FileNotFoundError:
            return
        self.spin_cf.setValue(p.crossfade_beats)

    # ---------- Завантаження з YouTube ----------
    def on_fetch(self) -> None:
        query = self.edit_fetch.text().strip()
        if not query:
            return
        downloads = Path.cwd() / "downloads"
        self.set_busy(True, "Завантаження з YouTube (анонімно)…")
        self._fetch_worker = FetchWorker(query, downloads)
        self._fetch_worker.progress.connect(lambda m: self.status.setText(m))
        self._fetch_worker.finished_ok.connect(self._on_fetch_done)
        self._fetch_worker.failed.connect(self._on_error)
        self._fetch_worker.start()

    def _on_fetch_done(self, folder: str) -> None:
        self.edit_fetch.clear()
        self.status.setText("Завантажено. Аналізую…")
        # Аналізуємо теку downloads (докладаються до вже наявних треків через скан).
        self._start_analyze(Path(folder))

    # ---------- Бібліотека ----------
    def on_open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Оберіть теку з треками")
        if not folder:
            return
        self._start_analyze(Path(folder))

    def _start_analyze(self, folder: Path) -> None:
        self.set_busy(True, "Аналіз треків…")
        self._analyze_worker = AnalyzeWorker(folder)
        self._analyze_worker.progress.connect(self._on_analyze_progress)
        self._analyze_worker.finished_ok.connect(self._on_analyze_done)
        self._analyze_worker.failed.connect(self._on_error)
        self._analyze_worker.start()

    def _on_analyze_progress(self, done: int, total: int, title: str) -> None:
        self.progress.setValue(int(done / max(1, total) * 100))
        self.status.setText(f"Аналіз [{done}/{total}]: {title}")

    def _on_analyze_done(self, tracks: list[Track]) -> None:
        self.tracks = [t for t in tracks if t.analysis is not None]
        self.refresh_table()
        self.set_busy(False, f"Проаналізовано {len(self.tracks)} треків.")

    # ---------- Таблиця ----------
    def refresh_table(self) -> None:
        self.table.setRowCount(len(self.tracks))
        for row, t in enumerate(self.tracks):
            a = t.analysis
            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            chk.setCheckState(Qt.Checked if t.include else Qt.Unchecked)
            self.table.setItem(row, 0, chk)
            self.table.setItem(row, 1, QTableWidgetItem(t.title))
            self.table.setItem(row, 2, QTableWidgetItem(f"{a.bpm:.1f}" if a else "-"))
            self.table.setItem(row, 3, QTableWidgetItem(a.key if a else "-"))
            self.table.setItem(row, 4, QTableWidgetItem(a.camelot if a else "-"))
            self.table.setItem(row, 5, QTableWidgetItem(f"{a.energy_mean:.2f}" if a else "-"))
            self.table.setItem(row, 6, QTableWidgetItem(f"{a.duration:.0f}s" if a else "-"))

    def _sync_includes_from_table(self) -> None:
        for row, t in enumerate(self.tracks):
            item = self.table.item(row, 0)
            if item is not None:
                t.include = item.checkState() == Qt.Checked

    def move_row(self, delta: int) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        new = row + delta
        if not (0 <= new < len(self.tracks)):
            return
        self._sync_includes_from_table()
        self.tracks[row], self.tracks[new] = self.tracks[new], self.tracks[row]
        self.refresh_table()
        self.table.selectRow(new)

    def on_auto_order(self) -> None:
        if not self.tracks:
            return
        self._sync_includes_from_table()
        ordered = plan_order(self.tracks)
        # Виключені треки лишаємо в кінці, щоб не зникали з таблиці.
        excluded = [t for t in self.tracks if t not in ordered]
        self.tracks = ordered + excluded
        self.refresh_table()
        self.status.setText("Порядок оновлено (авто).")

    # ---------- Генерація ----------
    def on_generate(self) -> None:
        self._sync_includes_from_table()
        chosen = [t for t in self.tracks if t.include and t.analysis is not None]
        if len(chosen) < 2:
            QMessageBox.warning(self, "AutoMix", "Потрібно щонайменше 2 треки.")
            return

        out, _ = QFileDialog.getSaveFileName(
            self, "Зберегти мікс", "mix.mp3", "Аудіо (*.mp3 *.wav)"
        )
        if not out:
            return

        preset = presets.load_preset(self.cmb_preset.currentText())
        preset.crossfade_beats = self.spin_cf.value()
        if self.spin_bpm.value() > 0:
            preset.target_bpm = float(self.spin_bpm.value())

        remix = self.chk_remix.isChecked()
        self.set_busy(True, "Ремікс + рендер…" if remix else "Рендер міксу…")
        self._render_worker = RenderWorker(chosen, preset, Path(out), remix=remix)
        self._render_worker.progress.connect(self._on_render_progress)
        self._render_worker.finished_ok.connect(self._on_render_done)
        self._render_worker.failed.connect(self._on_error)
        self._render_worker.start()

    def _on_render_progress(self, msg: str, frac: float) -> None:
        self.progress.setValue(int(frac * 100))
        self.status.setText(f"Рендер: {msg}")

    def _on_render_done(self, path: str) -> None:
        self._last_output = path
        self.btn_play.setEnabled(True)
        self.set_busy(False, f"Готово: {path}")

    def on_play(self) -> None:
        if self._last_output and os.path.exists(self._last_output):
            os.startfile(self._last_output)  # type: ignore[attr-defined]

    # ---------- Утиліти ----------
    def _on_error(self, msg: str) -> None:
        self.set_busy(False, "Помилка.")
        QMessageBox.critical(self, "AutoMix — помилка", msg)

    def set_busy(self, busy: bool, status: str = "") -> None:
        for w in (self.btn_folder, self.btn_generate, self.btn_auto,
                  self.btn_up, self.btn_down, self.btn_fetch):
            w.setEnabled(not busy)
        if not busy:
            self.progress.setValue(0)
        if status:
            self.status.setText(status)
