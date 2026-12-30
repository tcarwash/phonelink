"""Phonelink Radio — Native Cross-Platform Amateur Radio PTT Client (PySide6).

Launch:
  bash scripts/phonelink_desktop.sh
  # or on Linux / macOS / Windows:
  python -m phonelink.desktop_app
"""
from __future__ import annotations

import base64
import datetime as dt
import math
import sys
import threading
import time

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .air_client import KITTEN_VOICES, PhonelinkAirState, voice_actor_available, voice_actor_ctc_available
from .audio_io import (
    AudioDevice,
    NativeAudioPlayer,
    NativeMicRecorder,
    backend_name,
    list_input_devices,
    list_output_devices,
    play_wav_bytes,
)
from .settings import load_settings, qso_log_path, save_settings

CODEC_LABELS = {
    "voice_actor_ctc": "Voice-Actor Direct IPA (~90 bps, instant ~224x RT)",
    "voice_actor": "Voice-Actor Whisper IPA (~88 bps, best clean WER)",
    "r8_225": "Acoustic r8-stream (225 bps, 320 ms — Noisy Mic / Raw)",
    "r9_150": "Acoustic r9-stream (150 bps, 320 ms — Low-Rate Raw)",
}

BLOCK_CW_CHOICES = {
    "1 CW (~1.0s)": 1,
    "2 CWs (~1.9s)": 2,
    "3 CWs (~2.9s)": 3,
    "4 CWs (~3.8s)": 4,
}

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #11161d;
    color: #f0f6fc;
    font-family: "Sans", "Inter", "Segoe UI", sans-serif;
    font-size: 10pt;
}
QGroupBox {
    background-color: #18202a;
    border: 1px solid #30363d;
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px 10px 8px 10px;
    font-weight: bold;
    color: #79c0ff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    background-color: #18202a;
}
QLabel {
    background-color: transparent;
    color: #f0f6fc;
}
QLabel#MutedLabel {
    color: #9da7b3;
    font-size: 9pt;
}
QLineEdit, QComboBox, QPlainTextEdit, QTableWidget {
    background-color: #0d1117;
    color: #f0f6fc;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 4px 6px;
    selection-background-color: #1f6feb;
    selection-color: #ffffff;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #0d1117;
    color: #f0f6fc;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
    selection-color: #ffffff;
}
QPushButton {
    background-color: #21262d;
    color: #f0f6fc;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 5px 10px;
}
QPushButton:hover {
    background-color: #30363d;
    color: #ffffff;
}
QPushButton:pressed {
    background-color: #1f6feb;
    color: #ffffff;
}
QPushButton:disabled {
    background-color: #161b22;
    color: #6e7681;
}
QPushButton#PttButton {
    background-color: #1f6feb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 12px;
    font-size: 11pt;
    font-weight: bold;
}
QPushButton#PttButton:hover {
    background-color: #388bfd;
}
QPushButton#PttButton[state="tx"] {
    background-color: #da3633;
}
QPushButton#PttButton[state="tx"]:hover {
    background-color: #f85149;
}
QPushButton#PttButton[state="busy"] {
    background-color: #6e7681;
}
QPushButton#ConfirmBtn {
    background-color: #238636;
    color: #ffffff;
    border: none;
    font-weight: bold;
    padding: 5px 12px;
}
QPushButton#ConfirmBtn:hover {
    background-color: #2ea043;
}
QCheckBox {
    background-color: transparent;
    color: #f0f6fc;
    spacing: 6px;
}
QCheckBox:disabled {
    color: #6e7681;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #58a6ff;
}
QHeaderView::section {
    background-color: #21262d;
    color: #f0f6fc;
    border: 1px solid #30363d;
    padding: 4px;
    font-weight: bold;
    font-size: 9pt;
}
QTableWidget {
    gridline-color: #21262d;
}
QPlainTextEdit#LogBox {
    font-family: "Monospace", "DejaVu Sans Mono", monospace;
    font-size: 9pt;
    color: #8b949e;
}
"""


class VUMeterWidget(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.rms = 0.0
        self.peak = 0.0
        self.setMinimumHeight(20)
        self.setMaximumHeight(20)

    def set_levels(self, rms: float, peak: float) -> None:
        self.rms = rms
        self.peak = peak
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        w = self.width()
        h = self.height()
        p.fillRect(0, 0, w, h, QColor("#0d1117"))
        p.setPen(QPen(QColor("#30363d")))
        p.drawRect(0, 0, w - 1, h - 1)

        db = 20.0 * math.log10(max(self.rms, 1e-5))
        frac = max(0.0, min(1.0, (db + 55.0) / 55.0))
        pfrac = max(0.0, min(1.0, (20.0 * math.log10(max(self.peak, 1e-5)) + 55.0) / 55.0))
        color = "#2ea043" if pfrac < 0.8 else ("#d29922" if pfrac < 0.95 else "#f85149")
        bw = int((w - 2) * frac)
        if bw > 0:
            p.fillRect(1, 1, bw, h - 2, QColor(color))
        if pfrac > 0.02:
            px = int(1 + (w - 3) * pfrac)
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawLine(px, 1, px, h - 2)
        p.end()


class _Bridge(QObject):
    encode_done = Signal(object, object, bool)
    audition_done = Signal(str, str)


class PhonelinkDesktopApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Phonelink Radio — Ultra-Low-Bitrate Amateur Voice Client")
        self.resize(1100, 880)
        self.setStyleSheet(DARK_QSS)

        self.cfg = load_settings()
        self.bridge = _Bridge()
        self.bridge.encode_done.connect(self._on_encode_done)
        self.bridge.audition_done.connect(self._on_audition_done)

        self.player = NativeAudioPlayer(sample_rate=16000, gain=float(self.cfg.get("rx_gain", 1.0)))
        self.state = PhonelinkAirState(
            on_rx_pcm=self._on_live_rx_pcm,
            on_rx_stream_end=self._on_live_rx_end,
            warmup_voice_actor=True,
            enable_qso_log=True,
        )
        self.in_devs: list[AudioDevice] = []
        self.tap_devs: list[AudioDevice] = []
        self.out_devs: list[AudioDevice] = []
        self._label_to_codec: dict[str, str] = {}
        self.recorder: NativeMicRecorder | None = None
        self.recording = False
        self.streaming_tx_active = False
        self.mic_testing = False
        self.rec_t0 = 0.0
        self.vu_rms = 0.0
        self.vu_peak = 0.0
        self.rx_active_until = 0.0
        self.seen_rx_ids: set[int] = set()
        self.rx_wavs: dict[int, bytes] = {}
        self._busy = False

        self._build_ui()
        self._refresh_audio_devices(apply_saved=True)
        self._apply_saved_state()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh_status_loop)
        self.timer.start(120)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(12, 10, 12, 10)
        root_lay.setSpacing(8)

        # --- Header Status Bar ---
        hdr = QHBoxLayout()
        title = QLabel("Phonelink Radio")
        title.setStyleSheet("font-size: 15pt; font-weight: bold; color: #e6edf3;")
        hdr.addWidget(title)

        self.utc_lbl = QLabel("UTC 00:00:00")
        self.utc_lbl.setStyleSheet(
            "background-color: #161b22; color: #8b949e; padding: 3px 8px; "
            "border-radius: 4px; font-family: Monospace; font-weight: bold;"
        )
        hdr.addSpacing(8)
        hdr.addWidget(self.utc_lbl)

        self.tx_lamp = QLabel("TX")
        self.tx_lamp.setStyleSheet(
            "background-color: #21262d; color: #6e7681; padding: 3px 8px; "
            "border-radius: 4px; font-weight: bold; font-size: 9pt;"
        )
        hdr.addWidget(self.tx_lamp)

        self.rx_lamp = QLabel("RX")
        self.rx_lamp.setStyleSheet(
            "background-color: #21262d; color: #6e7681; padding: 3px 8px; "
            "border-radius: 4px; font-weight: bold; font-size: 9pt;"
        )
        hdr.addWidget(self.rx_lamp)

        self.heard_lbl = QLabel("")
        self.heard_lbl.setObjectName("MutedLabel")
        hdr.addWidget(self.heard_lbl)
        hdr.addStretch()

        self.badge_lbl = QLabel("LOOPBACK DRY-RUN")
        self.badge_lbl.setStyleSheet(
            "background-color: #1f3a5f; color: #79c0ff; padding: 3px 10px; "
            "border-radius: 4px; font-weight: bold; font-size: 9pt;"
        )
        hdr.addWidget(self.badge_lbl)
        root_lay.addLayout(hdr)

        # --- Row 1: Audio Hardware & Soft-RX Tap ---
        af = QGroupBox(f"1. Audio Hardware && Soft-RX Tap ({backend_name()})")
        af_lay = QVBoxLayout(af)

        row_a = QHBoxLayout()
        row_a.addWidget(QLabel("Operator Mic:"))
        self.in_cb = QComboBox()
        self.in_cb.setMinimumWidth(240)
        row_a.addWidget(self.in_cb, 1)

        row_a.addSpacing(8)
        row_a.addWidget(QLabel("Speaker Out:"))
        self.out_cb = QComboBox()
        self.out_cb.setMinimumWidth(220)
        self.out_cb.currentTextChanged.connect(lambda _t: self.player.set_device(self._selected_out_id()))
        row_a.addWidget(self.out_cb, 1)

        row_a.addSpacing(8)
        lbl_vol = QLabel("RX Vol:")
        lbl_vol.setObjectName("MutedLabel")
        row_a.addWidget(lbl_vol)
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 150)
        self.vol_slider.setValue(int(round(float(self.cfg.get("rx_gain", 1.0)) * 100)))
        self.vol_slider.setFixedWidth(90)
        self.vol_slider.valueChanged.connect(lambda v: self.player.set_gain(float(v) / 100.0))
        row_a.addWidget(self.vol_slider)

        ref_btn = QPushButton("Refresh")
        ref_btn.clicked.connect(lambda: self._refresh_audio_devices(apply_saved=False))
        row_a.addWidget(ref_btn)
        af_lay.addLayout(row_a)

        row_vu = QHBoxLayout()
        self.mic_test_btn = QPushButton("Test Mic Level")
        self.mic_test_btn.clicked.connect(self._toggle_mic_test)
        row_vu.addWidget(self.mic_test_btn)
        row_vu.addWidget(QLabel("Mic VU:"))
        self.vu_widget = VUMeterWidget()
        row_vu.addWidget(self.vu_widget, 1)
        self.vu_txt = QLabel("— dBFS")
        self.vu_txt.setObjectName("MutedLabel")
        self.vu_txt.setMinimumWidth(110)
        row_vu.addWidget(self.vu_txt)
        af_lay.addLayout(row_vu)

        row_tap = QHBoxLayout()
        st0 = self.state.status_dict()
        self.soft_rx_chk = QCheckBox("Soft-RX Turbo Tap (read-only 12 kHz radio RX rescue)")
        self.soft_rx_chk.toggled.connect(self._toggle_soft_rx)
        row_tap.addWidget(self.soft_rx_chk)
        lbl_tap = QLabel("RX Radio Source:")
        lbl_tap.setObjectName("MutedLabel")
        row_tap.addSpacing(8)
        row_tap.addWidget(lbl_tap)
        self.tap_cb = QComboBox()
        self.tap_cb.setMinimumWidth(220)
        row_tap.addWidget(self.tap_cb, 1)
        tap_note = (
            f"Ready (priors D={st0['soft_rx_priors']})" if st0["soft_rx_available"]
            else "Optional: set DATA2G_ROOT"
        )
        self.tap_status_lbl = QLabel(tap_note)
        self.tap_status_lbl.setObjectName("MutedLabel")
        row_tap.addWidget(self.tap_status_lbl)
        if not st0["soft_rx_available"]:
            self.soft_rx_chk.setEnabled(False)
        af_lay.addLayout(row_tap)
        root_lay.addWidget(af)

        # --- Row 2: Two Columns ---
        mid = QHBoxLayout()

        # Left: Station & Data2G
        tf = QGroupBox("2. Station && Data2G v1.0 KISS (PHONELINK)")
        tg = QGridLayout(tf)

        def _mlbl(text: str) -> QLabel:
            l = QLabel(text)
            l.setObjectName("MutedLabel")
            return l

        tg.addWidget(_mlbl("Transport Mode:"), 0, 0)
        self.tr_cb = QComboBox()
        self.tr_cb.addItems(["loopback", "data2g"])
        self.tr_cb.setCurrentText(str(self.cfg.get("transport", "loopback")))
        tg.addWidget(self.tr_cb, 0, 1)

        tg.addWidget(_mlbl("My Callsign (FROM):"), 1, 0)
        self.call_edit = QLineEdit(str(self.cfg.get("from_call", "N0CALL")))
        tg.addWidget(self.call_edit, 1, 1)

        tg.addWidget(_mlbl("Data2G Submode:"), 2, 0)
        self.mode_cb = QComboBox()
        self.mode_cb.addItems(list(self.state.transport.modes.keys()))
        self.mode_cb.setCurrentText(str(self.cfg.get("mode", "n10-qpsk-r1/3")))
        tg.addWidget(self.mode_cb, 2, 1)

        self.dup_chk = QCheckBox("DUP Control (+3 dB ctrl)")
        self.dup_chk.setChecked(bool(self.cfg.get("dup_ctrl", False)))
        tg.addWidget(self.dup_chk, 3, 0, 1, 2)

        tg.addWidget(_mlbl("Loopback Loss %:"), 4, 0)
        loss_row = QHBoxLayout()
        init_loss = int(round(float(self.cfg.get("loopback_loss", 0.0)) * 100))
        self.loss_slider = QSlider(Qt.Orientation.Horizontal)
        self.loss_slider.setRange(0, 60)
        self.loss_slider.setValue(init_loss)
        self.loss_lbl = QLabel(f"{init_loss}%")
        self.loss_lbl.setMinimumWidth(36)
        self.loss_slider.valueChanged.connect(lambda v: self.loss_lbl.setText(f"{v}%"))
        loss_row.addWidget(self.loss_slider, 1)
        loss_row.addWidget(self.loss_lbl)
        tg.addLayout(loss_row, 4, 1)

        tg.addWidget(_mlbl("Data2G Host/Cmd/KISS:"), 5, 0)
        hc_row = QHBoxLayout()
        self.host_edit = QLineEdit(str(self.cfg.get("d2g_host", "127.0.0.1")))
        self.cmd_edit = QLineEdit(str(self.cfg.get("d2g_cmd_port", 8300)))
        self.cmd_edit.setFixedWidth(58)
        self.kiss_edit = QLineEdit(str(self.cfg.get("d2g_kiss_port", 8100)))
        self.kiss_edit.setFixedWidth(58)
        hc_row.addWidget(self.host_edit, 1)
        hc_row.addWidget(self.cmd_edit)
        hc_row.addWidget(self.kiss_edit)
        tg.addLayout(hc_row, 5, 1)

        apply_btn = QPushButton("Apply / Connect && Save Settings")
        apply_btn.clicked.connect(self._apply_config)
        tg.addWidget(apply_btn, 6, 0, 1, 2)
        tg.setColumnStretch(1, 1)
        mid.addWidget(tf, 1)

        # Right: Codec, Voice Packs & PTT
        pf = QGroupBox("3. Voice Codec, Streaming && Push-To-Talk")
        pg = QGridLayout(pf)

        pg.addWidget(_mlbl("TX Codec:"), 0, 0)
        self.codec_cb = QComboBox()
        pg.addWidget(self.codec_cb, 0, 1)
        self._refresh_codec_choices()

        pg.addWidget(_mlbl("RX Voice Pack (OOB):"), 1, 0)
        vrow = QHBoxLayout()
        self.voice_cb = QComboBox()
        self.voice_cb.addItems(list(KITTEN_VOICES.keys()))
        self.voice_cb.setCurrentText(str(self.cfg.get("default_voice", "Jasper")))
        self.voice_cb.currentTextChanged.connect(self._on_voice_selected)
        vrow.addWidget(self.voice_cb, 1)
        self.audition_btn = QPushButton("Audition")
        self.audition_btn.clicked.connect(self._audition_voice)
        if not voice_actor_available():
            self.audition_btn.setEnabled(False)
        vrow.addWidget(self.audition_btn)
        pg.addLayout(vrow, 1, 1)

        pg.addWidget(_mlbl("Call→Voice (W1AW=Bruno):"), 2, 0)
        saved_map = self.cfg.get("call_voice_map") or {}
        map_str = ", ".join(f"{k}={v}" for k, v in saved_map.items()) if isinstance(saved_map, dict) else ""
        self.map_edit = QLineEdit(map_str)
        pg.addWidget(self.map_edit, 2, 1)

        srow = QHBoxLayout()
        self.live_tx_chk = QCheckBox("Live Stream TX (phrase / frame)")
        self.live_tx_chk.setChecked(bool(self.cfg.get("live_tx", True)))
        self.live_tx_chk.toggled.connect(self._on_live_tx_toggle)
        srow.addWidget(self.live_tx_chk)
        srow.addWidget(_mlbl("Block:"))
        self.block_cb = QComboBox()
        self.block_cb.addItems(list(BLOCK_CW_CHOICES.keys()))
        saved_cws = int(self.cfg.get("block_cws", 2))
        init_blk = next((k for k, v in BLOCK_CW_CHOICES.items() if v == saved_cws), "2 CWs (~1.9s)")
        self.block_cb.setCurrentText(init_blk)
        srow.addWidget(self.block_cb)
        srow.addWidget(_mlbl("TOT:"))
        self.tot_cb = QComboBox()
        self.tot_cb.addItems(["30s", "60s", "120s", "180s"])
        self.tot_cb.setCurrentText(f"{int(self.cfg.get('tx_timeout_s', 60))}s")
        srow.addWidget(self.tot_cb)
        pg.addLayout(srow, 3, 0, 1, 2)

        opts = QHBoxLayout()
        self.preview_chk = QCheckBox("Preview TX")
        self.preview_chk.setChecked(bool(self.cfg.get("preview_tx", False)))
        self.preview_chk.toggled.connect(self._on_preview_toggle)
        self.autoplay_chk = QCheckBox("Auto-play RX")
        self.autoplay_chk.setChecked(bool(self.cfg.get("autoplay_rx", True)))
        self.nato_chk = QCheckBox("NATO prompt")
        self.nato_chk.setChecked(bool(self.cfg.get("nato_prompt", True)))
        self.hold_ptt_chk = QCheckBox("Hold-to-Talk")
        self.hold_ptt_chk.setChecked(bool(self.cfg.get("ptt_hold_mode", False)))
        self.hold_ptt_chk.toggled.connect(self._update_ptt_mode)
        opts.addWidget(self.preview_chk)
        opts.addWidget(self.autoplay_chk)
        opts.addWidget(self.nato_chk)
        opts.addWidget(self.hold_ptt_chk)
        opts.addStretch()
        pg.addLayout(opts, 4, 0, 1, 2)

        self.ptt_btn = QPushButton("CLICK OR PRESS SPACEBAR TO TALK (STREAMING PTT)")
        self.ptt_btn.setObjectName("PttButton")
        self.ptt_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ptt_btn.pressed.connect(self._on_ptt_pressed)
        self.ptt_btn.released.connect(self._on_ptt_released)
        pg.addWidget(self.ptt_btn, 5, 0, 1, 2)
        self._update_ptt_mode()

        self.tx_status = QLabel("Idle. Ready to stream Voice-Actor (~88 bps) or Acoustic (225 bps).")
        self.tx_status.setObjectName("MutedLabel")
        self.tx_status.setWordWrap(True)
        pg.addWidget(self.tx_status, 6, 0, 1, 2)

        # Preview confirmation box
        self.prev_widget = QWidget()
        prev_lay = QVBoxLayout(self.prev_widget)
        prev_lay.setContentsMargins(0, 4, 0, 0)
        self.prev_lbl = QLabel("")
        self.prev_lbl.setWordWrap(True)
        self.prev_lbl.setStyleSheet(
            "background-color: #2d2310; color: #f2cc60; padding: 6px 8px; border-radius: 4px; font-size: 9pt;"
        )
        prev_lay.addWidget(self.prev_lbl)
        pbtns = QHBoxLayout()
        confirm_btn = QPushButton("Transmit Now")
        confirm_btn.setObjectName("ConfirmBtn")
        confirm_btn.clicked.connect(self._confirm_tx)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self._cancel_preview)
        pbtns.addWidget(confirm_btn)
        pbtns.addWidget(cancel_btn)
        pbtns.addStretch()
        prev_lay.addLayout(pbtns)
        self.prev_widget.hide()
        pg.addWidget(self.prev_widget, 7, 0, 1, 2)
        pg.setColumnStretch(1, 1)
        mid.addWidget(pf, 1)
        root_lay.addLayout(mid)

        # --- Row 3: Received Overs ---
        rf = QGroupBox(f"4. Received Overs (QSO log: {qso_log_path()})")
        rf_lay = QHBoxLayout(rf)
        heads = ["#", "UTC", "FROM", "Codec / Mode", "SNR", "Pkts", "Infill", "RX Voice", "Decode"]
        self.rx_table = QTableWidget(0, len(heads))
        self.rx_table.setHorizontalHeaderLabels(heads)
        self.rx_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.rx_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.rx_table.verticalHeader().setVisible(False)
        widths = [36, 68, 86, 220, 68, 66, 58, 170, 68]
        for i, w in enumerate(widths):
            self.rx_table.setColumnWidth(i, w)
        self.rx_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        rf_lay.addWidget(self.rx_table, 1)

        rbtns = QVBoxLayout()
        b_rep = QPushButton("Replay Selected")
        b_rep.clicked.connect(self._replay_selected)
        b_lat = QPushButton("Replay Latest")
        b_lat.clicked.connect(self._replay_latest)
        b_sav = QPushButton("Save WAV...")
        b_sav.clicked.connect(self._save_selected_wav)
        rbtns.addWidget(b_rep)
        rbtns.addWidget(b_lat)
        rbtns.addSpacing(8)
        rbtns.addWidget(b_sav)
        rbtns.addStretch()
        rf_lay.addLayout(rbtns)
        root_lay.addWidget(rf, 1)

        # --- Row 4: Event Log ---
        lf = QGroupBox("Data2G / Transport Event Log")
        lf_lay = QVBoxLayout(lf)
        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("LogBox")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(110)
        lf_lay.addWidget(self.log_box)
        root_lay.addWidget(lf)

        # Spacebar shortcut for toggle PTT
        self._space_sc = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self._space_sc.activated.connect(self._on_space)

    def _set_ptt_style(self, state: str, text: str) -> None:
        self.ptt_btn.setText(text)
        self.ptt_btn.setProperty("state", state)
        self.ptt_btn.style().unpolish(self.ptt_btn)
        self.ptt_btn.style().polish(self.ptt_btn)

    def _update_ptt_mode(self) -> None:
        if not self.recording and not self._busy:
            if self.hold_ptt_chk.isChecked():
                self._set_ptt_style("idle", "PRESS AND HOLD TO TALK (HOLD-TO-TALK PTT)")
            else:
                self._set_ptt_style("idle", "CLICK OR PRESS SPACEBAR TO TALK (STREAMING PTT)")

    def _on_ptt_pressed(self) -> None:
        if self.hold_ptt_chk.isChecked():
            self._start_ptt()
        else:
            self._toggle_ptt()

    def _on_ptt_released(self) -> None:
        if self.hold_ptt_chk.isChecked():
            self._stop_ptt()

    def _on_space(self) -> None:
        if isinstance(self.focusWidget(), QLineEdit):
            return
        if not self.hold_ptt_chk.isChecked():
            self._toggle_ptt()

    def _apply_saved_state(self) -> None:
        cfg = {
            "transport": self.cfg.get("transport", "loopback"),
            "from_call": self.call_edit.text(),
            "mode": self.mode_cb.currentText(),
            "dup_ctrl": bool(self.dup_chk.isChecked()),
            "loopback_loss": self.loss_slider.value() / 100.0,
            "default_voice": self.voice_cb.currentText(),
            "call_voice_map": self._parse_call_map(),
            "stream_block_cws": BLOCK_CW_CHOICES.get(self.block_cb.currentText(), 2),
            "d2g_host": self.host_edit.text(),
            "d2g_cmd_port": int(self.cmd_edit.text() or 8300),
            "d2g_kiss_port": int(self.kiss_edit.text() or 8100),
        }
        try:
            self.state.configure(cfg)
        except Exception:
            self.tr_cb.setCurrentText("loopback")
            cfg["transport"] = "loopback"
            self.state.configure(cfg)
            self.state._log("INFO", "Data2G not running at startup — started in Loopback Dry-Run")

    def _parse_call_map(self) -> dict[str, str]:
        cmap = {}
        for part in self.map_edit.text().split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() and v.strip():
                    cmap[k.strip().upper()] = v.strip()
        return cmap

    def _save_current_settings(self) -> None:
        try:
            tot_s = int(self.tot_cb.currentText().rstrip("s"))
        except Exception:
            tot_s = 60
        save_settings({
            "from_call": self.call_edit.text().strip().upper() or "N0CALL",
            "transport": self.tr_cb.currentText(),
            "d2g_host": self.host_edit.text().strip() or "127.0.0.1",
            "d2g_cmd_port": int(self.cmd_edit.text() or 8300),
            "d2g_kiss_port": int(self.kiss_edit.text() or 8100),
            "mode": self.mode_cb.currentText(),
            "dup_ctrl": bool(self.dup_chk.isChecked()),
            "loopback_loss": self.loss_slider.value() / 100.0,
            "codec": self._label_to_codec.get(self.codec_cb.currentText(), "voice_actor"),
            "live_tx": bool(self.live_tx_chk.isChecked()),
            "block_cws": BLOCK_CW_CHOICES.get(self.block_cb.currentText(), 2),
            "preview_tx": bool(self.preview_chk.isChecked()),
            "autoplay_rx": bool(self.autoplay_chk.isChecked()),
            "nato_prompt": bool(self.nato_chk.isChecked()),
            "ptt_hold_mode": bool(self.hold_ptt_chk.isChecked()),
            "tx_timeout_s": tot_s,
            "rx_gain": self.vol_slider.value() / 100.0,
            "default_voice": self.voice_cb.currentText(),
            "call_voice_map": self._parse_call_map(),
            "input_device_label": self.in_cb.currentText(),
            "output_device_label": self.out_cb.currentText(),
            "tap_device_label": self.tap_cb.currentText(),
            "soft_rx_enabled": bool(self.soft_rx_chk.isChecked()),
        })

    def _on_live_tx_toggle(self, checked: bool) -> None:
        if checked:
            self.preview_chk.setChecked(False)

    def _on_preview_toggle(self, checked: bool) -> None:
        if checked:
            self.live_tx_chk.setChecked(False)

    def _on_voice_selected(self, vname: str) -> None:
        if vname:
            self.state.default_voice = vname
            self._save_current_settings()
            self.tx_status.setText(f"RX voice pack set to '{vname}'.")

    def _on_live_rx_pcm(self, pcm_int16) -> None:
        self.rx_active_until = time.monotonic() + 1.0
        if self.autoplay_chk.isChecked():
            self.player.write(pcm_int16)

    def _on_live_rx_end(self) -> None:
        self.player.finish_utterance()

    def _audition_voice(self) -> None:
        vname = self.voice_cb.currentText()
        self.audition_btn.setEnabled(False)
        self.tx_status.setText(f"Auditioning voice pack '{vname}'...")

        def _worker() -> None:
            try:
                wav = self.state.audition_voice(vname)
                play_wav_bytes(wav, self._selected_out_id())
                self.bridge.audition_done.emit(f"Playing voice pack '{vname}' (1 KB OOB).", "")
            except Exception as e:
                self.bridge.audition_done.emit("", str(e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_audition_done(self, ok_msg: str, err_msg: str) -> None:
        self.audition_btn.setEnabled(True)
        if err_msg:
            QMessageBox.critical(self, "Voice Pack Error", err_msg)
        else:
            self.tx_status.setText(ok_msg)

    def _refresh_codec_choices(self) -> None:
        self.state.refresh_codecs()
        keys = (
            (["voice_actor_ctc"] if voice_actor_ctc_available() else [])
            + (["voice_actor"] if voice_actor_available() else [])
            + list(self.state.codec_by_key.keys())
        )
        vals = [CODEC_LABELS.get(k, k) for k in keys] or ["(No codec checkpoints in ./models/)"]
        self._label_to_codec = dict(zip(vals, keys))
        prev = self.codec_cb.currentText()
        self.codec_cb.clear()
        self.codec_cb.addItems(vals)
        saved_codec = str(self.cfg.get("codec", "voice_actor"))
        saved_lbl = CODEC_LABELS.get(saved_codec)
        if saved_lbl and saved_lbl in vals and not prev:
            self.codec_cb.setCurrentText(saved_lbl)
        elif prev in vals:
            self.codec_cb.setCurrentText(prev)
        else:
            self.codec_cb.setCurrentIndex(0)

    def _refresh_audio_devices(self, *, apply_saved: bool = False) -> None:
        self.in_devs = list_input_devices(include_monitors=False)
        self.tap_devs = list_input_devices(include_monitors=True)
        self.out_devs = list_output_devices()
        in_labels = [d.label for d in self.in_devs] or ["(No input mic found)"]
        tap_labels = [d.label for d in self.tap_devs] or ["(No audio sources found)"]
        out_labels = [d.label for d in self.out_devs] or ["(Default output)"]

        prev_in, prev_tap, prev_out = self.in_cb.currentText(), self.tap_cb.currentText(), self.out_cb.currentText()
        self.in_cb.clear()
        self.in_cb.addItems(in_labels)
        self.tap_cb.clear()
        self.tap_cb.addItems(tap_labels)
        self.out_cb.clear()
        self.out_cb.addItems(out_labels)

        if apply_saved:
            if self.cfg.get("input_device_label") in in_labels:
                self.in_cb.setCurrentText(self.cfg["input_device_label"])
            if self.cfg.get("output_device_label") in out_labels:
                self.out_cb.setCurrentText(self.cfg["output_device_label"])
            if self.cfg.get("tap_device_label") in tap_labels:
                self.tap_cb.setCurrentText(self.cfg["tap_device_label"])
        else:
            if prev_in in in_labels:
                self.in_cb.setCurrentText(prev_in)
            if prev_tap in tap_labels:
                self.tap_cb.setCurrentText(prev_tap)
            if prev_out in out_labels:
                self.out_cb.setCurrentText(prev_out)

        if self.in_cb.currentText() not in in_labels:
            pref = next((d.label for d in self.in_devs if any(k in d.label.lower() for k in ("mic", "headset", "usb"))), in_labels[0])
            self.in_cb.setCurrentText(pref)
        if self.tap_cb.currentText() not in tap_labels:
            pref = next((d.label for d in self.tap_devs if any(k in d.label.lower() for k in ("rx", "codec", "rig", "sdr", "radio"))), tap_labels[0])
            self.tap_cb.setCurrentText(pref)
        self.player.set_device(self._selected_out_id())

    def _selected_in_id(self) -> str | None:
        lbl = self.in_cb.currentText()
        return next((d.id for d in self.in_devs if d.label == lbl), None)

    def _selected_tap_id(self) -> str | None:
        lbl = self.tap_cb.currentText()
        return next((d.id for d in self.tap_devs if d.label == lbl), None)

    def _selected_out_id(self) -> str | None:
        lbl = self.out_cb.currentText()
        return next((d.id for d in self.out_devs if d.label == lbl), None)

    def _toggle_soft_rx(self, want: bool) -> None:
        try:
            self.state.configure_soft_rx(want, self._selected_tap_id())
            self.tap_status_lbl.setText("ACTIVE (12 kHz Turbo-JSCD)" if want else "Stopped")
            self._save_current_settings()
        except Exception as e:
            self.soft_rx_chk.blockSignals(True)
            self.soft_rx_chk.setChecked(False)
            self.soft_rx_chk.blockSignals(False)
            self.tap_status_lbl.setText("Error")
            QMessageBox.critical(self, "Soft-RX Tap Error", str(e))

    def _on_vu(self, rms: float, peak: float) -> None:
        self.vu_rms = rms
        self.vu_peak = peak

    def _toggle_mic_test(self) -> None:
        if self.recording:
            return
        if not self.mic_testing:
            try:
                self.recorder = NativeMicRecorder(self._selected_in_id(), on_level=self._on_vu)
                self.recorder.start(capture=False)
                self.mic_testing = True
                self.mic_test_btn.setText("Stop Mic Test")
                self.tx_status.setText(f"Testing mic: {self.in_cb.currentText()} — speak and watch the VU bar!")
            except Exception as e:
                QMessageBox.critical(self, "Mic Error", str(e))
        else:
            if self.recorder:
                self.recorder.stop()
                self.recorder = None
            self.mic_testing = False
            self.vu_rms = self.vu_peak = 0.0
            self.mic_test_btn.setText("Test Mic Level")
            self.tx_status.setText("Mic test stopped.")

    def _toggle_ptt(self) -> None:
        if self.recording:
            self._stop_ptt()
        else:
            self._start_ptt()

    def _start_ptt(self) -> None:
        if self._busy or self.recording:
            return
        if self.mic_testing:
            self._toggle_mic_test()
        codec = self._label_to_codec.get(self.codec_cb.currentText(), "voice_actor")
        self._cancel_preview()
        self.player.set_device(self._selected_out_id())
        try:
            live_tx = bool(self.live_tx_chk.isChecked()) and not bool(self.preview_chk.isChecked())
            block_cws = BLOCK_CW_CHOICES.get(self.block_cb.currentText(), 2)
            nato = bool(self.nato_chk.isChecked())
            self.state.start_stream_tx(codec, live_tx=live_tx, block_cws=block_cws, nato=nato)
            self.streaming_tx_active = True
            self.recorder = NativeMicRecorder(
                self._selected_in_id(), on_level=self._on_vu, on_pcm=self.state.push_stream_tx_pcm,
            )
            self.recorder.start(capture=True)
            self.recording = True
            self.rec_t0 = time.monotonic()
            lbl = (
                "RELEASE TO STOP STREAMING" if self.hold_ptt_chk.isChecked()
                else ("STREAMING LIVE... PRESS SPACEBAR TO STOP" if live_tx else "RECORDING... CLICK OR PRESS SPACEBAR TO STOP")
            )
            self._set_ptt_style("tx", lbl)
            self.tx_status.setText(f"Streaming ({codec}) from {self.in_cb.currentText()}...")
        except Exception as e:
            self.state.cancel_stream_tx()
            self.streaming_tx_active = False
            QMessageBox.critical(self, "Mic Capture Error", str(e))

    def _stop_ptt(self, *, tot_triggered: bool = False) -> None:
        if not self.recording:
            return
        self.recording = False
        self.ptt_btn.setEnabled(False)
        self._set_ptt_style("busy", "FLUSHING FINAL PHRASE / TAIL...")
        if self.recorder:
            self.recorder.stop()
            self.recorder = None
        self.vu_rms = self.vu_peak = 0.0
        self._busy = True
        self.streaming_tx_active = False

        def _finish_worker() -> None:
            try:
                info = self.state.finish_stream_tx()
                self.bridge.encode_done.emit(info, None, tot_triggered)
            except Exception as e:
                self.bridge.encode_done.emit(None, str(e), tot_triggered)

        threading.Thread(target=_finish_worker, daemon=True).start()

    def _on_encode_done(self, info: dict | None, err: str | None, tot_triggered: bool) -> None:
        self._busy = False
        self.ptt_btn.setEnabled(True)
        self._update_ptt_mode()
        tot_note = " [TX TIME-OUT TIMER REACHED]" if tot_triggered else ""
        if err:
            self.tx_status.setText(f"Error: {err}{tot_note}")
            return
        assert info is not None
        if not info.get("transmitted"):
            lines = []
            if "text" in info:
                warn = "  [LOW TX CONFIDENCE!]" if info.get("min_prob", 1.0) < 0.35 else ""
                lines.append(f"Heard: \"{info['text']}\" (mean={info['mean_prob']}, min={info['min_prob']}){warn}")
            lines.append(
                f"{info['codec']}: {info['dur_s']}s -> {info['n_pkts']} KISS pkts "
                f"({info['wire_bytes']} B = {info['wire_bps']} bps, flush {info['enc_ms']} ms)"
            )
            self.prev_lbl.setText("\n".join(lines))
            self.prev_widget.show()
            self.tx_status.setText(f"Ready — click 'Transmit Now' to send or 'Cancel'.{tot_note}")
        else:
            blk_s = f"{info['blocks']} phr/blks, " if info.get("blocks") else ""
            txt_s = f' — "{info["text"][:80]}"' if info.get("text") else ""
            self.tx_status.setText(
                f"Sent {blk_s}{info['n_pkts']} pkts ({info['wire_bytes']} B, {info['wire_bps']} bps, flush {info['enc_ms']} ms){txt_s}{tot_note}"
            )

    def _confirm_tx(self) -> None:
        self._cancel_preview()
        try:
            info = self.state.confirm_tx()
            self.tx_status.setText(f"Transmitted {info['n_pkts']} pkts ({info['wire_bytes']} B, {info['wire_bps']} bps).")
        except Exception as e:
            QMessageBox.critical(self, "TX Error", str(e))

    def _cancel_preview(self) -> None:
        self.prev_widget.hide()

    def _apply_config(self) -> None:
        try:
            self.state.configure({
                "transport": self.tr_cb.currentText(),
                "from_call": self.call_edit.text(),
                "mode": self.mode_cb.currentText(),
                "dup_ctrl": bool(self.dup_chk.isChecked()),
                "loopback_loss": self.loss_slider.value() / 100.0,
                "default_voice": self.voice_cb.currentText(),
                "call_voice_map": self._parse_call_map(),
                "stream_block_cws": BLOCK_CW_CHOICES.get(self.block_cb.currentText(), 2),
                "d2g_host": self.host_edit.text(),
                "d2g_cmd_port": int(self.cmd_edit.text() or 8300),
                "d2g_kiss_port": int(self.kiss_edit.text() or 8100),
            })
            cur_mode = self.mode_cb.currentText()
            self.mode_cb.clear()
            self.mode_cb.addItems(list(self.state.transport.modes.keys()))
            self.mode_cb.setCurrentText(cur_mode)
            self._save_current_settings()
        except Exception as e:
            QMessageBox.critical(self, "Transport Error", str(e))

    def _selected_rx_id(self) -> int | None:
        row = self.rx_table.currentRow()
        if row < 0:
            return None
        it = self.rx_table.item(row, 0)
        return int(it.text()) if it else None

    def _replay_selected(self) -> None:
        iid = self._selected_rx_id()
        if iid is not None and iid in self.rx_wavs:
            play_wav_bytes(self.rx_wavs[iid], self._selected_out_id())

    def _replay_latest(self) -> None:
        if self.rx_wavs:
            iid = max(self.rx_wavs)
            play_wav_bytes(self.rx_wavs[iid], self._selected_out_id())

    def _save_selected_wav(self) -> None:
        iid = self._selected_rx_id()
        if iid is None and self.rx_wavs:
            iid = max(self.rx_wavs)
        if iid is None or iid not in self.rx_wavs:
            QMessageBox.information(self, "Save WAV", "No received audio to save yet.")
            return
        fname, _ = QFileDialog.getSaveFileName(
            self, "Save Received Audio", f"phonelink_rx_{iid}.wav", "WAV Audio (*.wav)"
        )
        if fname:
            with open(fname, "wb") as f:
                f.write(self.rx_wavs[iid])
            self.tx_status.setText(f"Saved RX #{iid} to {fname}")

    def _refresh_status_loop(self) -> None:
        self.vu_widget.set_levels(self.vu_rms, self.vu_peak)
        db = 20.0 * math.log10(max(self.vu_rms, 1e-5))
        if self.recording or self.mic_testing:
            t_extra = f" ({time.monotonic()-self.rec_t0:.1f}s)" if self.recording else ""
            self.vu_txt.setText(f"{db:5.1f} dBFS{t_extra}")
        else:
            self.vu_txt.setText("— dBFS")

        now_utc = dt.datetime.now(dt.timezone.utc).strftime("UTC %H:%M:%S")
        self.utc_lbl.setText(now_utc)

        if self.recording:
            self.tx_lamp.setStyleSheet(
                "background-color: #da3633; color: #ffffff; padding: 3px 8px; "
                "border-radius: 4px; font-weight: bold; font-size: 9pt;"
            )
            try:
                tot_s = int(self.tot_cb.currentText().rstrip("s"))
            except Exception:
                tot_s = 60
            if (time.monotonic() - self.rec_t0) >= tot_s:
                self._stop_ptt(tot_triggered=True)
        else:
            self.tx_lamp.setStyleSheet(
                "background-color: #21262d; color: #6e7681; padding: 3px 8px; "
                "border-radius: 4px; font-weight: bold; font-size: 9pt;"
            )

        if time.monotonic() < self.rx_active_until:
            self.rx_lamp.setStyleSheet(
                "background-color: #238636; color: #ffffff; padding: 3px 8px; "
                "border-radius: 4px; font-weight: bold; font-size: 9pt;"
            )
        else:
            self.rx_lamp.setStyleSheet(
                "background-color: #21262d; color: #6e7681; padding: 3px 8px; "
                "border-radius: 4px; font-weight: bold; font-size: 9pt;"
            )

        if self.recording and self.streaming_tx_active:
            st_tx = self.state.stream_tx_stats()
            if st_tx is not None:
                if st_tx.get("kind") in ("voice_actor", "voice_actor_ctc"):
                    warn = " [LOW CONF!]" if st_tx["phrases"] > 0 and st_tx["min_prob"] < 0.35 else ""
                    snippet = st_tx["text"][-70:] if st_tx["text"] else "(listening for phrase pause...)"
                    mode_s = "LIVE PHRASE TX" if st_tx["live_tx"] else "PRE-TRANSCRIBING"
                    self.tx_status.setText(
                        f"{mode_s}: {st_tx['dur_s']:.1f}s | {st_tx['phrases']} phr ({st_tx['wire_bytes']} B){warn} — \"{snippet}\""
                    )
                else:
                    if st_tx["live_tx"]:
                        self.tx_status.setText(
                            f"LIVE STREAMING: {st_tx['dur_s']:.1f}s | {st_tx['latents']} latents | "
                            f"{st_tx['blocks_sent']} blks ({st_tx['pkts_sent']} pkts, {st_tx['wire_bytes']} B) sent"
                        )
                    else:
                        self.tx_status.setText(
                            f"PRE-ENCODING LIVE: {st_tx['dur_s']:.1f}s | {st_tx['latents']} latents ready (instant preview on stop)"
                        )

        s = self.state.status_dict()
        if s.get("last_heard_call") or s.get("last_heard_snr") is not None:
            hc = s.get("last_heard_call") or "—"
            hs = f"{s['last_heard_snr']:+.1f} dB" if s.get("last_heard_snr") is not None else "—"
            self.heard_lbl.setText(f"Last Heard: {hc} ({hs})")

        tap_s = " + TURBO-RX" if s["soft_rx_enabled"] else ""
        if s["transport"] == "data2g":
            self.badge_lbl.setText(f"LIVE DATA2G ({s['mode']}, MTU {s['mtu']}B){tap_s}")
            self.badge_lbl.setStyleSheet(
                "background-color: #4a3410; color: #f2cc60; padding: 3px 10px; "
                "border-radius: 4px; font-weight: bold; font-size: 9pt;"
            )
        else:
            self.badge_lbl.setText(f"LOOPBACK DRY-RUN ({s['mode']}, loss {int(s['loopback_loss']*100)}%){tap_s}")
            self.badge_lbl.setStyleSheet(
                "background-color: #1f3a5f; color: #79c0ff; padding: 3px 10px; "
                "border-radius: 4px; font-weight: bold; font-size: 9pt;"
            )

        for it in s["rx_items"]:
            iid = it["id"]
            if iid not in self.seen_rx_ids:
                self.seen_rx_ids.add(iid)
                wav_b = base64.b64decode(it["wav_b64"])
                self.rx_wavs[iid] = wav_b
                utc_s = dt.datetime.fromtimestamp(it["ts"], tz=dt.timezone.utc).strftime("%H:%M:%S")
                snr = f"{it['snr_db']:+.1f} dB" if it["snr_db"] is not None else "—"
                inf = f"{int(it['reconstructed_frac']*100)}%" if it["reconstructed_frac"] > 0 else "0%"
                vals = [
                    str(iid), utc_s, it["from_call"], it["kind"], snr,
                    f"{it['rx_pkts']}/{it['n_pkts']}", inf, it["voice_used"], f"{it['decode_ms']}ms",
                ]
                self.rx_table.insertRow(0)
                for col, v in enumerate(vals):
                    self.rx_table.setItem(0, col, QTableWidgetItem(v))
                if self.autoplay_chk.isChecked() and not it.get("streamed_live"):
                    play_wav_bytes(wav_b, self._selected_out_id())

        lines = [f"[{e['kind']}] {e['msg']}" for e in s["events"][-12:]]
        txt = "\n".join(reversed(lines))
        if self.log_box.toPlainText() != txt:
            self.log_box.setPlainText(txt)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        try:
            self._save_current_settings()
        except Exception:
            pass
        if self.recorder:
            self.recorder.stop()
        self.state.close()
        self.player.close()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    win = PhonelinkDesktopApp()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
