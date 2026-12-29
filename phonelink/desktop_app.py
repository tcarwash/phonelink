"""Phonelink Radio — Native Cross-Platform Amateur Radio PTT Client (Tkinter).

Launch:
  bash scripts/phonelink_desktop.sh
  # or on Linux / macOS / Windows:
  python -m phonelink.desktop_app

Features:
- Persistent station settings & callsign voice directory (~/.config/phonelink/settings.json)
- Automatic UTC QSO logging (~/.config/phonelink/qso_log.csv) on live Data2G overs
- Native Linux (PipeWire/PulseAudio) & Windows/macOS (sounddevice) audio I/O + RX volume + live VU
- Real-time Streaming TX & RX for BOTH codec families:
  * Voice-Actor IPA (~88 bps, 24 kHz): warm Whisper TX + pause-triggered phrase streaming
    + 1 KB out-of-band voice packs (auditionable locally!) mapped by Data2G FROM callsign.
  * Acoustic Streaming (r8_225 @ 225 bps / r9_150 @ 150 bps): continuous 320 ms frame-level
    Conformer + FARGAN streaming with graceful packet-loss infilling.
- Optional Read-Only Soft-RX Turbo Audio Tap: rescues failed 0xA3 codewords on unmodified Data2G v1.0.
- Ham radio ergonomics: UTC clock, TX Time-Out Timer (TOT), Toggle or Hold-to-Talk PTT,
  Save WAV export, and safe Loopback Dry-Run with adjustable packet loss.
"""
from __future__ import annotations

import base64
import datetime as dt
import math
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .air_client import KITTEN_VOICES, PhonelinkAirState, voice_actor_available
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
    "voice_actor": "Voice-Actor IPA (~88 bps, 24 kHz — Best Margin)",
    "r8_225": "Acoustic r8-stream (225 bps, 320 ms — Noisy Mic / Raw)",
    "r9_150": "Acoustic r9-stream (150 bps, 320 ms — Low-Rate Raw)",
}

BLOCK_CW_CHOICES = {
    "1 CW (~1.0s)": 1,
    "2 CWs (~1.9s)": 2,
    "3 CWs (~2.9s)": 3,
    "4 CWs (~3.8s)": 4,
}


class PhonelinkDesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Phonelink Radio — Ultra-Low-Bitrate Amateur Voice Client")
        self.root.geometry("1080x870")
        self.root.configure(bg="#11161d")

        # Worker threads must not call Tk; they post callbacks here (see _post_ui).
        self._ui_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._drain_ui_queue()

        self.cfg = load_settings()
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

        self._setup_style()
        self._build_ui()
        self._refresh_audio_devices(apply_saved=True)
        self._apply_saved_state()
        self._refresh_status_loop()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _post_ui(self, fn):
        """Run ``fn`` on the Tk main thread. Safe to call from any thread.

        ``root.after`` is not: CPython builds that do not recognise Tcl 9 as
        threaded (e.g. 3.12 + Tk 9.0) silently lose callbacks scheduled from a
        worker thread, which left the PTT button stuck after a transmission.
        """
        self._ui_queue.put(fn)

    def _drain_ui_queue(self):
        while not self._ui_queue.empty():
            self.root.after_idle(self._ui_queue.get())
        self.root.after(50, self._drain_ui_queue)

    def _setup_style(self):
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except Exception:
            pass
        bg = "#11161d"
        card = "#18202a"
        inp_bg = "#0d1117"
        btn_bg = "#21262d"
        btn_active = "#30363d"
        fg = "#f0f6fc"
        muted = "#9da7b3"
        disabled_fg = "#6e7681"
        accent = "#1f6feb"
        border = "#30363d"

        # Fix opened TCombobox popup listbox colors (Tk option database)
        self.root.option_add("*TCombobox*Listbox.background", inp_bg)
        self.root.option_add("*TCombobox*Listbox.foreground", fg)
        self.root.option_add("*TCombobox*Listbox.selectBackground", accent)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.root.option_add("*TCombobox*Listbox.font", ("Sans", 10))

        st.configure(".", background=bg, foreground=fg, font=("Sans", 10))
        st.configure("Card.TLabelframe", background=card, foreground="#79c0ff", borderwidth=1, bordercolor=border)
        st.configure("Card.TLabelframe.Label", background=card, foreground="#79c0ff", font=("Sans", 10, "bold"))
        st.configure("Card.TFrame", background=card)
        st.configure("Card.TLabel", background=card, foreground=fg)
        st.configure("Muted.TLabel", background=card, foreground=muted, font=("Sans", 9))

        st.configure("TCheckbutton", background=card, foreground=fg, indicatorbackground=inp_bg, indicatorforeground=fg)
        st.map(
            "TCheckbutton",
            background=[("active", card), ("disabled", card)],
            foreground=[("active", "#ffffff"), ("disabled", disabled_fg)],
            indicatorbackground=[("selected", accent), ("active", btn_active), ("!selected", inp_bg)],
            indicatorforeground=[("selected", "#ffffff")],
        )

        st.configure(
            "TCombobox",
            fieldbackground=inp_bg,
            background=btn_bg,
            foreground=fg,
            arrowcolor=fg,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            insertcolor=fg,
            selectbackground=accent,
            selectforeground="#ffffff",
        )
        st.map(
            "TCombobox",
            fieldbackground=[("readonly", inp_bg), ("disabled", "#161b22"), ("focus", inp_bg)],
            foreground=[("readonly", fg), ("disabled", disabled_fg), ("active", "#ffffff")],
            background=[("readonly", btn_bg), ("active", btn_active)],
            selectbackground=[("readonly", inp_bg), ("focus", accent)],
            selectforeground=[("readonly", fg), ("focus", "#ffffff")],
            arrowcolor=[("disabled", disabled_fg), ("active", "#ffffff")],
        )

        st.configure(
            "TEntry",
            fieldbackground=inp_bg,
            foreground=fg,
            insertcolor=fg,
            bordercolor=border,
            lightcolor=border,
            darkcolor=border,
            selectbackground=accent,
            selectforeground="#ffffff",
        )
        st.map(
            "TEntry",
            fieldbackground=[("disabled", "#161b22"), ("readonly", inp_bg)],
            foreground=[("disabled", disabled_fg), ("readonly", fg)],
        )

        st.configure("TButton", background=btn_bg, foreground=fg, bordercolor=border, padding=5)
        st.map(
            "TButton",
            background=[("active", btn_active), ("pressed", accent), ("disabled", "#161b22")],
            foreground=[("active", "#ffffff"), ("pressed", "#ffffff"), ("disabled", disabled_fg)],
        )

        st.configure(
            "Treeview",
            background=inp_bg,
            fieldbackground=inp_bg,
            foreground=fg,
            bordercolor=border,
            rowheight=24,
        )
        st.map(
            "Treeview",
            background=[("selected", accent)],
            foreground=[("selected", "#ffffff")],
        )
        st.configure(
            "Treeview.Heading",
            background=btn_bg,
            foreground=fg,
            bordercolor=border,
            font=("Sans", 9, "bold"),
        )
        st.map(
            "Treeview.Heading",
            background=[("active", btn_active)],
            foreground=[("active", "#ffffff")],
        )

    def _build_ui(self):
        # --- Header Status Bar (Station, UTC Clock, TX/RX Lamps, Transport Badge) ---
        top = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        top.pack(fill="x")
        tk.Label(top, text="Phonelink Radio", bg="#11161d", fg="#e6edf3",
                 font=("Sans", 15, "bold")).pack(side="left")

        self.utc_lbl = tk.Label(top, text="UTC 00:00:00", bg="#161b22", fg="#8b949e",
                                padx=8, pady=3, font=("Monospace", 10, "bold"))
        self.utc_lbl.pack(side="left", padx=(14, 6))

        self.tx_lamp = tk.Label(top, text="TX", bg="#21262d", fg="#6e7681",
                                padx=8, pady=3, font=("Sans", 9, "bold"))
        self.tx_lamp.pack(side="left", padx=3)

        self.rx_lamp = tk.Label(top, text="RX", bg="#21262d", fg="#6e7681",
                                padx=8, pady=3, font=("Sans", 9, "bold"))
        self.rx_lamp.pack(side="left", padx=3)

        self.heard_lbl = tk.Label(top, text="", bg="#11161d", fg="#8b949e",
                                  padx=8, pady=3, font=("Sans", 9))
        self.heard_lbl.pack(side="left", padx=6)

        self.badge_lbl = tk.Label(top, text="LOOPBACK DRY-RUN", bg="#1f3a5f", fg="#79c0ff",
                                  padx=10, pady=3, font=("Sans", 9, "bold"))
        self.badge_lbl.pack(side="right")

        # --- Row 1: Audio Hardware + RX Volume + VU + Optional Soft-RX Tap ---
        af = ttk.LabelFrame(self.root, text=f"1. Audio Hardware & Soft-RX Tap ({backend_name()})", style="Card.TLabelframe", padding=10)
        af.pack(fill="x", padx=12, pady=6)

        row_a = ttk.Frame(af, style="Card.TFrame")
        row_a.pack(fill="x")
        ttk.Label(row_a, text="Operator Mic:", style="Card.TLabel").pack(side="left")
        self.in_var = tk.StringVar()
        self.in_cb = ttk.Combobox(row_a, textvariable=self.in_var, state="readonly", width=33)
        self.in_cb.pack(side="left", padx=(6, 12))

        ttk.Label(row_a, text="Speaker Out:", style="Card.TLabel").pack(side="left")
        self.out_var = tk.StringVar()
        self.out_cb = ttk.Combobox(row_a, textvariable=self.out_var, state="readonly", width=31)
        self.out_cb.pack(side="left", padx=(6, 10))
        self.out_cb.bind("<<ComboboxSelected>>", lambda _e: self.player.set_device(self._selected_out_id()))

        ttk.Label(row_a, text="RX Vol:", style="Muted.TLabel").pack(side="left")
        self.vol_var = tk.IntVar(value=int(round(float(self.cfg.get("rx_gain", 1.0)) * 100)))
        tk.Scale(row_a, from_=0, to=150, orient="horizontal", variable=self.vol_var, showvalue=False, length=85,
                 bg="#18202a", fg="#e6edf3", troughcolor="#0d1117", highlightthickness=0,
                 command=lambda v: self.player.set_gain(float(v) / 100.0)).pack(side="left", padx=(4, 8))

        ttk.Button(row_a, text="Refresh", command=lambda: self._refresh_audio_devices(apply_saved=False)).pack(side="left")

        row_vu = ttk.Frame(af, style="Card.TFrame")
        row_vu.pack(fill="x", pady=(8, 0))
        self.mic_test_btn = ttk.Button(row_vu, text="Test Mic Level", command=self._toggle_mic_test)
        self.mic_test_btn.pack(side="left", padx=(0, 10))
        ttk.Label(row_vu, text="Mic VU:", style="Card.TLabel").pack(side="left")
        self.vu_canvas = tk.Canvas(row_vu, height=18, bg="#0d1117", highlightthickness=1, highlightbackground="#30363d")
        self.vu_canvas.pack(side="left", fill="x", expand=True, padx=8)
        self.vu_txt = ttk.Label(row_vu, text="— dBFS", style="Muted.TLabel", width=13)
        self.vu_txt.pack(side="left")

        row_tap = ttk.Frame(af, style="Card.TFrame")
        row_tap.pack(fill="x", pady=(8, 0))
        st0 = self.state.status_dict()
        self.soft_rx_var = tk.BooleanVar(value=False)
        self.soft_rx_chk = ttk.Checkbutton(
            row_tap, text="Soft-RX Turbo Tap (read-only 12 kHz radio RX rescue)",
            variable=self.soft_rx_var, command=self._toggle_soft_rx,
        )
        self.soft_rx_chk.pack(side="left")
        ttk.Label(row_tap, text="RX Radio Source:", style="Muted.TLabel").pack(side="left", padx=(12, 4))
        self.tap_var = tk.StringVar()
        self.tap_cb = ttk.Combobox(row_tap, textvariable=self.tap_var, state="readonly", width=34)
        self.tap_cb.pack(side="left", padx=(0, 8))
        tap_note = (
            f"Ready (priors D={st0['soft_rx_priors']})" if st0["soft_rx_available"]
            else "Optional: set DATA2G_ROOT"
        )
        self.tap_status_lbl = ttk.Label(row_tap, text=tap_note, style="Muted.TLabel")
        self.tap_status_lbl.pack(side="left")
        if not st0["soft_rx_available"]:
            self.soft_rx_chk.state(["disabled"])

        # --- Row 2: Two Columns (Radio / Data2G & Codec / Streaming PTT) ---
        mid = ttk.Frame(self.root)
        mid.pack(fill="x", padx=12, pady=4)
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)

        # Left: Station & Data2G v1.0 KISS Transport
        tf = ttk.LabelFrame(mid, text="2. Station & Data2G v1.0 KISS (`PHONELINK`)", style="Card.TLabelframe", padding=10)
        tf.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.tr_var = tk.StringVar(value=str(self.cfg.get("transport", "loopback")))
        ttk.Label(tf, text="Transport Mode:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Combobox(tf, textvariable=self.tr_var, state="readonly", values=["loopback", "data2g"], width=18).grid(row=0, column=1, sticky="ew", padx=4)

        ttk.Label(tf, text="My Callsign (FROM):", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        self.call_var = tk.StringVar(value=str(self.cfg.get("from_call", "N0CALL")))
        ttk.Entry(tf, textvariable=self.call_var, width=18).grid(row=1, column=1, sticky="ew", padx=4)

        ttk.Label(tf, text="Data2G Submode:", style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        self.mode_var = tk.StringVar(value=str(self.cfg.get("mode", "n10-qpsk-r1/3")))
        self.mode_cb = ttk.Combobox(tf, textvariable=self.mode_var, state="readonly",
                                    values=list(self.state.transport.modes.keys()), width=18)
        self.mode_cb.grid(row=2, column=1, sticky="ew", padx=4)

        self.dup_var = tk.BooleanVar(value=bool(self.cfg.get("dup_ctrl", False)))
        ttk.Checkbutton(tf, text="DUP Control (+3 dB ctrl)", variable=self.dup_var).grid(row=3, column=0, columnspan=2, sticky="w", pady=2)

        ttk.Label(tf, text="Loopback Loss %:", style="Muted.TLabel").grid(row=4, column=0, sticky="w", pady=4)
        loss_f = ttk.Frame(tf, style="Card.TFrame")
        loss_f.grid(row=4, column=1, sticky="ew", padx=4)
        init_loss = int(round(float(self.cfg.get("loopback_loss", 0.0)) * 100))
        self.loss_var = tk.IntVar(value=init_loss)
        self.loss_lbl = ttk.Label(loss_f, text=f"{init_loss}%", style="Card.TLabel", width=4)
        tk.Scale(loss_f, from_=0, to=60, orient="horizontal", variable=self.loss_var, showvalue=False,
                 bg="#18202a", fg="#e6edf3", troughcolor="#0d1117", highlightthickness=0,
                 command=lambda v: self.loss_lbl.config(text=f"{int(float(v))}%")).pack(side="left", fill="x", expand=True)
        self.loss_lbl.pack(side="left")

        ttk.Label(tf, text="Data2G Host/Cmd/KISS:", style="Muted.TLabel").grid(row=5, column=0, sticky="w", pady=4)
        hc = ttk.Frame(tf, style="Card.TFrame")
        hc.grid(row=5, column=1, sticky="ew", padx=4)
        self.host_var = tk.StringVar(value=str(self.cfg.get("d2g_host", "127.0.0.1")))
        self.cmd_var = tk.StringVar(value=str(self.cfg.get("d2g_cmd_port", 8300)))
        self.kiss_var = tk.StringVar(value=str(self.cfg.get("d2g_kiss_port", 8100)))
        ttk.Entry(hc, textvariable=self.host_var, width=11).pack(side="left")
        ttk.Entry(hc, textvariable=self.cmd_var, width=5).pack(side="left", padx=2)
        ttk.Entry(hc, textvariable=self.kiss_var, width=5).pack(side="left")

        ttk.Button(tf, text="Apply / Connect & Save Settings", command=self._apply_config).grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        tf.columnconfigure(1, weight=1)

        # Right: Codec, Voice Packs, Streaming & PTT
        pf = ttk.LabelFrame(mid, text="3. Voice Codec, Streaming & Push-To-Talk", style="Card.TLabelframe", padding=10)
        pf.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        ttk.Label(pf, text="TX Codec:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        self.codec_var = tk.StringVar()
        self.codec_cb = ttk.Combobox(pf, textvariable=self.codec_var, state="readonly", width=38)
        self.codec_cb.grid(row=0, column=1, sticky="ew", padx=4)
        self._refresh_codec_choices()

        ttk.Label(pf, text="RX Voice Pack (OOB):", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        vrow = ttk.Frame(pf, style="Card.TFrame")
        vrow.grid(row=1, column=1, sticky="ew", padx=4)
        self.voice_var = tk.StringVar(value=str(self.cfg.get("default_voice", "Jasper")))
        ttk.Combobox(vrow, textvariable=self.voice_var, state="readonly", values=list(KITTEN_VOICES.keys()), width=14).pack(side="left", fill="x", expand=True)
        self.audition_btn = ttk.Button(vrow, text="Audition", command=self._audition_voice)
        self.audition_btn.pack(side="left", padx=(6, 0))
        if not voice_actor_available():
            self.audition_btn.state(["disabled"])

        ttk.Label(pf, text="Call→Voice (W1AW=Bruno):", style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        saved_map = self.cfg.get("call_voice_map") or {}
        map_str = ", ".join(f"{k}={v}" for k, v in saved_map.items()) if isinstance(saved_map, dict) else ""
        self.map_var = tk.StringVar(value=map_str)
        ttk.Entry(pf, textvariable=self.map_var).grid(row=2, column=1, sticky="ew", padx=4)

        # Streaming TX & block/TOT row
        srow = ttk.Frame(pf, style="Card.TFrame")
        srow.grid(row=3, column=0, columnspan=2, sticky="ew", pady=4)
        self.live_tx_var = tk.BooleanVar(value=bool(self.cfg.get("live_tx", True)))
        self.preview_var = tk.BooleanVar(value=bool(self.cfg.get("preview_tx", False)))
        ttk.Checkbutton(srow, text="Live Stream TX (phrase / frame)",
                        variable=self.live_tx_var, command=self._on_live_tx_toggle).pack(side="left")
        ttk.Label(srow, text="Block:", style="Muted.TLabel").pack(side="left", padx=(8, 3))
        saved_cws = int(self.cfg.get("block_cws", 2))
        init_blk = next((k for k, v in BLOCK_CW_CHOICES.items() if v == saved_cws), "2 CWs (~1.9s)")
        self.block_var = tk.StringVar(value=init_blk)
        ttk.Combobox(srow, textvariable=self.block_var, state="readonly",
                     values=list(BLOCK_CW_CHOICES.keys()), width=13).pack(side="left")
        ttk.Label(srow, text="TOT:", style="Muted.TLabel").pack(side="left", padx=(8, 2))
        self.tot_var = tk.StringVar(value=f"{int(self.cfg.get('tx_timeout_s', 60))}s")
        ttk.Combobox(srow, textvariable=self.tot_var, state="readonly",
                     values=["30s", "60s", "120s", "180s"], width=5).pack(side="left")

        opts = ttk.Frame(pf, style="Card.TFrame")
        opts.grid(row=4, column=0, columnspan=2, sticky="w", pady=2)
        self.nato_var = tk.BooleanVar(value=bool(self.cfg.get("nato_prompt", True)))
        self.autoplay_var = tk.BooleanVar(value=bool(self.cfg.get("autoplay_rx", True)))
        self.hold_ptt_var = tk.BooleanVar(value=bool(self.cfg.get("ptt_hold_mode", False)))
        ttk.Checkbutton(opts, text="Preview TX", variable=self.preview_var,
                        command=self._on_preview_toggle).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(opts, text="Auto-play RX", variable=self.autoplay_var).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(opts, text="NATO prompt", variable=self.nato_var).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(opts, text="Hold-to-Talk", variable=self.hold_ptt_var,
                        command=self._update_ptt_bindings).pack(side="left")

        self.ptt_btn = tk.Button(
            pf, text="CLICK OR PRESS SPACEBAR TO TALK (STREAMING PTT)",
            bg="#1f6feb", fg="#ffffff", activebackground="#388bfd", activeforeground="#ffffff",
            font=("Sans", 11, "bold"), relief="flat", pady=12, cursor="hand2",
        )
        self.ptt_btn.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(8, 4))
        self._update_ptt_bindings()

        self.tx_status = ttk.Label(pf, text="Idle. Ready to stream Voice-Actor (~88 bps) or Acoustic (225 bps).", style="Muted.TLabel", wraplength=480)
        self.tx_status.grid(row=6, column=0, columnspan=2, sticky="w")

        # Preview confirmation bar
        self.prev_frame = ttk.Frame(pf, style="Card.TFrame")
        self.prev_lbl = tk.Label(self.prev_frame, text="", bg="#2d2310", fg="#f2cc60",
                                 justify="left", anchor="w", wraplength=480, padx=8, pady=6, font=("Sans", 9))
        self.prev_lbl.pack(fill="x")
        pbtns = ttk.Frame(self.prev_frame, style="Card.TFrame")
        pbtns.pack(fill="x", pady=(4, 0))
        tk.Button(pbtns, text="Transmit Now", bg="#238636", fg="#fff", relief="flat", padx=12, pady=4,
                  font=("Sans", 9, "bold"), command=self._confirm_tx).pack(side="left")
        tk.Button(pbtns, text="Cancel", bg="#30363d", fg="#e6edf3", relief="flat", padx=10, pady=4,
                  command=self._cancel_preview).pack(side="left", padx=6)
        pf.columnconfigure(1, weight=1)

        # --- Row 3: Received Overs + Export WAV / QSO Log ---
        rf = ttk.LabelFrame(self.root, text=f"4. Received Overs (QSO log: {qso_log_path()})", style="Card.TLabelframe", padding=8)
        rf.pack(fill="both", expand=True, padx=12, pady=6)
        cols = ("id", "utc", "from", "codec", "snr", "pkts", "infill", "voice", "ms")
        self.rx_tree = ttk.Treeview(rf, columns=cols, show="headings", height=7)
        heads = [("id", "#", 32), ("utc", "UTC", 64), ("from", "FROM", 82), ("codec", "Codec / Mode", 235),
                 ("snr", "SNR", 62), ("pkts", "Pkts", 62), ("infill", "Infill", 56), ("voice", "RX Voice", 170), ("ms", "Decode", 64)]
        for c, txt, w in heads:
            self.rx_tree.heading(c, text=txt)
            self.rx_tree.column(c, width=w, anchor="w")
        self.rx_tree.pack(side="left", fill="both", expand=True)
        rbtns = ttk.Frame(rf, style="Card.TFrame")
        rbtns.pack(side="left", fill="y", padx=(8, 0))
        ttk.Button(rbtns, text="Replay Selected", command=self._replay_selected).pack(fill="x", pady=2)
        ttk.Button(rbtns, text="Replay Latest", command=self._replay_latest).pack(fill="x", pady=2)
        ttk.Button(rbtns, text="Save WAV...", command=self._save_selected_wav).pack(fill="x", pady=(8, 2))

        # --- Row 4: Event Log ---
        lf = ttk.LabelFrame(self.root, text="Data2G / Transport Event Log", style="Card.TLabelframe", padding=6)
        lf.pack(fill="x", padx=12, pady=(0, 10))
        self.log_txt = tk.Text(lf, height=5, bg="#0d1117", fg="#8b949e", font=("Monospace", 9),
                               relief="flat", state="disabled")
        self.log_txt.pack(fill="x")

        self.root.bind("<space>", self._on_space)

    def _update_ptt_bindings(self):
        self.ptt_btn.unbind("<ButtonPress-1>")
        self.ptt_btn.unbind("<ButtonRelease-1>")
        if self.hold_ptt_var.get():
            self.ptt_btn.config(command=lambda: None)
            self.ptt_btn.bind("<ButtonPress-1>", lambda _e: self._start_ptt())
            self.ptt_btn.bind("<ButtonRelease-1>", lambda _e: self._stop_ptt())
            if not self.recording:
                self.ptt_btn.config(text="PRESS AND HOLD TO TALK (HOLD-TO-TALK PTT)")
        else:
            self.ptt_btn.config(command=self._toggle_ptt)
            if not self.recording:
                self.ptt_btn.config(text="CLICK OR PRESS SPACEBAR TO TALK (STREAMING PTT)")

    def _apply_saved_state(self):
        # Always start safely in Loopback if saved transport was data2g and Data2G isn't running yet
        cfg = {
            "transport": self.cfg.get("transport", "loopback"),
            "from_call": self.call_var.get(),
            "mode": self.mode_var.get(),
            "dup_ctrl": bool(self.dup_var.get()),
            "loopback_loss": self.loss_var.get() / 100.0,
            "default_voice": self.voice_var.get(),
            "call_voice_map": self._parse_call_map(),
            "stream_block_cws": BLOCK_CW_CHOICES.get(self.block_var.get(), 2),
            "d2g_host": self.host_var.get(),
            "d2g_cmd_port": int(self.cmd_var.get()),
            "d2g_kiss_port": int(self.kiss_var.get()),
        }
        try:
            self.state.configure(cfg)
        except Exception:
            # Graceful fallback to safe loopback if Data2G daemon isn't running at launch
            self.tr_var.set("loopback")
            cfg["transport"] = "loopback"
            self.state.configure(cfg)
            self.state._log("INFO", "Data2G not running at startup — started in Loopback Dry-Run")

    def _parse_call_map(self) -> dict[str, str]:
        cmap = {}
        for part in self.map_var.get().split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() and v.strip():
                    cmap[k.strip().upper()] = v.strip()
        return cmap

    def _save_current_settings(self):
        try:
            tot_s = int(self.tot_var.get().rstrip("s"))
        except Exception:
            tot_s = 60
        save_settings({
            "from_call": self.call_var.get().strip().upper() or "N0CALL",
            "transport": self.tr_var.get(),
            "d2g_host": self.host_var.get().strip() or "127.0.0.1",
            "d2g_cmd_port": int(self.cmd_var.get() or 8300),
            "d2g_kiss_port": int(self.kiss_var.get() or 8100),
            "mode": self.mode_var.get(),
            "dup_ctrl": bool(self.dup_var.get()),
            "loopback_loss": self.loss_var.get() / 100.0,
            "codec": self._label_to_codec.get(self.codec_var.get(), "voice_actor"),
            "live_tx": bool(self.live_tx_var.get()),
            "block_cws": BLOCK_CW_CHOICES.get(self.block_var.get(), 2),
            "preview_tx": bool(self.preview_var.get()),
            "autoplay_rx": bool(self.autoplay_var.get()),
            "nato_prompt": bool(self.nato_var.get()),
            "ptt_hold_mode": bool(self.hold_ptt_var.get()),
            "tx_timeout_s": tot_s,
            "rx_gain": self.vol_var.get() / 100.0,
            "default_voice": self.voice_var.get(),
            "call_voice_map": self._parse_call_map(),
            "input_device_label": self.in_var.get(),
            "output_device_label": self.out_var.get(),
            "tap_device_label": self.tap_var.get(),
            "soft_rx_enabled": bool(self.soft_rx_var.get()),
        })

    def _on_live_tx_toggle(self):
        if self.live_tx_var.get():
            self.preview_var.set(False)

    def _on_preview_toggle(self):
        if self.preview_var.get():
            self.live_tx_var.set(False)

    def _on_live_rx_pcm(self, pcm_int16):
        self.rx_active_until = time.monotonic() + 1.0
        if self.autoplay_var.get():
            self.player.write(pcm_int16)

    def _on_live_rx_end(self):
        self.player.finish_utterance()

    def _audition_voice(self):
        vname = self.voice_var.get()
        self.audition_btn.state(["disabled"])
        self.tx_status.config(text=f"Auditioning voice pack '{vname}'...")
        out_id = self._selected_out_id()

        def _worker():
            try:
                wav = self.state.audition_voice(vname)
                play_wav_bytes(wav, out_id)
                self._post_ui(lambda: self.tx_status.config(text=f"Playing voice pack '{vname}' (1 KB OOB)."))
            except Exception as e:
                err_msg = str(e)
                self._post_ui(lambda m=err_msg: messagebox.showerror("Voice Pack Error", m))
            finally:
                self._post_ui(lambda: self.audition_btn.state(["!disabled"]))

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_codec_choices(self):
        self.state.refresh_codecs()
        keys = (["voice_actor"] if voice_actor_available() else []) + list(self.state.codec_by_key.keys())
        vals = [CODEC_LABELS.get(k, k) for k in keys] or ["(No codec checkpoints in ./models/)"]
        self._label_to_codec = dict(zip(vals, keys))
        self.codec_cb["values"] = vals
        saved_codec = str(self.cfg.get("codec", "voice_actor"))
        saved_lbl = CODEC_LABELS.get(saved_codec)
        if saved_lbl and saved_lbl in vals and not self.codec_var.get():
            self.codec_var.set(saved_lbl)
        elif not self.codec_var.get() or self.codec_var.get() not in vals:
            self.codec_var.set(vals[0])

    def _refresh_audio_devices(self, *, apply_saved: bool = False):
        self.in_devs = list_input_devices(include_monitors=False)
        self.tap_devs = list_input_devices(include_monitors=True)
        self.out_devs = list_output_devices()
        in_labels = [d.label for d in self.in_devs] or ["(No input mic found)"]
        tap_labels = [d.label for d in self.tap_devs] or ["(No audio sources found)"]
        out_labels = [d.label for d in self.out_devs] or ["(Default output)"]
        self.in_cb["values"] = in_labels
        self.tap_cb["values"] = tap_labels
        self.out_cb["values"] = out_labels

        if apply_saved:
            if self.cfg.get("input_device_label") in in_labels:
                self.in_var.set(self.cfg["input_device_label"])
            if self.cfg.get("output_device_label") in out_labels:
                self.out_var.set(self.cfg["output_device_label"])
            if self.cfg.get("tap_device_label") in tap_labels:
                self.tap_var.set(self.cfg["tap_device_label"])

        if not self.in_var.get() or self.in_var.get() not in in_labels:
            pref = next((d.label for d in self.in_devs if any(k in d.label.lower() for k in ("mic", "headset", "usb"))), in_labels[0])
            self.in_var.set(pref)
        if not self.tap_var.get() or self.tap_var.get() not in tap_labels:
            pref = next((d.label for d in self.tap_devs if any(k in d.label.lower() for k in ("rx", "codec", "rig", "sdr", "radio"))), tap_labels[0])
            self.tap_var.set(pref)
        if not self.out_var.get() or self.out_var.get() not in out_labels:
            self.out_var.set(out_labels[0])
        self.player.set_device(self._selected_out_id())

    def _selected_in_id(self) -> str | None:
        lbl = self.in_var.get()
        return next((d.id for d in self.in_devs if d.label == lbl), None)

    def _selected_tap_id(self) -> str | None:
        lbl = self.tap_var.get()
        return next((d.id for d in self.tap_devs if d.label == lbl), None)

    def _selected_out_id(self) -> str | None:
        lbl = self.out_var.get()
        return next((d.id for d in self.out_devs if d.label == lbl), None)

    def _toggle_soft_rx(self):
        want = bool(self.soft_rx_var.get())
        try:
            self.state.configure_soft_rx(want, self._selected_tap_id())
            self.tap_status_lbl.config(text="ACTIVE (12 kHz Turbo-JSCD)" if want else "Stopped")
            self._save_current_settings()
        except Exception as e:
            self.soft_rx_var.set(False)
            self.tap_status_lbl.config(text="Error")
            messagebox.showerror("Soft-RX Tap Error", str(e))

    def _on_vu(self, rms: float, peak: float):
        self.vu_rms = rms
        self.vu_peak = peak

    def _toggle_mic_test(self):
        if self.recording:
            return
        if not self.mic_testing:
            try:
                self.recorder = NativeMicRecorder(self._selected_in_id(), on_level=self._on_vu)
                self.recorder.start(capture=False)
                self.mic_testing = True
                self.mic_test_btn.config(text="Stop Mic Test")
                self.tx_status.config(text=f"Testing mic: {self.in_var.get()} — speak and watch the VU bar!")
            except Exception as e:
                messagebox.showerror("Mic Error", str(e))
        else:
            if self.recorder:
                self.recorder.stop()
                self.recorder = None
            self.mic_testing = False
            self.vu_rms = self.vu_peak = 0.0
            self.mic_test_btn.config(text="Test Mic Level")
            self.tx_status.config(text="Mic test stopped.")

    def _on_space(self, event):
        if isinstance(self.root.focus_get(), (ttk.Entry, tk.Entry)):
            return
        if not self.hold_ptt_var.get():
            self._toggle_ptt()
            return "break"
        return None

    def _toggle_ptt(self):
        if self.recording:
            self._stop_ptt()
        else:
            self._start_ptt()

    def _start_ptt(self):
        if self._busy or self.recording:
            return
        if self.mic_testing:
            self._toggle_mic_test()
        codec = self._label_to_codec.get(self.codec_var.get(), "voice_actor")
        self._cancel_preview()
        self.player.set_device(self._selected_out_id())
        try:
            live_tx = bool(self.live_tx_var.get()) and not bool(self.preview_var.get())
            block_cws = BLOCK_CW_CHOICES.get(self.block_var.get(), 2)
            nato = bool(self.nato_var.get())
            # Both Voice-Actor AND Acoustic codecs now support live streaming TX!
            self.state.start_stream_tx(codec, live_tx=live_tx, block_cws=block_cws, nato=nato)
            self.streaming_tx_active = True

            self.recorder = NativeMicRecorder(
                self._selected_in_id(), on_level=self._on_vu, on_pcm=self.state.push_stream_tx_pcm,
            )
            self.recorder.start(capture=True)
            self.recording = True
            self.rec_t0 = time.monotonic()
            lbl = (
                "RELEASE TO STOP STREAMING" if self.hold_ptt_var.get()
                else ("STREAMING LIVE... PRESS SPACEBAR TO STOP" if live_tx else "RECORDING... CLICK OR PRESS SPACEBAR TO STOP")
            )
            self.ptt_btn.config(text=lbl, bg="#da3633", activebackground="#f85149")
            self.tx_status.config(text=f"Streaming ({codec}) from {self.in_var.get()}...")
        except Exception as e:
            self.state.cancel_stream_tx()
            self.streaming_tx_active = False
            messagebox.showerror("Mic Capture Error", str(e))

    def _stop_ptt(self, *, tot_triggered: bool = False):
        if not self.recording:
            return
        self.recording = False
        self.ptt_btn.config(text="FLUSHING FINAL PHRASE / TAIL...", bg="#6e7681", state="disabled")
        if self.recorder:
            self.recorder.stop()
            self.recorder = None
        self.vu_rms = self.vu_peak = 0.0
        self._busy = True
        self.streaming_tx_active = False

        def _finish_worker():
            try:
                info = self.state.finish_stream_tx()
                self._post_ui(lambda: self._on_encode_done(info, None, tot_triggered=tot_triggered))
            except Exception as e:
                err_msg = str(e)
                self._post_ui(lambda m=err_msg: self._on_encode_done(None, m, tot_triggered=tot_triggered))

        threading.Thread(target=_finish_worker, daemon=True).start()

    def _on_encode_done(self, info: dict | None, err: str | None, *, tot_triggered: bool = False):
        self._busy = False
        idle_txt = (
            "PRESS AND HOLD TO TALK (HOLD-TO-TALK PTT)" if self.hold_ptt_var.get()
            else "CLICK OR PRESS SPACEBAR TO TALK (STREAMING PTT)"
        )
        self.ptt_btn.config(text=idle_txt, bg="#1f6feb", state="normal")
        tot_note = " [TX TIME-OUT TIMER REACHED]" if tot_triggered else ""
        if err:
            self.tx_status.config(text=f"Error: {err}{tot_note}")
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
            self.prev_lbl.config(text="\n".join(lines))
            self.prev_frame.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 0))
            self.tx_status.config(text=f"Ready — click 'Transmit Now' to send or 'Cancel'.{tot_note}")
        else:
            blk_s = f"{info['blocks']} phr/blks, " if info.get("blocks") else ""
            txt_s = f' — "{info["text"][:80]}"' if info.get("text") else ""
            self.tx_status.config(
                text=f"Sent {blk_s}{info['n_pkts']} pkts ({info['wire_bytes']} B, {info['wire_bps']} bps, flush {info['enc_ms']} ms){txt_s}{tot_note}"
            )

    def _confirm_tx(self):
        self._cancel_preview()
        try:
            info = self.state.confirm_tx()
            self.tx_status.config(text=f"Transmitted {info['n_pkts']} pkts ({info['wire_bytes']} B, {info['wire_bps']} bps).")
        except Exception as e:
            messagebox.showerror("TX Error", str(e))

    def _cancel_preview(self):
        self.prev_frame.grid_forget()

    def _apply_config(self):
        try:
            self.state.configure({
                "transport": self.tr_var.get(),
                "from_call": self.call_var.get(),
                "mode": self.mode_var.get(),
                "dup_ctrl": bool(self.dup_var.get()),
                "loopback_loss": self.loss_var.get() / 100.0,
                "default_voice": self.voice_var.get(),
                "call_voice_map": self._parse_call_map(),
                "stream_block_cws": BLOCK_CW_CHOICES.get(self.block_var.get(), 2),
                "d2g_host": self.host_var.get(),
                "d2g_cmd_port": int(self.cmd_var.get()),
                "d2g_kiss_port": int(self.kiss_var.get()),
            })
            self.mode_cb["values"] = list(self.state.transport.modes.keys())
            self._save_current_settings()
        except Exception as e:
            messagebox.showerror("Transport Error", str(e))

    def _replay_selected(self):
        sel = self.rx_tree.selection()
        if not sel:
            return
        iid = int(self.rx_tree.item(sel[0], "values")[0])
        if iid in self.rx_wavs:
            play_wav_bytes(self.rx_wavs[iid], self._selected_out_id())

    def _replay_latest(self):
        if self.rx_wavs:
            iid = max(self.rx_wavs)
            play_wav_bytes(self.rx_wavs[iid], self._selected_out_id())

    def _save_selected_wav(self):
        sel = self.rx_tree.selection()
        iid = int(self.rx_tree.item(sel[0], "values")[0]) if sel else (max(self.rx_wavs) if self.rx_wavs else None)
        if iid is None or iid not in self.rx_wavs:
            messagebox.showinfo("Save WAV", "No received audio to save yet.")
            return
        fname = filedialog.asksaveasfilename(
            title="Save Received Audio",
            defaultextension=".wav",
            initialfile=f"phonelink_rx_{iid}.wav",
            filetypes=[("WAV Audio", "*.wav")],
        )
        if fname:
            with open(fname, "wb") as f:
                f.write(self.rx_wavs[iid])
            self.tx_status.config(text=f"Saved RX #{iid} to {fname}")

    def _draw_vu(self):
        c = self.vu_canvas
        w = max(10, c.winfo_width())
        h = max(10, c.winfo_height())
        c.delete("all")
        db = 20.0 * math.log10(max(self.vu_rms, 1e-5))
        frac = max(0.0, min(1.0, (db + 55.0) / 55.0))
        pfrac = max(0.0, min(1.0, (20.0 * math.log10(max(self.vu_peak, 1e-5)) + 55.0) / 55.0))
        color = "#2ea043" if pfrac < 0.8 else ("#d29922" if pfrac < 0.95 else "#f85149")
        c.create_rectangle(0, 0, int(w * frac), h, fill=color, width=0)
        if pfrac > 0.02:
            px = int(w * pfrac)
            c.create_line(px, 0, px, h, fill="#ffffff", width=2)
        if self.recording or self.mic_testing:
            t_extra = f" ({time.monotonic()-self.rec_t0:.1f}s)" if self.recording else ""
            self.vu_txt.config(text=f"{db:5.1f} dBFS{t_extra}")
        else:
            self.vu_txt.config(text="— dBFS")

    def _refresh_status_loop(self):
        self._draw_vu()
        now_utc = dt.datetime.now(dt.timezone.utc).strftime("UTC %H:%M:%S")
        self.utc_lbl.config(text=now_utc)

        # TX / RX indicator lamps + TX Time-Out Timer safety watchdog
        if self.recording:
            self.tx_lamp.config(bg="#da3633", fg="#ffffff")
            try:
                tot_s = int(self.tot_var.get().rstrip("s"))
            except Exception:
                tot_s = 60
            if (time.monotonic() - self.rec_t0) >= tot_s:
                self._stop_ptt(tot_triggered=True)
        else:
            self.tx_lamp.config(bg="#21262d", fg="#6e7681")

        if time.monotonic() < self.rx_active_until:
            self.rx_lamp.config(bg="#238636", fg="#ffffff")
        else:
            self.rx_lamp.config(bg="#21262d", fg="#6e7681")

        # Live streaming telemetry while talking
        if self.recording and self.streaming_tx_active:
            st_tx = self.state.stream_tx_stats()
            if st_tx is not None:
                if st_tx.get("kind") == "voice_actor":
                    warn = " [LOW CONF!]" if st_tx["phrases"] > 0 and st_tx["min_prob"] < 0.35 else ""
                    snippet = st_tx["text"][-70:] if st_tx["text"] else "(listening for phrase pause...)"
                    mode_s = "LIVE PHRASE TX" if st_tx["live_tx"] else "PRE-TRANSCRIBING"
                    self.tx_status.config(
                        text=f"{mode_s}: {st_tx['dur_s']:.1f}s | {st_tx['phrases']} phr ({st_tx['wire_bytes']} B){warn} — \"{snippet}\""
                    )
                else:
                    if st_tx["live_tx"]:
                        self.tx_status.config(
                            text=f"LIVE STREAMING: {st_tx['dur_s']:.1f}s | {st_tx['latents']} latents | "
                                 f"{st_tx['blocks_sent']} blks ({st_tx['pkts_sent']} pkts, {st_tx['wire_bytes']} B) sent"
                        )
                    else:
                        self.tx_status.config(
                            text=f"PRE-ENCODING LIVE: {st_tx['dur_s']:.1f}s | {st_tx['latents']} latents ready (instant preview on stop)"
                        )

        s = self.state.status_dict()
        if s.get("last_heard_call") or s.get("last_heard_snr") is not None:
            hc = s.get("last_heard_call") or "—"
            hs = f"{s['last_heard_snr']:+.1f} dB" if s.get("last_heard_snr") is not None else "—"
            self.heard_lbl.config(text=f"Last Heard: {hc} ({hs})")

        tap_s = " + TURBO-RX" if s["soft_rx_enabled"] else ""
        if s["transport"] == "data2g":
            self.badge_lbl.config(text=f"LIVE DATA2G ({s['mode']}, MTU {s['mtu']}B){tap_s}", bg="#4a3410", fg="#f2cc60")
        else:
            self.badge_lbl.config(text=f"LOOPBACK DRY-RUN ({s['mode']}, loss {int(s['loopback_loss']*100)}%){tap_s}", bg="#1f3a5f", fg="#79c0ff")

        for it in s["rx_items"]:
            iid = it["id"]
            if iid not in self.seen_rx_ids:
                self.seen_rx_ids.add(iid)
                wav_b = base64.b64decode(it["wav_b64"])
                self.rx_wavs[iid] = wav_b
                utc_s = dt.datetime.fromtimestamp(it["ts"], tz=dt.timezone.utc).strftime("%H:%M:%S")
                snr = f"{it['snr_db']:+.1f} dB" if it["snr_db"] is not None else "—"
                inf = f"{int(it['reconstructed_frac']*100)}%" if it["reconstructed_frac"] > 0 else "0%"
                self.rx_tree.insert("", 0, values=(
                    iid, utc_s, it["from_call"], it["kind"], snr,
                    f"{it['rx_pkts']}/{it['n_pkts']}", inf, it["voice_used"], f"{it['decode_ms']}ms",
                ))
                if self.autoplay_var.get() and not it.get("streamed_live"):
                    play_wav_bytes(wav_b, self._selected_out_id())

        lines = [f"[{e['kind']}] {e['msg']}" for e in s["events"][-12:]]
        self.log_txt.config(state="normal")
        self.log_txt.delete("1.0", "end")
        self.log_txt.insert("1.0", "\n".join(reversed(lines)))
        self.log_txt.config(state="disabled")

        self.root.after(120, self._refresh_status_loop)

    def _on_close(self):
        try:
            self._save_current_settings()
        except Exception:
            pass
        if self.recorder:
            self.recorder.stop()
        self.state.close()
        self.player.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    PhonelinkDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
