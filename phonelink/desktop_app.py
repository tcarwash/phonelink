"""Native Cross-Platform Phonelink On-Air PTT Desktop Application (Tkinter).

Launch:
  bash scripts/phonelink_desktop.sh
  # or on Linux / macOS / Windows:
  python -m phonelink.desktop_app

Features:
- Native Linux (PipeWire/PulseAudio) & Windows/macOS (sounddevice) mic & speaker selection
- Live VU meter + Mic Test button (verify mic audio level before ever keying!)
- True Real-Time Streaming Encode & Streaming Decode for acoustic codecs (`r8_225`, `r9_150`):
  * Live streaming TX encodes your speech continuously while you speak (~7x RT on CPU)
    and optionally streams exact-MTU `0xA3` blocks over the air mid-over.
  * Live streaming RX decodes incoming blocks continuously through persistent Conformer
    + FARGAN vocoder state into a gapless 16 kHz speaker output (<60 ms start latency).
- Optional Read-Only Soft-RX Turbo Audio Tap: passively taps RX radio audio at 12 kHz
  to rescue failed `0xA3` codewords on unmodified Data2G v1.0 via Turbo-JSCD!
- Safe Loopback Dry-Run (0–60% packet loss slider) + Live Data2G v1.0 KISS (`PHONELINK` group)
- Out-of-band callsign -> 1 KB RX voice-pack mapping (zero identity bits in tokens!)
"""
from __future__ import annotations

import base64
import math
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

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

CODEC_LABELS = {
    "r8_225": "Acoustic r8-stream (225 bps, 320 ms)",
    "r9_150": "Acoustic r9-stream (150 bps, 320 ms)",
    "voice_actor": "Voice-Actor Huffman IPA (~88 bps, 24 kHz)",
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
        self.root.title("Phonelink On-Air PTT Client (Native Streaming)")
        self.root.geometry("1040x835")
        self.root.configure(bg="#11161d")

        self.player = NativeAudioPlayer(sample_rate=16000)
        self.state = PhonelinkAirState(
            on_rx_pcm=self._on_live_rx_pcm,
            on_rx_stream_end=self._on_live_rx_end,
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
        self.seen_rx_ids: set[int] = set()
        self.rx_wavs: dict[int, bytes] = {}
        self._busy = False

        self._setup_style()
        self._build_ui()
        self._refresh_audio_devices()
        self._refresh_status_loop()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_style(self):
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except Exception:
            pass
        bg = "#11161d"
        card = "#18202a"
        fg = "#e6edf3"
        muted = "#8b949e"
        st.configure(".", background=bg, foreground=fg, font=("Sans", 10))
        st.configure("Card.TLabelframe", background=card, foreground="#79c0ff", borderwidth=1)
        st.configure("Card.TLabelframe.Label", background=card, foreground="#79c0ff", font=("Sans", 10, "bold"))
        st.configure("Card.TFrame", background=card)
        st.configure("Card.TLabel", background=card, foreground=fg)
        st.configure("Muted.TLabel", background=card, foreground=muted, font=("Sans", 9))
        st.configure("TCheckbutton", background=card, foreground=fg)
        st.configure("TCombobox", fieldbackground="#0d1117", background="#21262d", foreground=fg)
        st.configure("TEntry", fieldbackground="#0d1117", foreground=fg)
        st.configure("TButton", background="#21262d", foreground=fg, padding=6)
        st.map("TButton", background=[("active", "#30363d")])

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        top.pack(fill="x")
        tk.Label(top, text="Phonelink On-Air PTT Client", bg="#11161d", fg="#e6edf3",
                 font=("Sans", 14, "bold")).pack(side="left")
        self.badge_lbl = tk.Label(top, text="LOOPBACK DRY-RUN", bg="#1f3a5f", fg="#79c0ff",
                                  padx=10, pady=3, font=("Sans", 9, "bold"))
        self.badge_lbl.pack(side="right")

        # --- Row 1: Native Audio Devices + Live VU Meter + Optional Soft-RX Tap ---
        af = ttk.LabelFrame(self.root, text=f"1. Native Audio Hardware ({backend_name()})", style="Card.TLabelframe", padding=10)
        af.pack(fill="x", padx=12, pady=6)

        row_a = ttk.Frame(af, style="Card.TFrame")
        row_a.pack(fill="x")
        ttk.Label(row_a, text="Operator Mic:", style="Card.TLabel").pack(side="left")
        self.in_var = tk.StringVar()
        self.in_cb = ttk.Combobox(row_a, textvariable=self.in_var, state="readonly", width=36)
        self.in_cb.pack(side="left", padx=(6, 12))

        ttk.Label(row_a, text="Speaker Out:", style="Card.TLabel").pack(side="left")
        self.out_var = tk.StringVar()
        self.out_cb = ttk.Combobox(row_a, textvariable=self.out_var, state="readonly", width=34)
        self.out_cb.pack(side="left", padx=(6, 8))
        self.out_cb.bind("<<ComboboxSelected>>", lambda _e: self.player.set_device(self._selected_out_id()))

        ttk.Button(row_a, text="Refresh", command=self._refresh_audio_devices).pack(side="left")

        row_vu = ttk.Frame(af, style="Card.TFrame")
        row_vu.pack(fill="x", pady=(8, 0))
        self.mic_test_btn = ttk.Button(row_vu, text="Test Mic Level", command=self._toggle_mic_test)
        self.mic_test_btn.pack(side="left", padx=(0, 10))
        ttk.Label(row_vu, text="Mic VU:", style="Card.TLabel").pack(side="left")
        self.vu_canvas = tk.Canvas(row_vu, height=18, bg="#0d1117", highlightthickness=1, highlightbackground="#30363d")
        self.vu_canvas.pack(side="left", fill="x", expand=True, padx=8)
        self.vu_txt = ttk.Label(row_vu, text="— dBFS", style="Muted.TLabel", width=12)
        self.vu_txt.pack(side="left")

        # Optional Read-Only Soft-RX Turbo Audio Tap
        row_tap = ttk.Frame(af, style="Card.TFrame")
        row_tap.pack(fill="x", pady=(8, 0))
        st0 = self.state.status_dict()
        self.soft_rx_var = tk.BooleanVar(value=False)
        self.soft_rx_chk = ttk.Checkbutton(
            row_tap, text="Soft-RX Turbo Tap (read-only RX radio audio rescue)",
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

        # --- Row 2: Two columns (Transport & Codec/PTT) ---
        mid = ttk.Frame(self.root)
        mid.pack(fill="x", padx=12, pady=4)
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)

        # Left: Transport & Data2G
        tf = ttk.LabelFrame(mid, text="2. Transport & Data2G v1.0 KISS (`PHONELINK`)", style="Card.TLabelframe", padding=10)
        tf.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.tr_var = tk.StringVar(value="loopback")
        ttk.Label(tf, text="Transport Mode:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Combobox(tf, textvariable=self.tr_var, state="readonly", values=["loopback", "data2g"], width=18).grid(row=0, column=1, sticky="ew", padx=4)

        ttk.Label(tf, text="My Callsign (FROM):", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        self.call_var = tk.StringVar(value="N0CALL")
        ttk.Entry(tf, textvariable=self.call_var, width=18).grid(row=1, column=1, sticky="ew", padx=4)

        ttk.Label(tf, text="Data2G Submode:", style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        self.mode_var = tk.StringVar(value="n10-qpsk-r1/3")
        self.mode_cb = ttk.Combobox(tf, textvariable=self.mode_var, state="readonly",
                                    values=list(self.state.transport.modes.keys()), width=18)
        self.mode_cb.grid(row=2, column=1, sticky="ew", padx=4)

        self.dup_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(tf, text="DUP Control (+3 dB ctrl)", variable=self.dup_var).grid(row=3, column=0, columnspan=2, sticky="w", pady=2)

        ttk.Label(tf, text="Loopback Loss %:", style="Muted.TLabel").grid(row=4, column=0, sticky="w", pady=4)
        loss_f = ttk.Frame(tf, style="Card.TFrame")
        loss_f.grid(row=4, column=1, sticky="ew", padx=4)
        self.loss_var = tk.IntVar(value=0)
        self.loss_lbl = ttk.Label(loss_f, text="0%", style="Card.TLabel", width=4)
        tk.Scale(loss_f, from_=0, to=60, orient="horizontal", variable=self.loss_var, showvalue=False,
                 bg="#18202a", fg="#e6edf3", troughcolor="#0d1117", highlightthickness=0,
                 command=lambda v: self.loss_lbl.config(text=f"{int(float(v))}%")).pack(side="left", fill="x", expand=True)
        self.loss_lbl.pack(side="left")

        ttk.Label(tf, text="Data2G Host/Cmd/KISS:", style="Muted.TLabel").grid(row=5, column=0, sticky="w", pady=4)
        hc = ttk.Frame(tf, style="Card.TFrame")
        hc.grid(row=5, column=1, sticky="ew", padx=4)
        self.host_var = tk.StringVar(value="127.0.0.1")
        self.cmd_var = tk.StringVar(value="8300")
        self.kiss_var = tk.StringVar(value="8100")
        ttk.Entry(hc, textvariable=self.host_var, width=11).pack(side="left")
        ttk.Entry(hc, textvariable=self.cmd_var, width=5).pack(side="left", padx=2)
        ttk.Entry(hc, textvariable=self.kiss_var, width=5).pack(side="left")

        ttk.Button(tf, text="Apply / Connect Transport", command=self._apply_config).grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        tf.columnconfigure(1, weight=1)

        # Right: Codec, Streaming & PTT
        pf = ttk.LabelFrame(mid, text="3. Streaming Codec, Voice Pack & Push-To-Talk", style="Card.TLabelframe", padding=10)
        pf.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        ttk.Label(pf, text="TX Codec:", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        self.codec_var = tk.StringVar()
        self.codec_cb = ttk.Combobox(pf, textvariable=self.codec_var, state="readonly", width=34)
        self.codec_cb.grid(row=0, column=1, sticky="ew", padx=4)
        self._refresh_codec_choices()

        ttk.Label(pf, text="RX Voice Pack (OOB):", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=4)
        self.voice_var = tk.StringVar(value="Jasper")
        ttk.Combobox(pf, textvariable=self.voice_var, state="readonly", values=list(KITTEN_VOICES.keys()), width=18).grid(row=1, column=1, sticky="ew", padx=4)

        ttk.Label(pf, text="Call→Voice (e.g. W1AW=Bruno):", style="Muted.TLabel").grid(row=2, column=0, sticky="w", pady=4)
        self.map_var = tk.StringVar(value="")
        ttk.Entry(pf, textvariable=self.map_var).grid(row=2, column=1, sticky="ew", padx=4)

        # Streaming TX & block size row
        srow = ttk.Frame(pf, style="Card.TFrame")
        srow.grid(row=3, column=0, columnspan=2, sticky="ew", pady=4)
        self.live_tx_var = tk.BooleanVar(value=True)
        self.preview_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(srow, text="Live Stream TX (encode & send while speaking)",
                        variable=self.live_tx_var, command=self._on_live_tx_toggle).pack(side="left")
        ttk.Label(srow, text="Block:", style="Muted.TLabel").pack(side="left", padx=(8, 3))
        self.block_var = tk.StringVar(value="2 CWs (~1.9s)")
        ttk.Combobox(srow, textvariable=self.block_var, state="readonly",
                     values=list(BLOCK_CW_CHOICES.keys()), width=13).pack(side="left")

        opts = ttk.Frame(pf, style="Card.TFrame")
        opts.grid(row=4, column=0, columnspan=2, sticky="w", pady=2)
        self.nato_var = tk.BooleanVar(value=True)
        self.autoplay_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Preview before TX", variable=self.preview_var,
                        command=self._on_preview_toggle).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(opts, text="Auto-play RX (Live Stream)", variable=self.autoplay_var).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(opts, text="NATO prompt", variable=self.nato_var).pack(side="left")

        self.ptt_btn = tk.Button(
            pf, text="CLICK OR PRESS SPACEBAR TO TALK (STREAMING PTT)",
            bg="#1f6feb", fg="#ffffff", activebackground="#388bfd", activeforeground="#ffffff",
            font=("Sans", 11, "bold"), relief="flat", pady=12, cursor="hand2",
            command=self._toggle_ptt,
        )
        self.ptt_btn.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(8, 4))

        self.tx_status = ttk.Label(pf, text="Idle. Select your mic above and test level or press PTT.", style="Muted.TLabel", wraplength=460)
        self.tx_status.grid(row=6, column=0, columnspan=2, sticky="w")

        # Preview confirmation bar (hidden until preview ready)
        self.prev_frame = ttk.Frame(pf, style="Card.TFrame")
        self.prev_lbl = tk.Label(self.prev_frame, text="", bg="#2d2310", fg="#f2cc60",
                                 justify="left", anchor="w", wraplength=460, padx=8, pady=6, font=("Sans", 9))
        self.prev_lbl.pack(fill="x")
        pbtns = ttk.Frame(self.prev_frame, style="Card.TFrame")
        pbtns.pack(fill="x", pady=(4, 0))
        tk.Button(pbtns, text="Transmit Now", bg="#238636", fg="#fff", relief="flat", padx=12, pady=4,
                  font=("Sans", 9, "bold"), command=self._confirm_tx).pack(side="left")
        tk.Button(pbtns, text="Cancel", bg="#30363d", fg="#e6edf3", relief="flat", padx=10, pady=4,
                  command=self._cancel_preview).pack(side="left", padx=6)
        pf.columnconfigure(1, weight=1)

        # --- Row 3: Received Overs ---
        rf = ttk.LabelFrame(self.root, text="4. Received Overs (Live RX plays immediately; archived here for Replay)", style="Card.TLabelframe", padding=8)
        rf.pack(fill="both", expand=True, padx=12, pady=6)
        cols = ("id", "from", "codec", "snr", "pkts", "infill", "voice", "ms")
        self.rx_tree = ttk.Treeview(rf, columns=cols, show="headings", height=7)
        heads = [("id", "#", 35), ("from", "FROM", 85), ("codec", "Codec / Mode", 240), ("snr", "SNR", 65),
                 ("pkts", "Packets", 68), ("infill", "Infilled", 68), ("voice", "RX Voice", 165), ("ms", "Decode", 68)]
        for c, txt, w in heads:
            self.rx_tree.heading(c, text=txt)
            self.rx_tree.column(c, width=w, anchor="w")
        self.rx_tree.pack(side="left", fill="both", expand=True)
        rbtns = ttk.Frame(rf, style="Card.TFrame")
        rbtns.pack(side="left", fill="y", padx=(8, 0))
        ttk.Button(rbtns, text="Replay Selected", command=self._replay_selected).pack(fill="x", pady=2)
        ttk.Button(rbtns, text="Replay Latest", command=self._replay_latest).pack(fill="x", pady=2)

        # --- Row 4: Event Log ---
        lf = ttk.LabelFrame(self.root, text="Data2G / Transport Event Log", style="Card.TLabelframe", padding=6)
        lf.pack(fill="x", padx=12, pady=(0, 10))
        self.log_txt = tk.Text(lf, height=5, bg="#0d1117", fg="#8b949e", font=("Monospace", 9),
                               relief="flat", state="disabled")
        self.log_txt.pack(fill="x")

        self.root.bind("<space>", self._on_space)

    def _on_live_tx_toggle(self):
        if self.live_tx_var.get():
            self.preview_var.set(False)

    def _on_preview_toggle(self):
        if self.preview_var.get():
            self.live_tx_var.set(False)

    def _on_live_rx_pcm(self, pcm_int16):
        """Called directly from LiveStreamRxSession as 320 ms chunks finish decoding (<60 ms latency)."""
        if self.autoplay_var.get():
            self.player.write(pcm_int16)

    def _on_live_rx_end(self):
        self.player.finish_utterance()

    def _refresh_codec_choices(self):
        self.state.refresh_codecs()
        keys = list(self.state.codec_by_key.keys()) + (["voice_actor"] if voice_actor_available() else [])
        vals = [CODEC_LABELS.get(k, k) for k in keys] or ["(No codec checkpoints in ./models/)"]
        self._label_to_codec = dict(zip(vals, keys))
        self.codec_cb["values"] = vals
        if not self.codec_var.get() or self.codec_var.get() not in vals:
            self.codec_var.set(vals[0])

    def _refresh_audio_devices(self):
        self.in_devs = list_input_devices(include_monitors=False)
        self.tap_devs = list_input_devices(include_monitors=True)
        self.out_devs = list_output_devices()
        in_labels = [d.label for d in self.in_devs] or ["(No input mic found)"]
        tap_labels = [d.label for d in self.tap_devs] or ["(No audio sources found)"]
        out_labels = [d.label for d in self.out_devs] or ["(Default output)"]
        self.in_cb["values"] = in_labels
        self.tap_cb["values"] = tap_labels
        self.out_cb["values"] = out_labels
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
        for d in self.in_devs:
            if d.label == lbl:
                return d.id
        return None

    def _selected_tap_id(self) -> str | None:
        lbl = self.tap_var.get()
        for d in self.tap_devs:
            if d.label == lbl:
                return d.id
        return None

    def _selected_out_id(self) -> str | None:
        lbl = self.out_var.get()
        for d in self.out_devs:
            if d.label == lbl:
                return d.id
        return None

    def _toggle_soft_rx(self):
        want = bool(self.soft_rx_var.get())
        try:
            self.state.configure_soft_rx(want, self._selected_tap_id())
            self.tap_status_lbl.config(text="ACTIVE (12 kHz Turbo-JSCD)" if want else "Stopped")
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
        self._toggle_ptt()
        return "break"

    def _toggle_ptt(self):
        if self._busy:
            return
        if self.mic_testing:
            self._toggle_mic_test()
        codec = self._label_to_codec.get(self.codec_var.get(), "r8_225")
        is_acoustic = codec in ("r8_225", "r9_150")

        if not self.recording:
            self._cancel_preview()
            self.player.set_device(self._selected_out_id())
            try:
                on_pcm = None
                if is_acoustic:
                    live_tx = bool(self.live_tx_var.get()) and not bool(self.preview_var.get())
                    block_cws = BLOCK_CW_CHOICES.get(self.block_var.get(), 2)
                    self.state.start_stream_tx(codec, live_tx=live_tx, block_cws=block_cws)
                    self.streaming_tx_active = True
                    on_pcm = self.state.push_stream_tx_pcm
                else:
                    self.streaming_tx_active = False

                self.recorder = NativeMicRecorder(self._selected_in_id(), on_level=self._on_vu, on_pcm=on_pcm)
                self.recorder.start(capture=True)
                self.recording = True
                self.rec_t0 = time.monotonic()
                lbl = "STREAMING LIVE... PRESS SPACEBAR TO STOP" if (is_acoustic and self.live_tx_var.get() and not self.preview_var.get()) else "RECORDING... CLICK OR PRESS SPACEBAR TO STOP"
                self.ptt_btn.config(text=lbl, bg="#da3633", activebackground="#f85149")
                self.tx_status.config(text=f"Streaming from {self.in_var.get()}..." if self.streaming_tx_active else f"Recording from {self.in_var.get()}...")
            except Exception as e:
                self.state.cancel_stream_tx()
                self.streaming_tx_active = False
                messagebox.showerror("Mic Capture Error", str(e))
        else:
            self.recording = False
            self.ptt_btn.config(text="FLUSHING TAIL..." if self.streaming_tx_active else "ENCODING...", bg="#6e7681", state="disabled")
            wav_bytes = self.recorder.stop() if self.recorder else b""
            self.recorder = None
            self.vu_rms = self.vu_peak = 0.0
            self._busy = True
            was_stream = self.streaming_tx_active
            self.streaming_tx_active = False
            nato = bool(self.nato_var.get())
            preview = bool(self.preview_var.get())

            def _finish_worker():
                try:
                    if was_stream:
                        info = self.state.finish_stream_tx()
                    else:
                        info = self.state.encode_and_maybe_tx(wav_bytes, codec, nato=nato, preview_only=preview)
                    self.root.after(0, lambda: self._on_encode_done(info, None))
                except Exception as e:
                    self.root.after(0, lambda: self._on_encode_done(None, str(e)))

            threading.Thread(target=_finish_worker, daemon=True).start()

    def _on_encode_done(self, info: dict | None, err: str | None):
        self._busy = False
        self.ptt_btn.config(text="CLICK OR PRESS SPACEBAR TO TALK (STREAMING PTT)", bg="#1f6feb", state="normal")
        if err:
            self.tx_status.config(text=f"Error: {err}")
            return
        assert info is not None
        if not info.get("transmitted"):
            lines = []
            if "text" in info:
                warn = "  [LOW TX CONFIDENCE!]" if info.get("min_prob", 1.0) < 0.35 else ""
                lines.append(f"Heard: \"{info['text']}\" (mean={info['mean_prob']}, min={info['min_prob']}){warn}")
            tag = "tail flush" if info.get("streamed") else "enc"
            lines.append(f"{info['codec']}: {info['dur_s']}s -> {info['n_pkts']} KISS pkts ({info['wire_bytes']} B = {info['wire_bps']} bps, {tag} {info['enc_ms']} ms)")
            self.prev_lbl.config(text="\n".join(lines))
            self.prev_frame.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 0))
            self.tx_status.config(text="Ready — click 'Transmit Now' to send or 'Cancel'.")
        else:
            blk_s = f"{info['blocks']} blks, " if info.get("blocks") else ""
            tag = "tail flush" if info.get("streamed") else "enc"
            self.tx_status.config(
                text=f"Transmitted {blk_s}{info['n_pkts']} pkts ({info['wire_bytes']} B, {info['wire_bps']} bps, {tag} {info['enc_ms']} ms)."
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
        cmap = {}
        for part in self.map_var.get().split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() and v.strip():
                    cmap[k.strip().upper()] = v.strip()
        try:
            self.state.configure({
                "transport": self.tr_var.get(),
                "from_call": self.call_var.get(),
                "mode": self.mode_var.get(),
                "dup_ctrl": bool(self.dup_var.get()),
                "loopback_loss": self.loss_var.get() / 100.0,
                "default_voice": self.voice_var.get(),
                "call_voice_map": cmap,
                "stream_block_cws": BLOCK_CW_CHOICES.get(self.block_var.get(), 2),
                "d2g_host": self.host_var.get(),
                "d2g_cmd_port": int(self.cmd_var.get()),
                "d2g_kiss_port": int(self.kiss_var.get()),
            })
            self.mode_cb["values"] = list(self.state.transport.modes.keys())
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
        # Show real-time streaming TX telemetry while speaking!
        if self.recording and self.streaming_tx_active:
            st_tx = self.state.stream_tx_stats()
            if st_tx is not None:
                if st_tx["live_tx"]:
                    self.tx_status.config(
                        text=f"LIVE STREAMING: {st_tx['dur_s']:.1f}s | {st_tx['latents']} latents encoded | "
                             f"{st_tx['blocks_sent']} blks ({st_tx['pkts_sent']} pkts, {st_tx['wire_bytes']} B) sent"
                    )
                else:
                    self.tx_status.config(
                        text=f"PRE-ENCODING LIVE: {st_tx['dur_s']:.1f}s | {st_tx['latents']} latents ready (0ms wait on stop)"
                    )

        s = self.state.status_dict()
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
                snr = f"{it['snr_db']:+.1f} dB" if it["snr_db"] is not None else "—"
                inf = f"{int(it['reconstructed_frac']*100)}%" if it["reconstructed_frac"] > 0 else "0%"
                self.rx_tree.insert("", 0, values=(
                    iid, it["from_call"], it["kind"], snr,
                    f"{it['rx_pkts']}/{it['n_pkts']}", inf, it["voice_used"], f"{it['decode_ms']}ms",
                ))
                # Don't double-play acoustic overs that already streamed live to NativeAudioPlayer!
                if self.autoplay_var.get() and not it.get("streamed_live"):
                    play_wav_bytes(wav_b, self._selected_out_id())

        lines = [f"[{e['kind']}] {e['msg']}" for e in s["events"][-12:]]
        self.log_txt.config(state="normal")
        self.log_txt.delete("1.0", "end")
        self.log_txt.insert("1.0", "\n".join(reversed(lines)))
        self.log_txt.config(state="disabled")

        self.root.after(120, self._refresh_status_loop)

    def _on_close(self):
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
