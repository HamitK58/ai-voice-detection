"""
src/native_audio.py
Windows Donanim Tabanli Ses Motoru (PortAudio / sounddevice)
- Bilgisayardaki TUM fiziksel mikrofon ve harici kulakliklari gercek isimleriyle listeler (hot-plug destekli)
- Windows mikrofon sessiz (Muted) durumunu otomatik algilar
- Canli Mikrofon Testi (Direct Monitor: kullanicinin kendi sesini anlik duymasi)
- Adobe Audition tarzi canli kayit + gercek zamanli dalga formu, dB VU ve 64-bant FFT spektrum akisi
"""

import time
import threading
import subprocess
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
import librosa


def check_windows_mic_mute() -> Dict[str, any]:
    """Windows varsayilan mikrofonunun ses seviyesi ve Muted (Fn+F9) durumunu okur."""
    ps_code = r"""
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
[Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioEndpointVolume {
    int f(); int g(); int h(); int i();
    int SetMasterVolumeLevelScalar(float fLevel, Guid pguidEventContext);
    int j();
    int GetMasterVolumeLevelScalar(out float pfLevel);
    int k(); int l(); int m(); int n();
    int SetMute([MarshalAs(UnmanagedType.Bool)] bool bMute, Guid pguidEventContext);
    int GetMute(out bool pbMute);
}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {
    int Activate(ref Guid id, int clsCtx, IntPtr activationParams, out IAudioEndpointVolume aev);
}
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {
    int f();
    int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice endpoint);
}
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumeratorComObject {}
public class MicStatusReader {
    public static string Read() {
        var en = (IMMDeviceEnumerator)(new MMDeviceEnumeratorComObject());
        IMMDevice dev;
        en.GetDefaultAudioEndpoint(1, 0, out dev);
        Guid iid = typeof(IAudioEndpointVolume).GUID;
        IAudioEndpointVolume vol;
        dev.Activate(ref iid, 23, IntPtr.Zero, out vol);
        float lvl; bool muted;
        vol.GetMasterVolumeLevelScalar(out lvl);
        vol.GetMute(out muted);
        return ((int)Math.Round(lvl * 100)) + "|" + (muted ? "1" : "0");
    }
}
"@
[MicStatusReader]::Read()
"""
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_code],
            capture_output=True, text=True, timeout=4
        )
        out = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        if "|" in out:
            vol_s, mut_s = out.split("|", 1)
            return {"volume_percent": int(vol_s), "is_muted": mut_s.strip() == "1"}
    except Exception:
        pass
    return {"volume_percent": -1, "is_muted": False}


class NativeAudioEngine:
    """PortAudio uzerinden canli cihaz tarama, direct-monitor mikrofon testi ve WAV kayit motoru."""

    def __init__(self, target_sr: int = 22050):
        self.target_sr = target_sr
        self._lock = threading.Lock()
        self._stream = None
        self._mode = "idle"  # "idle" | "monitor" | "record"
        self._active_device_name = ""
        self._stream_sr = 44100
        self._start_time = 0.0
        self._recorded_chunks: List[np.ndarray] = []

        # Gercek zamanli gorsellestirme tamponlari
        self._live_rms = 0.0
        self._live_peak = 0.0
        self._live_db = -96.0
        self._live_fft = [0] * 64
        self._wave_peaks = deque(maxlen=600)  # (min, max) tepe ciftleri (Audition tarzi)
        self._frame_seq = 0

    def list_input_devices(self, rescan: bool = True) -> Dict[str, any]:
        """
        Bilgisayardaki tum Windows ses giris cihazlarini (PC dahili mikrofon, takili kulaklik,
        USB/Bluetooth mikrofon) tazeleyip dondurur.
        """
        with self._lock:
            is_busy = self._mode != "idle"

        # Yalnizca bosta iken PortAudio'yu tazele (yeni takilan kulakliklari gormek icin)
        if rescan and not is_busy:
            try:
                sd._terminate()
                sd._initialize()
            except Exception:
                pass

        devs = sd.query_devices()
        apis = sd.query_hostapis()
        default_in, _ = sd.default.device

        # Oncelik sirasi: Windows DirectSound -> MME -> WASAPI (en uyumlu ve net isimler)
        preferred_apis = ["Windows DirectSound", "Windows WASAPI", "MME"]
        seen_names = set()
        cleaned = []

        for api_pref in preferred_apis:
            for idx, d in enumerate(devs):
                if d["max_input_channels"] <= 0:
                    continue
                api_name = apis[d["hostapi"]]["name"]
                if api_name != api_pref:
                    continue
                raw_name = d["name"].strip()
                # Windows sanal eslestiricilerini en alta veya tekil birak
                norm_key = raw_name.lower()[:28]
                if norm_key in seen_names:
                    continue
                seen_names.add(norm_key)

                # Kategori etiketi
                low = raw_name.lower()
                if any(k in low for k in ["headset", "headphone", "kulakl", "airpods", "buds", "bluetooth", "hands-free", "usb", "earphone"]):
                    tag = "Kulaklık / Harici"
                elif any(k in low for k in ["stereo", "karışım", "karisim", "loopback"]):
                    tag = "Sistem Sesi"
                elif any(k in low for k in ["ai noise", "intelligo", "virtual"]):
                    tag = "Sanal Giriş"
                elif any(k in low for k in ["birincil", "eşleştirici", "primary", "mapper"]):
                    tag = "Sistem Varsayılanı"
                else:
                    tag = "PC Dahili"

                cleaned.append({
                    "id": idx,
                    "name": raw_name,
                    "label": f"{tag}: {raw_name}",
                    "api": api_name,
                    "channels": int(d["max_input_channels"]),
                    "samplerate": int(d["default_samplerate"]),
                    "is_default": idx == default_in,
                    "tag": tag
                })

        # Gercek PC mikrofonu veya kulakligi basa sirala (sanal/stereo mix'i sona)
        order_map = {"Kulaklık / Harici": 0, "PC Dahili": 1, "Sistem Varsayılanı": 2, "Sanal Giriş": 3, "Sistem Sesi": 4}
        cleaned.sort(key=lambda x: (order_map.get(x["tag"], 5), x["id"]))

        mic_hw = check_windows_mic_mute()
        return {
            "devices": cleaned,
            "count": len(cleaned),
            "windows_mic_muted": mic_hw["is_muted"],
            "windows_mic_volume": mic_hw["volume_percent"],
            "mode": self._mode
        }

    def _process_callback_block(self, mono: np.ndarray, sr: int):
        if len(mono) == 0:
            return
        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        pk = float(np.max(np.abs(mono)))
        mn = float(np.min(mono))
        mx = float(np.max(mono))
        db = float(20.0 * np.log10(rms + 1e-6))

        # 64-bant FFT spektrum (0..255 olceginde canli spektrogram selalesi icin)
        n = min(len(mono), 1024)
        seg = mono[-n:]
        if n < 512:
            seg = np.pad(seg, (0, 512 - n))
            n = 512
        win = np.hanning(n).astype(np.float32)
        spec = np.abs(np.fft.rfft(seg * win)) / (n / 2.0)
        spec_db = 20.0 * np.log10(spec + 1e-6)  # -120 .. 0 dB
        # Logaritmik olarak 64 banda ornekle
        n_bins = len(spec_db)
        idxs = np.unique(np.clip(np.geomspace(1, max(2, n_bins - 1), 65).astype(int), 0, n_bins - 1))
        bands = []
        for b in range(64):
            i0 = int((b / 64.0) ** 1.6 * (n_bins - 1))
            i1 = max(i0 + 1, int(((b + 1) / 64.0) ** 1.6 * (n_bins - 1)))
            val_db = float(np.max(spec_db[i0:min(i1, n_bins)]))
            norm = int(np.clip((val_db + 78.0) / 72.0 * 255.0, 0, 255))
            bands.append(norm)

        self._live_rms = rms
        self._live_peak = pk
        self._live_db = db
        self._live_fft = bands
        self._wave_peaks.append((round(mn, 4), round(mx, 4)))
        self._frame_seq += 1

    def stop(self):
        """Aktif kayit veya mikrofon testini guvenle durdurur."""
        with self._lock:
            st = self._stream
            self._stream = None
            prev_mode = self._mode
            self._mode = "idle"
        if st is not None:
            try:
                st.stop()
                st.close()
            except Exception:
                pass
        self._live_rms = 0.0
        self._live_peak = 0.0
        self._live_db = -96.0
        self._live_fft = [0] * 64
        return prev_mode

    def _pick_output_device_for_api(self, hostapi_idx: int) -> Optional[int]:
        devs = sd.query_devices()
        # Ayni host API'deki gercek hoparlor/kulaklik cikisini sec
        candidates = []
        for i, d in enumerate(devs):
            if d["hostapi"] == hostapi_idx and d["max_output_channels"] > 0:
                low = d["name"].lower()
                prio = 1 if ("ai noise" in low or "virtual" in low) else 0
                candidates.append((prio, i))
        if candidates:
            candidates.sort()
            return candidates[0][1]
        return None

    def start_monitor(self, device_id: Optional[int] = None) -> Dict[str, any]:
        """Mikrofon Testi: Secili mikrofondan sesi canli olarak hoparlor/kulakliga verir (Direct Monitor)."""
        self.stop()
        dev_idx = device_id if (device_id is not None and device_id >= 0) else sd.default.device[0]
        dev_info = sd.query_devices(dev_idx)
        sr = int(dev_info["default_samplerate"]) or 44100
        out_idx = self._pick_output_device_for_api(dev_info["hostapi"])

        self._wave_peaks.clear()
        self._start_time = time.time()
        self._stream_sr = sr
        self._active_device_name = dev_info["name"]

        def callback(indata, outdata, frames, time_info, status):
            mono = np.mean(indata, axis=1).astype(np.float32) if indata.ndim > 1 else indata.astype(np.float32)
            # Kendi sesini canli duy (0.9x kazanc, clipping korumali)
            out_sig = np.clip(mono * 0.9, -0.98, 0.98)
            if outdata.ndim == 2:
                outdata[:, 0] = out_sig
                if outdata.shape[1] > 1:
                    outdata[:, 1] = out_sig
            else:
                outdata[:] = out_sig
            self._process_callback_block(mono, sr)

        try:
            stream = sd.Stream(
                device=(dev_idx, out_idx),
                samplerate=sr,
                blocksize=1024,
                channels=(1, 2 if out_idx is not None and sd.query_devices(out_idx)["max_output_channels"] >= 2 else 1),
                dtype="float32",
                latency="low",
                callback=callback
            )
            stream.start()
        except Exception:
            # Bazi cihazlar sadece 2 kanal giris destekler -> 2 kanal fallback
            stream = sd.Stream(
                device=(dev_idx, out_idx),
                samplerate=sr,
                blocksize=1024,
                channels=(min(2, int(dev_info["max_input_channels"])), 2),
                dtype="float32",
                callback=callback
            )
            stream.start()

        with self._lock:
            self._stream = stream
            self._mode = "monitor"

        hw = check_windows_mic_mute()
        return {
            "status": "monitoring",
            "device_id": dev_idx,
            "device_name": self._active_device_name,
            "samplerate": sr,
            "windows_mic_muted": hw["is_muted"],
            "windows_mic_volume": hw["volume_percent"]
        }

    def start_recording(self, device_id: Optional[int] = None) -> Dict[str, any]:
        """Secili Windows mikrofonundan yuksek kaliteli gercek zamanli kayit baslatir."""
        self.stop()
        dev_idx = device_id if (device_id is not None and device_id >= 0) else sd.default.device[0]
        dev_info = sd.query_devices(dev_idx)
        sr = int(dev_info["default_samplerate"]) or 44100

        self._recorded_chunks = []
        self._wave_peaks.clear()
        self._start_time = time.time()
        self._stream_sr = sr
        self._active_device_name = dev_info["name"]

        def callback(indata, frames, time_info, status):
            mono = np.mean(indata, axis=1).astype(np.float32) if indata.ndim > 1 else indata.copy().astype(np.float32)
            self._recorded_chunks.append(mono.copy())
            self._process_callback_block(mono, sr)

        try:
            stream = sd.InputStream(
                device=dev_idx,
                samplerate=sr,
                blocksize=1024,
                channels=1,
                dtype="float32",
                callback=callback
            )
            stream.start()
        except Exception:
            stream = sd.InputStream(
                device=dev_idx,
                samplerate=sr,
                blocksize=1024,
                channels=min(2, int(dev_info["max_input_channels"])),
                dtype="float32",
                callback=callback
            )
            stream.start()

        with self._lock:
            self._stream = stream
            self._mode = "record"

        hw = check_windows_mic_mute()
        return {
            "status": "recording",
            "device_id": dev_idx,
            "device_name": self._active_device_name,
            "samplerate": sr,
            "windows_mic_muted": hw["is_muted"],
            "windows_mic_volume": hw["volume_percent"]
        }

    def stop_recording_and_save(self, target_wav: Path) -> Dict[str, any]:
        """Kaydi durdurur, 22.05 kHz standart WAV dosyasina yazar ve ozet dondurur."""
        self.stop()
        if not self._recorded_chunks:
            return {"ok": False, "error": "Kayıt verisi alınamadı."}

        raw = np.concatenate(self._recorded_chunks).astype(np.float32)
        sr = self._stream_sr
        if sr != self.target_sr:
            audio = librosa.resample(raw, orig_sr=sr, target_sr=self.target_sr).astype(np.float32)
        else:
            audio = raw

        sf.write(str(target_wav), audio, self.target_sr)
        rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
        pk = float(np.max(np.abs(audio))) if len(audio) else 0.0
        dur = len(audio) / self.target_sr

        return {
            "ok": True,
            "wav_path": target_wav,
            "duration": round(dur, 2),
            "rms": rms,
            "peak": pk,
            "device_name": self._active_device_name
        }

    def get_live_frame(self) -> Dict[str, any]:
        """Frontend'in Adobe Audition canli dalga formu, spektrogram ve VU metre cizimi icin anlik veri."""
        elapsed = (time.time() - self._start_time) if self._mode != "idle" else 0.0
        return {
            "mode": self._mode,
            "device_name": self._active_device_name,
            "elapsed": round(elapsed, 2),
            "rms": round(self._live_rms, 5),
            "peak": round(self._live_peak, 5),
            "db": round(self._live_db, 1),
            "fft": self._live_fft,
            "peaks": list(self._wave_peaks)[-260:],
            "seq": self._frame_seq
        }
