# camera_status.py - pengecekan status banyak kamera (tanpa YOLO), berdiri sendiri, setting dari .env.
# Tidak meng-import aw.py. Membaca .env yang sama (satu folder dengan file ini).
#
# Jalankan:  python camera_status.py          (terus-menerus)
#            python camera_status.py --once   (cek sekali lalu keluar)
#
# ===== .env =====
# Sudah ada (dipakai bersama aw.py):
#   CAMERA_USER, CAMERA_PASS, CAMERA_HOST, CAMERA_PORT
# Baru (opsional, bawaan = gaya Hikvision seperti aw.py):
#   CAMERA_PATH_TEMPLATE=/Streaming/Channels/{ch}
# Daftar channel yang dipantau. TINGGAL TAMBAH channel di sini. Format tiap entri:
#   channel:Nama Kamera
#   CAMERA_CHANNELS=102:Loading Kiri,202:Loading Kanan,302:Halaman Depan
# Nama boleh dikosongkan (hanya "402") -> otomatis "Kamera D" (huruf sesuai urutan).
#
# Bentuk lain yang boleh dicampur:
#   102@192.168.1.201:Gudang   channel 102 di IP lain (user/pass/port sama dengan bawaan)
#   k=502:Parkir               paksa pakai huruf K (huruf tidak bergeser bila ada channel dihapus)
# Urutan lengkap: [huruf=]channel[@ip][:Nama]   (nama tidak boleh mengandung koma)
#
# Pengaturan pemantauan (opsional):
#   PROBE_INTERVAL_SECONDS=60   PROBE_FAIL_THRESHOLD=2   PROBE_TIMEOUT_SECONDS=8
#   N8N_STATUS_WEBHOOK_URL=     webhook TERPISAH untuk peringatan perubahan status
#   STATUS_FILE=camera_status.json
#   STATUS_HTTP_PORT=0          >0 untuk membuka http://ip-server:PORT/status

import itertools
import json
import os
import re
import socket
import string
import sys
import threading
import time
import urllib.error
import urllib.parse as up
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# ---------------- Konfigurasi ----------------
DEF_USER = os.getenv("CAMERA_USER", "")
DEF_PASS = os.getenv("CAMERA_PASS", "")
DEF_HOST = os.getenv("CAMERA_HOST", "")
DEF_PORT = int(os.getenv("CAMERA_PORT", "554") or 554)
PATH_TEMPLATE = os.getenv("CAMERA_PATH_TEMPLATE", "").strip() or "/Streaming/Channels/{ch}"
CHANNELS_RAW = os.getenv("CAMERA_CHANNELS", "")

INTERVAL = float(os.getenv("PROBE_INTERVAL_SECONDS", "60"))
FAIL_THRESHOLD = int(os.getenv("PROBE_FAIL_THRESHOLD", "2"))
PROBE_TIMEOUT = float(os.getenv("PROBE_TIMEOUT_SECONDS", "8"))
STATUS_WEBHOOK = os.getenv("N8N_STATUS_WEBHOOK_URL", "").strip()
STATUS_FILE = os.getenv("STATUS_FILE", "camera_status.json").strip()
HTTP_PORT = int(os.getenv("STATUS_HTTP_PORT", "0") or 0)

def _apply_ffmpeg_options():
    """Hanya dipanggil saat dijalankan sendiri. Bila dipanggil dari aw.py, opsi RTSP milik aw.py DIBIARKAN
    (variabel ini global satu proses, menimpanya akan mengubah perilaku reconnect kamera deteksi)."""
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"rtsp_transport;tcp|stimeout;{int(PROBE_TIMEOUT * 1_000_000)}"
    )

_STATUS = {}  # huruf kamera -> dict
_LOCK = threading.Lock()


# ---------------- Daftar kamera (dari CAMERA_CHANNELS) ----------------
def _mask(text):
    return re.sub(r"(://[^:/@\s]+:)[^@\s]+@", r"\1***@", str(text))


def _rtsp(host, port, channel):
    auth = f"{up.quote(DEF_USER, safe='')}:{up.quote(DEF_PASS, safe='')}@" if DEF_USER else ""
    path = PATH_TEMPLATE.format(ch=channel)
    if not path.startswith("/"):
        path = "/" + path
    return f"rtsp://{auth}{host}:{port}{path}"


def _letters():
    """A..Z, lalu AA, AB, ... bila lebih dari 26 kamera."""
    for n in itertools.count(1):
        for combo in itertools.product(string.ascii_uppercase, repeat=n):
            yield "".join(combo)


def load_targets():
    parsed = []  # (huruf_eksplisit atau None, channel, host, nama atau None)
    for raw in CHANNELS_RAW.split(","):
        raw = raw.strip()
        if not raw:
            continue
        name = None
        if ":" in raw:  # nama kamera = teks setelah ':' pertama
            raw, name = raw.split(":", 1)
            raw, name = raw.strip(), (name.strip() or None)
        letter = None
        if "=" in raw:
            letter, raw = raw.split("=", 1)
            letter = letter.strip().upper()
            raw = raw.strip()
            if not letter.isalpha():
                print(f"[STATUS] peringatan: huruf '{letter}' tidak valid -> entri '{raw}' dilewati")
                continue
        host = DEF_HOST
        if "@" in raw:
            raw, host = [x.strip() for x in raw.split("@", 1)]
        if not raw or not host:
            print(f"[STATUS] peringatan: entri tanpa channel/host dilewati (isi CAMERA_HOST di .env)")
            continue
        parsed.append((letter, raw, host, name))

    used = {l for l, _, _, _ in parsed if l}
    if len(used) != len([1 for l, _, _, _ in parsed if l]):
        print("[STATUS] peringatan: ada huruf eksplisit yang dobel di CAMERA_CHANNELS")
    free = (l for l in _letters() if l not in used)

    targets, seen = [], set()
    for letter, ch, host, name in parsed:
        if (host, ch) in seen:
            print(f"[STATUS] peringatan: channel {ch} di {host} dobel, yang kedua dilewati")
            continue
        seen.add((host, ch))
        letter = letter or next(free)
        targets.append({
            "id": letter.lower(), "name": name or f"Kamera {letter}", "host": host, "port": DEF_PORT,
            "channel": ch, "url": _rtsp(host, DEF_PORT, ch),
        })
    return targets


# ---------------- Pengecekan ----------------
def _frame_corrupted(frame):
    """Sama dengan _is_frame_corrupted di aw.py (blocky/noise)."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        bs = 16
        if h < bs * 4 or w < bs * 4:
            return False
        small = cv2.resize(gray, (w // bs, h // bs), interpolation=cv2.INTER_AREA).astype(np.int16)
        dx = np.abs(np.diff(small, axis=1))
        dy = np.abs(np.diff(small, axis=0))
        total = dx.size + dy.size
        if total == 0:
            return False
        extreme = int(np.count_nonzero(dx > 60)) + int(np.count_nonzero(dy > 60))
        return (extreme / total) > 0.35
    except Exception:
        return False


def _frame_blank(frame):
    try:
        return float(np.std(frame)) < 3.0
    except Exception:
        return False


def tcp_reachable(host, port, timeout=3.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def probe_stream(url):
    """Return (status, detail, latency). ONLINE | NO_FRAME | CORRUPT | BLANK | OFFLINE"""
    t0 = time.time()
    cap = None
    try:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            return "OFFLINE", "host terjangkau tapi stream gagal dibuka (cek user/pass/channel)", None
        frame = None
        for _ in range(3):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        lat = round(time.time() - t0, 2)
        if frame is None:
            return "NO_FRAME", "stream terbuka tapi tidak ada frame", lat
        if _frame_corrupted(frame):
            return "CORRUPT", "frame rusak/blocky", lat
        if _frame_blank(frame):
            return "BLANK", "gambar kosong/hitam", lat
        return "ONLINE", "", lat
    except Exception as e:
        return "OFFLINE", f"error: {e}", None
    finally:
        if cap is not None:
            cap.release()


# ---------------- Status, notifikasi, penyimpanan ----------------
def _fmt(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else None


def get_all_camera_status():
    with _LOCK:
        return {
            k: {
                "nama": v["name"], "host": v["host"], "channel": v["channel"],
                "status": v["status"], "detail": v["detail"], "latency_detik": v["latency"],
                "sejak": _fmt(v["since"]), "terakhir_online": _fmt(v["last_ok"]),
                "terakhir_dicek": _fmt(v["last_check"]),
            }
            for k, v in sorted(_STATUS.items(), key=lambda kv: (len(kv[0]), kv[0]))
        }


def _notify(t, prev, new, detail, latency=None):
    if not STATUS_WEBHOOK:
        return
    payload = {
        "jenis_kejadian": "STATUS_KAMERA",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "kamera_id": t["id"], "kamera_nama": t["name"], "host": t["host"], "channel": t["channel"],
        "status_sebelumnya": prev, "status_sekarang": new, "detail": detail,
        "latency_detik": latency,
    }
    try:
        req = urllib.request.Request(
            STATUS_WEBHOOK,
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "AristidesCameraMonitor/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            r.read()
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore").strip()[:200]
        except Exception:
            pass
        print(f"[STATUS] gagal kirim peringatan ke webhook: HTTP {e.code} {e.reason}" + (f" | {body}" if body else ""))
    except Exception as e:
        print(f"[STATUS] gagal kirim peringatan ke webhook: {e}")


def _save_file():
    if not STATUS_FILE:
        return
    try:
        tmp = os.path.join(BASE_DIR, STATUS_FILE + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(get_all_camera_status(), f, indent=2, ensure_ascii=False)
        os.replace(tmp, os.path.join(BASE_DIR, STATUS_FILE))
    except Exception as e:
        print(f"[STATUS] gagal menulis {STATUS_FILE}: {e}")


def record(t, status, detail, latency):
    now = time.time()
    with _LOCK:
        st = _STATUS.setdefault(t["id"], {
            "name": t["name"], "host": t["host"], "channel": t["channel"], "status": "UNKNOWN",
            "fails": 0, "since": now, "last_ok": None, "last_check": None, "detail": "", "latency": None,
        })
        prev = st["status"]
        st["last_check"], st["detail"], st["latency"] = now, detail, latency
        if status == "ONLINE":
            st["fails"], st["last_ok"], new = 0, now, "ONLINE"
        else:
            st["fails"] += 1
            # pertama kali dicek langsung dilaporkan; setelahnya butuh gagal beruntun (hindari alarm palsu)
            new = status if (prev == "UNKNOWN" or st["fails"] >= FAIL_THRESHOLD) else prev
        changed = new != prev
        if changed:
            st["status"], st["since"] = new, now
    mark = "OK " if status == "ONLINE" else "!! "
    print(f"[STATUS] {mark}[{t['id'].upper()}] {t['name']} (ch{t['channel']}, {t['host']}): {status}"
          f"{' - ' + detail if detail else ''}{f' ({latency}s)' if latency is not None else ''}")
    if changed:
        if prev != "UNKNOWN":
            print(f"[STATUS] *** PERUBAHAN [{t['id'].upper()}] {t['name']}: {prev} -> {new}")
        _notify(t, prev, new, detail, latency)


def _check_host_group(group):
    """Satu host dicek BERURUTAN (NVR membatasi sesi RTSP); host berbeda dicek PARALEL."""
    host, port = group[0]["host"], group[0]["port"]
    if not tcp_reachable(host, port):
        for t in group:
            record(t, "HOST_DOWN", f"{host}:{port} tidak terjangkau (mati/jaringan putus)", None)
        return
    for t in group:
        status, detail, lat = probe_stream(t["url"])
        record(t, status, detail, lat)
        time.sleep(0.5)


def check_all(targets):
    groups = {}
    for t in targets:
        groups.setdefault((t["host"], t["port"]), []).append(t)
    threads = [threading.Thread(target=_check_host_group, args=(g,), daemon=True) for g in groups.values()]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    snap = get_all_camera_status()
    ok = sum(1 for v in snap.values() if v["status"] == "ONLINE")
    bad = {f"{v['nama']}(ch{v['channel']})": v["status"] for k, v in snap.items()
           if v["status"] not in ("ONLINE", "UNKNOWN")}
    print(f"[STATUS] RINGKASAN: {ok}/{len(snap)} online" + (f" | bermasalah: {bad}" if bad else ""))
    _save_file()


# ---------------- HTTP & main ----------------
class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.rstrip("/") not in ("/status", ""):
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps(get_all_camera_status(), indent=2, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _print_targets(targets):
    print(f"[STATUS] memantau {len(targets)} kamera:")
    for t in targets:
        print(f"   [{t['id'].upper()}] {t['name']} (ch{t['channel']}) -> {_mask(t['url'])}")


def run_forever(targets=None):
    """Loop pemantauan. Dipanggil aw.py sebagai thread (atau oleh main() bila dijalankan sendiri).
    TIDAK pernah sys.exit dan tidak melempar error ke pemanggil: kalau gagal, hanya mencetak pesan."""
    try:
        if targets is None:
            targets = load_targets()
        if not targets:
            print("[STATUS] CAMERA_CHANNELS kosong di .env -> pemantauan status kamera tidak dijalankan")
            return
        _print_targets(targets)
        if HTTP_PORT > 0:
            try:
                srv = HTTPServer(("0.0.0.0", HTTP_PORT), _Handler)
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                print(f"[STATUS] endpoint aktif: http://<ip-server>:{HTTP_PORT}/status")
            except Exception as e:
                print(f"[STATUS] endpoint HTTP gagal dibuka di port {HTTP_PORT}: {e}")
        print(f"[STATUS] interval {INTERVAL:.0f}s")
        while True:
            t0 = time.time()
            try:
                check_all(targets)
            except Exception as e:  # satu putaran gagal tidak boleh menghentikan pemantauan
                print(f"[STATUS] error pada putaran pengecekan (dilanjutkan): {e}")
            time.sleep(max(1.0, INTERVAL - (time.time() - t0)))
    except Exception as e:
        print(f"[STATUS] pemantauan status kamera berhenti: {e}")


def main():
    """Dijalankan sendiri: python camera_status.py [--once]"""
    _apply_ffmpeg_options()
    targets = load_targets()
    if not targets:
        print("!! FATAL: CAMERA_CHANNELS kosong di .env. Contoh: CAMERA_CHANNELS=102,202,302")
        sys.exit(1)
    if "--once" in sys.argv:
        _print_targets(targets)
        check_all(targets)
        return
    try:
        run_forever(targets)
    except KeyboardInterrupt:
        print("\n[STATUS] dihentikan.")


if __name__ == "__main__":
    main()