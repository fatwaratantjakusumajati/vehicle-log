"""Masukkan MASUK (dan opsional KELUAR) untuk sesi yang dibuang sistem, ke tabel vehicle_log.
Tidak mengubah kode cam1. Baris contoh disalin dari baris MASUK/SIKLUS_SELESAI yang sudah ada,
jadi kolom wajib & format gambar mengikuti tabel Anda.

Pakai (PowerShell):
  pip install psycopg2-binary
  $env:PGDSN="host=... port=5432 dbname=... user=... password=..."
  python kirim_manual.py --dry-run          # lihat dulu, tidak menulis
  python kirim_manual.py                    # tulis MASUK
  python kirim_manual.py --keluar "2026-11-20 15:20:00"   # + SIKLUS_SELESAI (opsional)
"""
import argparse, base64, os, sys
import psycopg2

ap = argparse.ArgumentParser()
ap.add_argument("--sesi", default="CAM1_20261120_150356_0001")
ap.add_argument("--masuk", default="2026-11-20 15:03:56")
ap.add_argument("--foto", default=r"evidence_cam1\_dibuang\CAM1_20261120_150356_0001.jpg")
ap.add_argument("--conf", type=float, default=0.90)
ap.add_argument("--keluar", default=None, help="waktu keluar (isi bila truknya sudah pergi)")
ap.add_argument("--status", default="Tidak Dapat Dipastikan", help="status_aktivitas utk KELUAR: Loading/Unloading/Tidak Dapat Dipastikan")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

if not os.path.exists(a.foto):
    sys.exit(f"foto tidak ada: {a.foto}")
raw = base64.b64encode(open(a.foto, "rb").read()).decode()

con = psycopg2.connect(os.environ["PGDSN"]); cur = con.cursor()
cur.execute("SELECT 1 FROM vehicle_log WHERE vehicle_id=%s LIMIT 1", (a.sesi,))
if cur.fetchone():
    sys.exit("sesi ini sudah ada di vehicle_log, dibatalkan")

def contoh(jenis):
    cur.execute("""SELECT * FROM vehicle_log WHERE kamera_id='cam1' AND jenis_kejadian=%s
                   ORDER BY id DESC LIMIT 1""", (jenis,))
    cols = [d[0] for d in cur.description]; row = cur.fetchone()
    if not row: sys.exit(f"tidak ada baris contoh {jenis}")
    return dict(zip(cols, row))

def gambar_seperti(c):  # ikuti format gambar yang sudah dipakai (dengan/ tanpa data URI)
    g = c.get("gambar_base64") or ""
    return ("data:image/jpeg;base64," + raw) if g.startswith("data:") else raw

def tulis(jenis, waktu, extra):
    c = contoh("MASUK" if jenis == "MASUK" else "SIKLUS_SELESAI")
    c.pop("id", None)
    c.update(timestamp=waktu, confidence=a.conf, vehicle_id=a.sesi, track_id=a.sesi,
             event_id=f"{a.sesi}_{jenis}", jenis_kejadian=jenis, gambar_base64=gambar_seperti(c),
             plat_nomor=None, plat_confidence=0, plat_ocr_status=None, plat_ocr_attempts=0,
             plat_ocr_last_try=None, created_at=None, is_false_positive=False)
    c.update(extra)
    c = {k: v for k, v in c.items() if k != "created_at"}   # biarkan default DB
    cols = ", ".join(f'"{k}"' for k in c); ph = ", ".join(["%s"] * len(c))
    print(f"-> {jenis} {waktu} | {a.sesi}")
    if not a.dry_run:
        cur.execute(f"INSERT INTO vehicle_log ({cols}) VALUES ({ph})", list(c.values()))

tulis("MASUK", a.masuk, dict(status_muatan="-", status_aktivitas=None, aktivitas_sumber=None,
                              aktivitas_alasan=None, aktivitas_confidence=None))
if a.keluar:
    tulis("SIKLUS_SELESAI", a.keluar, dict(status_aktivitas=a.status, aktivitas_sumber="koreksi_manual",
          aktivitas_alasan="dimasukkan manual: sesi sempat dibuang sistem", aktivitas_confidence=1))
if a.dry_run: con.rollback(); print("dry-run: tidak ada yang ditulis")
else: con.commit(); print("selesai")