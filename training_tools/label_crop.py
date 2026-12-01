# label_crops.py - alat pelabelan foto untuk melatih cargo_model (kosong / muatan / tertutup / forklift / bukan_truk).
# Jalankan di PowerShell, di folder aw.py (venv aktif):
#   python label_crops.py --src sampel_bak_v2 --out data_muatan --total 400
#   python label_crops.py --src fk_samples --out data_muatan --total 150 --default-label forklift   (mode periksa cepat: Enter = benar)
# Tombol:  k=kosong  m=muatan  t=tertutup  f=forklift  b=bukan_truk  s=lewati  u=urungkan terakhir  q=selesai
# Foto disalin (aslinya TIDAK diubah) ke <out>/<label>/<sesi>__<nama>.jpg  -> validasi per sesi di train_classifier.py jalan.
# Kemajuan disimpan di <out>/_labels.csv; dijalankan ulang = lanjut, foto yang sudah dilabel tidak muncul lagi.

import argparse
import csv
import os
import random
import shutil
import sys

import cv2
import numpy as np

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
KEYS = {ord("k"): "kosong", ord("m"): "muatan", ord("t"): "tertutup", ord("f"): "forklift", ord("b"): "bukan_truk"}


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def pick(src, total, per_session, seed, done):
    rng = random.Random(seed)
    sessions = {}
    for dp, dn, fns in os.walk(src):
        dn[:] = [d for d in dn if not d.startswith("_")]
        rel = os.path.relpath(dp, src)
        if rel == ".":
            continue
        sess = rel.split(os.sep)[0]
        for fn in fns:
            if fn.lower().endswith(EXT):
                p = os.path.join(dp, fn)
                if p not in done:
                    sessions.setdefault(sess, []).append(p)
    for v in sessions.values():
        rng.shuffle(v)
    names = sorted(sessions)
    rng.shuffle(names)
    out, taken = [], {n: 0 for n in names}
    while len(out) < total:                      # bergiliran antar sesi supaya merata
        progressed = False
        for n in names:
            if len(out) >= total:
                break
            if taken[n] < per_session and sessions[n]:
                out.append((n, sessions[n].pop()))
                taken[n] += 1
                progressed = True
        if not progressed:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data_muatan")
    ap.add_argument("--total", type=int, default=400)
    ap.add_argument("--per-session", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--default-label", default="", help="mode periksa cepat: Enter/Spasi = terima label ini")
    ap.add_argument("--dry-run", action="store_true", help="hanya tampilkan rencana pilihan, tanpa jendela")
    a = ap.parse_args()
    if a.default_label and a.default_label not in KEYS.values():
        sys.exit(f"--default-label harus salah satu dari {sorted(KEYS.values())}")

    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "_labels.csv")
    done, rows = set(), []
    if os.path.isfile(csv_path):
        with open(csv_path, encoding="utf-8", newline="") as f:
            for r in csv.reader(f):
                if len(r) >= 3:
                    rows.append(r); done.add(r[0])
    todo = pick(a.src, a.total, a.per_session, a.seed, done)
    print(f"{len(done)} foto sudah dilabel sebelumnya; {len(todo)} foto dipilih sekarang dari {len({s for s, _ in todo})} sesi")
    if a.dry_run or not todo:
        return

    win = "label_crops"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)      # ukuran jendela = ukuran kanvas (tetap), tidak diregangkan
    CW, CH, TH = 1000, 760, 140                    # kanvas, tinggi area teks
    i, history = 0, []
    counts = {}
    for r in rows:
        counts[r[1]] = counts.get(r[1], 0) + 1
    while i < len(todo):
        sess, p = todo[i]
        im = read_image(p)
        if im is None or im.size == 0:
            i += 1
            continue
        h, w = im.shape[:2]
        area_h = CH - TH
        sc = min(CW / float(w), area_h / float(h))           # pas ke area gambar, proporsi tetap (boleh diperbesar)
        nw, nh = max(1, int(w * sc)), max(1, int(h * sc))
        view = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA)
        canvas = np.zeros((CH, CW, 3), np.uint8)
        x0, y0 = (CW - nw) // 2, (area_h - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = view
        cv2.rectangle(canvas, (x0, y0), (x0 + nw - 1, y0 + nh - 1), (90, 90, 90), 1)
        t1 = f"{i + 1}/{len(todo)}  {sess}  ({w}x{h})"
        t2 = "k=kosong  m=muatan  t=tertutup  f=forklift  b=bukan_truk  s=lewati  u=urungkan  q=selesai"
        t3 = "sudah: " + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "-")
        if a.default_label:
            t2 = f"Enter/Spasi = {a.default_label}   |   " + t2
        for j, t in enumerate((t1, t2, t3)):
            cv2.putText(canvas, t, (10, area_h + 34 + j * 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, canvas)
        k = cv2.waitKey(0) & 0xFF
        if k == ord("q") or k == 27:
            break
        if k == ord("u") and history:
            lab, dst, src_p = history.pop()
            try:
                os.remove(dst)
            except OSError:
                pass
            rows = [r for r in rows if r[0] != src_p]
            counts[lab] = max(0, counts.get(lab, 1) - 1)
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(rows)
            i -= 1
            todo[i] = (todo[i][0], src_p)
            continue
        lab = KEYS.get(k)
        if lab is None and a.default_label and k in (13, 32):
            lab = a.default_label
        if k == ord("s"):
            i += 1
            continue
        if lab is None:
            continue
        d = os.path.join(a.out, lab)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"{sess}__{os.path.basename(p)}")
        shutil.copy2(p, dst)
        rows.append([p, lab, sess])
        counts[lab] = counts.get(lab, 0) + 1
        history.append((lab, dst, p))
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows)
        i += 1
    cv2.destroyAllWindows()
    print("selesai. jumlah per kelas:", counts)
    print(f"berikutnya: python train_classifier.py --data {a.out} --out cargo_model_v2.pkl")


if __name__ == "__main__":
    main()