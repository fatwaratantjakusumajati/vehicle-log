"""Uji: apa yang dilihat model cam2 pada foto halaman depan (tanpa filter kelas).
Pakai (di folder plate-det):  python uji_mobil_putih.py foto.jpg
Foto = ...HALAMAN_DEPAN_20261125143737.jpg. Hasil: daftar label+kepercayaan, dan gambar uji_hasil.jpg."""
import sys, cv2
from ultralytics import YOLO
img = cv2.imread(sys.argv[1]); H, W = img.shape[:2]
x0, x1, y0, y1 = 0.5078, 0.975, 0.12, 0.9972            # ROI cam2 (sama dengan aw.py)
crop = img[int(y0*H):int(y1*H), int(x0*W):int(x1*W)]
for path in ("yolo11n_openvino_model", "yolo11n.pt"):
    try: m = YOLO(path, task="detect"); print("model:", path); break
    except Exception as e: print("gagal", path, e)
r = m.predict(crop, imgsz=960, conf=0.05, classes=None, verbose=False)[0]   # TANPA filter kelas
out = crop.copy(); ch, cw = crop.shape[:2]
for b in r.boxes:
    x, y, X, Y = [float(v) for v in b.xyxy[0]]
    nm = r.names[int(b.cls)]; cf = float(b.conf)
    print(f"{nm:12s} conf={cf:.2f} pusat(ROI)=({(x+X)/2/cw:.2f},{(y+Y)/2/ch:.2f}) lebar={int(X-x)}px")
    cv2.rectangle(out, (int(x), int(y)), (int(X), int(Y)), (0, 255, 0), 3)
    cv2.putText(out, f"{nm} {cf:.2f}", (int(x), max(20, int(y)-8)), 0, 1.0, (0, 255, 0), 2)
cv2.imwrite("uji_hasil.jpg", out); print("gambar: uji_hasil.jpg")