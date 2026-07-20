# -*- coding: utf-8 -*-
"""
Aplikasi Web Klasifikasi Leukosit Berbasis Model CNN
====================================================
Fitur:
  - Login (session)
  - Input & simpan data pasien
  - Klasifikasi citra leukosit (granul / non granul) + deteksi OOD
  - Ekspor laporan hasil ke PDF (reportlab, offline)
"""

from flask import (Flask, request, jsonify, render_template,
                   redirect, url_for, session, send_file, flash)
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
import os
import base64
from datetime import datetime
from functools import wraps

# --- PDF (reportlab) ---
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

app = Flask(__name__)
# Kunci sesi diambil dari environment variable saat di-hosting.
# Di komputer sendiri, nilai cadangan di bawah sudah cukup.
app.secret_key = os.environ.get("SECRET_KEY", "kunci-lokal-ganti-saat-hosting-2026")
CORS(app)

# ==========================================================
# Akun login (demo sidang). Ganti/ tambah sesuai kebutuhan.
# ==========================================================
USERS = {
    "admin":  {"password": os.environ.get("ADMIN_PASSWORD", "admin123"),
               "nama": "Administrator Lab"},
    "analis": {"password": os.environ.get("ANALIS_PASSWORD", "analis123"),
               "nama": "Analis Kesehatan"},
}

# ==========================================================
# Load Model saat server start
# ==========================================================
# Folder tempat app.py berada. Semua jalur berkas dihitung dari sini agar
# aplikasi tetap menemukan model walau server menjalankannya dari folder lain
# (PythonAnywhere, Passenger/cPanel, dan systemd berperilaku seperti itu).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH  = os.path.join(BASE_DIR, "model_leukosit.h5")      # butuh TensorFlow penuh
TFLITE_PATH = os.path.join(BASE_DIR, "model_leukosit.tflite")  # cukup tflite-runtime

model = None              # objek Keras (mode "keras")
feature_extractor = None  # ekstraktor fitur untuk OOD (mode "keras")
interpreter = None        # objek TFLite (mode "tflite")
_tfl_in = None            # indeks tensor masukan
_tfl_feat = None          # indeks keluaran fitur
_tfl_pred = None          # indeks keluaran probabilitas
backend = None            # "tflite" atau "keras"

centroid = None
threshold = None
class_names = ['granul', 'non granul']
model_error = None

# Keterangan tiap kelas (dipakai di UI & laporan)
CLASS_INFO = {
    "granul":     "Leukosit granulosit (mis. neutrofil, eosinofil, basofil) - sitoplasma bergranula.",
    "non granul": "Leukosit agranulosit (mis. limfosit, monosit) - sitoplasma tanpa granula.",
}


def _import_tflite_interpreter():
    """Cari kelas Interpreter dari pustaka mana pun yang tersedia."""
    try:
        from ai_edge_litert.interpreter import Interpreter   # pustaka baru
        return Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter   # paling ringan (~3 MB)
        return Interpreter
    except ImportError:
        pass
    from tensorflow.lite import Interpreter                  # TensorFlow penuh
    return Interpreter


def _load_tflite():
    """Muat model TFLite. Kembalikan True bila berhasil."""
    global interpreter, _tfl_in, _tfl_feat, _tfl_pred, backend

    Interpreter = _import_tflite_interpreter()
    interpreter = Interpreter(model_path=TFLITE_PATH)
    interpreter.allocate_tensors()

    _tfl_in = interpreter.get_input_details()[0]["index"]
    outs = interpreter.get_output_details()

    # Keluaran dengan dimensi terakhir = jumlah kelas adalah probabilitas,
    # sisanya adalah vektor fitur untuk deteksi OOD.
    n_kelas = len(class_names)
    pred_out = [o for o in outs if int(o["shape"][-1]) == n_kelas]
    feat_out = [o for o in outs if int(o["shape"][-1]) != n_kelas]

    if len(outs) == 2 and pred_out and feat_out:
        _tfl_pred = pred_out[0]["index"]
        _tfl_feat = feat_out[0]["index"]
    else:
        # cadangan: pakai urutan seperti saat konversi (fitur, probabilitas)
        _tfl_feat = outs[0]["index"]
        _tfl_pred = outs[1]["index"]

    # Pastikan dimensi fitur cocok dengan centroid.npy, agar deteksi OOD sahih.
    dim_fitur = int([o for o in outs if o["index"] == _tfl_feat][0]["shape"][-1])
    if centroid is not None and dim_fitur != int(np.asarray(centroid).shape[-1]):
        raise ValueError(
            f"Dimensi fitur TFLite ({dim_fitur}) tidak cocok dengan "
            f"centroid.npy ({int(np.asarray(centroid).shape[-1])}). "
            f"Jalankan ulang konversi_tflite.py.")

    backend = "tflite"
    return True


def _load_keras():
    """Muat model Keras .h5 (butuh TensorFlow penuh)."""
    global model, feature_extractor, backend
    from tensorflow.keras.models import load_model, Model

    model = load_model(MODEL_PATH)
    feature_extractor = Model(inputs=model.input,
                              outputs=model.layers[-2].output)
    backend = "keras"
    return True


def load_ml_model():
    """
    Muat model. Urutan prioritas:
      1. model_leukosit.tflite  -> ringan, cocok untuk hosting gratis
      2. model_leukosit.h5      -> butuh TensorFlow penuh
    Kegagalan TIDAK mematikan aplikasi, hanya menonaktifkan prediksi.
    """
    global centroid, threshold, model_error

    # centroid & threshold dibutuhkan kedua mode
    try:
        centroid = np.load(os.path.join(BASE_DIR, "centroid.npy"))
        threshold = float(np.load(os.path.join(BASE_DIR, "threshold.npy")))
    except Exception as e:
        model_error = f"Gagal memuat centroid/threshold: {e}"
        print("PERINGATAN -", model_error)
        return

    if os.path.exists(TFLITE_PATH):
        try:
            _load_tflite()
            model_error = None
            print(f"OK - Model TFLite dimuat dari {TFLITE_PATH} (mode ringan)")
            print(f"OK - OOD aktif | threshold = {threshold:.2f}")
            return
        except Exception as e:
            print(f"INFO - TFLite gagal dimuat ({e}), mencoba model .h5 ...")

    if os.path.exists(MODEL_PATH):
        try:
            _load_keras()
            model_error = None
            print(f"OK - Model Keras dimuat dari {MODEL_PATH}")
            print(f"OK - OOD aktif | threshold = {threshold:.2f}")
            return
        except Exception as e:
            model_error = f"Gagal memuat model: {e}"
            print("PERINGATAN -", model_error)
            print("            Aplikasi tetap berjalan, prediksi dinonaktifkan.")
            return

    model_error = (f"Berkas model tidak ditemukan "
                   f"({TFLITE_PATH} maupun {MODEL_PATH})")
    print("PERINGATAN -", model_error)


def model_siap():
    """True bila salah satu mesin inferensi berhasil dimuat."""
    return backend is not None


def _infer(img_array):
    """Jalankan inferensi. Kembalikan (vektor_fitur, probabilitas)."""
    if backend == "tflite":
        interpreter.set_tensor(_tfl_in, img_array.astype(np.float32))
        interpreter.invoke()
        feat = interpreter.get_tensor(_tfl_feat)[0]
        pred = interpreter.get_tensor(_tfl_pred)[0]
        return np.asarray(feat), np.asarray(pred)

    feat = feature_extractor.predict(img_array, verbose=0)[0]
    pred = model.predict(img_array, verbose=0)[0]
    return np.asarray(feat), np.asarray(pred)


# ==========================================================
# Decorator: wajib login
# ==========================================================
def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            # untuk request API balikan JSON, untuk halaman redirect
            if request.path.startswith("/predict") or request.path.startswith("/report"):
                return jsonify({"error": "Sesi berakhir. Silakan login kembali."}), 401
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper


# ==========================================================
# Halaman: Login
# ==========================================================
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = USERS.get(username)
        if user and user["password"] == password:
            session["user"] = username
            session["nama"] = user["nama"]
            return redirect(url_for("index"))
        return render_template("login.html", error="Username atau kata sandi salah.")
    if "user" in session:
        return redirect(url_for("index"))
    return render_template("login.html", error=None)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ==========================================================
# Halaman utama (aplikasi)
# ==========================================================
@app.route("/", methods=["GET"])
@login_required
def index():
    return render_template(
        "index.html",
        nama=session.get("nama", "Pengguna"),
        model_loaded=model_siap(),
    )


# ==========================================================
# Status server (dipakai indikator koneksi)
# ==========================================================
@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "status": "ok",
        "model_loaded": model_siap(),
        "backend": backend,
        "model_error": model_error,
        "class_names": class_names,
    })


# ==========================================================
# Prediksi gambar
# ==========================================================
def _run_prediction(img_bytes):
    """Mengembalikan dict hasil prediksi dari bytes gambar."""
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((128, 128))
    img_array = np.asarray(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ---- Inferensi (TFLite atau Keras) ----
    feat, prediction = _infer(img_array)

    # ---- Deteksi OOD ----
    dist = float(np.linalg.norm(feat - centroid))

    if dist > threshold:
        return {
            "success": True,
            "predicted_class": "Bukan leukosit / tidak dikenali",
            "is_ood": True,
            "distance": round(dist, 2),
            "threshold": round(threshold, 2),
            "percentage": "-",
            "keterangan": "Citra tidak dikenali sebagai sampel leukosit oleh model.",
            "all_predictions": [],
        }

    predicted_index = int(np.argmax(prediction))
    predicted_class = class_names[predicted_index]
    probability = float(prediction[predicted_index])

    all_predictions = [
        {
            "class": class_names[i],
            "probability": float(prediction[i]),
            "percentage": f"{float(prediction[i]) * 100:.2f}%",
        }
        for i in range(len(class_names))
    ]

    return {
        "success": True,
        "predicted_class": predicted_class,
        "is_ood": False,
        "probability": probability,
        "percentage": f"{probability * 100:.2f}%",
        "keterangan": CLASS_INFO.get(predicted_class, ""),
        "all_predictions": all_predictions,
    }


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    if not model_siap():
        return jsonify({"error": model_error or "Model belum dimuat."}), 503
    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file gambar yang dikirim"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Nama file kosong"}), 400
    try:
        result = _run_prediction(file.read())
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Gagal memproses gambar: {str(e)}"}), 500


# ==========================================================
# Ekspor laporan PDF
# ==========================================================
def _draw_report(buf, data, img_bytes):
    """Membuat PDF laporan pemeriksaan ke buffer."""
    c = canvas.Canvas(buf, pagesize=A4)
    W, H = A4

    ink      = colors.HexColor("#0B1220")
    stain    = colors.HexColor("#7C3AED")   # ungu inti sel
    eosin    = colors.HexColor("#EC4899")   # pink eosin
    cyan     = colors.HexColor("#0891B2")
    muted    = colors.HexColor("#64748B")
    faint    = colors.HexColor("#94A3B8")
    line_col = colors.HexColor("#E2E8F0")
    panel    = colors.HexColor("#F8FAFC")

    m = 18 * mm                 # margin kiri/kanan
    CW = W - 2 * m              # lebar konten

    # ---------- util ----------
    def wrap(text, font, size, max_w):
        """Pecah teks jadi beberapa baris sesuai lebar."""
        words, lines, cur = str(text).split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if c.stringWidth(trial, font, size) <= max_w:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def section(title, y):
        """Judul seksi dengan penanda warna. Kembalikan y setelah judul."""
        c.setFillColor(stain)
        c.roundRect(m, y - 0.8 * mm, 2.6 * mm, 4.6 * mm, 1.2, fill=1, stroke=0)
        c.setFillColor(ink)
        c.setFont("Helvetica-Bold", 10.5)
        c.drawString(m + 6 * mm, y, title.upper())
        return y - 7.5 * mm

    # =====================================================
    # HEADER
    # =====================================================
    HDR = 32 * mm
    c.setFillColor(ink)
    c.rect(0, H - HDR, W, HDR, fill=1, stroke=0)

    logo_path = os.path.join(BASE_DIR, "static", "img", "logo1.png")
    tx = m
    if os.path.exists(logo_path):
        try:
            c.drawImage(ImageReader(logo_path), m, H - HDR + 7.5 * mm,
                        width=17 * mm, height=17 * mm,
                        preserveAspectRatio=True, mask='auto')
            tx = m + 23 * mm
        except Exception:
            pass

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(tx, H - 14 * mm, "LAPORAN HASIL KLASIFIKASI LEUKOSIT")
    c.setFillColor(faint)
    c.setFont("Helvetica", 8.5)
    c.drawString(tx, H - 19.5 * mm, "Sistem Klasifikasi Citra Leukosit Berbasis Model CNN")
    c.drawString(tx, H - 24.5 * mm,
                 "Metode: Convolutional Neural Network   |   Kelas: Granul / Non-granul")

    # garis aksen dua warna
    c.setFillColor(stain); c.rect(0, H - HDR - 1.4 * mm, W * 0.55, 1.4 * mm, fill=1, stroke=0)
    c.setFillColor(cyan);  c.rect(W * 0.55, H - HDR - 1.4 * mm, W * 0.45, 1.4 * mm, fill=1, stroke=0)

    y = H - HDR - 12 * mm

    # =====================================================
    # DATA PASIEN
    # =====================================================
    y = section("Data Pasien", y)

    rows = [
        ("Nama Pasien",         data.get("nama_pasien") or "-"),
        ("No. Rekam Medis",     data.get("no_rm") or "-"),
        ("Jenis Kelamin",       data.get("jenis_kelamin") or "-"),
        ("Umur",                f"{data.get('umur')} tahun" if data.get("umur") else "-"),
        ("Tanggal Pemeriksaan", data.get("tanggal") or "-"),
        ("Dokter / Analis",     data.get("pemeriksa") or "-"),
    ]

    ROW_H = 13 * mm
    n_rows = (len(rows) + 1) // 2
    box_h = n_rows * ROW_H
    box_top = y
    box_bot = y - box_h

    c.setFillColor(panel)
    c.setStrokeColor(line_col); c.setLineWidth(0.8)
    c.roundRect(m, box_bot, CW, box_h, 3 * mm, fill=1, stroke=1)

    # garis pemisah horizontal antar baris
    c.setStrokeColor(line_col); c.setLineWidth(0.5)
    for i in range(1, n_rows):
        yy = box_top - i * ROW_H
        c.line(m + 5 * mm, yy, m + CW - 5 * mm, yy)
    # garis pemisah vertikal tengah
    c.line(m + CW / 2, box_bot + 4 * mm, m + CW / 2, box_top - 4 * mm)

    for i, (label, val) in enumerate(rows):
        col, row = i % 2, i // 2
        cx = m + 7 * mm + col * (CW / 2)
        cy = box_top - row * ROW_H
        c.setFillColor(muted); c.setFont("Helvetica", 8)
        c.drawString(cx, cy - 5 * mm, label.upper())
        c.setFillColor(ink); c.setFont("Helvetica-Bold", 10.5)
        v = str(val)
        maxw = CW / 2 - 14 * mm
        while c.stringWidth(v, "Helvetica-Bold", 10.5) > maxw and len(v) > 4:
            v = v[:-2]
        if v != str(val):
            v += "\u2026"
        c.drawString(cx, cy - 10 * mm, v)

    y = box_bot - 11 * mm

    # =====================================================
    # HASIL PEMERIKSAAN
    # =====================================================
    y = section("Hasil Pemeriksaan", y)

    IMG = 56 * mm
    ix, iy = m, y - IMG
    c.setFillColor(colors.HexColor("#EFF2F7"))
    c.setStrokeColor(line_col); c.setLineWidth(0.8)
    c.roundRect(ix, iy, IMG, IMG, 3 * mm, fill=1, stroke=1)
    if img_bytes:
        try:
            c.saveState()
            path = c.beginPath()
            path.roundRect(ix + 1.5 * mm, iy + 1.5 * mm, IMG - 3 * mm, IMG - 3 * mm, 2 * mm)
            c.clipPath(path, stroke=0, fill=0)
            c.drawImage(ImageReader(io.BytesIO(img_bytes)),
                        ix + 1.5 * mm, iy + 1.5 * mm,
                        width=IMG - 3 * mm, height=IMG - 3 * mm,
                        preserveAspectRatio=True, anchor='c', mask='auto')
            c.restoreState()
        except Exception:
            c.restoreState()
    c.setFillColor(muted); c.setFont("Helvetica", 7.5)
    c.drawCentredString(ix + IMG / 2, iy - 5 * mm, "Citra spesimen yang dianalisis")

    # ----- panel hasil -----
    rx = ix + IMG + 9 * mm
    rw = W - m - rx
    is_ood = bool(data.get("is_ood", False))
    hasil = str(data.get("predicted_class", "-"))
    persen = str(data.get("percentage", "-"))

    c.setFillColor(muted); c.setFont("Helvetica", 8)
    c.drawString(rx, y - 4.5 * mm, "KLASIFIKASI MODEL")

    c.setFillColor(eosin if is_ood else stain)
    fs = 22 if len(hasil) <= 12 else 15
    c.setFont("Helvetica-Bold", fs)
    for k, ln in enumerate(wrap(hasil.upper(), "Helvetica-Bold", fs, rw)[:2]):
        c.drawString(rx, y - 13 * mm - k * (fs * 0.42 * mm), ln)

    c.setFillColor(muted); c.setFont("Helvetica", 8)
    c.drawString(rx, y - 24 * mm, "TINGKAT KEYAKINAN")
    c.setFillColor(ink); c.setFont("Helvetica-Bold", 16)
    c.drawString(rx, y - 31 * mm, persen)

    # bar probabilitas
    preds = data.get("all_predictions", []) or []
    by = y - 40 * mm
    for p in preds[:3]:
        pct = float(p.get("probability", 0)) * 100
        c.setFillColor(ink); c.setFont("Helvetica", 8)
        c.drawString(rx, by, str(p.get("class", "")))
        c.setFillColor(muted); c.setFont("Helvetica-Bold", 8)
        c.drawRightString(W - m, by, f"{pct:.1f}%")
        c.setFillColor(line_col)
        c.roundRect(rx, by - 4.4 * mm, rw, 2.4 * mm, 1.2 * mm, fill=1, stroke=0)
        bw = rw * (pct / 100.0)
        if bw > 0.8 * mm:
            c.setFillColor(stain)
            c.roundRect(rx, by - 4.4 * mm, bw, 2.4 * mm, 1.2 * mm, fill=1, stroke=0)
        by -= 10 * mm

    y = iy - 13 * mm

    # =====================================================
    # INTERPRETASI
    # =====================================================
    y = section("Interpretasi", y)

    ket = str(data.get("keterangan", "") or "-")
    ket_lines = wrap(ket, "Helvetica", 9.5, CW - 14 * mm)
    kb_h = max(16 * mm, 9 * mm + len(ket_lines) * 5 * mm)
    c.setFillColor(panel)
    c.setStrokeColor(line_col); c.setLineWidth(0.8)
    c.roundRect(m, y - kb_h, CW, kb_h, 3 * mm, fill=1, stroke=1)
    c.setFillColor(stain)
    c.roundRect(m, y - kb_h, 2.2 * mm, kb_h, 1.1 * mm, fill=1, stroke=0)
    c.setFillColor(ink); c.setFont("Helvetica", 9.5)
    text_h = len(ket_lines) * 5 * mm
    start = y - (kb_h - text_h) / 2 - 3.4 * mm
    for k, ln in enumerate(ket_lines):
        c.drawString(m + 8 * mm, start - k * 5 * mm, ln)

    y = y - kb_h - 11 * mm

    # =====================================================
    # PARAMETER MODEL (3 kartu)
    # =====================================================
    y = section("Parameter Model", y)

    cards = [
        ("Arsitektur",   "Convolutional Neural Network"),
        ("Ukuran Input", "128 \u00d7 128 piksel (RGB)"),
        ("Deteksi OOD",  "Aktif - penolakan citra asing"),
    ]
    gap = 4 * mm
    cwid = (CW - 2 * gap) / 3
    ch = 15 * mm
    for i, (lab, val) in enumerate(cards):
        cx = m + i * (cwid + gap)
        c.setFillColor(panel)
        c.setStrokeColor(line_col); c.setLineWidth(0.8)
        c.roundRect(cx, y - ch, cwid, ch, 2.5 * mm, fill=1, stroke=1)
        c.setFillColor(cyan); c.setFont("Helvetica-Bold", 7)
        c.drawString(cx + 4 * mm, y - 5.5 * mm, lab.upper())
        c.setFillColor(ink); c.setFont("Helvetica", 8.5)
        for k, ln in enumerate(wrap(val, "Helvetica", 8.5, cwid - 8 * mm)[:2]):
            c.drawString(cx + 4 * mm, y - 10.5 * mm - k * 4 * mm, ln)

    # =====================================================
    # TANDA TANGAN + FOOTER
    # =====================================================
    SIG_TOP = 56 * mm
    c.setStrokeColor(line_col); c.setLineWidth(0.7)
    c.line(m, SIG_TOP, W - m, SIG_TOP)

    pemeriksa = str(data.get("pemeriksa") or "-")
    c.setFillColor(muted); c.setFont("Helvetica", 9)
    c.drawRightString(W - m, SIG_TOP - 7 * mm, f"Jakarta, {data.get('tanggal', '-')}")
    c.drawRightString(W - m, SIG_TOP - 12.5 * mm, "Pemeriksa,")

    sig_line_y = SIG_TOP - 33 * mm
    c.setStrokeColor(muted); c.setLineWidth(0.7)
    c.line(W - m - 58 * mm, sig_line_y, W - m, sig_line_y)
    c.setFillColor(ink); c.setFont("Helvetica-Bold", 9.5)
    c.drawRightString(W - m, sig_line_y - 5 * mm, pemeriksa)

    # catatan di kiri
    c.setFillColor(muted); c.setFont("Helvetica-Oblique", 7.5)
    c.drawString(m, SIG_TOP - 7 * mm, "Catatan:")
    note = ("Hasil ini merupakan keluaran sistem bantu berbasis kecerdasan buatan dan "
            "bukan merupakan diagnosis akhir. Interpretasi klinis tetap memerlukan "
            "konfirmasi tenaga medis atau laboratorium yang berwenang.")
    for k, ln in enumerate(wrap(note, "Helvetica-Oblique", 7.5, CW * 0.52)):
        c.drawString(m, SIG_TOP - 12 * mm - k * 3.8 * mm, ln)

    # baris info cetak
    c.setFillColor(faint); c.setFont("Helvetica", 6.8)
    c.drawString(m, 9 * mm, "Dicetak otomatis oleh Sistem Klasifikasi Leukosit Berbasis CNN")
    c.drawRightString(W - m, 9 * mm,
                      "Dicetak: " + datetime.now().strftime("%d-%m-%Y %H:%M"))

    # garis warna bawah
    c.setFillColor(stain); c.rect(0, 0, W * 0.55, 3 * mm, fill=1, stroke=0)
    c.setFillColor(cyan);  c.rect(W * 0.55, 0, W * 0.45, 3 * mm, fill=1, stroke=0)

    c.showPage()
    c.save()


@app.route("/report", methods=["POST"])
@login_required
def report():
    """Terima data pasien + gambar, jalankan (ulang) prediksi bila perlu, kirim PDF."""
    try:
        # gambar
        img_bytes = None
        if "file" in request.files and request.files["file"].filename:
            img_bytes = request.files["file"].read()

        # kumpulkan field data
        data = {
            "nama_pasien":  request.form.get("nama_pasien", "-"),
            "no_rm":        request.form.get("no_rm", "-"),
            "jenis_kelamin": request.form.get("jenis_kelamin", "-"),
            "umur":         request.form.get("umur", ""),
            "tanggal":      request.form.get("tanggal") or datetime.now().strftime("%d-%m-%Y"),
            "pemeriksa":    request.form.get("pemeriksa") or session.get("nama", "-"),
        }

        # hasil prediksi: pakai yang dikirim frontend, atau hitung ulang
        if request.form.get("predicted_class"):
            data["predicted_class"] = request.form.get("predicted_class")
            data["percentage"] = request.form.get("percentage", "-")
            data["keterangan"] = request.form.get("keterangan", "")
            data["is_ood"] = request.form.get("is_ood", "false") == "true"
            preds = []
            classes = request.form.getlist("pred_class")
            probs = request.form.getlist("pred_prob")
            for cls, pr in zip(classes, probs):
                preds.append({"class": cls, "probability": float(pr)})
            data["all_predictions"] = preds
        elif img_bytes and model_siap():
            res = _run_prediction(img_bytes)
            data.update(res)

        buf = io.BytesIO()
        _draw_report(buf, data, img_bytes)
        buf.seek(0)
        fname = f"Laporan_{data['nama_pasien'].replace(' ', '_')}.pdf"
        return send_file(buf, mimetype="application/pdf",
                         as_attachment=True, download_name=fname)
    except Exception as e:
        return jsonify({"error": f"Gagal membuat PDF: {str(e)}"}), 500


# ==========================================================
# Muat model saat modul diimpor.
# Diperlukan oleh gunicorn / Passenger (cPanel) yang TIDAK
# menjalankan blok __main__ di bawah.
# ==========================================================
load_ml_model()

# alias untuk Passenger/cPanel (Rumahweb) yang mencari nama "application"
application = app


# ==========================================================
# Jalankan Server (hanya saat dijalankan langsung: python app.py)
# ==========================================================
def _alamat_lan():
    """Cari alamat IP komputer ini di jaringan WiFi/LAN."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))      # tidak benar-benar mengirim data
        ip = s.getsockname()[0]
    except Exception:
        ip = None
    finally:
        s.close()
    return ip


if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", 5000))
    ip = _alamat_lan()

    print("\n" + "=" * 58)
    print("  APLIKASI KLASIFIKASI LEUKOSIT - SERVER AKTIF")
    print("=" * 58)
    print(f"  Di komputer ini : http://localhost:{PORT}/login")
    if ip:
        print(f"  Dari HP/tablet  : http://{ip}:{PORT}/login")
        print("")
        print("  Syarat buka dari HP:")
        print("    1. HP dan komputer tersambung ke WiFi yang SAMA")
        print("    2. Ketik alamat di atas pada browser HP (Chrome/Safari)")
        print("    3. Jika gagal, izinkan Python di Windows Firewall")
    else:
        print("  Dari HP/tablet  : (alamat jaringan tidak terdeteksi)")
    print("")
    print("  Akun: admin / admin123   atau   analis / analis123")
    print("=" * 58 + "\n")

    # debug=False agar aman saat diakses perangkat lain di jaringan.
    # Ganti ke True hanya bila sedang mengembangkan sendiri.
    app.run(debug=False, host="0.0.0.0", port=PORT)
