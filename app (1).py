import glob
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from remotezip import RemoteZip
import os
from datetime import datetime
from math import gcd

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import soundfile as sf
import streamlit as st
from scipy.signal import resample_poly, spectrogram
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET_SR = 16000
FRAME_S, HOP_S = 1.0, 0.5
WAVELET, LEVEL = "db4", 5
BANDS = ["A5", "D5", "D4", "D3", "D2", "D1"]
FEATURE_NAMES = [f"relE_{b}" for b in BANDS] + [f"logE_{b}" for b in BANDS]
LABELS = ["normal", "abnormal"]
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH, HISTORY_PATH = str(BASE_DIR / "model.joblib"), str(BASE_DIR / "history.csv")
DEFAULT_FOLDER = str(BASE_DIR / "dataset")




def pick_members(names, n, seed=42):
    """Pilih n file per kelas, dibagi rata antar id mesin (id_00, id_02, ...)."""
    rng = random.Random(seed)
    picked = []
    for label in ("normal", "abnormal"):
        groups = {}
        for nm in names:
            parts = nm.split("/")
            if len(parts) >= 2 and parts[-2] == label:
                gid = next((p for p in parts if p.startswith("id_")), "id_x")
                groups.setdefault(gid, []).append(nm)
        for g in groups.values():
            rng.shuffle(g)
        keys = sorted(groups)
        sel = []
        while len(sel) < n and any(groups[k] for k in keys):
            for k in keys:
                if groups[k] and len(sel) < n:
                    sel.append(groups[k].pop())
        picked += sel
    return picked

def download_dataset(folder, progress):
    url = "https://zenodo.org/records/3384388/files/6_dB_pump.zip?download=1"
    root = Path(folder).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with RemoteZip(url) as z:
        names = [i.filename for i in z.infolist() if i.filename.lower().endswith(".wav")]
    selected = pick_members(names, 60)
    if len(selected) < 120:
        raise ValueError("Dataset tidak memiliki 60 file untuk setiap kelas.")
    def fetch_one(name):
        dest = (root / name).resolve()
        if not dest.is_relative_to(root):
            raise ValueError("Path dataset tidak valid")
        if dest.exists() and dest.stat().st_size > 0:
            return
        with RemoteZip(url) as z:
            data = z.read(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(".part")
        temp.write_bytes(data)
        temp.replace(dest)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fetch_one, name) for name in selected]
        for i, job in enumerate(as_completed(jobs), 1):
            job.result()
            progress.progress(i / len(jobs))


def read_wav(src):
    try:
        data, sr = sf.read(src, always_2d=True, dtype="float32")
    except Exception as e:
        raise ValueError(f"File bukan WAV valid: {e}")
    if sr < 8000:
        raise ValueError(f"Sampling rate {sr} Hz terlalu rendah (minimal 8000 Hz).")
    info = {"sr_asli": sr, "kanal": data.shape[1], "durasi_s": round(len(data) / sr, 2)}
    y = data.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(sr, TARGET_SR)
        y = resample_poly(y, TARGET_SR // g, sr // g).astype("float32")
    if len(y) < int(FRAME_S * TARGET_SR):
        raise ValueError(f"Durasi terlalu pendek (minimal {FRAME_S} detik).")
    return y, info


def segment(y):
    n, h = int(FRAME_S * TARGET_SR), int(HOP_S * TARGET_SR)
    return np.stack([y[i:i + n] for i in range(0, len(y) - n + 1, h)])


def frame_features(frame):
    coeffs = pywt.wavedec(frame, WAVELET, level=LEVEL)
    e = np.array([np.sum(c ** 2) for c in coeffs])
    rel = e / (e.sum() + 1e-12)
    return np.concatenate([rel, np.log10(e + 1e-12)])


def file_features(y):
    return np.array([frame_features(f) for f in segment(y)])


@st.cache_data(show_spinner=False)
def cached_features(path):
    # Fitur tiap file dihitung sekali; melatih ulang (ganti k / porsi uji) jadi instan.
    try:
        return file_features(read_wav(path)[0])
    except ValueError:
        return None


def list_files(folder, max_per_class):
    files = []
    for label in LABELS:
        paths = sorted(glob.glob(os.path.join(folder, "**", label, "*.wav"), recursive=True))
        rng = np.random.default_rng(42)
        if len(paths) > max_per_class:
            paths = [str(p) for p in rng.choice(paths, max_per_class, replace=False)]
        files += [(p, LABELS.index(label)) for p in paths]
    return files


def train_model(folder, max_per_class, test_size, k, progress):
    files = list_files(folder, max_per_class)
    counts = {l: sum(1 for _, y in files if y == i) for i, l in enumerate(LABELS)}
    if min(counts.values()) < 4:
        raise ValueError(f"Data tidak cukup / kelas hilang: {counts}. "
                         "Folder harus berisi subfolder 'normal' dan 'abnormal'.")
    feats = {}
    for i, (p, _) in enumerate(files):
        f = cached_features(p)
        if f is not None:
            feats[p] = f
        progress.progress((i + 1) / len(files))
    files = [(p, y) for p, y in files if p in feats]
    counts_valid = {l: sum(1 for _, yy in files if yy == i) for i, l in enumerate(LABELS)}
    if min(counts_valid.values()) < 4:
        raise ValueError(
            f"Setelah file WAV yang gagal dibaca dikeluarkan, data valid per kelas tidak cukup: "
            f"{counts_valid}. Periksa file WAV pada folder normal dan abnormal."
        )
    paths = [p for p, _ in files]
    labels = [y for _, y in files]
    test_count = max(2, min(len(paths)-2, int(np.ceil(len(paths)*test_size))))
    tr_p, te_p = train_test_split(paths, test_size=test_count, stratify=labels, random_state=42)
    lab = dict(files)
    X_tr = np.vstack([feats[p] for p in tr_p]); y_tr = np.concatenate([[lab[p]] * len(feats[p]) for p in tr_p])
    X_te = np.vstack([feats[p] for p in te_p]); y_te = np.concatenate([[lab[p]] * len(feats[p]) for p in te_p])
    if k > len(X_tr):
        raise ValueError("Nilai k melebihi jumlah frame latih.")
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, weights="distance"))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, labels=[0, 1], zero_division=0)
    file_true, file_pred = [], []
    for pth in te_p:
        file_true.append(lab[pth])
        file_pred.append(int(model.predict_proba(feats[pth])[:, 1].mean() >= 0.5))
    res = {
        "model": model, "k": k, "counts": counts, "n_train_files": len(tr_p), "n_test_files": len(te_p),
        "cm": confusion_matrix(y_te, pred, labels=[0, 1]), "acc_frame": accuracy_score(y_te, pred),
        "acc_file": accuracy_score(file_true, file_pred),
        "prec": p, "rec": r, "f1": f, "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    return res


def predict(model, y):
    """
    Menghasilkan indeks kemiripan kelas NORMAL (0-100).
    Nilai ini adalah skor indikatif dari model, bukan pengukuran
    kesehatan mekanis pompa yang tersertifikasi.
    """
    X = file_features(y)

    # Jangan menganggap kolom ke-2 selalu abnormal tanpa memeriksa label model.
    classes = np.asarray(model[-1].classes_)
    abnormal_col = np.where(classes == 1)[0]
    if len(abnormal_col) != 1:
        raise ValueError(
            f"Model tidak memiliki kelas abnormal (label 1). Kelas model: {classes.tolist()}. "
            "Latih ulang menggunakan folder normal dan abnormal."
        )

    probabilities = model.predict_proba(X)
    p_abn = probabilities[:, int(abnormal_col[0])]
    p_abn = np.clip(p_abn, 0.0, 1.0)

    # Skor = rata-rata probabilitas NORMAL seluruh frame.
    score = float(np.round(100.0 * np.mean(1.0 - p_abn), 1))
    score = float(np.clip(score, 0.0, 100.0))

    if score >= 70:
        status = "NORMAL"
    elif score >= 40:
        status = "WASPADA"
    else:
        status = "INDIKASI ANOMALI"

    return X, p_abn, score, status


def plot_signal(y):
    t = np.arange(len(y)) / TARGET_SR
    fig, ax = plt.subplots(3, 1, figsize=(9, 8))
    ax[0].plot(t, y, lw=0.5); ax[0].set(title="Waveform", xlabel="Waktu (s)", ylabel="Amplitudo")
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))); fr = np.fft.rfftfreq(len(y), 1 / TARGET_SR)
    ax[1].semilogy(fr, spec + 1e-9, lw=0.5); ax[1].set(title="Spektrum", xlabel="Frekuensi (Hz)", ylabel="Magnitudo")
    f, tt, S = spectrogram(y, TARGET_SR, nperseg=512, noverlap=256)
    ax[2].pcolormesh(tt, f, 10 * np.log10(S + 1e-12), shading="auto")
    ax[2].set(title="Spektrogram (dB)", xlabel="Waktu (s)", ylabel="Frekuensi (Hz)")
    fig.tight_layout()
    return fig


def plot_cm(cm):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=LABELS, yticklabels=LABELS, xlabel="Prediksi", ylabel="Aktual")
    fig.tight_layout()
    return fig


st.set_page_config(page_title="Deteksi Anomali Pompa", layout="wide")
st.title("Deteksi Ketidakwajaran Pompa Industri Berbasis Audio")
st.caption("DWT + energi subband + k-NN | Dataset MIMII (pump) | Skor 0-100 adalah indeks kemiripan kelas normal, bukan sertifikasi alat.")

st.session_state.setdefault("history", [])

tab1, tab2, tab3 = st.tabs(["1. Data & Latih Model", "2. Uji / Prediksi", "3. Histori Pengujian"])

with tab1:
    st.markdown("Folder dataset harus berisi subfolder `normal` dan `abnormal`. "
                "Rekaman sendiri boleh ditaruh di struktur yang sama.")
    folder = st.text_input("Path folder dataset", DEFAULT_FOLDER)
    if st.button("Unduh dataset MIMII (60 normal + 60 abnormal)"):
        try:
            with st.spinner("Mengunduh sebagian dataset dari Zenodo..."):
                download_dataset(folder, st.progress(0.0))
            st.success("Dataset siap. Klik Latih model.")
        except Exception as e:
            st.error(f"Unduhan gagal: {e}. Coba lagi atau gunakan dataset lokal pada folder normal dan abnormal.")
    c1, c2, c3 = st.columns(3)
    max_pc = c1.slider("Maks. file per kelas", 20, 500, 60, 10)
    test_size = c2.slider("Porsi data uji", 0.1, 0.5, 0.3, 0.05)
    k = c3.slider("Nilai k (k-NN)", 1, 21, 5, 2)
    if st.button("Latih model", type="primary"):
        try:
            bar = st.progress(0.0)
            st.session_state["res"] = train_model(folder, max_pc, test_size, k, bar)
            st.success("Model selesai dilatih dan disimpan untuk sesi ini.")
        except Exception as e:
            st.error(str(e))
    res = st.session_state.get("res")
    if res:
        import io
        model_buffer = io.BytesIO()
        joblib.dump(res, model_buffer)
        st.download_button("Unduh model (JOBLIB)", model_buffer.getvalue(), file_name="model.joblib")
        st.subheader("Hasil evaluasi")
        m = st.columns(4)
        m[0].metric("Akurasi frame", f"{res['acc_frame']:.1%}")
        m[1].metric("Akurasi file", f"{res['acc_file']:.1%}")
        m[2].metric("F1 abnormal", f"{res['f1'][1]:.2f}")
        m[3].metric("Recall abnormal", f"{res['rec'][1]:.2f}")
        a, b = st.columns([1, 2])
        a.pyplot(plot_cm(res["cm"]))
        b.dataframe(pd.DataFrame({"precision": res["prec"], "recall": res["rec"], "f1": res["f1"]}, index=LABELS).round(3))
        b.write(f"File per kelas: {res['counts']} | latih {res['n_train_files']} file, uji {res['n_test_files']} file | k={res['k']} | {res['trained_at']}")

with tab2:
    res = st.session_state.get("res")
    if not res:
        st.info("Latih model dulu di tab 1.")
    else:
        up = st.file_uploader("Unggah file WAV", type=["wav"])
        if up:
            try:
                y, info = read_wav(up)
                X, p_abn, score, status = predict(res["model"], y)
            except ValueError as e:
                st.error(str(e)); st.stop()
            st.caption(f"Validasi OK: {info['sr_asli']} Hz, {info['kanal']} kanal, {info['durasi_s']} s (diresample ke {TARGET_SR} Hz, mono)")
            c1, c2, c3 = st.columns(3)
            c1.metric("Skor kesehatan pompa (indikatif)", f"{score}/100")
            c2.metric("Status", status)
            c3.metric("Frame terdeteksi anomali", f"{int((p_abn >= 0.5).sum())}/{len(p_abn)}")
            st.progress(int(round(score)))
            st.caption(
                f"Rata-rata keyakinan model terhadap kelas abnormal: "
                f"{100 * float(np.mean(p_abn)):.1f}% | "
                f"kemiripan terhadap kelas normal: {score:.1f}%"
            )
            st.warning(
                "Skor ini adalah indeks berbasis keluaran K-NN, bukan persentase kondisi fisik "
                "atau sisa umur pompa. Anomali tidak otomatis menunjukkan jenis kerusakan tertentu."
            )
            if score <= 1:
                st.error(
                    "Semua atau hampir semua frame dinilai abnormal oleh model. "
                    "Ini bukan berarti file gagal diunggah. Jika yang diuji adalah audio demo sintetis, "
                    "hasil dapat berbeda karena karakter suaranya tidak berasal dari rekaman MIMII. "
                    "Coba uji WAV normal asli dari dataset MIMII yang tidak dipakai saat pelatihan."
                )
            st.pyplot(plot_signal(y))
            df = pd.DataFrame(X, columns=FEATURE_NAMES)
            df.insert(0, "frame", range(len(df)))
            df["p_anomali"] = p_abn.round(3)
            st.subheader("Fitur DWT per frame & probabilitas anomali")
            st.dataframe(df.round(4))
            st.line_chart(df.set_index("frame")["p_anomali"])
            new = pd.DataFrame([{"waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "file": up.name,
                                 "skor": score, "status": status, "frame_anomali": int((p_abn >= 0.5).sum()),
                                 "total_frame": len(p_abn)}])
            if st.session_state.get("last_logged") != (up.name, up.size):
                st.session_state["history"].extend(new.to_dict("records"))
                st.session_state["last_logged"] = (up.name, up.size)
            report = (f"LAPORAN PENGUJIAN POMPA\nFile: {up.name}\nWaktu: {new.waktu[0]}\nSkor: {score}\nStatus: {status}\n"
                      f"Catatan: prototipe indikatif, bukan sertifikasi alat.\n\n") + df.to_csv(index=False)
            st.download_button("Ekspor laporan (CSV/teks)", report, file_name=f"laporan_{up.name}.csv")

with tab3:
    if st.session_state["history"]:
        h = pd.DataFrame(st.session_state["history"])
        st.dataframe(h.iloc[::-1])
        st.download_button("Unduh histori", h.to_csv(index=False), file_name="histori_pengujian.csv")
    else:
        st.info("Belum ada pengujian.")
