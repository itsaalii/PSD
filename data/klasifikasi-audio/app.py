"""
=============================================================================
APLIKASI STREAMLIT: KLASIFIKASI & DETEKSI REAL-TIME AUDIO BERISIK (TUNED KNN - 4s)
Akurasi Model: 97.64% (5-Fold CV 97.58%, Precision Berisik 98.60%)
Dataset: 5.286 Baris Segmen Fitur (Sliding Window 4s / Hop 1s / Overlap 75%)
Visualisasi: Gelombang Real-Time (Live Streaming) & Gelombang Analisis Jendela 4s
Referensi Desain: https://psd-interpolasi.basisdata2-c.my.id/
Styling: CSS Mandiri (IBM Plex Sans, Ink, Paper, Teal, Slate, Rose)
Heroicons: 100% SVG Heroicons (Tanpa Emote/Emoji)
=============================================================================
"""

import os
import time
import numpy as np
import pandas as pd
import streamlit as st

# Import komponen kustom & utilitas (dengan reload dinamis)
import importlib
import components
importlib.reload(components)
import charts
importlib.reload(charts)
import audio_utils
importlib.reload(audio_utils)

import streamlit.components.v1 as st_components

from components import (
    get_tailwind_head,
    heroicon,
    render_app_header,
    render_notification_card,
    render_kpi_cards,
    render_model_eval_metrics,
    render_model_info_card,
    render_confusion_matrix,
    render_algorithms_benchmark,
    render_smooth_live_visualizer_html
)
from audio_utils import (
    load_knn_and_scaler,
    get_audio_input_devices,
    record_audio_chunk,
    predict_audio,
    trigger_sound_alert,
    analyze_audio_stream,
    SR_DEFAULT,
    CSV_PATH
)
from charts import (
    create_waveform_figure,
    create_mfcc_figure,
    create_file_waveform_timeline
)

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Deteksi Audio Berisik - Tuned KNN 97.64%",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Injeksi CSS Mandiri & IBM Plex Sans via st.html
st.html(get_tailwind_head())

# Inisialisasi Session State
if "monitoring" not in st.session_state:
    st.session_state.monitoring = False
if "history" not in st.session_state:
    st.session_state.history = []
if "consecutive_noisy" not in st.session_state:
    st.session_state.consecutive_noisy = 0
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "cycle_count" not in st.session_state:
    st.session_state.cycle_count = 0
if "file_analysis_result" not in st.session_state:
    st.session_state.file_analysis_result = None

# Memuat Model & Scaler
@st.cache_resource(show_spinner=False)
def get_model_and_scaler():
    try:
        return load_knn_and_scaler(), None
    except Exception as e:
        return (None, None), str(e)

(knn_model, feature_scaler), model_err = get_model_and_scaler()

# Render Header Halaman Utama
st.html(
    render_app_header(
        model_ready=(knn_model is not None),
        is_active=st.session_state.monitoring
    )
)

if model_err:
    st.html(f"""
<div class="rounded-xl border border-rose-300 bg-rose-50 p-4 text-sm text-rose-800 mb-6">
<div class="flex items-center gap-2 font-semibold">
{heroicon('exclamation_triangle', 'h-5 w-5 text-rose-600')}
<span>Gagal Memuat Model Tuned KNN</span>
</div>
<p class="mt-1 text-xs">{model_err}</p>
</div>
""")
    st.stop()

# =============================================================================
# Navigasi Tab (Pill Tab Bar Sesuai Referensi psd-interpolasi)
# =============================================================================
tab_monitoring, tab_data, tab_info = st.tabs([
    "Monitoring Real-Time",
    "Data & Ekstraksi Fitur",
    "Informasi Model"
])

# =============================================================================
# TAB 1: MONITORING REAL-TIME & UJI AUDIO
# =============================================================================
with tab_monitoring:
    # 1. Panel Kontrol di dalam Card
    with st.container(border=True):
        st.html(f"""
<div class="flex items-center justify-between pb-3 border-b border-slate-100 mb-3">
<div class="flex items-center gap-2">
{heroicon('adjustments_horizontal', 'h-5 w-5 text-teal-600')}
<span class="text-sm font-semibold text-slate-800">Panel Kontrol Deteksi Real-Time (Model Tuned KNN 97.64%)</span>
</div>
<span class="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
Sample Rate: 22.050 Hz &bull; Jendela Evaluasi Model 4.0s (88.200 sampel)
</span>
</div>
""")

        col_dev, col_dur, col_alarm = st.columns([2, 1.2, 1.2])
        
        devices = get_audio_input_devices()
        dev_names = [d["name"] for d in devices] if devices else ["Default Microphone"]
        
        with col_dev:
            selected_dev_name = st.selectbox(
                "Perangkat Mikrofon",
                options=dev_names,
                index=0,
                disabled=st.session_state.monitoring
            )
            selected_dev_idx = None
            if devices:
                for d in devices:
                    if d["name"] == selected_dev_name:
                        selected_dev_idx = d["index"]
                        break

        with col_dur:
            duration_val = st.selectbox(
                "Durasi Jendela Model",
                options=[2.0, 3.0, 4.0, 5.0],
                index=2, # Default 4.0s sesuai Model 4s
                format_func=lambda x: f"{x:.1f} Detik",
                disabled=st.session_state.monitoring
            )

        with col_alarm:
            st.write("")
            st.write("")
            sound_alert_enabled = st.checkbox(
                "Alarm Bip Panjang",
                value=True,
                help="Membunyikan nada bip panjang sistem (3 detik) saat terdeteksi kebisingan"
            )

        st.html("<div style='margin-bottom: 0.85rem;'></div>")

        col_btn1, col_btn2, col_btn3 = st.columns([1.5, 1.5, 1.5])
        
        with col_btn1:
            if not st.session_state.monitoring:
                if st.button("Mulai Monitoring Real-Time", type="primary", use_container_width=True):
                    st.session_state.monitoring = True
                    st.rerun()
            else:
                if st.button("Hentikan Monitoring", type="secondary", use_container_width=True):
                    st.session_state.monitoring = False
                    st.rerun()

        with col_btn2:
            test_single = st.button(
                f"Uji 1 Siklus ({duration_val:.0f} Detik)",
                type="secondary",
                use_container_width=True,
                disabled=st.session_state.monitoring,
                help="Merekam 1 jendela audio dan menganalisis seketika dengan model Tuned KNN"
            )

        with col_btn3:
            if st.button("Bersihkan Log Riwayat", type="secondary", use_container_width=True):
                st.session_state.history = []
                st.session_state.consecutive_noisy = 0
                st.session_state.cycle_count = 0
                st.session_state.latest_result = None
                st.session_state.live_samples = None
                st.session_state.live_peak = 0.0
                st.session_state.live_rms = 0.0
                st.session_state.audio_buffer = None
                st.rerun()

        st.html("<div style='margin-bottom: 0.85rem;'></div>")

        # Opsi Pengujian File Audio Tambahan
        with st.expander("Opsi Pengujian Tambahan: Uji File Rekaman Audio (.wav / .mp3)", expanded=False):
            st.markdown(
                "<p class='text-xs text-slate-500'>Unggah file rekaman suara untuk menguji performa model Tuned KNN secara per-segmen 4 detik tanpa memerlukan mikrofon aktif.</p>",
                unsafe_allow_html=True
            )
            uploaded_audio = st.file_uploader(
                "Pilih File Audio Rekaman:",
                type=["wav", "mp3", "ogg", "flac"],
                disabled=st.session_state.monitoring,
                help="File akan dianalisis dan dipotong ke dalam segmen 4 detik sesuai model training"
            )
            if uploaded_audio is not None:
                btn_analyze_file = st.button("Analisis Segmen File Audio", type="primary", use_container_width=False)
                if btn_analyze_file:
                    with st.spinner("Memproses sinyal dan mengekstrak 16 fitur per-segmen..."):
                        file_res = analyze_audio_stream(
                            uploaded_audio,
                            knn_model,
                            feature_scaler,
                            segment_duration=4.0,
                            sr=SR_DEFAULT
                        )
                        st.session_state.file_analysis_result = file_res
                        st.rerun()

    # Tampilkan Hasil Analisis File Audio (Jika Ada)
    if st.session_state.file_analysis_result is not None:
        f_res = st.session_state.file_analysis_result
        st.html(f"""
<div class="rounded-2xl border border-teal-200 bg-teal-50/50 p-5 my-4 shadow-sm">
<div class="flex items-center justify-between pb-3 border-b border-teal-200 mb-4">
<div class="flex items-center gap-2">
{heroicon('waveform', 'h-5 w-5 text-teal-600')}
<span class="text-sm font-semibold text-teal-900">Hasil Analisis File Audio ({f_res['total_duration']:.1f} Detik &bull; {f_res['n_segments']} Segmen 4s)</span>
</div>
<span class="rounded-full bg-teal-100 text-teal-800 text-xs px-3 py-1 font-semibold border border-teal-200">
Proporsi Berisik: {f_res['noisy_percentage']:.1f}%
</span>
</div>
<div class="grid grid-cols-2 md:grid-cols-4 gap-4 text-xs mb-3">
<div class="bg-white p-4 rounded-xl border border-teal-100 shadow-xs">
<span class="text-slate-500">Total Durasi</span>
<div class="text-sm font-bold text-slate-800 mt-1">{f_res['total_duration']:.1f} Detik</div>
</div>
<div class="bg-white p-4 rounded-xl border border-teal-100 shadow-xs">
<span class="text-slate-500">Jumlah Segmen 4s</span>
<div class="text-sm font-bold text-slate-800 mt-1">{f_res['n_segments']} Segmen</div>
</div>
<div class="bg-white p-4 rounded-xl border border-rose-100 shadow-xs">
<span class="text-rose-600 font-medium">Segmen Berisik</span>
<div class="text-sm font-bold text-rose-800 mt-1">{f_res['noisy_count']} Segmen</div>
</div>
<div class="bg-white p-4 rounded-xl border border-teal-100 shadow-xs">
<span class="text-teal-600 font-medium">Segmen Non-Berisik</span>
<div class="text-sm font-bold text-teal-800 mt-1">{f_res['clean_count']} Segmen</div>
</div>
</div>
</div>
""")
        fig_file = create_file_waveform_timeline(
            full_audio=f_res["full_audio"],
            segments=f_res["segments"],
            sr=SR_DEFAULT
        )
        st.plotly_chart(fig_file, use_container_width=True, config={"displayModeBar": False})

        st.html("<div style='margin-top: 0.85rem;'></div>")
        if st.button("Tutup Hasil Analisis File", type="secondary"):
            st.session_state.file_analysis_result = None
            st.rerun()

    # Eksekusi Uji 1 Siklus Seketika
    if test_single and not st.session_state.monitoring:
        with st.spinner(f"Merekam audio selama {duration_val:.1f} detik dari mikrofon..."):
            audio_data = record_audio_chunk(
                duration=duration_val,
                sr=SR_DEFAULT,
                device_index=selected_dev_idx
            )
            result = predict_audio(audio_data, knn_model, feature_scaler, sr=SR_DEFAULT)
            
            st.session_state.cycle_count += 1
            if result["prediction"] == 1:
                st.session_state.consecutive_noisy += 1
                if sound_alert_enabled:
                    trigger_sound_alert()
            else:
                st.session_state.consecutive_noisy = 0

            st.session_state.latest_result = result
            
            # Catat riwayat
            st.session_state.history.insert(0, {
                "siklus": st.session_state.cycle_count,
                "waktu": time.strftime("%H:%M:%S"),
                "status": result["status"],
                "confidence": result["confidence"],
                "rms": result["rms"],
                "centroid": result["centroid"],
                "zcr": result["zcr"]
            })
            st.rerun()

    st.html("<div style='margin-top: 1.25rem; margin-bottom: 0.5rem;'></div>")

    # Visualizer Gelombang Akustik Otomatis 60 FPS (Light Paper Palette, Tanpa Klasifikasi)
    st_components.html(render_smooth_live_visualizer_html(), height=230)

    st.html("<div style='margin-top: 0.75rem; margin-bottom: 0.5rem;'></div>")

    # Wadah Dinamis untuk Notifikasi, Metrik, dan Grafik Evaluasi Model
    notif_container = st.empty()
    metrics_container = st.empty()
    charts_container = st.empty()

    latest = st.session_state.latest_result

    if latest is not None:
        notif_container.html(
            render_notification_card(
                status=latest["status"],
                confidence=latest["confidence"],
                rms=latest["rms"],
                centroid=latest["centroid"],
                zcr=latest["zcr"],
                consecutive_noisy=st.session_state.consecutive_noisy
            )
        )

        metrics_container.html(
            render_kpi_cards(
                status=latest["status"],
                confidence=latest["confidence"],
                rms=latest["rms"],
                centroid=latest["centroid"],
                zcr=latest["zcr"],
                cycle=st.session_state.cycle_count
            )
        )

        with charts_container.container():
            st.html("<div style='margin-top: 1.25rem; margin-bottom: 0.75rem;'></div>")
            col_chart1, col_chart2 = st.columns([1.35, 1.0])
            with col_chart1:
                fig_wave = create_waveform_figure(
                    audio_samples=latest["audio_samples"],
                    sr=SR_DEFAULT,
                    status=latest["status"],
                    rms=latest["rms"]
                )
                st.plotly_chart(fig_wave, use_container_width=True, config={"displayModeBar": False})
            with col_chart2:
                fig_mfcc = create_mfcc_figure(
                    mfccs=latest["mfccs"],
                    status=latest["status"]
                )
                st.plotly_chart(fig_mfcc, use_container_width=True, config={"displayModeBar": False})
    else:
        notif_container.html(
            render_notification_card("STANDBY", 0.0, 0.0, 0.0, 0.0)
        )
        metrics_container.html(
            render_kpi_cards("STANDBY", 0.0, 0.0, 0.0, 0.0, cycle=0)
        )
        with charts_container.container():
            st.html("<div style='margin-top: 1.25rem; margin-bottom: 0.75rem;'></div>")
            col_chart1, col_chart2 = st.columns([1.35, 1.0])
            with col_chart1:
                fig_wave = create_waveform_figure(
                    np.zeros(int(SR_DEFAULT * duration_val)),
                    sr=SR_DEFAULT,
                    status="STANDBY"
                )
                st.plotly_chart(fig_wave, use_container_width=True, config={"displayModeBar": False})
            with col_chart2:
                fig_mfcc = create_mfcc_figure([0.0]*13, status="STANDBY")
                st.plotly_chart(fig_mfcc, use_container_width=True, config={"displayModeBar": False})

    # Loop Monitoring Berkelanjutan (Refresh per Durasi Jendela Model, misal setiap 4 detik)
    if st.session_state.monitoring:
        while st.session_state.monitoring:
            # 1. Rekam audio sesuai durasi jendela model (misal 4 detik)
            chunk = record_audio_chunk(
                duration=duration_val,
                sr=SR_DEFAULT,
                device_index=selected_dev_idx
            )
            
            # 2. Inferensi Model Tuned KNN pada audio jendela model penuh
            result = predict_audio(chunk, knn_model, feature_scaler, sr=SR_DEFAULT)
            
            st.session_state.cycle_count += 1
            if result["prediction"] == 1:
                st.session_state.consecutive_noisy += 1
                if sound_alert_enabled:
                    trigger_sound_alert()
            else:
                st.session_state.consecutive_noisy = 0

            st.session_state.latest_result = result
            
            st.session_state.history.insert(0, {
                "siklus": st.session_state.cycle_count,
                "waktu": time.strftime("%H:%M:%S"),
                "status": result["status"],
                "confidence": result["confidence"],
                "rms": result["rms"],
                "centroid": result["centroid"],
                "zcr": result["zcr"]
            })
            if len(st.session_state.history) > 50:
                st.session_state.history.pop()

            # 3. Render ulang Notifikasi & Metrik
            notif_container.html(
                render_notification_card(
                    status=result["status"],
                    confidence=result["confidence"],
                    rms=result["rms"],
                    centroid=result["centroid"],
                    zcr=result["zcr"],
                    consecutive_noisy=st.session_state.consecutive_noisy
                )
            )

            metrics_container.html(
                render_kpi_cards(
                    status=result["status"],
                    confidence=result["confidence"],
                    rms=result["rms"],
                    centroid=result["centroid"],
                    zcr=result["zcr"],
                    cycle=st.session_state.cycle_count
                )
            )

            # 4. Render Grafik Jendela Model (Refresh setiap 4 detik, tanpa grafik realtime di bawah)
            with charts_container.container():
                st.html("<div style='margin-top: 1.25rem; margin-bottom: 0.75rem;'></div>")
                col_chart1, col_chart2 = st.columns([1.35, 1.0])
                with col_chart1:
                    fig_wave = create_waveform_figure(
                        audio_samples=chunk,
                        sr=SR_DEFAULT,
                        status=result["status"],
                        rms=result["rms"]
                    )
                    st.plotly_chart(fig_wave, use_container_width=True, config={"displayModeBar": False})
                with col_chart2:
                    fig_mfcc = create_mfcc_figure(
                        mfccs=result["mfccs"],
                        status=result["status"]
                    )
                    st.plotly_chart(fig_mfcc, use_container_width=True, config={"displayModeBar": False})

    # Tabel Riwayat Log Deteksi Real-Time
    # Tabel Riwayat Log Deteksi Real-Time (Card Terpadu dengan Padding & Margin Konsisten)
    history_len = len(st.session_state.history)
    card_log_header = f"""
<section class="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm my-6">
<div class="flex items-center justify-between gap-3 border-b border-slate-200 px-5 py-4">
<div class="flex items-center gap-2">
{heroicon('clock', 'h-5 w-5 text-teal-600')}
<h2 class="text-base font-semibold text-slate-800">Riwayat Log Deteksi Real-Time</h2>
</div>
<span class="rounded-full bg-teal-50 px-3 py-1 text-xs font-medium text-teal-700 border border-teal-200">
{history_len} siklus tercatat
</span>
</div>
"""

    if history_len > 0:
        df_hist = pd.DataFrame(st.session_state.history)
        
        table_html = card_log_header + """
<div class="max-h-[50vh] overflow-auto">
<table class="custom-table min-w-full text-sm">
<thead>
<tr>
<th>Siklus</th>
<th>Waktu</th>
<th>Status</th>
<th class="text-right">Confidence</th>
<th class="text-right">RMS Energy</th>
<th class="text-right">Centroid (Hz)</th>
<th class="text-right">ZCR</th>
</tr>
</thead>
<tbody>
"""
        for _, row in df_hist.iterrows():
            if row['status'] == 'BERISIK':
                badge = """<span class="rounded-full bg-rose-50 px-2.5 py-1 text-xs font-semibold text-rose-700 border border-rose-200">BERISIK</span>"""
            else:
                badge = """<span class="rounded-full bg-teal-50 px-2.5 py-1 text-xs font-semibold text-teal-700 border border-teal-200">NON-BERISIK</span>"""

            table_html += f"""
<tr>
<td class="font-medium text-slate-500">#{int(row['siklus'])}</td>
<td class="text-slate-700">{row['waktu']}</td>
<td>{badge}</td>
<td class="text-right font-medium">{row['confidence']:.1f}%</td>
<td class="text-right font-mono text-xs">{row['rms']:.4f}</td>
<td class="text-right font-mono text-xs">{row['centroid']:.1f}</td>
<td class="text-right font-mono text-xs">{row['zcr']:.4f}</td>
</tr>
"""
        table_html += """
</tbody>
</table>
</div>
</section>
"""
        st.html(table_html)

        st.html("<div style='margin-top: 1rem;'></div>")
        csv_data = df_hist.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Unduh Log Riwayat CSV",
            data=csv_data,
            file_name=f"log_deteksi_audio_{time.strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="secondary"
        )
    else:
        empty_html = card_log_header + f"""
<div class="p-8 text-center text-sm text-slate-500">
<div class="flex justify-center mb-2">{heroicon('waveform', 'h-8 w-8 text-slate-300')}</div>
Belum ada data monitoring yang direkam. Klik <strong>Mulai Monitoring Real-Time</strong> atau <strong>Uji 1 Siklus</strong> untuk melihat hasil deteksi.
</div>
</section>
"""
        st.html(empty_html)


# =============================================================================
# TAB 2: DATA & EKSTRAKSI FITUR
# =============================================================================
@st.cache_data
def get_features_dataset():
    if os.path.exists(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    return pd.DataFrame()

with tab_data:
    df_features = get_features_dataset()
    if df_features.empty and not os.path.exists(CSV_PATH):
        st.warning(f"File {CSV_PATH} tidak ditemukan.")

    total_rows = len(df_features)
    n_clean = len(df_features[df_features["label"] == 0]) if not df_features.empty else 0
    n_noisy = len(df_features[df_features["label"] == 1]) if not df_features.empty else 0

    with st.container(border=True):
        st.html(f"""
<div class="flex items-center justify-between pb-3 border-b border-slate-100 mb-3">
<div class="flex items-center gap-2">
{heroicon('table', 'h-5 w-5 text-teal-600')}
<span class="text-sm font-semibold text-slate-800">Dataset Fitur Audio (Segmentasi 4s - Hop 1s / Overlap 75%)</span>
</div>
<span class="rounded-full bg-teal-50 px-3 py-1 text-xs font-medium text-teal-700 border border-teal-200">
{total_rows:,} baris segmen fitur ({n_clean:,} Non-Berisik vs {n_noisy:,} Berisik)
</span>
</div>
<p class="text-xs text-slate-600 mb-3 leading-relaxed">
Dataset ini membagi sinyal rekaman audio ke dalam bingkai waktu 4.0 detik per segmen dengan pergeseran 1.0 detik (overlap 75%) serta pembersihan jeda hening (silence trimming RMS &ge; 0.015). Setiap baris berisi 16 parameter akustik domain waktu, frekuensi, dan spektral Mel yang digunakan untuk melatih model Tuned KNN hingga mencapai akurasi 97.64%.
</p>
""")

        if not df_features.empty:
            col_fil1, col_fil2, col_search = st.columns([1.5, 1.5, 2])
            with col_fil1:
                label_filter = st.selectbox(
                    "Filter Kategori Label:",
                    options=["Semua Kategori", "Berisik (1)", "Non-Berisik (0)"],
                    index=0
                )
            with col_search:
                search_query = st.text_input("Cari Nama File Audio:", placeholder="Contoh: 24-071...")

            filtered_df = df_features.copy()
            if label_filter == "Berisik (1)":
                filtered_df = filtered_df[filtered_df["label"] == 1]
            elif label_filter == "Non-Berisik (0)":
                filtered_df = filtered_df[filtered_df["label"] == 0]

            if search_query:
                filtered_df = filtered_df[filtered_df["file_name"].astype(str).str.contains(search_query, case=False)]

            st.html(f"""
<div class="grid grid-cols-1 sm:grid-cols-3 gap-4 my-4 text-xs">
<div class="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
<span class="text-slate-500 font-medium">Rata-rata RMS Energy</span>
<div class="text-lg font-bold text-slate-800 mt-1">{filtered_df['rms'].mean():.4f}</div>
<div class="text-slate-400 text-xs mt-0.5">Rentang: {filtered_df['rms'].min():.4f} - {filtered_df['rms'].max():.4f}</div>
</div>
<div class="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
<span class="text-slate-500 font-medium">Rata-rata Spectral Centroid</span>
<div class="text-lg font-bold text-slate-800 mt-1">{filtered_df['spectral_centroid'].mean():.1f} Hz</div>
<div class="text-slate-400 text-xs mt-0.5">Rentang: {filtered_df['spectral_centroid'].min():.1f} - {filtered_df['spectral_centroid'].max():.1f} Hz</div>
</div>
<div class="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
<span class="text-slate-500 font-medium">Rata-rata Zero Crossing Rate (ZCR)</span>
<div class="text-lg font-bold text-slate-800 mt-1">{filtered_df['zcr'].mean():.4f}</div>
<div class="text-slate-400 text-xs mt-0.5">Rentang: {filtered_df['zcr'].min():.4f} - {filtered_df['zcr'].max():.4f}</div>
</div>
</div>
""")

            st.html(f"""
<div class="flex items-center justify-between gap-3 my-4 px-1">
<div class="flex items-center gap-2">
{heroicon('table', 'h-4 w-4 text-teal-600')}
<h3 class="text-sm font-semibold text-slate-800 m-0">Daftar Fitur Segmen (Jendela 4 Detik per Segmen)</h3>
</div>
<span class="rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-600 font-medium border border-slate-200">
Menampilkan {len(filtered_df):,} dari {total_rows:,} data segmen
</span>
</div>
""")

            display_cols = ["file_name", "segment_idx", "label_name", "rms", "spectral_centroid", "zcr", "mfcc_1", "mfcc_2", "mfcc_3", "mfcc_4"]
            preview_df = filtered_df[display_cols].head(100)

            st.dataframe(
                preview_df,
                use_container_width=True,
                height=420,
                column_config={
                    "file_name": st.column_config.TextColumn("Nama File Audio"),
                    "segment_idx": st.column_config.NumberColumn("Segmen #", format="%d"),
                    "label_name": st.column_config.TextColumn("Label"),
                    "rms": st.column_config.NumberColumn("RMS", format="%.4f"),
                    "spectral_centroid": st.column_config.NumberColumn("Centroid (Hz)", format="%.1f"),
                    "zcr": st.column_config.NumberColumn("ZCR", format="%.4f"),
                    "mfcc_1": st.column_config.NumberColumn("MFCC 1", format="%.2f"),
                    "mfcc_2": st.column_config.NumberColumn("MFCC 2", format="%.2f"),
                    "mfcc_3": st.column_config.NumberColumn("MFCC 3", format="%.2f"),
                    "mfcc_4": st.column_config.NumberColumn("MFCC 4", format="%.2f"),
                }
            )

            st.html("<div style='margin-top: 1rem;'></div>")
            csv_filtered = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Unduh Dataset CSV",
                data=csv_filtered,
                file_name="audio_features_dataset_4s.csv",
                mime="text/csv",
                type="secondary"
            )


# =============================================================================
# TAB 3: INFORMASI MODEL & ARSITEKTUR
# =============================================================================
with tab_info:
    with st.container(border=True):
        st.html(f"""
<div class="flex items-center gap-2 pb-3 border-b border-slate-100 mb-3">
{heroicon('cpu', 'h-5 w-5 text-teal-600')}
<span class="text-sm font-semibold text-slate-800">Arsitektur Model & Metodologi Klasifikasi (Tuned KNN 4s - Akurasi 97.64%)</span>
</div>
<p class="text-xs text-slate-600 leading-relaxed">
Sistem klasifikasi audio ini dibangun melalui pemrosesan sinyal digital (PSD) dan algoritma <strong>Tuned K-Nearest Neighbors (KNN)</strong> dengan durasi jendela analisis 4.0 detik (hop 1.0s / overlap 75%). Melalui pembersihan hening (silence trimming RMS &ge; 0.015) dan penskalaan RobustScaler, model berhasil mencapai <strong>Akurasi Uji 97.64%</strong>, <strong>5-Fold Cross Validation 97.58%</strong>, serta <strong>Presisi Kelas Berisik 98.60%</strong> pada 1.058 sampel uji independen.
</p>
""")

    # 1. Empat Kartu Metrik Evaluasi Performa
    st.html(render_model_eval_metrics())

    # 2. Tiga Kartu Spesifikasi Arsitektur Model, Fitur, dan Audio
    st.html(render_model_info_card(knn_model, feature_scaler))

    # 3. Visualisasi Matriks Kebingungan (Confusion Matrix) 2x2
    st.html(render_confusion_matrix())

    # 4. Tabel Benchmark Komparatif 12 Algoritma
    st.html(render_algorithms_benchmark())

    # 5. Rincian 16 Fitur Akustik PSD & Rumus Matematika
    st.html(f"""
<section class="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm my-5 p-5">
<h3 class="text-sm font-semibold text-slate-800 mb-4">16 Fitur Akustik Pengolahan Sinyal Digital (PSD)</h3>
<div class="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-slate-600">
<div class="rounded-xl bg-slate-50 p-4 border border-slate-200">
<div class="font-bold text-slate-800 mb-1">1. RMS Energy (Daya Fisik)</div>
<p class="mb-2">Mengukur magnitudo dan energi sinyal audio. Suara bising memiliki rata-rata RMS jauh lebih tinggi dibanding suara tenang.</p>
<code class="text-xs bg-white px-2 py-1 rounded border border-slate-200 block text-slate-700">RMS = &radic;(1/N &Sigma; |x[n]|&sup2;)</code>
</div>
<div class="rounded-xl bg-slate-50 p-4 border border-slate-200">
<div class="font-bold text-slate-800 mb-1">2. Spectral Centroid (Hz)</div>
<p class="mb-2">Titik tengah massa spektrum frekuensi audio, menunjukkan derajat kecerahan (brightness) dan ketajaman suara.</p>
<code class="text-xs bg-white px-2 py-1 rounded border border-slate-200 block text-slate-700">fc = &Sigma;(f[k]&middot;|X[k]|) / &Sigma;|X[k]|</code>
</div>
<div class="rounded-xl bg-slate-50 p-4 border border-slate-200">
<div class="font-bold text-slate-800 mb-1">3. Zero Crossing Rate (ZCR)</div>
<p class="mb-2">Frekuensi perubahan tanda amplitudo sinyal melewati sumbu nol per detik. Indikator kuat derau frekuensi tinggi acak.</p>
<code class="text-xs bg-white px-2 py-1 rounded border border-slate-200 block text-slate-700">ZCR = 1/(2N) &Sigma; |sgn(x[n]) - sgn(x[n-1])|</code>
</div>
</div>
<div class="rounded-xl bg-slate-50 p-4 border border-slate-200 mt-4 text-xs text-slate-600">
<div class="font-bold text-slate-800 mb-1">4. Mel-Frequency Cepstral Coefficients (MFCC 1–13)</div>
<p>
Tiga belas koefisien spektral pada skala Mel yang merepresentasikan karakteristik selubung persepsi pendengaran manusia. 
MFCC 1 menggambarkan kontur energi keseluruhan, sedangkan MFCC 2–13 membedakan bentuk timbre suara manusia, kendaraan, knalpot, kipas angin, atau gesekan meja.
</p>
</div>
</section>
""")

    # 6. Tahapan Pipeline Pemrosesan Sinyal Real-Time
    st.html(f"""
<section class="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm my-5 p-5">
<h3 class="text-sm font-semibold text-slate-800 mb-4">Tahapan Pipeline Pemrosesan Sinyal Real-Time 4 Detik</h3>
<div class="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs text-slate-600">
<div class="rounded-xl bg-slate-50 p-4 border border-slate-200">
<div class="font-bold text-slate-800 mb-1">1. Akuisisi Sinyal</div>
<p>Merekam aliran audio dari mikrofon secara sinkron selama jendela 4.0 detik pada sample rate 22.050 Hz (88.200 sampel audio mono).</p>
</div>
<div class="rounded-xl bg-slate-50 p-4 border border-slate-200">
<div class="font-bold text-slate-800 mb-1">2. Ekstraksi Fitur</div>
<p>Menghitung RMS (energi daya), Spectral Centroid (frekuensi massa), ZCR (pelintasan nol), dan 13 konstanta selubung spektral MFCC.</p>
</div>
<div class="rounded-xl bg-slate-50 p-4 border border-slate-200">
<div class="font-bold text-slate-800 mb-1">3. Normalisasi Fitur</div>
<p>Vektor 16 fitur diskalakan dengan RobustScaler berbasis Median & Interquartile Range (IQR) agar kebal terhadap letupan sesaat (burst noise).</p>
</div>
<div class="rounded-xl bg-slate-50 p-4 border border-slate-200">
<div class="font-bold text-slate-800 mb-1">4. Inferensi & Notifikasi</div>
<p>Model Tuned KNN (K=4, distance weights) menghitung jarak geometris Euclidean, menentukan label (Berisik vs Non-Berisik), dan memicu peringatan.</p>
</div>
</div>
</section>
""")

    # 7. Penjelasan Mengapa Overlap 75% & RobustScaler
    st.html(f"""
<section class="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm my-5 p-5">
<h3 class="text-sm font-semibold text-slate-800 mb-3">Keunggulan Desain Sistem (Overlap 75% & RobustScaler)</h3>
<div class="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-slate-600">
<div class="rounded-xl bg-teal-50/50 p-4 border border-teal-200">
<div class="font-bold text-teal-900 mb-1">Sliding Window Overlap 75%</div>
<p>Dengan hop 1.0 detik, transisi suara tidak terpotong di perbatasan detik. Menghasilkan 5.286 sampel audio nyata tanpa data sintetis buatan.</p>
</div>
<div class="rounded-xl bg-teal-50/50 p-4 border border-teal-200">
<div class="font-bold text-teal-900 mb-1">Silence Trimming (RMS &ge; 0.015)</div>
<p>Membuang jeda intro/outro kosong saat merekam suara bising, sehingga model tidak salah mempelajari kondisi hening sebagai berisik.</p>
</div>
<div class="rounded-xl bg-teal-50/50 p-4 border border-teal-200">
<div class="font-bold text-teal-900 mb-1">Penskalaan RobustScaler</div>
<p>Menggunakan Median dan IQR (Q3 - Q1), membuat fitur kebal terhadap lonjakan ekstrem sinyal sesaat yang merusak rata-rata StandardScaler.</p>
</div>
</div>
</section>
""")

# Footer
st.html("""
<div class="mt-12 mb-8 pt-6 border-t border-slate-200 text-center text-xs text-slate-500">
<p>Proyek Sains Data &mdash; Sistem Klasifikasi & Deteksi Real-Time Audio Berisik (Tuned KNN 4-Segment 4s &bull; Akurasi 97.64%)</p>
</div>
""")
