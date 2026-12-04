# Catatan Rerun v3: Model Sinkronisasi Sadar-Staleness – 11 November 2026

Rerun ini melanjutkan v2 (`Catatan_Rerun_v2.md`). Tujuannya adalah memperbaiki semua penyebab hasil CR-DDQN yang lemah. Rancangannya (model, skenario, metode, dan hipotesis) ditetapkan dan dikirim ke Anda **sebelum** dijalankan, dan semua hasil di bawah dilaporkan apa adanya.
Sumber angka: `hasil_rerun_v3/v3_eval_runs.csv`. RL = rata-rata 3 seed training, kecuali dinyatakan lain.

---

## 1. Ringkasan

1. **Sinkronisasi adaptif kini memberi manfaat nyata.** Setelah kegagalan migrasi bergantung pada umur state yang sebenarnya, semua agent DRL menurunkan joint cost **3,7–21% dibanding interval statis terbaik** di 9 dari 9 skenario. Penurunan ini konsisten di 10/10 run berpasangan (DQN di 150-high 9/10), termasuk di tiga skenario dinamis. Manfaat ini juga terlihat di 6 skenario stasioner, karena agent bisa memilih *kapan* sinkron, bukan hanya *seberapa sering*.
2. **Interval statis dan XGBoost tertinggal.** XGBoost hanya memilih interval tetap yang tepat per kondisi lalu lintas, sehingga hasilnya hampir sama dengan interval statis terbaik (selisih 0 sampai −2,5%).
3. **Aturan prediktif sederhana sudah menangkap sebagian besar manfaatnya.** Aturannya: sync jika ada migrasi yang diprediksi dan umur state ≥5, atau umur state ≥15. Hasilnya −3% sampai −19% dibanding statis terbaik. Selisih agent DRL terhadap aturan ini hanya −4,7% sampai +1,2% (DQN bahkan sedikit lebih buruk di 150-low dan D3). Untuk CR-DDQN (λ=1), keunggulannya signifikan (p<0,05) di 4 dari 9 skenario: 100-high, 150-low, 150-high, dan D1.
4. **CR-DDQN tidak berbeda nyata dari DDQN dalam joint cost.** Selisihnya −2,1% sampai +0,9%, dan hanya signifikan di 150-high. Terhadap DQN, CR-DDQN lebih rendah di 9 dari 9 skenario (−0,4% sampai −3,6%), tetapi hanya signifikan di 150-low, D2, dan D3. **Jadi sebagian besar keuntungan datang dari formulasi dan state (umur state + prediksi migrasi), bukan dari modifikasi dua-head.**
5. **Bobot risiko λ adalah fitur khas CR-DDQN, dan berfungsi.** Dibanding λ=1, CR-DDQN dengan λ=1,5 menurunkan failure ratio 5–17% (relatif) di 8 dari 9 skenario, signifikan di 7 skenario. Imbalannya, joint cost naik 0,1–3%. Dengan begitu, operator bisa menggeser titik trade-off tanpa mengubah fungsi reward.

---

## 2. Apa yang diubah dari v2

| Penyebab (dari analisis sebelumnya) | Perbaikan v3 |
|---|---|
| Kegagalan migrasi = P₀ + κ·τ, tidak bergantung kapan sync terakhir | P_fail = min(1, P₀ + κ·umur), dengan umur = step sejak sinkronisasi terakhir pada saat migrasi terjadi. α, β, P₀, κ **tidak diubah**. |
| Biaya sync α/τ dibebankan setiap step | Biaya α dikenakan per event sinkronisasi. Agent memilih τ di setiap step, dan sync dieksekusi jika umur ≥ τ. Untuk interval statis, rata-ratanya tetap α/τ. |
| Fitur s₄ (sekitar 0,06) tidak informatif; fitur [2] = τ | s₄ = jumlah migrasi yang diprediksi dalam 2 detik ke depan (dead-reckoning + aturan asosiasi AP). Fitur [2] = umur state. |
| Skenario uji stasioner | Ditambah D1 (kepadatan 50→150→50), D2 (n=100, kecepatan lambat/cepat bergantian tiap 125 step), dan D3 (fase lancar n=50/cepat bergantian dengan fase padat n=150/lambat). |
| Dinamika training ±10 kendaraan dan ±2 m/s per step | Proses berganti fase: target (n, v) baru dengan peluang 1% per step, dicapai secara halus (laju 5%/step). |
| Objektif training (λ=1,5) ≠ metrik utama (λ=1) | CR-DDQN dilatih dengan λ=1,0 **dan** λ=1,5, lalu masing-masing dilaporkan. |
| Pembanding hanya interval tetap | Ditambah statis τ ∈ {2, 3, 5, 8, 10, 15} (dilaporkan yang terbaik per skenario) dan aturan prediktif. |

Yang tidak berubah: arsitektur dan hyperparameter DQN, DDQN, dan CR-DDQN, 1000 episode × 500 step, 3 seed per agent, ruang aksi {2, 3, 5, 8, 10, 15}, dan model laju migrasi v2.

**Kalibrasi** (seed 100–102, terpisah dari evaluasi):
- model μ_mig masih cocok dengan SUMO (selisih ≤2%);
- recall prediktor 0,949;
- false positive 0,054·n/100 per step;
- 100% migrasi sudah terprediksi 1–2 detik sebelum terjadi.

Aturan prediktif dituning di trace kalibrasi. Kombinasi terpilih (a_min=5, τ_max=15) bukan titik tepi grid.

**Pemilihan checkpoint.** Kriteria tesis (regret τ yang paling sering dipilih) tidak bermakna untuk policy yang mengatur waktu sinkronisasi. Karena itu, checkpoint dipilih berdasarkan rata-rata cost rollout greedy terhadap interval tetap terbaik, pada 6 episode validasi tetap. Kriteria ini sama untuk semua agent. Hasil per seed dilaporkan semua.

**Evaluasi dengan replay eksak.** Di v3, mobilitas SUMO tidak bergantung pada policy. Karena itu, setiap policy dievaluasi dengan memutar ulang trace SUMO (90 trace: 9 skenario × seed 0–9). Ini sudah diverifikasi identik 500/500 step dengan simulasi penuh untuk interval statis, aturan prediktif, XGBoost, dan CR-DDQN.

---

## 3. Hasil utama

Joint cost J (λ=1) per step, rata-rata 10 run. RL = rata-rata 3 seed. Dalam kurung: failure ratio dan jumlah sinkronisasi per step. **Tebal** = terendah.

| Skenario | Static τ=5 | Statis terbaik | Aturan prediktif | XGBoost | DQN | DDQN | CR-DDQN (λ=1) | CR-DDQN (λ=1,5) |
|---|---|---|---|---|---|---|---|---|
| 50-low | 0.0791 (27%, 0.20) | 0.0618 (44%, 0.10) τ=10 | 0.0500 (25%, 0.11) | 0.0619 (45%, 0.10) | 0.0498 (30%, 0.09) | **0.0487** (30%, 0.09) | 0.0492 (28%, 0.10) | 0.0506 (26%, 0.11) |
| 50-high | 0.1002 (27%, 0.20) | 0.0927 (37%, 0.12) τ=8 | 0.0784 (25%, 0.13) | 0.0927 (37%, 0.12) | 0.0778 (28%, 0.12) | **0.0769** (28%, 0.11) | 0.0773 (30%, 0.11) | 0.0777 (24%, 0.14) |
| 100-low | 0.0972 (27%, 0.20) | 0.0898 (38%, 0.12) τ=8 | 0.0737 (24%, 0.14) | 0.0890 (37%, 0.12) | 0.0736 (28%, 0.12) | 0.0737 (30%, 0.11) | **0.0733** (28%, 0.12) | 0.0734 (27%, 0.12) |
| 100-high | 0.1365 (26%, 0.20) | 0.1365 (26%, 0.20) τ=5 | 0.1264 (26%, 0.17) | 0.1358 (26%, 0.20) | 0.1228 (26%, 0.16) | **0.1205** (26%, 0.15) | 0.1216 (26%, 0.15) | 0.1227 (24%, 0.18) |
| 150-low | 0.1127 (26%, 0.20) | 0.1127 (26%, 0.20) τ=5 | 0.1001 (27%, 0.15) | 0.1120 (37%, 0.12) | 0.1006 (30%, 0.13) | 0.0973 (29%, 0.13) | **0.0970** (27%, 0.14) | 0.0981 (27%, 0.14) |
| 150-high | 0.1731 (26%, 0.20) | 0.1731 (26%, 0.20) τ=5 | 0.1683 (26%, 0.18) | 0.1727 (26%, 0.20) | 0.1662 (24%, 0.19) | 0.1668 (26%, 0.18) | **0.1633** (24%, 0.19) | 0.1658 (23%, 0.21) |
| D1 | 0.1308 (26%, 0.20) | 0.1308 (26%, 0.20) τ=5 | 0.1177 (26%, 0.16) | 0.1283 (30%, 0.16) | 0.1153 (26%, 0.15) | 0.1143 (26%, 0.14) | **0.1134** (26%, 0.14) | 0.1140 (24%, 0.17) |
| D2 | 0.1171 (27%, 0.20) | 0.1171 (27%, 0.20) τ=5 | 0.1006 (25%, 0.16) | 0.1142 (30%, 0.16) | 0.0994 (26%, 0.14) | 0.1003 (28%, 0.13) | **0.0984** (27%, 0.13) | 0.0996 (25%, 0.15) |
| D3 | 0.1144 (27%, 0.20) | 0.1139 (37%, 0.12) τ=8 | 0.0957 (25%, 0.15) | 0.1141 (37%, 0.13) | 0.0968 (28%, 0.13) | **0.0933** (27%, 0.13) | 0.0942 (27%, 0.13) | 0.0953 (25%, 0.15) |

**Uji berpasangan** (Wilcoxon, 10 run; % = selisih relatif rata-rata; k/10 = jumlah run dengan nilai lebih rendah):

| Perbandingan | 50-low | 50-high | 100-low | 100-high | 150-low | 150-high | D1 | D2 | D3 |
|---|---|---|---|---|---|---|---|---|---|
| CR-DDQN(λ=1) vs statis terbaik | −20,5%* | −16,6%* | −18,4%* | −10,9%* | −13,9%* | −5,7%* | −13,3%* | −15,9%* | −17,3%* |
| CR-DDQN(λ=1) vs aturan prediktif | −1,7% | −1,3% | −0,6% | −3,8%† | −3,1%† | −3,0%† | −3,7%† | −2,2% | −1,6% |
| CR-DDQN(λ=1) vs DQN | −1,3% | −0,7% | −0,4% | −0,9% | −3,6%* | −1,7% | −1,6% | −0,9%† | −2,8%† |
| CR-DDQN(λ=1) vs DDQN | +0,9% | +0,5% | −0,6% | +0,9% | −0,2% | −2,1%† | −0,8% | −1,9% | +0,9% |
| DDQN vs DQN | −2,2%† | −1,2% | +0,2% | −1,9% | −3,3%† | +0,4% | −0,8% | +1,0% | −3,6%† |

\* = 10/10 run, p = 0,002. † = p < 0,05. Tanpa tanda = tidak signifikan.

Koreksi untuk perbandingan berganda tidak dilakukan, jadi tanda † sebaiknya dibaca sebagai indikasi, bukan bukti kuat. Daftar lengkap ada di `v3_tests.txt`.

**Bobot risiko (CR-DDQN λ=1,5 vs λ=1):**
- failure ratio turun 5,2% / 17,4% / 4,6% / 9,1% / +0,1% / 4,9% / 9,0% / 7,6% / 6,7% (relatif; urutan skenario seperti tabel), signifikan di 7 dari 9;
- joint cost (λ=1) naik 0,1–3,0%;
- pada objektif berbobot λ=1,5 sendiri, selisihnya kecil (−3,6% sampai +1,6%, hanya 50-high yang signifikan).

**Mekanisme** (`fig_v3_age_at_migration.png`, `fig_v3_sync_vs_failure.png`):
- *Kepadatan rendah* (contoh 50-low): interval statis terbaik (τ=10) membuat umur state saat migrasi rata-rata 5,5 step. CR-DDQN menurunkannya menjadi 3,2 step dengan jumlah sinkronisasi yang hampir sama (0,096 vs 0,098 per step), karena sinkronisasi dilakukan menjelang migrasi.
- *Kepadatan tinggi dan skenario dinamis* (contoh 100-high, D1): umur state saat migrasi hampir sama (sekitar 2,9–3,0). Penghematannya datang dari jumlah sinkronisasi yang lebih sedikit (0,14–0,15 vs 0,20 per step).

**Variabilitas antar seed.** J per seed untuk agent yang sama bisa berbeda sampai sekitar 5%. Contoh: DQN di 150-high berkisar 0,1629–0,1718. Rinciannya ada di `v3_analysis_print.txt`. Variabilitas ini sebanding dengan selisih antar agent RL, jadi peringkat DQN/DDQN/CR-DDQN tidak stabil.

---

## 4. Implikasi untuk paper

**Kontribusi yang didukung data v3:**
1. Formulasi sinkronisasi antar-controller yang sadar staleness: event-based, dengan peluang gagal migrasi bergantung pada umur state replika. Formulasi ini membuat *waktu* sinkronisasi menjadi variabel keputusan.
2. State yang menyertakan umur state dan prediksi migrasi berbasis mobilitas. Dengan state ini, agent DRL menurunkan joint cost 3,7–21% dibanding interval statis terbaik dan XGBoost, di skenario stasioner maupun dinamis (SUMO, 9 skenario × 10 run).
3. CR-DDQN memberi knob risiko λ yang terukur: failure ratio turun hingga 17% dengan kenaikan cost ≤3%.

**Klaim yang TIDAK boleh dibuat:**
- "CR-DDQN lebih baik dari DDQN". Perbedaannya tidak signifikan.
- "DRL jauh lebih baik dari pendekatan prediktif". Selisihnya hanya −4,7% sampai +1,2%, dan signifikan hanya di sebagian skenario.
- Angka-angka tesis lama.

**Bingkai jujur yang disarankan:** manfaat utama datang dari menjadikan waktu sinkronisasi sebagai keputusan berbasis prediksi mobilitas. DRL (termasuk CR-DDQN) mempelajari policy itu tanpa aturan buatan tangan dan sedikit mengungguli aturan prediktif yang sudah dituning. Dekomposisi cost/risk pada CR-DDQN tidak menambah efisiensi, tetapi memberi kontrol trade-off risiko secara eksplisit.

**Perubahan bagian paper:**

| Bagian | Isi |
|---|---|
| Abstrak / Kontribusi | Disesuaikan dengan 3 kontribusi di atas. |
| III (System model) | Persamaan baru: biaya per event C_t = α·1[sync] + β·n_fail; P_fail = min(1, P₀ + κ·a_t) dengan a_t = t − t_sync; aturan eksekusi a_t ≥ τ_t; definisi fitur s₂ (umur state) dan s₄ (prediksi). μ_mig(n, v) dari v2. |
| IV (Method) | Arsitektur CR-DDQN tetap. Tambahkan definisi prediktor (dead-reckoning + aturan asosiasi). |
| V (Setup) | 9 skenario (termasuk D1–D3), 10 run, seed kalibrasi/evaluasi terpisah, replay eksak (diverifikasi), training env berganti fase, pemilihan checkpoint, baseline statis/aturan/XGBoost, hardware (2 vCPU Xeon 2,3 GHz, sekitar 65 menit per job training). |
| VI (Results) | Tabel di Bagian 3; `fig_v3_relative_cost.png` (gambar inti), `fig_v3_age_at_migration.png` (mekanisme), `fig_v3_sync_vs_failure.png`, `fig_v3_convergence.png`. |
| VII (Limitations) | Lihat di bawah. |

**Keterbatasan yang wajib ditulis:**
- Model kegagalan (P₀, κ) masih asumsi, belum diukur dari emulasi jaringan.
- Prediktor sangat akurat karena asosiasi AP di model ini deterministik secara geometris. Di jaringan radio nyata, prediksi akan lebih berisik.
- Asosiasi AP diemulasikan (tervalidasi terhadap Mininet-WiFi, tapi tanpa lapisan radio), dan Ryu tidak memengaruhi metrik.
- Hanya satu topologi grid dan 2 controller.
- Hanya 3 seed per agent, dan selisih antar agent RL sebanding dengan variasi antar seed.
- Uji statistik tanpa koreksi perbandingan berganda.
- Formulasi v3 **berbeda dari tesis**. Paper perlu menyatakan bahwa ini adalah pengembangan dari model tesis.

**Catatan untuk diskusi dengan dosen:** hasil ini bagus *dan* jujur. Tetapi formulasi masalahnya berubah dibanding buku tesis yang sudah diuji. Sebaiknya disepakati dulu dengan dosen apakah paper boleh memakai formulasi v3, dengan penjelasan bahwa ini koreksi dan pengembangan.

---

## 5. Isi folder

- `hasil_rerun_v3/`:
  - `v3_eval_runs.csv` (semua policy × skenario × run);
  - `v3_table_main.md`, `v3_tests.txt`, `v3_analysis.json`, `v3_analysis_print.txt`, `v3_eval_summary.json`, `rule_tuning_v3.json`, `calib_v3_pred.json`;
  - log training (`v3_train_*.json`, `v3_*_convergence.csv`);
  - trace SUMO (`trace_*.csv`, `cal_static5_*.csv`) dan run verifikasi (`ver_*.csv`);
  - `figs_v3/`.
- `sdn_vanet_v3/`: kode v3, termasuk `main_v3.py`, `env/sdn_env.py` (v3; versi v2 disimpan sebagai `env/sdn_env_v2.py`), `train_v3.py`, `train_xgb_v3.py`, `replay_v3.py`, `eval_v3.py`, `analysis_v3.py`, `run_v3.py`, `shim/`, dan model `models/v3_*.pth`, `models/xgb_v3.pkl`.

Folder `sdn_vanet/` asli dan hasil v2 tidak diubah.
