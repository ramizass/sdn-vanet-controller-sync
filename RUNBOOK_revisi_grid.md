# Runbook: menjalankan ulang simulasi pasca revisi grid (2026-07-22)

Semua langkah di bawah dijalankan di **mesin lokal kamu** (folder `sdn_vanet/`),
bukan di sandbox asisten — SUMO/Mininet-WiFi/Ryu tidak tersedia di sana. Urutan
ini WAJIB diikuti sesuai nomor karena tiap langkah bergantung pada output
langkah sebelumnya.

## 0. Yang sudah selesai (tidak perlu diulang)

- Grid diperluas ke 6x6 (1000x1000 m), 6 RSU didesain ulang, `config.py`
  (SPEED_CONFIG, AP_TO_CONTROLLER), `env/sdn_env.py`,
  `simulation/network_builder.py`, `simulation/sumo/generate_routes.py` sudah
  diupdate. `utils/policy_audit.py`'s `SCENARIOS` sudah diperbaiki ke
  kecepatan baru (3.5 / 7.0 m/s). Semua ada di folder `sdn_vanet/` (copy dari
  `sdn_vanet_17_l0.5`, yang aslinya tidak disentuh).
- `MIG_EXPONENT = 0.7` ditambahkan sebagai konstanta baru di `config.py`
  (sebelumnya ter-hardcode `** 0.7` di 10+ file) supaya langkah 3 di bawah
  cukup edit satu tempat.

## 0b. Update tambahan (2026-07-22): realisme kecepatan saat berbelok

Pertanyaan penguji: kecepatan kendaraan tidak boleh konstan/tinggi saat
berbelok. Sudah diperbaiki di 3 file:
- `simulation/traci_manager.py` -- `set_vehicle_speeds()` sekarang cuma
  set `maxSpeed` SEKALI per kendaraan (bukan `setSpeed()` paksa tiap
  langkah), jadi model car-following/junction bawaan SUMO yang menentukan
  kecepatan aktual (otomatis melambat saat berbelok). Ada fungsi baru
  `reset_speed_assignment()` yang dipanggil `main.py` setelah `start_sumo()`.
- `simulation/sumo/generate_routes.py` -- ditambah `<vType>` eksplisit
  (accel/decel/tau, nilai default SUMO yang didokumentasikan, bukan
  diam-diam terpakai).
- `main.py`, `calibrate_mu_mig.py` -- ikut dipatch untuk pakai fungsi baru.

**Karena `generate_routes.py` berubah lagi, kamu perlu sync ulang file ini
ke server `tesis` dan jalankan `generate_routes.py` sekali lagi** sebelum
lanjut ke langkah 3 (`calibrate_mu_mig.py`) -- kalau kamu sudah sempat
jalankan versi lama, hasilnya perlu diulang dengan route file yang baru.

## 0c. Update tambahan (2026-07-22): collision logging

Pertanyaan penguji: tanpa lampu merah, apakah bisa terjadi collision, dan
apakah itu mempengaruhi training/evaluasi? Jawaban singkat: training tidak
terpengaruh (tidak pernah menyentuh SUMO), evaluasi berpotensi terpengaruh
kalau SUMO men-teleport kendaraan yang collision (bisa salah terbaca
sebagai migrasi). Sudah ditangani:
- `simulation/traci_manager.py::start_sumo()` sekarang selalu menyalakan
  `--collision.action warn` (bukan teleport) + `--collision.check-junctions
  true` + `--collision-output results/collisions/collision_{density}_{seed}.xml`.
- Verifikasi tipe junction dari `manhattan.net.xml` kamu: semua 40 junction
  asli bertipe `priority` (bukan `unregulated`) -- hak-jalan tetap diatur
  walau tanpa lampu.

Setelah langkah 7 (`main.py`) selesai, jalankan:
```bash
python3 -m utils.summarize_collisions
```
untuk angka pasti berapa kali collision terjadi selama evaluasi -- bisa
langsung dikutip ke penguji.

## 0d. Update besar (2026-07-24): density label vs kendaraan riil tidak match

Ditemukan dari hasil evaluasi pertama pasca-recalibration BETA/KAPPA: kolom
`vehicles` di `results/*.csv` (jumlah kendaraan AKTIF sungguhan di SUMO)
jauh di bawah label skenario -- misal skenario "150-high" rata-rata cuma
~27 kendaraan aktif bersamaan, bukan 150. Akar masalah: `generate_routes.py`
lama memasukkan kendaraan satu per satu tiap 3 detik (supaya semua sempat
masuk sebelum episode 500 langkah berakhir), tapi ini tidak menjamin
berapa banyak yang aktif BERSAMAAN -- itu ditentukan hukum Little
(concurrent = laju_masuk x durasi_tempuh), yang independen dari label
density. Akibatnya SELURUH kalibrasi hari ini (`MIG_INTENSITY`/
`MIG_EXPONENT`, `ALPHA/BETA/KAPPA`, sweep `RISK_LAMBDA`) dihitung terhadap
density yang salah.

**Sudah diperbaiki** dengan mekanisme closed-loop baru:
- `simulation/traci_manager.py` -- fungsi baru `maintain_vehicle_density()`
  + `reset_density_maintenance()`. Tiap langkah simulasi, mengecek jumlah
  kendaraan aktif dan menyuntikkan kendaraan baru (rute diambil dari pool
  yang sama seperti sebelumnya, via `generate_routes.py::build_route_pool`)
  sampai jumlahnya benar-benar mendekati `target_density` -- bukan lagi
  cuma menjamin semua kendaraan "pernah" masuk.
- `simulation/sumo/generate_routes.py` -- route file (`routes_50/100/150.rou.xml`)
  disederhanakan jadi cuma berisi `<vType>`, TANPA daftar kendaraan sama
  sekali (kendaraan sepenuhnya disuntik saat runtime sekarang). **Sudah
  diregenerate di sandbox asisten** (pure Python, tidak butuh SUMO) -- tapi
  kamu tetap perlu sync file `.rou.xml` yang baru ke server, PLUS sync
  `traci_manager.py`, `main.py`, `calibrate_mu_mig.py`,
  `main_ensemble.py`, `main_lambda_sweep_eval.py` yang semuanya ikut diubah.
- `main.py` -- `run_simulation()` sekarang menerima parameter baru
  `target_density`, dipanggil dengan `vc`. Dipanggil `maintain_vehicle_density()`
  tiap langkah sebelum baca posisi kendaraan.
- `calibrate_mu_mig.py` -- punya loop sendiri (tidak lewat `run_simulation()`),
  jadi dipatch terpisah supaya kalibrasi ulang (langkah 3 di bawah) benar-benar
  terhadap density yang sudah benar.

**PENTING -- verifikasi dulu sebelum lanjut ke langkah manapun di bawah:**
jalankan smoke test singkat untuk pastikan kendaraan aktif benar-benar
mendekati target sebelum menghabiskan waktu ke kalibrasi ulang penuh:
```bash
cd sdn_vanet
python3 -c "
import traci, random
from simulation.network_builder import create_network
from simulation.traci_manager import start_sumo, update_positions, maintain_vehicle_density, reset_density_maintenance, reset_speed_assignment
random.seed(0)
start_sumo(num_vehicles=150, seed=0)
reset_speed_assignment(); reset_density_maintenance()
net, stations = create_network(150)
counts = []
for step in range(500):
    traci.simulationStep()
    maintain_vehicle_density(150)
    veh_ids, _ = update_positions(stations)
    counts.append(len(veh_ids))
traci.close(); net.stop()
print('min', min(counts), 'max', max(counts), 'mean', sum(counts)/len(counts))
print('last 50 mean:', sum(counts[-50:])/50)
"
```
Target: mean & last-50-mean mendekati 150 (bukan lagi ~27-55 seperti
sebelumnya). Kalau masih jauh dari target, kirim outputnya ke saya sebelum
lanjut -- jangan langsung jalankan kalibrasi ulang yang mahal waktu kalau
fix-nya belum terverifikasi bekerja.

Kalau sudah terverifikasi, urutan di bawah (langkah 1-7) SEMUA perlu
diulang dari nol -- termasuk yang sudah pernah dijalankan hari ini,
karena semuanya kalibrasi terhadap density yang salah.

## 0e. Pemotongan skala darurat (2026-07-24) -- waktu tersisa sangat sedikit

Setelah fix density di atas, tiap run SUMO jadi jauh lebih berat (lebih
banyak station Mininet-WiFi aktif bersamaan) -- 1 run 500-langkah di
density=150 makan waktu ~10 menit di server kamu. Total run yang tadinya
dibutuhkan (87 run: 15 kalibrasi + 72 evaluasi) bisa makan 7-14+ jam,
tidak realistis untuk sisa waktumu. Sudah dipotong drastis:

- `calibrate_mu_mig.py`: `N_SEEDS` 5 -> **2** (di file itu sendiri).
- `config.py`: `NUM_RUNS` 3 -> **1**.

Total run turun jadi ~30 (6 kalibrasi + 24 evaluasi). **Konsekuensi yang
HARUS ditulis jujur di batasan penelitian tesis:** dengan `NUM_RUNS=1`,
tidak ada lagi repetisi independen per skenario -- setiap angka di
`summary_results.csv` adalah SATU realisasi stokastik, bukan rata-rata.
Tidak ada confidence interval, tidak ada perbandingan berpasangan. Sampel
`N_SEEDS=2` untuk fit `mu_mig` juga jauh lebih tipis dari `N_SEEDS=5`
sebelumnya. Ini keputusan pragmatis darurat (kategori (c), bukan
literature-mandated) demi menyelesaikan tepat waktu -- jangan ditulis
seolah ini pilihan metodologis yang disengaja tanpa konteks tekanan waktu.

## 1. Regenerate jaringan SUMO

```bash
cd sdn_vanet/simulation/sumo
bash regenerate_network.sh
```

Menghasilkan `manhattan.net.xml` baru (6x6, 1000x1000m). Cek sekilas dengan
`sumo-gui manhattan.net.xml` — ini juga bisa jadi bukti visual GUI SUMO untuk
task #25.

## 2. Generate ulang route files

```bash
cd sdn_vanet/simulation/sumo
python3 generate_routes.py
```

Sudah diverifikasi jalan (pure Python, tidak butuh SUMO) — menghasilkan
`routes_50/100/150.rou.xml` untuk grid baru. **Catatan:** target jumlah
crossing di `CROSSING_TARGETS` dalam file ini masih PLACEHOLDER (dibawa dari
kalibrasi grid lama) — langkah 3 akan memvalidasi apakah target ini realistis.

## 3. Kalibrasi ulang mu_mig(n) — `calibrate_mu_mig.py`

```bash
cd sdn_vanet
python3 calibrate_mu_mig.py
```

**Butuh SUMO + Mininet-WiFi + Ryu berjalan** (menjalankan 5 seed x 3 densitas
x 500 langkah, StaticPolicy, murni untuk menghitung migrasi riil — bukan
untuk mengevaluasi kebijakan). Estimasi 15-25 menit. Ini menjawab task #33.

Output: `results/calibration_mu_mig.json` + rekomendasi `MIG_INTENSITY` dan
`MIG_EXPONENT` baru. **Paste manual ke `config.py`** (satu tempat saja,
berkat refactor `MIG_EXPONENT`), lalu hapus komentar
"STATUS AS OF 2026-07-22 GRID REVISION" di sekitar `MIG_INTENSITY`.

## 4. Kalibrasi ulang ALPHA/BETA/KAPPA — `calibrate_alpha_beta_kappa.py`

```bash
cd sdn_vanet
python3 calibrate_alpha_beta_kappa.py
# atau langsung override tanpa menunggu langkah 3:
python3 calibrate_alpha_beta_kappa.py --mig-intensity <hasil> --mig-exponent <hasil>
```

Pure Python (tidak butuh SUMO) — otomatis membaca
`results/calibration_mu_mig.json` kalau langkah 3 sudah dijalankan. Ini
menjawab task #34. **Sudah diuji berjalan** di sandbox dengan `--quick`
(masih pakai nilai placeholder lama, hasil hanya preview).

Output: `results/calibration_alpha_beta_kappa.json` + rekomendasi BETA/KAPPA.
Paste ke `config.py`, hapus komentar placeholder di sekitar
`ALPHA`/`BETA`/`KAPPA`.

## 5. Validasi lingkungan cepat — `validate_fast_env.py`

```bash
cd sdn_vanet
python3 validate_fast_env.py          # 1000 trial x 500 langkah, ~beberapa menit
```

Pure Python (tidak butuh SUMO) — reproduksi metodologi Modul 6 Bagian 5
(Error Relatif empiris vs analitik). Ini menjawab task #35. **Sudah diuji
berjalan** di sandbox dengan `--trials 50 --steps 100` (smoke test, error
lebih tinggi dari biasanya karena sampel kecil + nilai placeholder — wajar).
Jalankan versi penuh SETELAH langkah 3 & 4 selesai dan `config.py` sudah
berisi nilai final, bukan placeholder.

Target: error relatif < ~10% (thesis asli dapat ~2.3% pada grid lama).

## 6. Retrain (task #20)

Baru jalankan setelah langkah 3-5 selesai dan errornya sehat:

```bash
cd sdn_vanet
python3 -m utils.multi_seed --seeds 10 --agents dqn,crddqn
python3 train_xgb.py
```

DDQN di-skip atas keputusan eksplisit (2026-07-22) — lihat catatan di bawah.
(atau `train_dqn.py` / `train_crddqn.py` satu-satu kalau mau debug
per-agent dulu). Cek kesehatan checkpoint dengan
`python3 -m utils.policy_audit` sebelum lanjut ke evaluasi SUMO.

### Catatan: DDQN di-drop dari training (2026-07-22)

`main.py` SUDAH TIDAK melatih/mengevaluasi DDQN lewat SUMO sejak 2026-07-08
(lihat komentar di `main.py::run()`) — jadi permintaan "termasuk pada
main.py" sebenarnya sudah otomatis terpenuhi, tidak ada kode yang perlu
diubah di sana. Perubahan nyata hanya di command `multi_seed.py` di atas
(`--agents dqn,crddqn`, DDQN dibuang dari daftar).

Konsekuensi yang perlu disadari: sebelumnya DDQN masih dilatih (murni via
`multi_seed.py`, bukan SUMO) khusus untuk cerita ablasi DQN -> DDQN ->
CR-DDQN di `results/multiseed_regret.csv` (menunjukkan kontribusi bertahap
Double Q-learning sebelum ditambah risk-decomposition). Dengan DDQN
dihapus total, ablasi itu jadi DQN -> CR-DDQN saja (loncat langsung),
kontribusi spesifik Double Q-learning tidak lagi terukur terpisah dari
risk-decomposition. Kalau narasi Bab 4/Modul 11 masih menyebutkan
perbandingan tiga tahap ini, bagian itu perlu disesuaikan (task #30) --
beri tahu saya kalau perlu dibantu revisi teksnya.

## 7. Evaluasi SUMO 6 skenario (task #21)

```bash
cd sdn_vanet
python3 main.py
```

Menghasilkan `results/*.csv` baru untuk Bab 4. Setelah ini baru lanjut ke
task #27-30 (regenerate grafik, update narasi Bab 3/4).

---

## Ringkasan dependensi

```
regenerate_network.sh -> generate_routes.py -> calibrate_mu_mig.py (SUMO)
    -> calibrate_alpha_beta_kappa.py -> validate_fast_env.py
    -> retrain (#20) -> main.py evaluasi (#21) -> update grafik & narasi (#27-30)
```

Semua script Python baru (`calibrate_mu_mig.py`,
`calibrate_alpha_beta_kappa.py`, `validate_fast_env.py`) sudah ada di
`sdn_vanet/`. Yang butuh SUMO (langkah 1, 3, 7) harus dijalankan di mesinmu;
yang murni Python (langkah 2, 4, 5, 6) sudah diverifikasi berjalan.