#!/usr/bin/env bash
# =============================================================================
# setup_vm.sh  -  Setup VM Ubuntu 22.04 untuk eksperimen SDN-VANET v3
#
# Yang dipasang:
#   - Python 3.10 (bawaan Ubuntu 22.04) + virtualenv di ~/venv-sdn
#   - SUMO 1.12.0 + TraCI (sama dengan Tabel 4 paper)
#   - Mininet-WiFi (+ Mininet, Open vSwitch, wmediumd)
#   - Ryu 4.34 + eventlet 0.30.2
#   - PyTorch (CPU), XGBoost 3.x, numpy, pandas, scipy, matplotlib, scikit-learn
#
# Cara pakai (di dalam VM, sebagai user biasa, BUKAN root):
#   bash setup_vm.sh            # semua
#   bash setup_vm.sh --no-mnwifi  # lewati Mininet-WiFi (tidak dipakai eksperimen replay v3)
#
# Lama instalasi: kira-kira 20-40 menit (Mininet-WiFi paling lama).
# Aman dijalankan ulang: langkah yang sudah selesai akan dilewati.
# =============================================================================
set -euo pipefail

INSTALL_MNWIFI=1
[[ "${1:-}" == "--no-mnwifi" ]] && INSTALL_MNWIFI=0

VENV="$HOME/venv-sdn"
SUMO_HOME_DIR="/usr/share/sumo"
LOG="$HOME/setup_vm.log"
exec > >(tee -a "$LOG") 2>&1

step() { echo -e "\n\033[1;34m==> $*\033[0m"; }
ok()   { echo -e "\033[1;32m    OK: $*\033[0m"; }
warn() { echo -e "\033[1;33m    PERINGATAN: $*\033[0m"; }

if [[ $EUID -eq 0 ]]; then
  echo "Jalankan sebagai user biasa (script akan memanggil sudo sendiri)."; exit 1
fi
if ! grep -q 'VERSION_ID="22.04"' /etc/os-release; then
  warn "Script ini diuji untuk Ubuntu 22.04. OS terdeteksi: $(. /etc/os-release; echo "$PRETTY_NAME")"
fi

# -----------------------------------------------------------------------------
step "1/7  Paket dasar sistem"
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  git build-essential python3 python3-pip python3-venv python3-dev \
  openssh-server tmux htop unzip zip curl wget net-tools iproute2 \
  software-properties-common ca-certificates
sudo systemctl enable --now ssh
ok "paket dasar + SSH server aktif"

# Modul kernel mac80211_hwsim untuk Mininet-WiFi (image server kadang tidak menyertakannya)
if [[ $INSTALL_MNWIFI -eq 1 ]]; then
  sudo apt-get install -y "linux-modules-extra-$(uname -r)" || \
    warn "linux-modules-extra untuk kernel $(uname -r) tidak ditemukan; cek manual nanti"
fi

# -----------------------------------------------------------------------------
step "2/7  SUMO 1.12.0 (repo Ubuntu 22.04)"
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y sumo sumo-tools
SUMO_VER=$(sumo --version 2>/dev/null | head -1 || true)
echo "    $SUMO_VER"
[[ "$SUMO_VER" == *"1.12.0"* ]] && ok "SUMO 1.12.0" || warn "versi SUMO bukan 1.12.0 (paper memakai 1.12.0)"

# Variabel lingkungan SUMO, dipasang sekali di ~/.bashrc
if ! grep -q "SUMO_HOME=" "$HOME/.bashrc"; then
  {
    echo ""
    echo "# --- SDN-VANET ---"
    echo "export SUMO_HOME=$SUMO_HOME_DIR"
    echo 'export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"'
  } >> "$HOME/.bashrc"
fi
export SUMO_HOME="$SUMO_HOME_DIR"
export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"
ok "SUMO_HOME=$SUMO_HOME"

# -----------------------------------------------------------------------------
if [[ $INSTALL_MNWIFI -eq 1 ]]; then
  step "3/7  Mininet-WiFi (+ Mininet, OVS, wmediumd)  - langkah paling lama"
  if python3 -c "import mn_wifi" 2>/dev/null; then
    ok "Mininet-WiFi sudah terpasang, dilewati"
  else
    cd "$HOME"
    [[ -d mininet-wifi ]] || git clone https://github.com/intrig-unicamp/mininet-wifi
    cd mininet-wifi
    sudo util/install.sh -Wlnfv
    cd "$HOME"
    python3 -c "import mn_wifi" && ok "Mininet-WiFi terpasang" || warn "import mn_wifi gagal, cek $LOG"
  fi
else
  step "3/7  Mininet-WiFi dilewati (--no-mnwifi)"
fi

# -----------------------------------------------------------------------------
step "4/7  Virtualenv $VENV (bisa melihat paket sistem: mininet, mn_wifi)"
[[ -d "$VENV" ]] || python3 -m venv --system-site-packages "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel
# Ryu 4.34 gagal di-build dengan setuptools baru; pin versi yang kompatibel
python -m pip install "setuptools==67.6.1"
ok "venv aktif: $(python --version)"

if ! grep -q "venv-sdn/bin/activate" "$HOME/.bashrc"; then
  echo "source $VENV/bin/activate" >> "$HOME/.bashrc"
fi

# -----------------------------------------------------------------------------
step "5/7  PyTorch (CPU) dan paket ilmiah"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install \
  "numpy<2" "pandas>=1.5" "scipy>=1.10" "matplotlib>=3.6" \
  "xgboost>=3.0" "scikit-learn>=1.6,<1.8" "joblib>=1.2"
ok "torch, xgboost, numpy, pandas, scipy, matplotlib, scikit-learn"

# -----------------------------------------------------------------------------
step "6/7  Ryu 4.34 + eventlet 0.30.2"
python -m pip install --no-build-isolation "ryu==4.34"
python -m pip install "eventlet==0.30.2"
ok "ryu-manager: $(ryu-manager --version 2>&1 | tail -1)"

# -----------------------------------------------------------------------------
step "7/7  Verifikasi"
FAIL=0
check() { if eval "$2" >/dev/null 2>&1; then ok "$1"; else warn "$1 GAGAL"; FAIL=1; fi; }
check "import torch"     "python -c 'import torch; torch.set_num_threads(1)'"
check "import xgboost"   "python -c 'import xgboost'"
check "import scipy"     "python -c 'import scipy.stats'"
check "import traci"     "python -c 'import traci, sumolib'"
check "sumo binary"      "sumo --version"
check "ryu-manager"      "ryu-manager --version"
if [[ $INSTALL_MNWIFI -eq 1 ]]; then
  check "import mininet"  "python -c 'import mininet'"
  check "import mn_wifi"  "python -c 'import mn_wifi'"
  check "mac80211_hwsim"  "sudo modprobe mac80211_hwsim radios=2 && sudo modprobe -r mac80211_hwsim"
fi

echo ""
python - <<'EOF'
import os, torch, xgboost, numpy
print(f"    CPU cores terlihat : {os.cpu_count()}")
print(f"    torch {torch.__version__} | xgboost {xgboost.__version__} | numpy {numpy.__version__}")
EOF
free -h | head -2

if [[ $FAIL -eq 0 ]]; then
  echo -e "\n\033[1;32mSETUP SELESAI. Tutup lalu buka lagi terminal (atau: source ~/.bashrc).\033[0m"
else
  echo -e "\n\033[1;33mSetup selesai dengan peringatan. Kirim isi $LOG untuk dicek.\033[0m"
fi
