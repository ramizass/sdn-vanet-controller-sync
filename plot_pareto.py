import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. MASUKKAN DATA EVALUASI ANDA DI SINI
# (Contoh data diambil dari tren skenario 150-low / 100-high)
# Format: (Sync_Cost, Failure_Rate)
# ==========================================

# Baseline
data_dqn = (0.084, 49.5)        # Titik Vanilla DQN
data_xgb = (0.068, 57.8)        # Titik XGBoost (Cost rendah, Failure tinggi)
data_static = (0.079, 26.4)     # Titik Static Policy

# Proposed Method (CR-DDQN dengan berbagai Lambda)
# Masukkan data hasil run Anda untuk Lambda = 5 dan Lambda = 10
data_crddqn_l5 = (0.070, 30.2)  # Contoh titik Lambda = 5 (Pareto Optimal)
data_crddqn_l10 = (0.073, 12.7) # Titik Lambda = 10 dari CSV (Reliability tinggi)

# ==========================================
# 2. SETUP GRAFIK BERSKALA IEEE
# ==========================================
plt.figure(figsize=(8, 5.5))
plt.rcParams.update({'font.size': 11, 'font.family': 'serif'})

# Plot Baseline
plt.scatter(data_xgb[0], data_xgb[1], color='red', marker='X', s=100, label='XGBoost')
plt.scatter(data_static[0], data_static[1], color='gray', marker='s', s=100, label='Static')
plt.scatter(data_dqn[0], data_dqn[1], color='orange', marker='v', s=120, label='Vanilla DQN')

# Plot Proposed Method
plt.scatter(data_crddqn_l5[0], data_crddqn_l5[1], color='blue', marker='o', s=120, label=r'CR-DDQN ($\lambda=5$)')
plt.scatter(data_crddqn_l10[0], data_crddqn_l10[1], color='green', marker='o', s=120, label=r'CR-DDQN ($\lambda=10$)')

# ==========================================
# 3. GAMBAR GARIS PARETO FRONTIER
# Menghubungkan titik-titik CR-DDQN untuk menunjukkan kurva trade-off
# ==========================================
pareto_x = [data_crddqn_l10[0], data_crddqn_l5[0]]
pareto_y = [data_crddqn_l10[1], data_crddqn_l5[1]]
plt.plot(pareto_x, pareto_y, 'b--', alpha=0.6, label='Pareto Frontier (Proposed)')

# Anotasi teks pada titik CR-DDQN
plt.annotate('High Reliability', xy=data_crddqn_l10, xytext=(data_crddqn_l10[0]+0.001, data_crddqn_l10[1]-5),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))
plt.annotate('Balanced', xy=data_crddqn_l5, xytext=(data_crddqn_l5[0]-0.004, data_crddqn_l5[1]-5),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

# ==========================================
# 4. FORMATTING LABEL & GRID
# ==========================================
plt.title('Cost-Risk Trade-off: Pareto Frontier Analysis', fontsize=13, fontweight='bold')
plt.xlabel('Synchronization Cost (Overhead)', fontsize=12)
plt.ylabel('Migration Failure Rate', fontsize=12)

# Ideal point (0 cost, 0 failure) berada di pojok kiri bawah
plt.annotate('Ideal Point\n(Unreachable)', xy=(min(data_xgb[0], data_crddqn_l5[0])-0.005, 0), 
             xycoords='data', color='purple', style='italic')

plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='upper right', frameon=True, shadow=True)

plt.tight_layout()
plt.savefig('pareto_frontier_analysis.png', dpi=300)
plt.show()

print("Grafik Pareto Frontier berhasil disimpan sebagai 'pareto_frontier_analysis.png'")