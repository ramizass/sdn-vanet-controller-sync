import pandas as pd

import matplotlib.pyplot as plt


def plot_results(
    csv_file,
    output_png
):

    df = pd.read_csv(
        csv_file
    )

    # ===== MOVING AVERAGE =====

    df["mig_avg"] = \
        df["migration_cost"].rolling(
            20
        ).mean()

    df["total_avg"] = \
        df["joint_cost"].rolling(
            20
        ).mean()

    df["sync_avg"] = \
        df["sync_cost"].rolling(
            20
        ).mean()

    # ===== FIGURE =====

    plt.figure(
        figsize=(12, 6)
    )

    # ===== RAW VALUES =====

    plt.plot(
        df["step"],
        df["joint_cost"],
        alpha=0.3,
        label="Joint Cost Raw"
    )

    plt.plot(
        df["step"],
        df["migration_cost"],
        alpha=0.3,
        label="Migration Cost Raw"
    )

    plt.plot(
        df["step"],
        df["sync_cost"],
        alpha=0.3,
        label="Sync Cost Raw"
    )

    # ===== MOVING AVERAGE =====

    plt.plot(
        df["step"],
        df["total_avg"],
        linewidth=3,
        label="Joint Cost Avg"
    )

    plt.plot(
        df["step"],
        df["mig_avg"],
        linewidth=3,
        label="Migration Cost Avg"
    )

    plt.plot(
        df["step"],
        df["sync_avg"],
        linewidth=3,
        label="Sync Cost Avg"
    )

    # ===== LABEL =====

    plt.xlabel("Simulation Step")

    plt.ylabel("Cost")

    plt.title(
        "Synchronization & Migration Cost"
    )

    plt.legend()

    plt.grid()

    plt.tight_layout()

    plt.savefig(
        output_png
    )

    plt.close()