from config import ACTION_SPACE


class AdaptivePolicy:
    """
    Heuristic adaptive baseline policy.

    Computes a mobility-congestion score from current network state and
    maps it to a sync interval from ACTION_SPACE. All returned intervals
    are valid ACTION_SPACE values, enabling fair comparison with DQN/DDQN.

    Score logic:
      - Higher migration_rate  → network is unstable → sync more often
      - Higher vehicle_count   → denser traffic → sync more often
      - Higher staleness       → state is stale → sync more often
      - Higher predicted handover → mobility high → sync more often
    """

    def get_interval(

        self,

        avg_speed,

        migration_rate,

        staleness,

        vehicle_count,

        predicted_handover_rate

    ):

        score = 0

        score += (migration_rate / 10) * 0.3

        score += (vehicle_count / 150) * 0.2

        score += (staleness / max(ACTION_SPACE)) * 0.2

        score += predicted_handover_rate * 0.3

        # =============================================
        # DECISION — intervals from ACTION_SPACE only
        # ACTION_SPACE = [2, 3, 5, 8, 10, 15]
        # High score → high mobility/load → sync often → short interval
        # Low score  → stable network → sync less → longer interval
        # =============================================

        if score > 0.7:
            return ACTION_SPACE[0]   # 2  — very frequent sync

        elif score > 0.5:
            return ACTION_SPACE[2]   # 5

        elif score > 0.3:
            return ACTION_SPACE[4]   # 10

        return ACTION_SPACE[5]       # 15 — infrequent sync