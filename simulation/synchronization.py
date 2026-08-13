import time

from metrics.cost import compute_sync_cost
from config import MAX_STATE_ENTRIES

GLOBAL_STATE = {

    'vehicle_controller_map': {},

    'last_sync_step': 0
}


def sync_controllers(
    step,
    prev_ctrl,
):

    GLOBAL_STATE['vehicle_controller_map'] = prev_ctrl.copy()

    GLOBAL_STATE['last_sync_step'] = step

    data_size = min(
        len(prev_ctrl),
        MAX_STATE_ENTRIES
    )

    sync_cost, sync_delay = compute_sync_cost(data_size)

    return sync_cost, sync_delay

def proactive_state_transfer(
    vehicle_id,
    source_ctrl,
    target_ctrl,
    step
):
    """
    Prepare target controller state
    BEFORE real handover occurs.
    """

    if vehicle_id not in GLOBAL_STATE[
        'vehicle_controller_map'
    ]:
        return False

    if 'prepared_handover' not in GLOBAL_STATE:
        GLOBAL_STATE['prepared_handover'] = {}

    GLOBAL_STATE['prepared_handover'][
        vehicle_id
    ] = {
        'source': source_ctrl,
        'target': target_ctrl,
        'prepared_step': step,
        'status': 'prepared'
    }

    if target_ctrl not in GLOBAL_STATE:
        GLOBAL_STATE[target_ctrl] = {}

    GLOBAL_STATE[target_ctrl][vehicle_id] = {
        'prepared': True,
        'timestamp': time.time()
    }

    print(
        f"[PROACTIVE TRANSFER] "
        f"{vehicle_id}: "
        f"{source_ctrl} -> {target_ctrl}"
    )

    return True