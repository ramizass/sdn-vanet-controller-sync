import os


class SimulationLogger:

    def __init__(
        self,
        filename
    ):

        os.makedirs(
            "results",
            exist_ok=True
        )

        self.filename = \
            f"results/{filename}"

        self.initialize()

    def initialize(self):

        with open(
            self.filename,
            "w"
        ) as f:

            f.write(
                "step,joint_cost,"
                "sync_cost,"
                "migration_cost,"
                "sync_interval,"
                "mig_events,"
                "mig_fail,"
                "failure_rate,"
                "vehicles,"
                "staleness,"
                "avg_speed,"
                "pred_handover\n"
            )

    def log(
        self,
        text
    ):

        with open(
            self.filename,
            "a"
        ) as f:

            f.write(text)