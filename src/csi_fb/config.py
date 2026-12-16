"""System parameters shared by data generation, baselines and models."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SystemConfig:
    carrier_frequency_hz: float = 3.5e9
    subcarrier_spacing_hz: float = 30e3
    num_prbs: int = 48
    prbs_per_subband: int = 4
    # gNB: 4 x 4 dual-polarized panel -> 32 CSI-RS ports (N1 = N2 = 4).
    bs_rows: int = 4
    bs_cols: int = 4
    # UE: one dual-polarized element -> 2 receive antennas.
    ue_rows: int = 1
    ue_cols: int = 1
    # CSI report period and how many reports each sample sequence holds.
    report_period_s: float = 5e-3
    num_reports: int = 6

    @property
    def num_subbands(self) -> int:
        return self.num_prbs // self.prbs_per_subband

    @property
    def num_ports(self) -> int:
        return 2 * self.bs_rows * self.bs_cols

    @property
    def num_ue_antennas(self) -> int:
        return 2 * self.ue_rows * self.ue_cols


CONFIG = SystemConfig()
