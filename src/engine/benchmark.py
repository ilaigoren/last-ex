"""Automated benchmark + a tiny "training" (parameter tuning) mechanism.

Benchmark: drive the simulator headless on several tracks / noise levels for
a fixed time (default 60 s = one race) and report race metrics:
laps, clean laps, best lap, off-track events, latency and steering smoothness.

Tuning: random search over the controller gains on a set of *training* tracks,
scored by the race rules, then re-checked on *held-out* tracks so we don't
just over-fit one track layout.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

from src.actuators.actuators import SimActuator
from src.control.pid_controller import PIDConfig, PIDController
from src.engine.autonomous_loop import AutonomousLoop
from src.io.data_logger import DataLogger
from src.io.overlay_renderer import OverlayRenderer
from src.io.video_sources import SimVideoSource
from src.models.data_models import RaceMetrics
from src.simulation.fpv_simulator import FPVSimulator, NoiseConfig
from src.simulation.track import Track
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig


@dataclass
class Scenario:
    track: str = "oval"
    duration_s: float = 60.0
    noise: float = 0.0    # 0 = clean images, 1 = noisy + brightness changes + glare
    seed: int = 0

    @property
    def name(self) -> str:
        return f"{self.track}{'+noise' if self.noise > 0 else ''}"


DEFAULT_SCENARIOS = [
    Scenario("oval"), Scenario("stadium"), Scenario("bean"), Scenario("playmat"),
    Scenario("random:1"), Scenario("random:2"), Scenario("random:3"),
    Scenario("oval", noise=1.0), Scenario("random:4", noise=1.0), Scenario("playmat", noise=1.0),
]


def make_simulator(scenario: Scenario) -> FPVSimulator:
    noise = NoiseConfig(
        pixel_sigma=8.0 * scenario.noise,
        brightness_jitter=0.25 * scenario.noise,
        glare_probability=0.15 * scenario.noise,
        seed=scenario.seed,
    )
    return FPVSimulator(Track.by_name(scenario.track), noise=noise)


def run_scenario(scenario: Scenario, pid: Optional[PIDConfig] = None,
                 detector: Optional[LaneDetectorConfig] = None,
                 record_dir: Optional[str] = None, display: bool = False) -> RaceMetrics:
    """Drive one simulated race and return its metrics."""
    sim = make_simulator(scenario)
    logger = None
    if record_dir is not None:
        logger = DataLogger(record_dir, fps=sim.camera.fps)
    loop = AutonomousLoop(
        source=SimVideoSource(sim, duration_s=scenario.duration_s),
        detector=CVLaneDetector(detector),
        controller=PIDController(pid),
        actuator=SimActuator(sim),
        renderer=OverlayRenderer() if (logger is not None or display) else None,
        logger=logger,
        display=display,
    )
    stats = loop.run()
    st = sim.stats
    return RaceMetrics(
        name=scenario.name,
        duration_s=round(st.time_s, 3),
        frames=stats.frames,
        laps=st.laps,
        clean_laps=st.clean_laps,
        lap_times_s=[round(t, 2) for t in st.lap_times_s],
        off_track_events=st.off_track_events,
        off_track_time_s=round(st.off_track_time_s, 2),
        mean_abs_lateral_error_m=round(st.abs_lateral_sum / max(st.steps, 1), 4),
        mean_latency_ms=round(stats.mean_latency_ms, 2),
        p95_latency_ms=round(stats.p95_latency_ms, 2),
        smoothness=round(stats.smoothness, 2),
        lost_frames=stats.lost_frames,
    )


def run_benchmark(scenarios: Iterable[Scenario] = DEFAULT_SCENARIOS,
                  pid: Optional[PIDConfig] = None,
                  output_dir: Optional[str] = None, verbose: bool = True) -> List[RaceMetrics]:
    results = []
    for scenario in scenarios:
        metrics = run_scenario(scenario, pid)
        results.append(metrics)
        if verbose:
            print(format_row(metrics), flush=True)
    if output_dir is not None:
        save_results(results, output_dir)
    return results


TABLE_HEADER = (f"{'scenario':<18}{'laps':>5}{'clean':>6}{'best lap':>9}{'off-trk':>8}"
                f"{'|lat| cm':>9}{'lat ms':>8}{'p95 ms':>8}{'smooth':>7}  pass")


def format_row(m: RaceMetrics) -> str:
    best = f"{m.best_lap_s:.1f}s" if m.lap_times_s else "-"
    return (f"{m.name:<18}{m.laps:>5}{m.clean_laps:>6}{best:>9}{m.off_track_events:>8}"
            f"{m.mean_abs_lateral_error_m * 100:>9.1f}{m.mean_latency_ms:>8.1f}"
            f"{m.p95_latency_ms:>8.1f}{m.smoothness:>7.2f}  {'YES' if m.passed else 'no'}")


def save_results(results: Sequence[RaceMetrics], output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps([m.as_dict() for m in results], indent=2),
                                        encoding="utf-8")
    with open(out / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(results[0].as_dict().keys()) if results else []
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for m in results:
            row = m.as_dict()
            row["lap_times_s"] = " ".join(str(t) for t in m.lap_times_s)
            writer.writerow(row)


# ----------------------------------------------------------------------------
# Tuning ("training")
# ----------------------------------------------------------------------------
def score(results: Sequence[RaceMetrics]) -> float:
    """Race-rule score: clean laps count, leaving the track costs a lot."""
    return float(sum(m.clean_laps * 10 - m.off_track_events * 15 - m.off_track_time_s
                     - m.smoothness * 0.2 for m in results))


SEARCH_SPACE = {
    "kp": (60.0, 180.0),
    "kd": (0.0, 15.0),
    "far_weight": (0.2, 0.8),
    "max_speed": (45.0, 90.0),
    "min_speed": (25.0, 50.0),
}


def tune(train: Sequence[Scenario], validate: Sequence[Scenario], trials: int = 20,
         seed: int = 0, base: Optional[PIDConfig] = None, verbose: bool = True) -> PIDConfig:
    """Random search over SEARCH_SPACE. Returns the best PIDConfig found."""
    rng = np.random.default_rng(seed)
    best_cfg = base or PIDConfig()
    best_score = score([run_scenario(s, best_cfg) for s in train])
    if verbose:
        print(f"baseline  score={best_score:7.1f}  {_short(best_cfg)}", flush=True)
    for trial in range(trials):
        params = {k: float(rng.uniform(*bounds)) for k, bounds in SEARCH_SPACE.items()}
        params["near_weight"] = 1.0 - params["far_weight"]
        params["min_speed"] = min(params["min_speed"], params["max_speed"])
        cfg = replace(best_cfg, **params)
        trial_score = score([run_scenario(s, cfg) for s in train])
        better = trial_score > best_score
        if verbose:
            print(f"trial {trial + 1:>3} score={trial_score:7.1f}  {_short(cfg)}{'  <- best' if better else ''}",
                  flush=True)
        if better:
            best_cfg, best_score = cfg, trial_score
    if verbose and validate:
        print("\nvalidation on held-out tracks:")
        print(TABLE_HEADER)
        for m in (run_scenario(s, best_cfg) for s in validate):
            print(format_row(m))
        print(f"best config: {json.dumps(asdict(best_cfg))}")
    return best_cfg


def _short(cfg: PIDConfig) -> str:
    return (f"kp={cfg.kp:.0f} kd={cfg.kd:.1f} far={cfg.far_weight:.2f} "
            f"vmax={cfg.max_speed:.0f} vmin={cfg.min_speed:.0f}")
