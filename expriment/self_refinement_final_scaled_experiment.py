#!/usr/bin/env python3
"""
Final synthetic experiment for learning-augmented time-varying ski rental.

Prompt populations
------------------
Small, moderate, and complex prompts are independent populations with horizons
10, 20, and 30. The same normalized generator distributions are used for all
three populations; only the horizon changes. Within each scenario/population,
all algorithms, alpha values, and prediction qualities reuse the same tasks.

Structured scenarios use a random interior final major-improvement round J:

    J ~ Uniform({ceil(j_min*n), ..., floor(j_max*n)}),
    final verified failure F ~ Uniform(final_failure_low, final_failure_high).

The default interval is 20%--85% of the horizon and F is Uniform(0, 0.2).
Before J, noisy refinement follows correlated gradual progress, while the
breakthrough stress test uses objective-safe plateaus. At J, the final
substantial improvement is inserted. After J, only tiny polishing improvements
are permitted: their total slope is less than one unit of stopping cost per
round, so the oracle is not artificially pushed to the horizon.

Scenarios
---------
1. noisy_refinement (main): correlated gradual progress and regressions before
   one random final substantial improvement.
2. multi_stage_breakthrough (stress test): a random number of discrete stages,
   random stage locations, and a random final major breakthrough at J.
3. iid_uniform (appendix): fully unstructured iid Uniform(0,1) candidates.

For every scenario, retaining the best verified candidate gives

    e_t = min_{i <= t} x_i,
    C = kappa * n,
    a_t = C e_t,
    V_t = t + a_t.

The default kappa is 5, giving C=50,100,150 for n=10,20,30. Holding C/n
constant makes the refinement-cost/error-cost trade-off comparable across
prompt horizons.

The program reports terminal-optimum rates, Pr(tau*=J), E|tau*-J|, paired
bootstrap confidence intervals, safety-ceiling violations, and paper-ready
figures. It audits the deterministic robustness and perfect-advice guarantees.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


SCRIPT_VERSION = "2026-07-28-final-scaled-C-v3"

ALGORITHM_ORDER = [
    "oracle",
    "blind_trust",
    "prediction_free",
    "first_certifiable",
    "certified_commitment",
    "robust_wait",
]

ALGORITHM_LABELS = {
    "oracle": "Oracle",
    "blind_trust": "Blind trust",
    "prediction_free": "Prediction-free",
    "first_certifiable": r"First-certifiable $R^0_\alpha$",
    "certified_commitment": "Certified commitment",
    "robust_wait": r"Robust-wait $R_\alpha$",
}

SCENARIOS = (
    "noisy_refinement",
    "multi_stage_breakthrough",
    "iid_uniform",
)

PROMPT_TYPE_ORDER = ("small", "moderate", "complex")
PROMPT_SPECS = {
    "small": {"label": "Small prompts", "n": 10},
    "moderate": {"label": "Moderate prompts", "n": 20},
    "complex": {"label": "Complex prompts", "n": 30},
}


@dataclass(frozen=True)
class ScaleConfig:
    scenario: str
    complexity: str
    kappa: float
    C: float
    n: int


def parse_list(text: str, cast: Callable) -> List:
    values = [cast(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a non-empty comma-separated list.")
    return values


def stable_seed(base_seed: int, *parts: object) -> int:
    payload = "|".join([str(base_seed), *map(str, parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little", signed=False) % (2**32 - 1)


def clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


# =============================================================================
# Synthetic raw-candidate generators
# =============================================================================

GeneratorMetadata = Dict[str, np.ndarray]


def _blank_generator_metadata(instances: int) -> GeneratorMetadata:
    return {
        "final_major_round": np.full(instances, np.nan, dtype=np.float64),
        "target_final_failure": np.full(instances, np.nan, dtype=np.float64),
        "breakthrough_count": np.full(instances, np.nan, dtype=np.float64),
        "post_final_gamma": np.full(instances, np.nan, dtype=np.float64),
        "breakthrough_rounds": np.full(instances, "", dtype=object),
    }


def _sample_final_major_round(
    rng: np.random.Generator,
    n: int,
    minimum_relative: float,
    maximum_relative: float,
) -> int:
    low = max(2, int(math.ceil(minimum_relative * n)))
    high = min(n - 1, int(math.floor(maximum_relative * n)))
    if high < low:
        raise ValueError(
            "The final-major-round interval is empty. Increase n or widen "
            "--final-round-min-relative/--final-round-max-relative."
        )
    return int(rng.integers(low, high + 1))


def _sample_target_final_failure(
    rng: np.random.Generator,
    J: int,
    C: float,
    low: float,
    high: float,
    safety_margin: float,
) -> float:
    # Feasibility of e_1 > F + (J-1)/C while all failures remain <= 1.
    feasible_high = min(high, 0.88 - (J - 1) / C - safety_margin)
    if feasible_high < low:
        raise ValueError(
            "C is too small for the selected horizon/final-round range and "
            "final-failure interval. Increase C, reduce the maximum final "
            "round, or reduce --final-failure-high."
        )
    return float(rng.uniform(low, feasible_high))


def _correlated_vector(
    rng: np.random.Generator,
    length: int,
    innovation_std: float,
    correlation: float,
) -> np.ndarray:
    innovations = rng.normal(0.0, innovation_std, size=length)
    values = np.empty(length, dtype=np.float64)
    values[0] = innovations[0]
    for index in range(1, length):
        values[index] = correlation * values[index - 1] + innovations[index]
    return values


def _safe_post_final_candidates(
    rng: np.random.Generator,
    F: float,
    J: int,
    n: int,
    C: float,
    gamma_max: float,
) -> Tuple[np.ndarray, float]:
    """
    Generate regressions and tiny polishing improvements after J.

    The best-so-far failure is constrained by

        e_{J+k} >= F - gamma*k/C,   gamma < 1,

    which implies V_{J+k} > V_J. Thus minor polishing cannot move the oracle
    to the horizon.
    """
    length = n - J
    if length <= 0:
        return np.empty(0, dtype=np.float64), 0.0

    feasible_gamma = min(gamma_max, 0.90 * F * C / length) if F > 0 else 0.0
    gamma = float(rng.uniform(0.0, max(feasible_gamma, 0.0)))
    steps = np.arange(1, length + 1, dtype=np.float64)
    lower_bound = F - gamma * steps / C

    correlated = _correlated_vector(
        rng,
        length,
        innovation_std=float(rng.uniform(0.006, 0.018)),
        correlation=0.55,
    )
    output = np.empty(length, dtype=np.float64)
    for index in range(length):
        if rng.random() < 0.35:
            # A polishing candidate close to the safe lower envelope.
            candidate = lower_bound[index] + abs(
                float(rng.normal(0.0, 0.12 / C))
            )
        else:
            # A regression or neutral candidate after the major improvement.
            candidate = F + abs(correlated[index]) + float(
                rng.uniform(0.0, 0.025)
            )
        output[index] = max(candidate, lower_bound[index])

    return clip01(output), gamma


def generate_iid_uniform(
    rng: np.random.Generator,
    instances: int,
    n: int,
    complexity: str,
    C: float,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, GeneratorMetadata]:
    """Neutral appendix generator with no imposed temporal structure."""
    del complexity, C, args
    return rng.uniform(0.0, 1.0, size=(instances, n)), _blank_generator_metadata(instances)


def generate_noisy_refinement(
    rng: np.random.Generator,
    instances: int,
    n: int,
    complexity: str,
    C: float,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, GeneratorMetadata]:
    """
    Correlated gradual refinement with one random final substantial improvement.

    J and F are random. Before J, candidate losses follow a smooth, correlated,
    noisy decreasing process and remain above F by a random substantial gap.
    We do not force J to be the oracle: the extra round cost can make a nearby
    earlier round optimal. After J, only safe tiny polishing is possible.
    """
    expected_n = int(PROMPT_SPECS[complexity]["n"])
    if n != expected_n:
        raise ValueError(
            f"{complexity} prompts require n={expected_n}, received n={n}."
        )

    raw = np.empty((instances, n), dtype=np.float64)
    metadata = _blank_generator_metadata(instances)

    for instance in range(instances):
        J = _sample_final_major_round(
            rng,
            n,
            args.final_round_min_relative,
            args.final_round_max_relative,
        )
        # The final improvement is substantial in failure space, but unlike
        # the breakthrough stress test we do not force J to be the oracle. The
        # extra waiting cost can make a nearby earlier round optimal.
        final_drop = float(rng.uniform(0.025, 0.080))
        feasible_high = min(
            args.final_failure_high,
            0.92 - final_drop,
        )
        if feasible_high < args.final_failure_low:
            raise ValueError(
                "The final-failure interval leaves insufficient headroom for "
                "a substantial noisy-refinement improvement."
            )
        F = float(
            rng.uniform(args.final_failure_low, feasible_high)
        )

        pre_final_floor = F + final_drop
        start_low = max(0.68, pre_final_floor + 0.12)
        start = float(rng.uniform(start_low, 0.98))
        pre_final_level = float(
            pre_final_floor + rng.uniform(0.000, 0.020)
        )

        if J - 1 == 1:
            latent = np.array([start], dtype=np.float64)
        else:
            progress = np.linspace(0.0, 1.0, J - 1)
            curvature = float(rng.uniform(1.5, 3.5))
            weight = (
                np.exp(-curvature * progress) - math.exp(-curvature)
            ) / (1.0 - math.exp(-curvature))
            latent = pre_final_level + (start - pre_final_level) * weight

        noise = _correlated_vector(
            rng,
            J - 1,
            innovation_std=float(rng.uniform(0.020, 0.050)),
            correlation=0.65,
        )
        # Preserve a genuine final substantial improvement, while allowing the
        # objective optimum to occur slightly before J.
        raw_pre = np.maximum(
            latent + noise,
            F + 0.75 * final_drop,
        )
        raw[instance, : J - 1] = clip01(raw_pre)
        raw[instance, J - 1] = F

        post, gamma = _safe_post_final_candidates(
            rng,
            F,
            J,
            n,
            C,
            args.post_final_gamma_max,
        )
        raw[instance, J:] = post

        metadata["final_major_round"][instance] = J
        metadata["target_final_failure"][instance] = F
        metadata["breakthrough_count"][instance] = 1
        metadata["post_final_gamma"][instance] = gamma
        metadata["breakthrough_rounds"][instance] = str(J)

    return raw, metadata


def generate_multi_stage_breakthrough(
    rng: np.random.Generator,
    instances: int,
    n: int,
    complexity: str,
    C: float,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, GeneratorMetadata]:
    """
    Random discrete breakthroughs with a random final major breakthrough J.

    K = clip(1 + Poisson(1.5), 1, 5) has the same distribution for every prompt
    type. K-1 earlier stage locations are random in {2,...,J-1}; J is always the
    final major breakthrough. All pre-J values remain above the objective-safe
    envelope. After J, only safe tiny polishing is possible.
    """
    expected_n = int(PROMPT_SPECS[complexity]["n"])
    if n != expected_n:
        raise ValueError(
            f"{complexity} prompts require n={expected_n}, received n={n}."
        )

    raw = np.empty((instances, n), dtype=np.float64)
    metadata = _blank_generator_metadata(instances)

    for instance in range(instances):
        J = _sample_final_major_round(
            rng,
            n,
            args.final_round_min_relative,
            args.final_round_max_relative,
        )
        margin = float(rng.uniform(0.025, 0.060))
        F = _sample_target_final_failure(
            rng,
            J,
            C,
            args.final_failure_low,
            args.final_failure_high,
            safety_margin=margin,
        )

        maximum_stages = min(5, J - 1)
        K = int(np.clip(1 + rng.poisson(1.5), 1, maximum_stages))
        if K > 1:
            earlier_candidates = np.arange(2, J, dtype=np.int64)
            earlier_rounds = np.sort(
                rng.choice(
                    earlier_candidates,
                    size=K - 1,
                    replace=False,
                )
            )
        else:
            earlier_rounds = np.empty(0, dtype=np.int64)
        breakthrough_rounds = np.r_[earlier_rounds, J].astype(np.int64)

        rounds = np.arange(1, J, dtype=np.float64)
        safe_envelope = F + (J - rounds) / C + margin
        start_low = max(0.72, float(safe_envelope[0] + 0.05))
        start = float(rng.uniform(start_low, 0.98))
        pre_final_level = float(safe_envelope[-1] + rng.uniform(0.008, 0.030))

        latent = np.full(J - 1, start, dtype=np.float64)
        if K > 1:
            total_drop = max(start - pre_final_level, 1e-6)
            shares = rng.dirichlet(np.ones(K - 1))
            stage_levels = start - np.cumsum(total_drop * shares)
            for stage_round, stage_level in zip(earlier_rounds, stage_levels):
                latent[stage_round - 1 :] = stage_level

        noise = _correlated_vector(
            rng,
            J - 1,
            innovation_std=float(rng.uniform(0.012, 0.030)),
            correlation=0.50,
        )
        raw_pre = np.maximum(latent + noise, safe_envelope)
        # Make each intended earlier stage observable as a fresh low candidate.
        for stage_round in earlier_rounds:
            raw_pre[stage_round - 1] = max(
                latent[stage_round - 1],
                safe_envelope[stage_round - 1],
            )

        raw[instance, : J - 1] = clip01(raw_pre)
        raw[instance, J - 1] = F

        post, gamma = _safe_post_final_candidates(
            rng,
            F,
            J,
            n,
            C,
            args.post_final_gamma_max,
        )
        raw[instance, J:] = post

        metadata["final_major_round"][instance] = J
        metadata["target_final_failure"][instance] = F
        metadata["breakthrough_count"][instance] = K
        metadata["post_final_gamma"][instance] = gamma
        metadata["breakthrough_rounds"][instance] = ";".join(
            map(str, breakthrough_rounds.tolist())
        )

    return raw, metadata


GENERATOR_MAP: Mapping[
    str,
    Callable[
        [
            np.random.Generator,
            int,
            int,
            str,
            float,
            argparse.Namespace,
        ],
        Tuple[np.ndarray, GeneratorMetadata],
    ],
] = {
    "noisy_refinement": generate_noisy_refinement,
    "multi_stage_breakthrough": generate_multi_stage_breakthrough,
    "iid_uniform": generate_iid_uniform,
}


# =============================================================================
# Model quantities and algorithms
# =============================================================================

def build_quantities(raw_failure: np.ndarray, C: float) -> Dict[str, np.ndarray]:
    if raw_failure.ndim != 2:
        raise ValueError("raw_failure must have shape (instances, n).")
    if C <= 0:
        raise ValueError("C must be positive.")

    instances, n = raw_failure.shape
    time = np.arange(1, n + 1, dtype=np.float64)[None, :]

    best_failure = np.minimum.accumulate(raw_failure, axis=1)
    a = C * best_failure
    V = time + a
    P = np.minimum.accumulate(V, axis=1)

    L = np.minimum(P, time + 1.0)
    L[:, -1] = P[:, -1]

    r = V / L
    tau_star = np.argmin(V, axis=1).astype(np.int64) + 1
    rows = np.arange(instances)
    opt = V[rows, tau_star - 1]

    return {
        "raw_failure": raw_failure,
        "best_failure": best_failure,
        "a": a,
        "V": V,
        "P": P,
        "L": L,
        "r": r,
        "tau_star": tau_star,
        "opt": opt,
    }


def first_true_index(mask: np.ndarray, default_stop: int) -> np.ndarray:
    has_true = mask.any(axis=1)
    first = np.argmax(mask, axis=1) + 1
    return np.where(has_true, first, default_stop).astype(np.int64)


def simulate_algorithms(
    quantities: Mapping[str, np.ndarray],
    prediction: np.ndarray,
    alpha: float,
    lambda_value: float,
) -> Dict[str, Dict[str, np.ndarray]]:
    if alpha < 2.0:
        raise ValueError("The robust-wait theorem requires alpha >= 2.")
    if not (0.0 < lambda_value <= 1.0):
        raise ValueError("lambda_value must be in (0,1].")

    a = quantities["a"]
    V = quantities["V"]
    P = quantities["P"]
    r = quantities["r"]
    tau_star = quantities["tau_star"]
    opt = quantities["opt"]

    instances, n = a.shape
    rows = np.arange(instances)
    time_int = np.arange(1, n + 1, dtype=np.int64)[None, :]
    time_float = time_int.astype(np.float64)

    # Prediction-free lambda-threshold.
    threshold_mask = a <= lambda_value * time_float
    prediction_free_stop = first_true_index(threshold_mask, default_stop=n)

    # First-certifiable R^0_alpha.
    certifiable = r <= alpha + 1e-12
    first_certifiable_stop = first_true_index(certifiable, default_stop=n)

    # Certified commitment (Algorithm 2 in the paper).
    pred_index = prediction - 1
    pred_certified = certifiable[rows, pred_index]
    certified_commitment_stop = np.where(
        pred_certified & (prediction <= prediction_free_stop),
        prediction,
        prediction_free_stop,
    ).astype(np.int64)

    # Robust-wait R_alpha (Algorithm 3).
    wait_guard = (
        (time_int >= prediction[:, None])
        | (prediction[:, None].astype(np.float64) + a > alpha * P)
    )
    robust_wait_stop = first_true_index(
        certifiable & wait_guard,
        default_stop=n,
    )

    stops = {
        "oracle": tau_star.copy(),
        "blind_trust": prediction.copy(),
        "prediction_free": prediction_free_stop,
        "first_certifiable": first_certifiable_stop,
        "certified_commitment": certified_commitment_stop,
        "robust_wait": robust_wait_stop,
    }

    results: Dict[str, Dict[str, np.ndarray]] = {}
    for algorithm, stop in stops.items():
        cost = V[rows, stop - 1]
        cr = cost / opt
        results[algorithm] = {
            "stop": stop,
            "cost": cost,
            "cr": cr,
            "violation": cr > alpha + 1e-10,
        }

    # Implementation audits.
    if np.any(results["prediction_free"]["cr"] > 2.0 + 1e-9):
        raise AssertionError("Prediction-free threshold exceeded factor 2.")
    if np.any(results["first_certifiable"]["cr"] > alpha + 1e-9):
        raise AssertionError("First-certifiable exceeded alpha.")
    if np.any(results["robust_wait"]["cr"] > alpha + 1e-9):
        raise AssertionError("Robust-wait exceeded alpha.")
    if np.any(
        results["certified_commitment"]["cr"]
        > max(alpha, 1.0 + 1.0 / lambda_value) + 1e-9
    ):
        raise AssertionError("Certified commitment exceeded its bound.")

    perfect_prediction = np.array_equal(prediction, tau_star)
    if perfect_prediction:
        beta = alpha / (alpha - 1.0)
        if np.any(results["robust_wait"]["cr"] > beta + 1e-9):
            raise AssertionError(
                "Robust-wait exceeded beta(alpha) under perfect advice."
            )

    return results


# =============================================================================
# Confidence intervals
# =============================================================================

def bootstrap_statistics(
    cr_by_algorithm: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    repetitions: int,
    confidence: float,
    batch_size: int,
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Paired bootstrap over instances. The same indices are used for all
    algorithms and both paired-gain statistics.
    """
    matrix = np.column_stack(
        [cr_by_algorithm[name] for name in ALGORITHM_ORDER]
    )
    instances, algorithms = matrix.shape

    boot_means = np.empty((repetitions, algorithms), dtype=np.float64)
    boot_maxes = np.empty((repetitions, algorithms), dtype=np.float64)
    boot_prediction_gain = np.empty(repetitions, dtype=np.float64)
    boot_waiting_gain = np.empty(repetitions, dtype=np.float64)

    pf_index = ALGORITHM_ORDER.index("prediction_free")
    fc_index = ALGORITHM_ORDER.index("first_certifiable")
    rw_index = ALGORITHM_ORDER.index("robust_wait")

    offset = 0
    while offset < repetitions:
        batch = min(batch_size, repetitions - offset)
        indices = rng.integers(0, instances, size=(batch, instances))
        sampled = matrix[indices, :]

        means = sampled.mean(axis=1)
        boot_means[offset : offset + batch] = means
        boot_maxes[offset : offset + batch] = sampled.max(axis=1)
        boot_prediction_gain[offset : offset + batch] = (
            means[:, pf_index] - means[:, rw_index]
        )
        boot_waiting_gain[offset : offset + batch] = (
            means[:, fc_index] - means[:, rw_index]
        )
        offset += batch

    tail = (1.0 - confidence) / 2.0
    q = [tail, 1.0 - tail]
    mean_ci = np.quantile(boot_means, q, axis=0)
    max_ci = np.quantile(boot_maxes, q, axis=0)
    pred_gain_ci = np.quantile(boot_prediction_gain, q)
    wait_gain_ci = np.quantile(boot_waiting_gain, q)

    point_means = matrix.mean(axis=0)
    point_maxes = matrix.max(axis=0)
    point_pred_gain = point_means[pf_index] - point_means[rw_index]
    point_wait_gain = point_means[fc_index] - point_means[rw_index]

    output: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for index, algorithm in enumerate(ALGORITHM_ORDER):
        output[algorithm] = {
            "mean": (
                float(min(mean_ci[0, index], point_means[index])),
                float(max(mean_ci[1, index], point_means[index])),
            ),
            "max": (
                float(min(max_ci[0, index], point_maxes[index])),
                float(max(max_ci[1, index], point_maxes[index])),
            ),
        }

    output["prediction_gain"] = {
        "mean": (
            float(min(pred_gain_ci[0], point_pred_gain)),
            float(max(pred_gain_ci[1], point_pred_gain)),
        )
    }
    output["waiting_gain"] = {
        "mean": (
            float(min(wait_gain_ci[0], point_wait_gain)),
            float(max(wait_gain_ci[1], point_wait_gain)),
        )
    }
    return output


def wilson_interval(
    successes: int,
    total: int,
    confidence: float,
) -> Tuple[float, float]:
    if total <= 0:
        return float("nan"), float("nan")

    point = successes / total
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    denominator = 1.0 + z * z / total
    center = (point + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            point * (1.0 - point) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    low = max(0.0, center - radius)
    high = min(1.0, center + radius)
    return min(low, point), max(high, point)


# =============================================================================
# Experiment execution
# =============================================================================

def make_prediction(
    tau_star: np.ndarray,
    n: int,
    relative_error: float,
    common_z: np.ndarray,
    prediction_bias_relative: float,
) -> np.ndarray:
    """Generate a stopping-time prediction with error scaled by horizon n."""
    sigma = relative_error * n
    bias = prediction_bias_relative * n
    prediction = np.rint(
        tau_star.astype(np.float64) + bias + sigma * common_z
    ).astype(np.int64)
    return np.clip(prediction, 1, n)


def run_scale(
    scale: ScaleConfig,
    args: argparse.Namespace,
    raw_failure: np.ndarray,
    common_z: np.ndarray,
    generator_metadata: GeneratorMetadata,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate one independently generated prompt-complexity population.

    All algorithms, alpha values, and predictor qualities reuse these exact
    instances and instance IDs. Different prompt classes are independent.
    """
    if raw_failure.shape != (args.instances, scale.n):
        raise ValueError(
            "raw_failure must have shape "
            f"({args.instances}, {scale.n}), received {raw_failure.shape}."
        )
    if common_z.shape != (args.instances,):
        raise ValueError("common_z must contain one value per instance.")
    for key, values in generator_metadata.items():
        if np.asarray(values).shape != (args.instances,):
            raise ValueError(
                f"Generator metadata {key!r} must contain one value per instance."
            )

    quantities = build_quantities(raw_failure, scale.C)
    tau_star = quantities["tau_star"]
    terminal_optimum_rate = float(np.mean(tau_star == scale.n))
    oracle_mean_tau = float(np.mean(tau_star))
    oracle_median_tau = float(np.median(tau_star))
    oracle_p90_tau = float(np.quantile(tau_star, 0.90))

    best_failure = quantities["best_failure"]
    improvement = np.zeros_like(best_failure)
    improvement[:, 1:] = best_failure[:, :-1] - best_failure[:, 1:]
    record_minima_count = (
        1 + np.sum(improvement[:, 1:] > 1e-15, axis=1)
    )
    major_improvement_count = np.sum(
        improvement[:, 1:] >= args.major_improvement_threshold,
        axis=1,
    )
    raw_regression_rate = float(
        np.mean(raw_failure[:, 1:] > raw_failure[:, :-1])
    )
    mean_record_minima = float(np.mean(record_minima_count))
    mean_major_improvements = float(np.mean(major_improvement_count))
    final_best_failure = float(np.mean(best_failure[:, -1]))

    final_major_round = np.asarray(
        generator_metadata["final_major_round"],
        dtype=np.float64,
    )
    has_final_major_round = np.isfinite(final_major_round)
    if np.any(has_final_major_round):
        final_round_int = final_major_round[has_final_major_round].astype(np.int64)
        oracle_for_structured = tau_star[has_final_major_round]
        oracle_matches_final_major_round_rate = float(
            np.mean(oracle_for_structured == final_round_int)
        )
        mean_abs_oracle_final_round_gap = float(
            np.mean(np.abs(oracle_for_structured - final_round_int))
        )
        mean_final_major_round = float(np.mean(final_round_int))
        final_major_round_terminal_rate = float(
            np.mean(final_round_int == scale.n)
        )
        mean_target_final_failure = float(
            np.nanmean(generator_metadata["target_final_failure"])
        )
        mean_breakthrough_count = float(
            np.nanmean(generator_metadata["breakthrough_count"])
        )
        mean_post_final_gamma = float(
            np.nanmean(generator_metadata["post_final_gamma"])
        )
    else:
        oracle_matches_final_major_round_rate = float("nan")
        mean_abs_oracle_final_round_gap = float("nan")
        mean_final_major_round = float("nan")
        final_major_round_terminal_rate = float("nan")
        mean_target_final_failure = float("nan")
        mean_breakthrough_count = float("nan")
        mean_post_final_gamma = float("nan")

    if terminal_optimum_rate > args.terminal_warning_threshold:
        print(
            f"WARNING: scenario={scale.scenario}, complexity={scale.complexity}, "
            f"C={scale.C:g}, n={scale.n}: "
            f"{100.0 * terminal_optimum_rate:.2f}% of oracle stops occur at n. "
            "This prompt population may be horizon-capped."
        )

    raw_frames: List[pd.DataFrame] = []
    summary_rows: List[dict] = []

    for relative_error in args.relative_errors:
        prediction = make_prediction(
            tau_star,
            scale.n,
            relative_error,
            common_z,
            args.prediction_bias_relative,
        )

        absolute_error = np.abs(prediction - tau_star)
        realized_mae = float(np.mean(absolute_error))
        realized_relative_mae = float(
            np.mean(absolute_error / np.maximum(tau_star + 1, 1))
        )
        realized_mae_over_horizon = realized_mae / scale.n

        for alpha in args.alphas:
            results = simulate_algorithms(
                quantities,
                prediction,
                alpha,
                args.lambda_value,
            )

            cr_by_algorithm = {
                name: results[name]["cr"] for name in ALGORITHM_ORDER
            }
            bootstrap_rng = np.random.default_rng(
                stable_seed(
                    args.seed,
                    "bootstrap_prompt_class",
                    scale.scenario,
                    scale.complexity,
                    scale.C,
                    scale.n,
                    relative_error,
                    alpha,
                )
            )
            bootstrap = bootstrap_statistics(
                cr_by_algorithm,
                bootstrap_rng,
                args.bootstrap,
                args.confidence,
                args.bootstrap_batch,
            )

            mean_pf = float(np.mean(results["prediction_free"]["cr"]))
            mean_fc = float(np.mean(results["first_certifiable"]["cr"]))
            mean_rw = float(np.mean(results["robust_wait"]["cr"]))
            prediction_gain = mean_pf - mean_rw
            waiting_gain = mean_fc - mean_rw
            oracle_gap_closed = (
                prediction_gain / (mean_pf - 1.0)
                if mean_pf > 1.0 + 1e-15
                else float("nan")
            )

            beta = alpha / (alpha - 1.0)
            perfect_advice = bool(np.array_equal(prediction, tau_star))

            for algorithm in ALGORITHM_ORDER:
                result = results[algorithm]
                violations = int(np.sum(result["violation"]))
                violation_low, violation_high = wilson_interval(
                    violations,
                    args.instances,
                    args.confidence,
                )

                summary_rows.append(
                    {
                        **asdict(scale),
                        "prompt_label": PROMPT_SPECS[scale.complexity]["label"],
                        "independent_prompt_class": True,
                        "shared_prefix_design": False,
                        "terminal_optimum_rate": terminal_optimum_rate,
                        "oracle_mean_tau": oracle_mean_tau,
                        "oracle_median_tau": oracle_median_tau,
                        "oracle_p90_tau": oracle_p90_tau,
                        "mean_record_minima": mean_record_minima,
                        "mean_major_improvements": mean_major_improvements,
                        "raw_regression_rate": raw_regression_rate,
                        "mean_final_best_failure": final_best_failure,
                        "mean_final_major_round": mean_final_major_round,
                        "oracle_matches_final_major_round_rate": (
                            oracle_matches_final_major_round_rate
                        ),
                        "mean_abs_oracle_final_round_gap": (
                            mean_abs_oracle_final_round_gap
                        ),
                        "final_major_round_terminal_rate": (
                            final_major_round_terminal_rate
                        ),
                        "mean_target_final_failure": mean_target_final_failure,
                        "mean_breakthrough_count": mean_breakthrough_count,
                        "mean_post_final_gamma": mean_post_final_gamma,
                        "major_improvement_threshold": (
                            args.major_improvement_threshold
                        ),
                        "alpha": alpha,
                        "beta": beta,
                        "relative_error_input": relative_error,
                        "prediction_sigma": relative_error * scale.n,
                        "prediction_bias_relative": args.prediction_bias_relative,
                        "realized_mae": realized_mae,
                        "realized_relative_mae": realized_relative_mae,
                        "realized_mae_over_horizon": realized_mae_over_horizon,
                        "perfect_advice": perfect_advice,
                        "algorithm": algorithm,
                        "mean_cr": float(np.mean(result["cr"])),
                        "mean_ci_low": bootstrap[algorithm]["mean"][0],
                        "mean_ci_high": bootstrap[algorithm]["mean"][1],
                        "median_cr": float(np.median(result["cr"])),
                        "p95_cr": float(np.quantile(result["cr"], 0.95)),
                        "max_observed_cr": float(np.max(result["cr"])),
                        "max_ci_low": bootstrap[algorithm]["max"][0],
                        "max_ci_high": bootstrap[algorithm]["max"][1],
                        "violation_rate": violations / args.instances,
                        "violation_ci_low": violation_low,
                        "violation_ci_high": violation_high,
                        "mean_stop_time": float(np.mean(result["stop"])),
                        "prediction_gain": prediction_gain,
                        "prediction_gain_ci_low": bootstrap[
                            "prediction_gain"
                        ]["mean"][0],
                        "prediction_gain_ci_high": bootstrap[
                            "prediction_gain"
                        ]["mean"][1],
                        "waiting_gain": waiting_gain,
                        "waiting_gain_ci_low": bootstrap[
                            "waiting_gain"
                        ]["mean"][0],
                        "waiting_gain_ci_high": bootstrap[
                            "waiting_gain"
                        ]["mean"][1],
                        "oracle_gap_closed": oracle_gap_closed,
                        "instances": args.instances,
                        "bootstrap_repetitions": args.bootstrap,
                        "confidence": args.confidence,
                    }
                )

                if args.save_raw:
                    raw_frames.append(
                        pd.DataFrame(
                            {
                                "scenario": scale.scenario,
                                "complexity": scale.complexity,
                                "kappa": scale.kappa,
                                "C": scale.C,
                                "n": scale.n,
                                "alpha": alpha,
                                "beta": beta,
                                "relative_error_input": relative_error,
                                "instance_id": np.arange(args.instances),
                                "tau_star": tau_star,
                                "final_major_round": generator_metadata[
                                    "final_major_round"
                                ],
                                "target_final_failure": generator_metadata[
                                    "target_final_failure"
                                ],
                                "breakthrough_count": generator_metadata[
                                    "breakthrough_count"
                                ],
                                "breakthrough_rounds": generator_metadata[
                                    "breakthrough_rounds"
                                ],
                                "prediction": prediction,
                                "absolute_prediction_error": absolute_error,
                                "algorithm": algorithm,
                                "stop_time": result["stop"],
                                "cost": result["cost"],
                                "opt": quantities["opt"],
                                "competitive_ratio": result["cr"],
                                "ceiling_violation": result["violation"],
                            }
                        )
                    )

    raw_df = (
        pd.concat(raw_frames, ignore_index=True)
        if raw_frames
        else pd.DataFrame()
    )
    return raw_df, pd.DataFrame(summary_rows)


def trace_sample_frame(
    scale: ScaleConfig,
    raw_failure: np.ndarray,
    sample_count: int,
    major_improvement_threshold: float,
    generator_metadata: GeneratorMetadata,
) -> pd.DataFrame:
    """Return long-form samples for inspecting generated prompt traces."""
    sample_count = min(sample_count, raw_failure.shape[0])
    raw = raw_failure[:sample_count]
    best = np.minimum.accumulate(raw, axis=1)
    improvement = np.zeros_like(best)
    improvement[:, 1:] = best[:, :-1] - best[:, 1:]

    rows: List[pd.DataFrame] = []
    rounds = np.arange(1, scale.n + 1)
    for instance_id in range(sample_count):
        rows.append(
            pd.DataFrame(
                {
                    "scenario": scale.scenario,
                    "complexity": scale.complexity,
                    "prompt_label": PROMPT_SPECS[scale.complexity]["label"],
                    "kappa": scale.kappa,
                    "C": scale.C,
                    "n": scale.n,
                    "instance_id": instance_id,
                    "final_major_round": generator_metadata[
                        "final_major_round"
                    ][instance_id],
                    "target_final_failure": generator_metadata[
                        "target_final_failure"
                    ][instance_id],
                    "breakthrough_count": generator_metadata[
                        "breakthrough_count"
                    ][instance_id],
                    "breakthrough_rounds": generator_metadata[
                        "breakthrough_rounds"
                    ][instance_id],
                    "post_final_gamma": generator_metadata[
                        "post_final_gamma"
                    ][instance_id],
                    "round": rounds,
                    "raw_failure": raw[instance_id],
                    "best_so_far_failure": best[instance_id],
                    "a_t": scale.C * best[instance_id],
                    "best_so_far_improvement": improvement[instance_id],
                    "major_improvement": (
                        improvement[instance_id]
                        >= major_improvement_threshold
                    ),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


# =============================================================================
# Plotting
# =============================================================================

def sanitize_band(
    y: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    low = np.where(np.isfinite(low), low, y)
    high = np.where(np.isfinite(high), high, y)
    return np.minimum(low, y), np.maximum(high, y)


def save_figure(figure: plt.Figure, stem: Path, *, w_pad: float | None = None) -> None:
    for axis in figure.axes:
        axis.tick_params(axis="both", which="both", labelsize=14)
    figure.tight_layout(w_pad=w_pad)
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def nearest_available_errors(
    available: Sequence[float],
    requested: Sequence[float],
) -> List[float]:
    available_array = np.asarray(sorted(set(available)), dtype=float)
    selected: List[float] = []
    for value in requested:
        nearest = float(
            available_array[np.argmin(np.abs(available_array - value))]
        )
        if nearest not in selected:
            selected.append(nearest)
    return selected


def algorithm_curve(
    axis: plt.Axes,
    data: pd.DataFrame,
    algorithm: str,
    relative_error: float,
    y_column: str,
    low_column: str,
    high_column: str,
    label: str,
    linestyle: str = "-",
    marker: str = "o",
    fill: bool = True,
) -> None:
    subset = data[
        (data["algorithm"] == algorithm)
        & np.isclose(data["relative_error_input"], relative_error)
    ].sort_values("alpha")
    if subset.empty:
        return

    x = subset["alpha"].to_numpy(dtype=float)
    y = subset[y_column].to_numpy(dtype=float)
    low, high = sanitize_band(
        y,
        subset[low_column].to_numpy(dtype=float),
        subset[high_column].to_numpy(dtype=float),
    )

    axis.plot(
        x,
        y,
        linestyle=linestyle,
        marker=marker,
        linewidth=1.6,
        label=label,
    )
    if fill:
        axis.fill_between(x, low, high, alpha=0.15)


def _ordered_prompt_scales(scenario_data: pd.DataFrame) -> pd.DataFrame:
    scales = scenario_data[["complexity", "C", "n"]].drop_duplicates().copy()
    order = {name: index for index, name in enumerate(PROMPT_TYPE_ORDER)}
    scales["_order"] = scales["complexity"].map(order)
    return scales.sort_values(["_order", "n"]).drop(columns="_order").reset_index(drop=True)


def _prompt_title(complexity: str, n: int, C: float) -> str:
    return (
    	f"{n}-Round Repair Budget"
    )


def make_main_tradeoff_figure(
    summary: pd.DataFrame,
    scenario: str,
    paper_errors: Sequence[float],
    output_dir: Path,
) -> None:
    scenario_data = summary[summary["scenario"] == scenario].copy()
    scales = _ordered_prompt_scales(scenario_data)
    if scales.empty:
        return

    selected_errors = nearest_available_errors(
        scenario_data["relative_error_input"].unique(),
        paper_errors,
    )
    perfect_error = min(selected_errors, key=lambda value: abs(value))

    columns = len(scales)
    figure, axes = plt.subplots(
        2,
        columns,
        figsize=(5.0 * columns, 8.0),
        squeeze=False,
        sharex="col",
    )

    for column, scale in enumerate(scales.itertuples(index=False)):
        data = scenario_data[
            (scenario_data["complexity"] == scale.complexity)
            & np.isclose(scenario_data["C"], float(scale.C))
            & (scenario_data["n"] == int(scale.n))
        ]

        top = axes[0, column]
        for error_index, relative_error in enumerate(selected_errors):
            algorithm_curve(
                top,
                data,
                algorithm="robust_wait",
                relative_error=relative_error,
                y_column="mean_cr",
                low_column="mean_ci_low",
                high_column="mean_ci_high",
                label=rf"$R_\alpha$, $\eta={relative_error:g}$",
                linestyle=["-", "--", "-."][error_index % 3],
                marker=["o", "s", "^"][error_index % 3],
            )

        algorithm_curve(
            top,
            data,
            algorithm="first_certifiable",
            relative_error=perfect_error,
            y_column="mean_cr",
            low_column="mean_ci_low",
            high_column="mean_ci_high",
            label=r"$R^0_\alpha$, perfect",
            linestyle=":",
            marker="D",
        )
        algorithm_curve(
            top,
            data,
            algorithm="prediction_free",
            relative_error=perfect_error,
            y_column="mean_cr",
            low_column="mean_ci_low",
            high_column="mean_ci_high",
            label="Prediction-free",
            linestyle="-",
            marker="x",
            fill=False,
        )

        top.axhline(1.0, linestyle=":", linewidth=1.0)
        top.set_title(_prompt_title(scale.complexity, int(scale.n), float(scale.C)), fontsize=18)
        top.set_ylabel("Mean competitive ratio", fontsize=18)
        top.grid(True, alpha=0.25)

        bottom = axes[1, column]
        for error_index, relative_error in enumerate(selected_errors):
            algorithm_curve(
                bottom,
                data,
                algorithm="robust_wait",
                relative_error=relative_error,
                y_column="max_observed_cr",
                low_column="max_ci_low",
                high_column="max_ci_high",
                label=rf"$R_\alpha$, $\eta={relative_error:g}$",
                linestyle=["-", "--", "-."][error_index % 3],
                marker=["o", "s", "^"][error_index % 3],
            )

        alpha_values = np.sort(data["alpha"].unique().astype(float))
        bottom.plot(
            alpha_values,
            alpha_values,
            linestyle="--",
            linewidth=1.5,
            label=r"Robustness ceiling $y=\alpha$",
        )
        bottom.plot(
            alpha_values,
            alpha_values / (alpha_values - 1.0),
            linestyle=":",
            linewidth=1.7,
            label=r"Perfect-advice bound $\beta(\alpha)$",
        )
        bottom.set_xlabel(r"Robustness budget $\alpha$", fontsize=18)
        bottom.set_ylabel("Maximum competitive ratio", fontsize=18)
        bottom.grid(True, alpha=0.25)

    # Match the horizons' scales and leave room for the upper-left legends.
    mean_top = {
        "noisy_refinement": 1.60,
        "multi_stage_breakthrough": 1.50,
        "iid_uniform": 1.55,
    }[scenario]
    for row_index, requested_top in [(0, mean_top), (1, 6.0)]:
        limits = [axis.get_ylim() for axis in axes[row_index, :]]
        lower = min(low for low, high in limits)
        upper = max(requested_top, max(high for low, high in limits))
        for axis in axes[row_index, :]:
            axis.set_ylim(lower, upper)

    axes[0, 0].legend(fontsize=13, loc="upper left", framealpha=0.3)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: len(labels[i]), reverse=True)
    axes[1, 0].legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        fontsize=13,
        loc="upper left",
        framealpha=0.3,
    )
    save_figure(figure, output_dir / f"main_tradeoff__{scenario}")


def make_gain_figure(
    summary: pd.DataFrame,
    scenario: str,
    paper_errors: Sequence[float],
    output_dir: Path,
) -> None:
    scenario_data = summary[summary["scenario"] == scenario].copy()
    scales = _ordered_prompt_scales(scenario_data)
    if scales.empty:
        return

    selected_errors = nearest_available_errors(
        scenario_data["relative_error_input"].unique(),
        paper_errors,
    )
    base = scenario_data[scenario_data["algorithm"] == "robust_wait"]

    columns = len(scales)
    figure, axes = plt.subplots(
        2,
        columns,
        figsize=(5.0 * columns, 7.8),
        squeeze=False,
        sharex="col",
    )

    metrics = [
        (
            "prediction_gain",
            "prediction_gain_ci_low",
            "prediction_gain_ci_high",
            r"Prediction Gain",
        ),
        (
            "waiting_gain",
            "waiting_gain_ci_low",
            "waiting_gain_ci_high",
            r"Waiting Gain",
        ),
    ]

    for column, scale in enumerate(scales.itertuples(index=False)):
        data = base[
            (base["complexity"] == scale.complexity)
            & np.isclose(base["C"], float(scale.C))
            & (base["n"] == int(scale.n))
        ]

        for row_index, (metric, low_metric, high_metric, ylabel) in enumerate(metrics):
            axis = axes[row_index, column]
            for error_index, relative_error in enumerate(selected_errors):
                subset = data[
                    np.isclose(data["relative_error_input"], relative_error)
                ].sort_values("alpha")
                if subset.empty:
                    continue
                x = subset["alpha"].to_numpy(dtype=float)
                y = subset[metric].to_numpy(dtype=float)
                low, high = sanitize_band(
                    y,
                    subset[low_metric].to_numpy(dtype=float),
                    subset[high_metric].to_numpy(dtype=float),
                )
                axis.plot(
                    x,
                    y,
                    linestyle=["-", "--", "-."][error_index % 3],
                    marker=["o", "s", "^"][error_index % 3],
                    linewidth=1.6,
                    label=rf"$\eta={relative_error:g}$",
                )
                axis.fill_between(x, low, high, alpha=0.15)

            axis.axhline(0.0, linestyle=":", linewidth=1.0)
            axis.grid(True, alpha=0.25)
            axis.set_ylabel(ylabel, fontsize=18)
            if row_index == 0:
                axis.set_title(_prompt_title(scale.complexity, int(scale.n), float(scale.C)), fontsize=18)
            else:
                axis.set_xlabel(r"Robustness budget $\alpha$", fontsize=18)

    # Match the y-axis range across horizons, with 0.05 tick spacing
    # in both the prediction-gain and waiting-gain rows.
    step = 0.05
    for row_index in range(2):
        limits = [axis.get_ylim() for axis in axes[row_index, :]]
        lower = min(low for low, high in limits)
        upper = max(high for low, high in limits)
        if row_index == 0:
            upper = max(0.34, upper)  # Space for the prediction-gain legend.
        first = math.floor(lower / step)
        last = math.ceil(upper / step)
        ticks = np.round(np.arange(first, last + 1) * step, 2)
        for axis in axes[row_index, :]:
            axis.set_yticks(ticks)
            axis.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
            axis.set_ylim(ticks[0], ticks[-1])

    axes[0, 0].legend(fontsize=13, loc="upper left", framealpha=0.3)
    save_figure(figure, output_dir / f"gains__{scenario}", w_pad=2.0)


def make_violation_figure(
    summary: pd.DataFrame,
    scenario: str,
    high_error: float,
    output_dir: Path,
) -> None:
    scenario_data = summary[summary["scenario"] == scenario].copy()
    scales = _ordered_prompt_scales(scenario_data)
    if scales.empty:
        return

    selected_error = nearest_available_errors(
        scenario_data["relative_error_input"].unique(),
        [high_error],
    )[0]

    columns = len(scales)
    figure, axes = plt.subplots(
        1,
        columns,
        figsize=(5.0 * columns, 4.2),
        squeeze=False,
        sharey=True,
    )

    for column, scale in enumerate(scales.itertuples(index=False)):
        axis = axes[0, column]
        data = scenario_data[
            (scenario_data["complexity"] == scale.complexity)
            & np.isclose(scenario_data["C"], float(scale.C))
            & (scenario_data["n"] == int(scale.n))
            & np.isclose(scenario_data["relative_error_input"], selected_error)
        ]

        for algorithm, linestyle, marker in [
            ("robust_wait", "-", "o"),
            ("first_certifiable", "--", "s"),
            ("blind_trust", "-.", "^"),
        ]:
            subset = data[data["algorithm"] == algorithm].sort_values("alpha")
            if subset.empty:
                continue
            x = subset["alpha"].to_numpy(dtype=float)
            y = 100.0 * subset["violation_rate"].to_numpy(dtype=float)
            low, high = sanitize_band(
                y,
                100.0 * subset["violation_ci_low"].to_numpy(dtype=float),
                100.0 * subset["violation_ci_high"].to_numpy(dtype=float),
            )
            axis.plot(
                x,
                y,
                linestyle=linestyle,
                marker=marker,
                linewidth=1.6,
                label=ALGORITHM_LABELS[algorithm],
            )
            axis.fill_between(x, low, high, alpha=0.15)

        axis.set_title(_prompt_title(scale.complexity, int(scale.n), float(scale.C)), fontsize=18)
        axis.set_xlabel(r"Robustness budget $\alpha$",fontsize=18)
        axis.grid(True, alpha=0.25)

    axes[0, 0].set_ylabel(
        rf"Violations (%) at $\eta={selected_error:g}$",
        fontsize=18
    )
    # The axes already share y, so this applies to both repair horizons.
    requested_top = 45.0 if scenario == "noisy_refinement" else 55.0
    axes[0, 0].set_ylim(top=max(requested_top, axes[0, 0].get_ylim()[1]))
    axes[0, 0].legend(fontsize=13, loc="upper left", framealpha=0.3)
    save_figure(figure, output_dir / f"violations__{scenario}")


def make_paper_table(
    summary: pd.DataFrame,
    paper_errors: Sequence[float],
    output_path: Path,
) -> None:
    """
    Compact CSV containing robust-wait, first-certifiable, and prediction-free
    results at the requested paper error levels.
    """
    selected_by_scenario: List[pd.DataFrame] = []

    for scenario in sorted(summary["scenario"].unique()):
        scenario_data = summary[summary["scenario"] == scenario]
        selected_errors = nearest_available_errors(
            scenario_data["relative_error_input"].unique(),
            paper_errors,
        )
        keep = scenario_data[
            scenario_data["algorithm"].isin(
                ["prediction_free", "first_certifiable", "robust_wait"]
            )
            & scenario_data["relative_error_input"].apply(
                lambda value: any(
                    math.isclose(value, target)
                    for target in selected_errors
                )
            )
        ].copy()
        selected_by_scenario.append(keep)

    table = pd.concat(selected_by_scenario, ignore_index=True)
    columns = [
        "scenario",
        "complexity",
        "prompt_label",
        "kappa",
        "C",
        "n",
        "alpha",
        "beta",
        "relative_error_input",
        "prediction_sigma",
        "realized_mae",
        "realized_mae_over_horizon",
        "realized_relative_mae",
        "terminal_optimum_rate",
        "oracle_mean_tau",
        "mean_final_major_round",
        "oracle_matches_final_major_round_rate",
        "mean_abs_oracle_final_round_gap",
        "mean_target_final_failure",
        "mean_breakthrough_count",
        "algorithm",
        "mean_cr",
        "mean_ci_low",
        "mean_ci_high",
        "max_observed_cr",
        "max_ci_low",
        "max_ci_high",
        "violation_rate",
        "prediction_gain",
        "prediction_gain_ci_low",
        "prediction_gain_ci_high",
        "waiting_gain",
        "waiting_gain_ci_low",
        "waiting_gain_ci_high",
        "oracle_gap_closed",
    ]
    table[columns].to_csv(output_path, index=False)


def make_figures(
    summary: pd.DataFrame,
    output_dir: Path,
    paper_errors: Sequence[float],
) -> None:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    for scenario in sorted(summary["scenario"].unique()):
        make_main_tradeoff_figure(
            summary,
            scenario,
            paper_errors,
            figures_dir,
        )
        make_gain_figure(
            summary,
            scenario,
            paper_errors,
            figures_dir,
        )
        make_violation_figure(
            summary,
            scenario,
            high_error=max(paper_errors),
            output_dir=figures_dir,
        )

    make_paper_table(
        summary,
        paper_errors,
        output_dir / "paper_table.csv",
    )


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate realistic noisy refinement, random multi-stage "
            "breakthroughs, and iid random sanity checks."
        )
    )
    parser.add_argument("--version", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate figures from output/summary.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/final_scaled_experiment"),
    )
    parser.add_argument(
        "--scenarios",
        default="noisy_refinement,multi_stage_breakthrough,iid_uniform",
        help=f"Comma-separated subset of {','.join(SCENARIOS)}, or all.",
    )
    parser.add_argument(
        "--prompt-types",
        default="small,moderate,complex",
        help="Comma-separated subset of small,moderate,complex.",
    )
    parser.add_argument(
        "--kappa",
        type=float,
        default=5.0,
        help=(
            "Normalized error-cost coefficient kappa=C/n. The experiment sets "
            "C=kappa*n separately for each prompt horizon."
        ),
    )
    parser.add_argument(
        "--alphas",
        default="2,2.25,2.5,3,4,5",
        help="Robustness budgets alpha >= 2.",
    )
    parser.add_argument(
        "--relative-errors",
        default="0,0.05,0.1,0.2,0.3",
        help="Prediction noise eta, where sigma=eta*n rounds.",
    )
    parser.add_argument(
        "--paper-errors",
        default="0,0.1,0.3",
        help="Predictor qualities shown in the main figures.",
    )
    parser.add_argument("--instances", type=int, default=5000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-batch", type=int, default=64)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--lambda-value", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--prediction-bias-relative", type=float, default=0.0)
    parser.add_argument(
        "--terminal-warning-threshold",
        type=float,
        default=0.10,
        help="Warn when more than this fraction of oracle stops equal n.",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="Save the large per-instance raw_results.csv.gz file.",
    )
    parser.add_argument(
        "--trace-samples",
        type=int,
        default=10,
        help="Number of generated traces per class written to trace_samples.csv.",
    )
    parser.add_argument(
        "--major-improvement-threshold",
        type=float,
        default=0.08,
        help=(
            "Best-so-far loss reduction counted as a major improvement in "
            "diagnostics and trace_samples.csv."
        ),
    )
    parser.add_argument(
        "--final-round-min-relative",
        type=float,
        default=0.20,
        help="Earliest random final major-improvement round as a fraction of n.",
    )
    parser.add_argument(
        "--final-round-max-relative",
        type=float,
        default=0.85,
        help="Latest random final major-improvement round as a fraction of n.",
    )
    parser.add_argument(
        "--final-failure-low",
        type=float,
        default=0.0,
        help="Lower endpoint for the random final verified failure F.",
    )
    parser.add_argument(
        "--final-failure-high",
        type=float,
        default=0.2,
        help="Upper endpoint for the random final verified failure F.",
    )
    parser.add_argument(
        "--post-final-gamma-max",
        type=float,
        default=0.25,
        help=(
            "Maximum post-final polishing slope gamma. Values below 1 ensure "
            "later tiny improvements cannot beat the final major round."
        ),
    )

    args = parser.parse_args()

    if args.version:
        print(
            "self_refinement_final_scaled_experiment.py "
            + SCRIPT_VERSION
        )
        raise SystemExit(0)

    if args.scenarios.strip().lower() == "all":
        args.scenarios = list(SCENARIOS)
    else:
        args.scenarios = parse_list(args.scenarios, str)
    args.prompt_types = parse_list(args.prompt_types, str)
    args.alphas = parse_list(args.alphas, float)
    args.relative_errors = parse_list(args.relative_errors, float)
    args.paper_errors = parse_list(args.paper_errors, float)

    unknown_scenarios = set(args.scenarios) - set(SCENARIOS)
    if unknown_scenarios:
        parser.error(f"Unknown scenarios: {sorted(unknown_scenarios)}")
    unknown_prompt_types = set(args.prompt_types) - set(PROMPT_SPECS)
    if unknown_prompt_types:
        parser.error(
            f"Unknown prompt types: {sorted(unknown_prompt_types)}; "
            f"expected a subset of {list(PROMPT_TYPE_ORDER)}."
        )
    if len(set(args.prompt_types)) != len(args.prompt_types):
        parser.error("--prompt-types must not contain duplicates.")
    if args.kappa <= 0:
        parser.error("--kappa must be positive.")
    if any(alpha < 2.0 for alpha in args.alphas):
        parser.error("All alpha values must be at least 2.")
    if any(error < 0 for error in args.relative_errors):
        parser.error("Prediction errors must be nonnegative.")
    if args.instances < 2:
        parser.error("--instances must be at least 2.")
    if args.trace_samples < 0:
        parser.error("--trace-samples must be nonnegative.")
    if not (0.0 <= args.major_improvement_threshold <= 1.0):
        parser.error("--major-improvement-threshold must be in [0,1].")
    if not (0.0 <= args.final_round_min_relative < args.final_round_max_relative <= 1.0):
        parser.error(
            "Require 0 <= --final-round-min-relative < "
            "--final-round-max-relative <= 1."
        )
    if not (0.0 <= args.final_failure_low <= args.final_failure_high <= 1.0):
        parser.error(
            "Require 0 <= --final-failure-low <= --final-failure-high <= 1."
        )
    if not (0.0 <= args.post_final_gamma_max < 1.0):
        parser.error("--post-final-gamma-max must be in [0,1).")
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100.")
    if not (0.0 < args.lambda_value <= 1.0):
        parser.error("--lambda-value must be in (0,1].")
    if not (0.0 <= args.terminal_warning_threshold <= 1.0):
        parser.error("--terminal-warning-threshold must be in [0,1].")

    # Preserve the canonical presentation order regardless of CLI order.
    args.prompt_types = [
        prompt_type
        for prompt_type in PROMPT_TYPE_ORDER
        if prompt_type in args.prompt_types
    ]
    return args


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        summary_path = args.output / "summary.csv"
        if not summary_path.exists():
            raise FileNotFoundError(
                f"Cannot plot: {summary_path} does not exist."
            )
        summary = pd.read_csv(summary_path)
        make_figures(summary, args.output, args.paper_errors)
        print(f"Regenerated figures in {args.output / 'figures'}")
        print(f"Regenerated table: {args.output / 'paper_table.csv'}")
        return

    scales = []
    for scenario in args.scenarios:
        for complexity in args.prompt_types:
            n = int(PROMPT_SPECS[complexity]["n"])
            C = float(args.kappa * n)
            scales.append(
                ScaleConfig(
                    scenario=scenario,
                    complexity=complexity,
                    kappa=float(args.kappa),
                    C=C,
                    n=n,
                )
            )

    raw_frames: List[pd.DataFrame] = []
    summary_frames: List[pd.DataFrame] = []
    trace_sample_frames: List[pd.DataFrame] = []

    for index, scale in enumerate(scales, start=1):
        # Prompt classes are independent data populations. The seed includes the
        # complexity label, so small/moderate/complex are not shared prefixes.
        data_rng = np.random.default_rng(
            stable_seed(
                args.seed,
                "prompt_population",
                scale.scenario,
                scale.complexity,
                scale.C,
                scale.n,
            )
        )
        raw_failure, generator_metadata = GENERATOR_MAP[scale.scenario](
            data_rng,
            args.instances,
            scale.n,
            scale.complexity,
            scale.C,
            args,
        )

        prediction_rng = np.random.default_rng(
            stable_seed(
                args.seed,
                "prediction_z",
                scale.scenario,
                scale.complexity,
                scale.C,
                scale.n,
            )
        )
        common_z = prediction_rng.normal(0.0, 1.0, size=args.instances)

        print(
            f"[{index}/{len(scales)}] scenario={scale.scenario}, "
            f"prompt_type={scale.complexity}, C={scale.C:g}, n={scale.n}; "
            "all methods reuse the same class-specific instances."
        )

        if args.trace_samples > 0:
            trace_sample_frames.append(
                trace_sample_frame(
                    scale,
                    raw_failure,
                    args.trace_samples,
                    args.major_improvement_threshold,
                    generator_metadata,
                )
            )

        raw, summary = run_scale(
            scale,
            args,
            raw_failure,
            common_z,
            generator_metadata,
        )
        if not raw.empty:
            raw_frames.append(raw)
        summary_frames.append(summary)

    summary_results = pd.concat(summary_frames, ignore_index=True)
    summary_path = args.output / "summary.csv"
    summary_results.to_csv(summary_path, index=False)

    class_path = args.output / "prompt_classes.csv"
    pd.DataFrame(
        [
            {
                "complexity": complexity,
                "prompt_label": PROMPT_SPECS[complexity]["label"],
                "n": int(PROMPT_SPECS[complexity]["n"]),
                "kappa": float(args.kappa),
                "C": float(args.kappa * PROMPT_SPECS[complexity]["n"]),
                "generator_parameters": (
                    "common normalized distribution; C=kappa*n"
                ),
            }
            for complexity in args.prompt_types
        ]
    ).to_csv(class_path, index=False)

    diagnostics_columns = [
        "scenario",
        "complexity",
        "prompt_label",
        "kappa",
        "C",
        "n",
        "terminal_optimum_rate",
        "oracle_mean_tau",
        "oracle_median_tau",
        "oracle_p90_tau",
        "mean_record_minima",
        "mean_major_improvements",
        "raw_regression_rate",
        "mean_final_best_failure",
        "mean_final_major_round",
        "oracle_matches_final_major_round_rate",
        "mean_abs_oracle_final_round_gap",
        "final_major_round_terminal_rate",
        "mean_target_final_failure",
        "mean_breakthrough_count",
        "mean_post_final_gamma",
        "major_improvement_threshold",
    ]
    diagnostics_path = args.output / "task_diagnostics.csv"
    summary_results[diagnostics_columns].drop_duplicates().to_csv(
        diagnostics_path,
        index=False,
    )

    if trace_sample_frames:
        trace_path = args.output / "trace_samples.csv"
        pd.concat(trace_sample_frames, ignore_index=True).to_csv(
            trace_path,
            index=False,
        )
        print(f"Saved trace samples: {trace_path}")

    if raw_frames:
        raw_path = args.output / "raw_results.csv.gz"
        pd.concat(raw_frames, ignore_index=True).to_csv(
            raw_path,
            index=False,
            compression="gzip",
        )
        print(f"Saved raw results: {raw_path}")

    metadata = {
        "script_version": SCRIPT_VERSION,
        "seed": args.seed,
        "scenarios": args.scenarios,
        "scenario_roles": {
            "noisy_refinement": "primary realistic synthetic experiment",
            "multi_stage_breakthrough": "random waiting-mechanism stress test",
            "iid_uniform": "neutral appendix sanity check",
        },
        "prompt_types": args.prompt_types,
        "prompt_horizons": {
            name: int(PROMPT_SPECS[name]["n"])
            for name in args.prompt_types
        },
        "penalty_scaling": "C = kappa * n",
        "kappa": float(args.kappa),
        "C_by_prompt_type": {
            name: float(args.kappa * PROMPT_SPECS[name]["n"])
            for name in args.prompt_types
        },
        "independent_prompt_class_populations": True,
        "shared_prefix_design": False,
        "common_normalized_generator_parameters_across_prompt_types": True,
        "no_prompt_specific_decay_rules": True,
        "no_prompt_specific_breakthrough_counts": True,
        "multi_stage_count_model": "clip(1 + Poisson(1.5), 1, 5)",
        "final_major_round_model": (
            "discrete uniform on [ceil(min_relative*n), "
            "floor(max_relative*n)]"
        ),
        "final_round_min_relative": args.final_round_min_relative,
        "final_round_max_relative": args.final_round_max_relative,
        "final_failure_interval": [
            args.final_failure_low,
            args.final_failure_high,
        ],
        "post_final_gamma_max": args.post_final_gamma_max,
        "prediction_error_model": "sigma = eta * n",
        "alphas": args.alphas,
        "relative_errors": args.relative_errors,
        "paper_errors": args.paper_errors,
        "instances": args.instances,
        "bootstrap": args.bootstrap,
        "confidence": args.confidence,
        "lambda": args.lambda_value,
        "prediction_bias_relative": args.prediction_bias_relative,
        "terminal_warning_threshold": args.terminal_warning_threshold,
        "major_improvement_threshold": args.major_improvement_threshold,
        "trace_samples": args.trace_samples,
        "save_raw": args.save_raw,
        "interpretation": (
            "The error-cost coefficient is scaled as C=kappa*n so C/n is "
            "constant across prompt horizons. Both structured generators sample "
            "a random interior final major "
            "improvement round and a final verified failure in the requested "
            "interval. Before that round they generate either gradual correlated "
            "progress or random discrete stages. After it they permit only tiny "
            "safe polishing. IID uniform remains a neutral appendix check."
        ),
        "statistical_note": (
            "Within each scenario/prompt population, all methods share the "
            "same instances and paired bootstrap samples. Prompt populations "
            "are independent. Maximum observed ratio is a finite-sample "
            "diagnostic; the theorem provides the worst-case guarantee."
        ),
    }
    with (args.output / "metadata.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(metadata, handle, indent=2)

    make_figures(summary_results, args.output, args.paper_errors)

    print(f"Saved summary: {summary_path}")
    print(f"Saved prompt classes: {class_path}")
    print(f"Saved task diagnostics: {diagnostics_path}")
    print(f"Saved paper table: {args.output / 'paper_table.csv'}")
    print(f"Saved figures: {args.output / 'figures'}")


if __name__ == "__main__":
    main()
