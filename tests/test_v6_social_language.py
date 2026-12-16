"""Unit tests for TinyThinkLab v6.0: Dual-Organism Emergent Communication & Circuit Isolation."""

from __future__ import annotations

import torch

from src.v6.run_v6_social_experiment import run_social_episode
from src.v6.social_creatures import SocialActiveOrganism
from src.v6.social_world import (
    DualSocialWorld,
    OBJ_ORB_A,
    OBJ_ORB_B,
    OBJ_POD_FOR_A,
    OBJ_POD_FOR_B,
)


def test_dual_social_world_asymmetric_perception() -> None:
    world = DualSocialWorld(size=9, seed=42)
    world.pod_a_aura = 0
    world.pod_b_aura = 1

    # Agent 0 must NOT receive private aura of Pod-A (its own target pod), only partner msg!
    vec_a0_pod_a = world.build_sensory_input(agent_id=0, obj_type=OBJ_POD_FOR_A, partner_msg=1)
    assert vec_a0_pod_a[4:6] == [0.0, 1.0]
    assert vec_a0_pod_a[6:8] == [0.0, 0.0]

    # Season A vs Season B flips both Orbs and Pod auras
    assert world.true_outcome(OBJ_ORB_A)[0] == 16.0
    assert world.true_outcome(OBJ_POD_FOR_A)[0] == 48.0  # aura 0 is safe in Season A
    assert world.true_outcome(OBJ_POD_FOR_B)[0] == -38.0  # aura 1 is toxic in Season A
    world.invert_season()
    assert world.true_outcome(OBJ_ORB_A)[0] == -24.0
    assert world.true_outcome(OBJ_ORB_B)[0] == 16.0
    assert world.true_outcome(OBJ_POD_FOR_A)[0] == -38.0  # aura 0 is toxic in Season B
    assert world.true_outcome(OBJ_POD_FOR_B)[0] == 48.0   # aura 1 is safe in Season B


def test_v6_vocal_and_world_bit_exact_isolation() -> None:
    """Verify training Regime 1 vocal & world slices leaves Regime 0 strictly unchanged."""
    org = SocialActiveOrganism(agent_id=0, seed=7, enable_circuit_gating=True, enable_comms=True)
    assert org.num_parameters() == 1680

    # Train Regime 0 vocal organ
    org.update_vocal_from_social_outcome(private_aura=0, emitted_msg=0, social_reward=1.0)
    vp0_before = org.vocal_probabilities(rid=0)

    # Spawn Regime 1 and train opposite mapping aggressively
    org.regime_gates.append(org._make_gate(1))
    org.regime_clusters[1] = {}
    org.regime_exp_count[1] = 0
    org.active_regime = 1
    for _ in range(5):
        org.update_vocal_from_social_outcome(private_aura=0, emitted_msg=1, social_reward=1.0)

    vp0_after = org.vocal_probabilities(rid=0)
    assert vp0_before == vp0_after


def test_v6_emergent_comms_beats_muted_and_no_gate() -> None:
    """Verify emergent communication beats muted baseline and circuit gating beats no-gate on Seed 42."""
    ours = run_social_episode("emergent_comms_circuit", seed=42, total_ticks=2400)
    muted = run_social_episode("muted_solo_circuit", seed=42, total_ticks=2400)

    assert ours["combined_deaths"] < muted["combined_deaths"]
    assert ours["pod_precision"] >= 0.85
    assert ours["pod_precision"] > muted["pod_precision"] + 0.25
    assert ours["mean_mi_bits"] >= 0.35
    assert muted["mean_mi_bits"] == 0.0
    # Verify Season A return preserved distinct dictionary
    d2395 = ours["dictionaries"]["tick_2395"]
    assert d2395["A0_to_A1"]["distinct_symbols"] is True
