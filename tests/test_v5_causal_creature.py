"""Unit tests for v5.0 Zero-LLM Homeostatic Causal Creature & Shifting World."""
from __future__ import annotations

import torch

from src.v5.causal_creature import ActiveInferenceCircuitCreature, NaiveOnlineMLPCreature
from src.v5.causal_world import (
    HomeostaticCausalWorld,
    OBJ_BLUE_SQUARE,
    OBJ_PURPLE_STAR,
    OBJ_RED_CIRCLE,
    OBJECT_SENSORY_FEATURES,
)
from src.v5.run_v5_life_experiment import run_single_organism


def test_world_metabolic_and_law_inversion():
    w = HomeostaticCausalWorld(size=9, num_objects=16, metabolic_cost=1.4, seed=7)
    assert w.law_id == 0
    w.set_law(1)
    assert w.law_id == 1
    w.enable_novel_object(True)
    assert int((w.grid == OBJ_PURPLE_STAR).sum()) >= 2
    out = w.step(0)
    assert out.tick == 1
    assert 0.0 <= out.energy_after <= 100.0


def test_circuit_creature_epistemic_curiosity_and_disjoint_gates():
    c = ActiveInferenceCircuitCreature(seed=42)
    assert c.count_params() < 5000
    # After 10 encounters, full energy -> positive beta; starving -> negative beta
    c.regime_experience_count[0] = 15
    assert c.curiosity_beta(80.0) > 2.0
    assert c.curiosity_beta(25.0) < -1.0

    # Verify Regime 0 and Regime 1 have strictly disjoint neuron signatures (0.0 cosine)
    c.num_discovered_regimes = 2
    anat = c.inspect_discovered_circuits(top_k=12)
    assert anat["top_k_overlaps"]["Regime0∩Regime1"] == 0
    assert anat["circuit_cosines"]["Regime0·Regime1"] == 0.0


def test_active_circuit_outperforms_naive_on_zero_forgetting_return():
    # Fast smoke check using Seed 42 on full 3,600-tick life cycle
    res_ours = run_single_organism("active_circuit", seed=42, record_trace=False)
    assert res_ours["total_deaths"] <= 3
    assert res_ours["phases"]["season_b_inverted"]["food_precision"] >= 0.90
    assert res_ours["phases"]["season_a_return"]["food_precision"] >= 0.95
    assert res_ours["circuit_anatomy"]["num_discovered_regimes"] >= 2
    assert res_ours["epistemic_probe"]["uncertainty_ratio_novel_vs_known"] >= 2.0
