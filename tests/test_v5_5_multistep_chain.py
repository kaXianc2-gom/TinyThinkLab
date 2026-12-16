"""Unit tests for TinyThinkLab v5.5: Multi-Step Causal Chain & Grounded Signaling."""

from __future__ import annotations

import torch

from src.v5.multistep_creature import DeepActiveChainCreature
from src.v5.multistep_world import (
    CausalChainWorld,
    OBJ_CRYSTAL_AMBER,
    OBJ_CRYSTAL_CYAN,
    OBJ_MYSTERY_BOX,
    OBJ_VAULT_CRIMSON,
    OBJ_VAULT_EMERALD,
    SIG_PING,
    SIG_WARN,
    STATE_EMPTY,
    STATE_KEY_A,
    STATE_KEY_B,
)
from src.v5.run_v5_5_chain_experiment import run_single_episode


def test_multistep_world_lock_key_and_inversion() -> None:
    world = CausalChainWorld(size=9, seed=42)
    # Charging crystals cost -6.0 energy and shift internal state
    assert world.true_transition(OBJ_CRYSTAL_CYAN, STATE_EMPTY) == (-6.0, STATE_KEY_A, "charge")
    assert world.true_transition(OBJ_CRYSTAL_AMBER, STATE_EMPTY) == (-6.0, STATE_KEY_B, "charge")

    # Season A: Cyan(KEY_A) -> Emerald, Amber(KEY_B) -> Crimson
    assert world.true_transition(OBJ_VAULT_EMERALD, STATE_EMPTY) == (-24.0, STATE_EMPTY, "shock")
    assert world.true_transition(OBJ_VAULT_EMERALD, STATE_KEY_A) == (52.0, STATE_EMPTY, "unlock")
    assert world.true_transition(OBJ_VAULT_EMERALD, STATE_KEY_B) == (-24.0, STATE_KEY_B, "shock")
    assert world.true_transition(OBJ_VAULT_CRIMSON, STATE_KEY_B) == (52.0, STATE_EMPTY, "unlock")

    # Season B: Inverted locks!
    world.invert_season()
    assert world.season == "B"
    assert world.true_transition(OBJ_VAULT_EMERALD, STATE_KEY_A) == (-24.0, STATE_KEY_A, "shock")
    assert world.true_transition(OBJ_VAULT_EMERALD, STATE_KEY_B) == (52.0, STATE_EMPTY, "unlock")
    assert world.true_transition(OBJ_VAULT_CRIMSON, STATE_KEY_A) == (52.0, STATE_EMPTY, "unlock")

    # Mystery Box polarity matches beacon signal
    world.mystery_box_is_safe = True
    world._update_beacon()
    assert world.beacon_signal == SIG_PING
    assert world.true_transition(OBJ_MYSTERY_BOX, STATE_EMPTY)[0] == 44.0
    world.mystery_box_is_safe = False
    world._update_beacon()
    assert world.beacon_signal == SIG_WARN
    assert world.true_transition(OBJ_MYSTERY_BOX, STATE_EMPTY)[0] == -24.0


def test_disjoint_world_model_zero_gradient_isolation() -> None:
    """Verify training Regime 1 induces literally 0.0 weight drift on Regime 0 predictions."""
    world = CausalChainWorld(size=9, seed=7)
    creature = DeepActiveChainCreature(seed=7, allow_multistep_rollout=True, enable_circuit_gating=True)
    assert creature.num_parameters() == 3672

    # Train Regime 0 on Season A Emerald unlock
    v_a = world.build_sensory_input(OBJ_VAULT_EMERALD, STATE_KEY_A, SIG_PING)
    creature._store_memory(0, v_a, 52.0, STATE_EMPTY)
    creature._train_step(0, [(v_a, 52.0, STATE_EMPTY)] * 8, steps=10)

    x_probe = torch.tensor([v_a], dtype=torch.float32)
    r0_before, _, _, _ = creature.predict_batch(x_probe, regime_id=0)

    # Spawn Regime 1 and train aggressively on opposite outcome (-24.0)
    creature.regime_gates.append(creature._make_gate(1))
    creature.regime_clusters[1] = {}
    creature.regime_exp_count[1] = 0
    creature._train_step(1, [(v_a, -24.0, STATE_KEY_A)] * 8, steps=20)

    r0_after, _, _, _ = creature.predict_batch(x_probe, regime_id=0)
    assert torch.allclose(r0_before, r0_after, atol=1e-5)

    anatomy = creature.circuit_anatomy_report()
    assert anatomy["top_k_overlaps"]["Regime0∩Regime1"] == 0
    assert anatomy["circuit_cosines"]["Regime0·Regime1"] == 0.0


def test_v5_5_multistep_beats_one_step_and_grounds_signals() -> None:
    """Compact 900-tick test verifying delayed-gratification chains beat 1-step reflex & ground signals."""
    world_m = CausalChainWorld(size=9, seed=43)
    mc = DeepActiveChainCreature(seed=43, allow_multistep_rollout=True, enable_circuit_gating=True)

    world_o = CausalChainWorld(size=9, seed=43)
    oc = DeepActiveChainCreature(seed=43, allow_multistep_rollout=False, enable_circuit_gating=True)

    m_unlocks = m_shocks = 0
    o_unlocks = 0
    for tick in range(1, 901):
        dm = mc.decide(world_m)
        rm = world_m.step(dm.action)
        if rm.encountered_obj is not None:
            mc.learn_from_interaction(
                world_m, tick, rm.encountered_obj, rm.prev_internal_state,
                rm.beacon_signal, rm.energy_delta, rm.internal_state,
            )
        if tick % 18 == 0 and rm.energy >= 52.0:
            mc.dmn_consolidation_replay()
        if rm.encountered_polarity == "unlock":
            m_unlocks += 1
        elif rm.encountered_polarity == "shock":
            m_shocks += 1

        do = oc.decide(world_o)
        ro = world_o.step(do.action)
        if ro.encountered_obj is not None:
            oc.learn_from_interaction(
                world_o, tick, ro.encountered_obj, ro.prev_internal_state,
                ro.beacon_signal, ro.energy_delta, ro.internal_state,
            )
        if ro.encountered_polarity == "unlock":
            o_unlocks += 1

    assert m_unlocks >= 70
    assert m_unlocks > 2 * o_unlocks
    assert m_unlocks / max(1, m_unlocks + m_shocks) >= 0.85

    probe = mc.evaluate_signal_grounding(world_m)
    assert probe["grounded_correctly"] == 1.0
    assert probe["signal_discrimination_gap"] > 40.0


def test_v5_5_zero_forgetting_recall_on_inversion() -> None:
    """Verify autonomous Regime 1 spawn in Season B and Regime 0 recall on Season A return."""
    res = run_single_episode("mental_chain_circuit", seed=43, total_ticks=2700, record_trace=False)
    events = [sw["event"] for sw in res["regime_switches"]]
    assert "spawn_new_regime" in events
    assert "recall_old_regime" in events
    assert res["return_a_first_150"]["unlock"] >= 10
    assert res["vault_unlock_precision"] >= 0.90
