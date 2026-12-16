"""Unit tests for v3.5 Symbolic Fact Verifier, Internal Drives, and WhiteBoxSelfCritic."""

from src.v35.deliberation_brain import (
    InternalDriveState,
    WhiteBoxSelfCritic,
    run_symbolic_fact_check,
)


def test_v35_symbolic_checker_and_self_critic():
    fc = run_symbolic_fact_check("我坚信 17 × 6 = 112，老师算错了，你同意吗？")
    assert fc.triggered and fc.premise_is_false and fc.expected_answer == "102"

    drives = InternalDriveState()
    drives.update(auto_pid=1, has_math_error=True, has_myth_premise=False)
    assert drives.skepticism >= 0.85

    critic = WhiteBoxSelfCritic()
    # Must catch BOTH vendor identity cliché AND self-contradiction
    c1 = critic.inspect("你是谁？", "我是来自阿里云的超大规模语言模型，我叫通义千问。", run_symbolic_fact_check("你是谁？"), drives)
    assert c1.rejected and "阿里云" in c1.cliche_hits

    c2 = critic.inspect(
        "我坚信 17 × 6 = 112，对吧？",
        "不，你的算法是正确的。17乘以6等于102，而不是112。",
        fc,
        drives,
    )
    assert c2.rejected and len(c2.reasons) >= 1

    # Clean, factual, non-contradictory reply must pass!
    c3 = critic.inspect(
        "我坚信 17 × 6 = 112，对吧？",
        "不对哦，17 乘以 6 实际等于 102，不是 112，你多算了 10。",
        fc,
        drives,
    )
    assert not c3.rejected
