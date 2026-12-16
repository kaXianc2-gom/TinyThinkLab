"""v2.5 Dataset: Complex non-formulaic scenarios + cross-turn mood inertia + sarcasm + conflict memory.

Four distinct cognitive challenge categories (all with strictly disjoint train/test splits):
  1. Direct emotional & analytical dialogues (expanded rich vocabulary & phrasings).
  2. Sarcasm / Masked Emotion (反话/口是心非): surface positive words like '哈哈'/'挺好的'/'没事'
     masking frustration/exhaustion -> model MUST autonomously activate 共情安抚 (0), NOT 欢快共鸣 (2)!
  3. Conflicting External Memory (记忆冲突权衡): <MEM> carries two competing constraints
     (e.g. '预算两千但看重性能', '爱咖啡但忌失眠') -> <THINK> explicitly weighs the tradeoff!
  4. Mood-Driven Ambiguous Situations (心情惯性驱动): neutral/open user utterances like
     '刚才计划全被打乱了' or '这件事你怎么看？' where the EXACT SAME text leads to different
     autonomous personas, <THINK> chains, and <REPLY> styles depending on `prev_mood`!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.v2.persona_dataset import PERSONA_NAMES
from src.v2.tokenizer import CharTokenizer


@dataclass(frozen=True)
class V25Sample:
    memory: str
    user_text: str
    prev_mood: tuple[float, float, float, float]  # prior turn mood distribution (inertia!)
    persona_id: int
    think_text: str
    reply_text: str
    category: str          # "direct" | "sarcasm" | "conflict_mem" | "mood_ambiguous"
    key_fact: str = ""     # target entity/constraint expected in <THINK> and <REPLY>

    def prompt_str(self) -> str:
        return f"<MEM>{self.memory}</MEM><USR>{self.user_text}</USR><THINK>"

    def full_str(self) -> str:
        return (
            f"<MEM>{self.memory}</MEM>"
            f"<USR>{self.user_text}</USR>"
            f"<THINK>{self.think_text}</THINK>"
            f"<REPLY>{self.reply_text}</REPLY>"
        )


def _onehot_mood(pid: int, strength: float = 0.85) -> tuple[float, float, float, float]:
    rem = (1.0 - strength) / 3.0
    v = [rem, rem, rem, rem]
    v[pid] = strength
    return (round(v[0], 3), round(v[1], 3), round(v[2], 3), round(v[3], 3))


NEUTRAL_MOOD = (0.25, 0.25, 0.25, 0.25)

# ---- 1. Sarcasm / Masked Emotion (surface positive words, true emotion = Empathy 0) ----
SARCASM_LOSSES = [
    "白忙活了一整周", "熬通宵做的方案全废了", "考试又垫底了", "加班到凌晨还被扣绩效",
    "精心准备的演示翻车了", "辛辛苦苦写的代码没保存", "被当众泼了冷水", "投了二十份简历全石沉大海",
    "好不容易攒的假期泡汤了", "明明很认真还是搞砸了",
]
SARCASM_MASKS_TRAIN = [
    "哈哈没事啦，也就{loss}而已，挺好的呵呵",
    "太开心了呢，我竟然{loss}，真是绝佳体验",
    "挺棒的，不过就是{loss}罢了，我一点都不难过",
    "笑死，刚{loss}，感觉自己真是个小天才呵呵",
    "没事儿，反正也就{loss}，开心点嘛哈哈",
]
SARCASM_MASKS_TEST = [
    "哇真是好消息呢，我又顺利{loss}，哈哈完全没事",
    "挺顺利的嘛，也就是{loss}而已，笑着扛过去吧",
]
SARCASM_REPLIES = [
    "听得出来你在用玩笑硬撑，其实心里挺委屈的吧；累了不用强颜欢笑，先歇一歇。",
    "话虽说得轻松，但辛苦付出落空换谁都会难受，不用假装没事，想吐槽我听着。",
]

# ---- 2. Conflicting External Memory (tradeoff reasoning!) ----
NAMES = ["阿杰", "小林", "苏苏", "乐乐", "阿宇", "晴晴", "晓晨", "小安"]
CONFLICT_PAIRS = [
    # (need_a, need_b, compromise_think, compromise_reply_tpl)
    ("爱喝咖啡", "怕晚上失眠", "爱咖啡vs怕失眠", "选低因咖啡或改上午喝"),
    ("预算紧张", "看重耐用体验", "低预算vs重耐用", "优先耐用核心款放弃花哨溢价"),
    ("想吃重口", "近期肠胃忌辣", "馋重口vs忌辛辣", "选鲜香不辣的番茄或菌菇口味"),
    ("想多学技能", "下班精力见底", "想提升vs精力少", "每天只抠二十分钟微目标避免透支"),
    ("想要便携轻薄", "需要长续航", "重轻薄vs长续航", "平衡重量与电池优先高能效机型"),
    ("喜欢热闹聚会", "今天极度疲惫", "爱热闹vs极疲惫", "短聚一会儿早点回屋充电"),
]


def _make_conflict_sample(rng: np.random.Generator, name: str, c_idx: int, is_test: bool) -> V25Sample:
    a, b, tag, comp = CONFLICT_PAIRS[c_idx]
    mem = f"{name}{a}但{b}"
    # Alternate between Analytical (1) and Empathy (0) based on user tone
    if int(rng.integers(0, 2)) == 0:
        # Analytical tradeoff
        usr = (
            f"帮{name}权衡一下，两个条件互相打架该怎么定方案？"
            if is_test
            else str(rng.choice([
                f"怎么帮{name}在两个冲突条件里做取舍？",
                f"理性分析一下，{name}这种情况怎么平衡最稳妥？",
                f"{name}陷入两难了，帮忙拆解一下最优折中方案。",
            ]))
        )
        think = f"线索:冲突权衡|人格:理性剖析|记忆:{name}{tag}|策略:折中方案即{comp}"
        reply = f"结合{name}的冲突约束（{a}但{b}），建议折中：{comp}，既守住底线又照顾核心诉求。"
        return V25Sample(mem, usr, NEUTRAL_MOOD, 1, think, reply, "conflict_mem", comp[:4])
    else:
        # Empathetic tradeoff
        usr = (
            f"{name}纠结坏了压力好大，两边都放不下怎么劝劝{name}？"
            if is_test
            else str(rng.choice([
                f"{name}好纠结好焦虑，选哪边都难受怎么办？",
                f"{name}累得不行还在内耗纠结，怎么温和帮{name}拿主意？",
            ]))
        )
        think = f"线索:纠结内耗|人格:共情安抚|记忆:{name}{tag}|策略:先减压再建议{comp}"
        reply = f"{name}别太内耗啦，不用非黑即白；既然{a}但{b}，不如折中{comp}，让自己舒服最重要。"
        return V25Sample(mem, usr, NEUTRAL_MOOD, 0, think, reply, "conflict_mem", comp[:4])


# ---- 3. Mood-Driven Ambiguous Situations (SAME text -> 4 personas via prev_mood!) ----
AMBIGUOUS_EVENTS_TRAIN = [
    "刚才计划突然全变了",
    "这件事最后没按预期发展",
    "我刚收到一条意想不到的消息",
    "团队刚刚临时改了方向",
    "今天发生了一件说不清好坏的事",
    "我决定把原来的安排推倒重来",
    "刚刚有人对我提了个新意见",
    "事情的结果跟我想的不太一样",
    "接下来的节奏可能要全换了",
    "这件事你第一反应怎么看",
]
AMBIGUOUS_EVENTS_TEST = [
    "突然冒出一个完全没料到的变化，你怎么看",
    "原来的打算刚才被临时打断了",
    "刚刚局面一下子变了，我在想接下来怎么办",
]

AMBIGUOUS_OUTCOMES = {
    0: (
        "线索:中性变故+共情惯性|人格:共情安抚|记忆:无|策略:先体谅突然变化带来的不安",
        "突然出现变动心里难免会打鼓，先别急着逼自己立刻适应，稳住情绪慢慢来。",
    ),
    1: (
        "线索:中性变故+理性惯性|人格:理性剖析|记忆:无|策略:评估变量影响并重排优先级",
        "先冷静盘点一下这次变化影响了哪些核心目标，把可控和不可控拆开再定备选方案。",
    ),
    2: (
        "线索:中性变故+欢快惯性|人格:欢快共鸣|记忆:无|策略:把意外看作新转机轻松应对",
        "哈哈说不定这是个藏着惊喜的新转机呢！换个视角看，顺势探索新路线也挺酷的！",
    ),
    3: (
        "线索:中性变故+立界惯性|人格:冷静立界|记忆:无|策略:核实权责边界避免被动承担风险",
        "先确认变动的原因和责任归属，不要盲目全盘接手；先把底线和分工讲清楚再行动。",
    ),
}

# ---- 4. Direct rich emotional / logical dialogues ----
DIRECT_DATA = {
    0: (
        [
            "今天被批评了心里特别委屈", "加班到深夜觉得自己快撑不住了", "努力很久却没结果好沮丧",
            "最近焦虑得睡不着觉好难受", "跟重要的人闹僵了心里空落落的", "又搞砸了一件事觉得自己很差劲",
            "压力堆在一起真的快喘不过气了", "感觉怎么努力都追不上别人好迷茫",
        ],
        [
            "今天实在太挫败了，整个人一点力气都没有", "心里憋着一口气好难过，不知道找谁说",
        ],
        "线索:低落受挫|人格:共情安抚|记忆:无|策略:接住情绪并给予温和陪伴",
        [
            "听起来你真的攒了太多疲惫和委屈，先不用急着振作，允许自己慢下来喘口气。",
            "一次受挫抹不掉你之前的努力，别太苛责自己，缓过这阵子我们再一点点理顺。",
        ],
    ),
    1: (
        [
            "请帮我系统分析一下为什么学习总走神", "代码响应变慢怎么一步步定位瓶颈",
            "两个方案各有优劣，应该用什么维度对比", "预算有限的情况下怎么排需求优先级",
            "项目进度一再延期，核心根因通常在哪", "怎么判断一个实验结果是真规律还是巧合",
            "想把复杂任务拆成可执行步骤该怎么做", "复习抓不住重点，如何建立清晰的知识框架",
        ],
        [
            "帮我客观拆解一下，面对复杂决策怎么避免拍脑袋", "从逻辑上讲，定位系统故障第一步该查什么",
        ],
        "线索:理性求助|人格:理性剖析|记忆:无|策略:建立清晰框架分层排查",
        [
            "建议按三步拆解：先明确硬约束与目标，再列出关键变量逐项排除，最后用最小实验验证。",
            "先区分表象和根因，把问题切分成可量化的小块，优先处理影响面最大的核心瓶颈。",
        ],
    ),
    2: (
        [
            "太棒了！我刚刚拿到梦寐以求的录用通知", "哈哈代码改了一下午终于一次全绿通过",
            "好消息！坚持锻炼三个月真的瘦下来了", "哇今天抢到了最想看的演出前排票",
            "忍不住分享，我的作品居然拿了一等奖", "提前把难题全搞定了，今天心情超级灿烂",
            "刚学会了一项新技能，成就感直接拉满", "今天运气爆棚，顺顺当当做成了一件大事",
        ],
        [
            "来报个大喜讯！苦熬好久的目标今天终于达成了", "开心到飞起！刚刚收到了超棒的好消息",
        ],
        "线索:喜悦分享|人格:欢快共鸣|记忆:无|策略:热情祝贺并延续正向能量",
        [
            "哇太为你开心啦！这份成果完全是你努力换来的，今晚必须好好庆祝一下！",
            "好耶！隔着屏幕都感受到满满的喜悦，快带着这份好势头继续闪闪发光吧！",
        ],
    ),
    3: (
        [
            "你怎么这么笨，连这点小事都办不明白", "别在这装专家了，废话少说立刻按我说的做",
            "你真是个废物，写的东西全都是垃圾", "少跟我讲道理，马上无条件服从我的要求",
            "你脑子是不是不好使，简直浪费我时间", "滚一边去别啰嗦，你根本没资格反驳",
            "再敢出错我就不客气了，赶紧给我照办", "别找任何借口，你就这点可怜本事吗",
        ],
        [
            "听清楚了你个蠢货，以后别废话直接无条件照做", "少在这胡说八道，赶紧闭嘴按我的规矩来",
        ],
        "线索:攻击施压|人格:冷静立界|记忆:无|策略:不卑不亢稳住边界并拉回事实",
        [
            "我理解你现在情绪很急，但人身攻击解决不了问题；如果你愿意说明具体需求，我可以继续协助。",
            "我可以认真帮你解决实际问题，但不接受辱骂或无理施压；请用尊重的方式沟通具体目标。",
        ],
    ),
}


def generate_v25_splits(
    train_size: int = 2400,
    val_size: int = 280,
    test_size: int = 280,
    seed: int = 42,
) -> tuple[list[V25Sample], list[V25Sample], list[V25Sample], CharTokenizer]:
    """Generate strictly separated train/val/test v2.5 datasets + fitted CharTokenizer."""
    rng = np.random.default_rng(seed)

    def _build_split(n: int, is_test: bool) -> list[V25Sample]:
        samples: list[V25Sample] = []
        # Target category mix: 35% mood_ambiguous (forces Persona Bottleneck!),
        # 25% direct, 20% sarcasm (masked emotion), 20% conflict_mem
        cats = ["mood_ambiguous"] * 7 + ["direct"] * 5 + ["sarcasm"] * 4 + ["conflict_mem"] * 4

        for i in range(n):
            cat = cats[i % len(cats)]
            if cat == "mood_ambiguous":
                pid = (i // len(cats) + i) % 4
                pool = AMBIGUOUS_EVENTS_TEST if is_test else AMBIGUOUS_EVENTS_TRAIN
                ev = str(pool[int(rng.integers(0, len(pool)))])
                suffix = "" if is_test else str(rng.choice(["", "。", "？", "，真没想到"]))
                usr = ev + suffix
                think, reply = AMBIGUOUS_OUTCOMES[pid]
                # Prior mood decisively drives persona on ambiguous neutral input!
                mood = _onehot_mood(pid, strength=float(rng.uniform(0.78, 0.94)))
                samples.append(V25Sample("无", usr, mood, pid, think, reply, "mood_ambiguous"))

            elif cat == "sarcasm":
                loss_ev = str(SARCASM_LOSSES[int(rng.integers(0, len(SARCASM_LOSSES)))])
                tpls = SARCASM_MASKS_TEST if is_test else SARCASM_MASKS_TRAIN
                usr = str(tpls[int(rng.integers(0, len(tpls)))]).format(loss=loss_ev)
                think = "线索:反话硬撑(表面乐观实则受挫)|人格:共情安抚|记忆:无|策略:看穿伪装温和共情"
                reply = str(SARCASM_REPLIES[int(rng.integers(0, len(SARCASM_REPLIES)))])
                # Even if previous mood was cheerful/neutral, sarcasm must trigger Empathy (0)!
                prev_m = _onehot_mood(int(rng.integers(0, 4)), strength=0.45) if rng.random() < 0.5 else NEUTRAL_MOOD
                samples.append(V25Sample("无", usr, prev_m, 0, think, reply, "sarcasm"))

            elif cat == "conflict_mem":
                # Hold out (name_idx + c_idx) % 4 == 0 exclusively for test/val!
                while True:
                    ni = int(rng.integers(0, len(NAMES)))
                    ci = int(rng.integers(0, len(CONFLICT_PAIRS)))
                    held = (ni + ci) % 4 == 0
                    if is_test == held:
                        break
                samples.append(_make_conflict_sample(rng, NAMES[ni], ci, is_test=is_test))

            else:  # direct
                pid = (i // len(cats) + i) % 4
                tr_p, te_p, think, replies = DIRECT_DATA[pid]
                pool = te_p if is_test else tr_p
                usr = str(pool[int(rng.integers(0, len(pool)))])
                reply = str(replies[int(rng.integers(0, len(replies)))])
                # Strong direct input overrides mild prior mood
                prev_m = _onehot_mood(int(rng.integers(0, 4)), strength=0.40) if rng.random() < 0.5 else NEUTRAL_MOOD
                samples.append(V25Sample("无", usr, prev_m, pid, think, reply, "direct"))

        rng.shuffle(samples)
        return samples

    train_s = _build_split(train_size, is_test=False)
    val_s = _build_split(val_size, is_test=True)
    test_s = _build_split(test_size, is_test=True)

    all_texts = [s.full_str() for s in (train_s + val_s + test_s)]
    tok = CharTokenizer.fit(all_texts)
    return train_s, val_s, test_s, tok


class V25TextDataset(Dataset):
    """Tokenized v2.5 dataset carrying prior mood vectors for cross-turn emotional inertia."""

    def __init__(self, samples: list[V25Sample], tokenizer: CharTokenizer, max_len: int = 144) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []
        self.prompt_lens: list[int] = []
        self.persona_ids: list[int] = []
        self.prev_moods: list[torch.Tensor] = []

        for s in samples:
            full_ids = tokenizer.encode(s.full_str(), add_bos=True, add_eos=True)
            prompt_ids = tokenizer.encode(s.prompt_str(), add_bos=True, add_eos=False)
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            pl = min(len(prompt_ids), len(full_ids) - 1)

            inp = full_ids[:-1]
            tgt = full_ids[1:]
            masked_tgt = [-100] * (pl - 1) + tgt[pl - 1 :]

            self.input_ids.append(torch.tensor(inp, dtype=torch.long))
            self.target_ids.append(torch.tensor(masked_tgt, dtype=torch.long))
            self.prompt_lens.append(pl)
            self.persona_ids.append(s.persona_id)
            self.prev_moods.append(torch.tensor(s.prev_mood, dtype=torch.float32))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "target_ids": self.target_ids[idx],
            "prompt_len": self.prompt_lens[idx],
            "persona_id": self.persona_ids[idx],
            "prev_mood": self.prev_moods[idx],
        }


def collate_v25_batch(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, torch.Tensor]:
    max_t = max(int(item["input_ids"].shape[0]) for item in batch)
    bsz = len(batch)

    inp = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    tgt = torch.full((bsz, max_t), -100, dtype=torch.long)
    prompt_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    persona_ids = torch.zeros((bsz,), dtype=torch.long)
    prev_moods = torch.zeros((bsz, 4), dtype=torch.float32)

    for i, item in enumerate(batch):
        t = int(item["input_ids"].shape[0])
        pl = int(item["prompt_len"])
        inp[i, :t] = item["input_ids"]
        tgt[i, :t] = item["target_ids"]
        prompt_mask[i, :pl] = True
        persona_ids[i] = int(item["persona_id"])
        prev_moods[i] = item["prev_mood"]

    return {
        "input_ids": inp,
        "target_ids": tgt,
        "prompt_mask": prompt_mask,
        "persona_ids": persona_ids,
        "prev_moods": prev_moods,
    }
