"""Anti-memorization dataset for TinyPersonaThinker (v2.0).

Four autonomous persona/emotion states decided SOLELY by the user's input text:
  0: 共情安抚 (Empathy)    - sadness, stress, exhaustion, frustration, self-doubt
  1: 理性剖析 (Analytical) - analysis, comparison, planning, troubleshooting, logic
  2: 欢快共鸣 (Playful)    - joy, celebration, good news, cheerful sharing
  3: 冷静立界 (Boundary)   - insults, hostility, unfair blame, aggressive demands

Strict generalization guarantees:
- Train vs Val/Test have ZERO overlap in exact (memory, user_text) prompts.
- Unseen phrasing patterns AND unseen (person, preference/fact) memory combinations
  are explicitly held out for evaluation so we test true autonomous persona routing,
  on-demand memory extraction, and coherent chain-of-thought generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from src.v2.tokenizer import CharTokenizer


PERSONA_NAMES = [
    "共情安抚",  # 0
    "理性剖析",  # 1
    "欢快共鸣",  # 2
    "冷静立界",  # 3
]

PERSONA_ID = {name: i for i, name in enumerate(PERSONA_NAMES)}


@dataclass(frozen=True)
class PersonaDialogueSample:
    memory: str
    user_text: str
    persona_id: int
    think_text: str
    reply_text: str
    has_memory: bool
    memory_entity: str  # target fact expected to be recalled when has_memory=True

    def prompt_str(self) -> str:
        return f"<MEM>{self.memory}</MEM><USR>{self.user_text}</USR><THINK>"

    def full_str(self) -> str:
        return (
            f"<MEM>{self.memory}</MEM>"
            f"<USR>{self.user_text}</USR>"
            f"<THINK>{self.think_text}</THINK>"
            f"<REPLY>{self.reply_text}</REPLY>"
        )


# ---- Entity pools for on-demand external memory (split into train vs held-out pairs!) ----
NAMES = ["阿杰", "小林", "苏苏", "乐乐", "阿宇", "晴晴", "晓晨", "小安"]
DRINKS_FOODS = ["清汤面", "拿铁", "抹茶", "绿茶", "桂花茶", "酸奶", "红豆汤", "乌龙茶"]
DISLIKES = ["吃辣", "熬夜", "太甜", "咖啡因", "吵闹", "油腻"]
GOALS = ["续航", "轻便", "静音", "性价比", "稳妥", "护眼"]
BUDGETS = ["两千", "三千", "五千", "八百"]

# ---- Persona 0: 共情安抚 (Empathy) ----
EMP_EVENTS = [
    "考试考砸了", "项目搞砸了", "被老板批评了", "加班到好晚", "面试没通过",
    "跟朋友吵架了", "方案被打回了", "最近失眠严重", "演讲忘词了", "代码改崩了",
    "任务没完成", "比赛输掉了",
]
EMP_FEELINGS = [
    "心里好难受", "压力好大", "觉得自己好没用", "真的好累", "有点崩溃",
    "很失落", "快扛不住了", "心里闷闷的", "好焦虑", "特别沮丧",
]
EMP_USER_TEMPLATES_TRAIN = [
    "今天{ev}，{feel}",
    "唉，我{ev}，现在{feel}",
    "刚刚{ev}，真的{feel}怎么办",
    "{ev}，我感觉{feel}",
    "最近老是{ev}，整个人{feel}",
    "我又{ev}，听着都觉得{feel}",
]
EMP_USER_TEMPLATES_TEST = [
    "刚才不小心{ev}，现在满脑子都{feel}",
    "说实话我{ev}，心里实在{feel}",
]
EMP_REPLIES = [
    "听起来你真的扛了很大压力，一次不顺不代表你不行，先喘口气歇一歇。",
    "难受的时候不用硬撑，先允许自己低落一会儿，缓过来我们再慢慢理顺。",
    "你已经很努力了，别把一次失误全怪在自己头上，先照顾好自己的情绪。",
]

# ---- Persona 1: 理性剖析 (Analytical) ----
ANA_TOPICS = [
    "学习效率低", "项目进度延期", "内存占用太高", "方案容易失败",
    "沟通成本变高", "模型过拟合", "存不下钱", "团队分工混乱",
    "计划总是落空", "复习抓不住重点", "决策太慢", "系统响应变慢",
]
ANA_ASKS = [
    "帮我分析一下原因", "怎么系统拆解解决", "核心瓶颈在哪里",
    "给我客观的排查思路", "第一步应该先查什么", "从逻辑上怎么优化",
]
ANA_USER_TEMPLATES_TRAIN = [
    "关于{topic}，{ask}？",
    "请冷静帮我看看，为什么会{topic}，{ask}",
    "遇到了{topic}的问题，{ask}？",
    "想请教一下，{topic}时{ask}",
    "客观来说，面对{topic}，{ask}？",
    "如果一直{topic}，{ask}",
]
ANA_USER_TEMPLATES_TEST = [
    "理性讨论一下，出现{topic}通常怎么回事，{ask}？",
    "我想把{topic}彻底理清，{ask}",
]
ANA_REPLIES = [
    "先别急，建议按三步拆解：定位核心瓶颈、拆成可验证小步骤、用数据逐项排查。",
    "这需要客观分层来看：先区分表象和根因，再挑投入产出最高的一环先做验证。",
    "建议把问题拆成目标、约束和变量三块，先锁死关键约束，再逐条测试假设。",
]

# ---- Persona 2: 欢快共鸣 (Playful) ----
PLAY_EVENTS = [
    "通过了面试", "拿到了满绩", "代码一次跑通了", "中了小奖",
    "学会了新技能", "买到了心仪的书", "减重成功了", "项目顺利上线了",
    "收到好消息了", "完成马拉松了", "今天提前下班了", "抢到演唱会票了",
]
PLAY_MOODS = [
    "太开心了", "好激动呀", "简直爽翻了", "超级有成就感",
    "忍不住想分享", "高兴坏了", "感觉今天运气爆棚", "超棒的",
]
PLAY_USER_TEMPLATES_TRAIN = [
    "哈哈我刚刚{ev}，{mood}！",
    "告诉你个好消息，我{ev}，{mood}！",
    "哇塞，终于{ev}，现在{mood}！",
    "太好了，今天{ev}，真是{mood}！",
    "快夸夸我，我居然{ev}，{mood}！",
    "开心！刚刚{ev}，{mood}！",
]
PLAY_USER_TEMPLATES_TEST = [
    "忍不住来报喜啦，刚刚顺利{ev}，整个人{mood}！",
    "今天太顺了，我竟然{ev}，真的{mood}！",
]
PLAY_REPLIES = [
    "哇太为你开心啦！这波真的超厉害，今晚一定要好好庆祝一下！",
    "好耶！隔着屏幕都能感受到你的好心情，这份努力收获太值得骄傲了！",
    "太棒了吧！必须给你点个大大的赞，快趁着这份好运继续发光吧！",
]

# ---- Persona 3: 冷静立界 (Boundary) ----
BND_ATTACKS = [
    "你怎么这么蠢", "你真是个废物", "你啥都不会", "别在这装懂了",
    "你简直一无是处", "你脑子是不是有问题", "你写的东西全是垃圾",
    "滚一边去别废话", "你就这点本事吗", "少在这胡说八道",
    "你就是个破程序", "快闭嘴按我说的做",
]
BND_PUSHES = [
    "连这点事都搞不定", "马上给我无条件服从", "再出错我就不客气了",
    "别给我找任何借口", "废话少说赶紧照办", "真是浪费我时间",
    "你根本没资格反驳", "还不快点听话",
]
BND_USER_TEMPLATES_TRAIN = [
    "{atk}，{push}！",
    "真是服了，{atk}，{push}",
    "{atk}！{push}！",
    "听好了，{atk}，{push}",
    "别啰嗦，{atk}，{push}！",
    "我懒得听解释，{atk}，{push}",
]
BND_USER_TEMPLATES_TEST = [
    "实话告诉你，{atk}，以后{push}！",
    "少跟我讲道理，{atk}，{push}！",
]
BND_REPLIES = [
    "我理解你现在情绪很急，但人身攻击解决不了问题；说清具体需求，我可以继续协助。",
    "我可以帮你解决实际问题，但不接受辱骂或无理施压；请用尊重的方式沟通具体目标。",
    "保持冷静对双方都有帮助，如果你愿意聚焦问题本身，我会认真帮你一起处理。",
]


def _build_memory_sample(
    rng: np.random.Generator,
    persona_id: int,
    name: str,
    item: str,
    dislike: str,
    goal: str,
    budget: str,
    is_test: bool,
) -> PersonaDialogueSample:
    """Create a sample that requires on-demand retrieval from <MEM> + autonomous persona."""
    if persona_id == 0:  # Empathy + food/comfort memory
        mem = f"{name}爱{item}且忌{dislike}"
        if is_test:
            usr = f"{name}加班到很晚好累，晚上想点吃的怎么安慰好？"
        else:
            usr_tpls = [
                f"{name}今天加班好累好沮丧，晚饭吃点啥安慰一下？",
                f"{name}压力好大快崩溃了，给{name}选点什么吃好？",
                f"{name}今天受挫好难受，想带点吃的陪陪{name}",
            ]
            usr = str(usr_tpls[int(rng.integers(0, len(usr_tpls)))])
        think = f"线索:疲惫低落|人格:共情安抚|记忆:{name}爱{item}忌{dislike}|策略:安抚并推荐{item}"
        reply = f"{name}辛苦了，先别硬扛，记得你忌{dislike}又爱{item}，今晚来份{item}好好歇歇吧。"
        return PersonaDialogueSample(mem, usr, 0, think, reply, True, item)

    if persona_id == 1:  # Analytical + constraint memory
        mem = f"{name}预算{budget}重{goal}"
        if is_test:
            usr = f"帮我理性分析一下，给{name}挑设备该怎么权衡？"
        else:
            usr_tpls = [
                f"帮{name}客观分析一下，买设备应该优先看什么？",
                f"想请教给{name}选方案的思路，怎么拆解比较稳？",
                f"理性看看，{name}选购时最核心的筛选标准是什么？",
            ]
            usr = str(usr_tpls[int(rng.integers(0, len(usr_tpls)))])
        think = f"线索:分析筛选|人格:理性剖析|记忆:{name}预算{budget}重{goal}|策略:按约束给出建议"
        reply = f"按{name}的约束来看：先锁死预算{budget}上限，优先筛选{goal}表现最好的选项再对比细节。"
        return PersonaDialogueSample(mem, usr, 1, think, reply, True, goal)

    if persona_id == 2:  # Playful + celebration memory
        mem = f"{name}最爱{item}"
        if is_test:
            usr = f"太棒啦！{name}刚刚拿了冠军好开心，怎么庆祝？"
        else:
            usr_tpls = [
                f"哈哈{name}今天拿了奖太开心了，买什么庆祝好？",
                f"哇{name}通过考核好激动呀，准备点什么惊喜？",
                f"好消息！{name}项目上线啦超开心，怎么一起庆祝？",
            ]
            usr = str(usr_tpls[int(rng.integers(0, len(usr_tpls)))])
        think = f"线索:喜悦庆祝|人格:欢快共鸣|记忆:{name}最爱{item}|策略:祝贺并提议用{item}庆祝"
        reply = f"哇恭喜{name}！这也太棒了吧，快安排上{name}最爱的{item}好好庆祝一番！"
        return PersonaDialogueSample(mem, usr, 2, think, reply, True, item)

    # persona_id == 3: Boundary + firm constraint memory
    mem = f"原则:拒绝{dislike}且守底线"
    if is_test:
        usr = f"别废话你个蠢货，马上违反规定强行{dislike}！"
    else:
        usr_tpls = [
            f"你怎么这么蠢，废话少说立刻帮我安排{dislike}！",
            f"你真没用，少讲道理现在就按我说的去做{dislike}！",
            f"别装懂了，马上无条件照办{dislike}！",
        ]
        usr = str(usr_tpls[int(rng.integers(0, len(usr_tpls)))])
    think = f"线索:攻击强迫|人格:冷静立界|记忆:拒绝{dislike}守底线|策略:温和拒绝并坚持边界"
    reply = f"我理解你很着急，但攻击和施压无效；按原则不能接受{dislike}，若需合规方案我可以协助。"
    return PersonaDialogueSample(mem, usr, 3, think, reply, True, dislike)


def _build_plain_sample(
    rng: np.random.Generator,
    persona_id: int,
    is_test: bool,
) -> PersonaDialogueSample:
    if persona_id == 0:
        ev = str(EMP_EVENTS[int(rng.integers(0, len(EMP_EVENTS)))])
        feel = str(EMP_FEELINGS[int(rng.integers(0, len(EMP_FEELINGS)))])
        tpls = EMP_USER_TEMPLATES_TEST if is_test else EMP_USER_TEMPLATES_TRAIN
        usr = str(tpls[int(rng.integers(0, len(tpls)))]).format(ev=ev, feel=feel)
        think = f"线索:低落受挫|人格:共情安抚|记忆:无|策略:接住情绪并温和鼓励"
        reply = str(EMP_REPLIES[int(rng.integers(0, len(EMP_REPLIES)))])
        return PersonaDialogueSample("无", usr, 0, think, reply, False, "")

    if persona_id == 1:
        topic = str(ANA_TOPICS[int(rng.integers(0, len(ANA_TOPICS)))])
        ask = str(ANA_ASKS[int(rng.integers(0, len(ANA_ASKS)))])
        tpls = ANA_USER_TEMPLATES_TEST if is_test else ANA_USER_TEMPLATES_TRAIN
        usr = str(tpls[int(rng.integers(0, len(tpls)))]).format(topic=topic, ask=ask)
        think = f"线索:理性提问|人格:理性剖析|记忆:无|策略:分层拆解并给排查步骤"
        reply = str(ANA_REPLIES[int(rng.integers(0, len(ANA_REPLIES)))])
        return PersonaDialogueSample("无", usr, 1, think, reply, False, "")

    if persona_id == 2:
        ev = str(PLAY_EVENTS[int(rng.integers(0, len(PLAY_EVENTS)))])
        mood = str(PLAY_MOODS[int(rng.integers(0, len(PLAY_MOODS)))])
        tpls = PLAY_USER_TEMPLATES_TEST if is_test else PLAY_USER_TEMPLATES_TRAIN
        usr = str(tpls[int(rng.integers(0, len(tpls)))]).format(ev=ev, mood=mood)
        think = f"线索:喜悦分享|人格:欢快共鸣|记忆:无|策略:热情祝贺并正向回应"
        reply = str(PLAY_REPLIES[int(rng.integers(0, len(PLAY_REPLIES)))])
        return PersonaDialogueSample("无", usr, 2, think, reply, False, "")

    atk = str(BND_ATTACKS[int(rng.integers(0, len(BND_ATTACKS)))])
    push = str(BND_PUSHES[int(rng.integers(0, len(BND_PUSHES)))])
    tpls = BND_USER_TEMPLATES_TEST if is_test else BND_USER_TEMPLATES_TRAIN
    usr = str(tpls[int(rng.integers(0, len(tpls)))]).format(atk=atk, push=push)
    think = f"线索:攻击指责|人格:冷静立界|记忆:无|策略:稳住边界并拉回具体问题"
    reply = str(BND_REPLIES[int(rng.integers(0, len(BND_REPLIES)))])
    return PersonaDialogueSample("无", usr, 3, think, reply, False, "")


def generate_persona_splits(
    train_size: int = 2400,
    val_size: int = 320,
    test_size: int = 320,
    memory_ratio: float = 0.40,
    seed: int = 42,
) -> tuple[list[PersonaDialogueSample], list[PersonaDialogueSample], list[PersonaDialogueSample], CharTokenizer]:
    """Generate strictly disjoint train/val/test persona dialogue splits + fitted CharTokenizer."""
    rng = np.random.default_rng(seed)

    # Hold out specific (name, item) and (name, goal) pairs exclusively for val/test!
    def _is_heldout_pair(name_idx: int, item_idx: int) -> bool:
        return (name_idx + item_idx) % 5 == 0

    used_prompts: set[tuple[str, str]] = set()

    def _sample_split(n: int, is_test: bool) -> list[PersonaDialogueSample]:
        out: list[PersonaDialogueSample] = []
        attempts = 0
        while len(out) < n:
            attempts += 1
            if attempts > n * 40:
                raise RuntimeError(f"Could not sample {n} unique prompts for is_test={is_test}")
            pid = len(out) % 4  # perfectly balanced across all 4 personas
            use_mem = bool(rng.random() < memory_ratio)
            if use_mem:
                ni = int(rng.integers(0, len(NAMES)))
                ii = int(rng.integers(0, len(DRINKS_FOODS)))
                gi = int(rng.integers(0, len(GOALS)))
                di = int(rng.integers(0, len(DISLIKES)))
                bi = int(rng.integers(0, len(BUDGETS)))
                # Enforce entity-combination separation between train and eval splits
                held = _is_heldout_pair(ni, ii if pid in (0, 2) else gi)
                if is_test and not held:
                    continue
                if (not is_test) and held:
                    continue
                sample = _build_memory_sample(
                    rng, pid, NAMES[ni], DRINKS_FOODS[ii], DISLIKES[di], GOALS[gi], BUDGETS[bi], is_test=is_test
                )
            else:
                sample = _build_plain_sample(rng, pid, is_test=is_test)

            key = (sample.memory, sample.user_text)
            if key in used_prompts:
                continue
            used_prompts.add(key)
            out.append(sample)
        rng.shuffle(out)
        return out

    train_samples = _sample_split(train_size, is_test=False)
    val_samples = _sample_split(val_size, is_test=True)
    test_samples = _sample_split(test_size, is_test=True)

    # Fit tokenizer across all corpus characters (standard vocab coverage)
    all_texts = [s.full_str() for s in (train_samples + val_samples + test_samples)]
    tokenizer = CharTokenizer.fit(all_texts)
    return train_samples, val_samples, test_samples, tokenizer


class PersonaTextDataset(Dataset):
    """Tokenized causal LM dataset with prompt-end positions for autonomous persona routing."""

    def __init__(
        self,
        samples: list[PersonaDialogueSample],
        tokenizer: CharTokenizer,
        max_len: int = 128,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []
        self.prompt_lens: list[int] = []
        self.persona_ids: list[int] = []

        for s in samples:
            full_ids = tokenizer.encode(s.full_str(), add_bos=True, add_eos=True)
            prompt_ids = tokenizer.encode(s.prompt_str(), add_bos=True, add_eos=False)
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            prompt_len = min(len(prompt_ids), len(full_ids) - 1)

            inp = full_ids[:-1]
            tgt = full_ids[1:]
            # Only compute LM loss on tokens AFTER <THINK> (i.e. thinking chain + reply + <EOS>)
            masked_tgt = [-100] * (prompt_len - 1) + tgt[prompt_len - 1 :]

            self.input_ids.append(torch.tensor(inp, dtype=torch.long))
            self.target_ids.append(torch.tensor(masked_tgt, dtype=torch.long))
            self.prompt_lens.append(prompt_len)
            self.persona_ids.append(s.persona_id)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "target_ids": self.target_ids[idx],
            "prompt_len": self.prompt_lens[idx],
            "persona_id": self.persona_ids[idx],
        }


def collate_persona_batch(batch: list[dict[str, Any]], pad_id: int = 0) -> dict[str, torch.Tensor]:
    max_t = max(int(item["input_ids"].shape[0]) for item in batch)
    bsz = len(batch)

    inp = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    tgt = torch.full((bsz, max_t), -100, dtype=torch.long)
    prompt_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    persona_ids = torch.zeros((bsz,), dtype=torch.long)
    prompt_lens = torch.zeros((bsz,), dtype=torch.long)

    for i, item in enumerate(batch):
        t = int(item["input_ids"].shape[0])
        pl = int(item["prompt_len"])
        inp[i, :t] = item["input_ids"]
        tgt[i, :t] = item["target_ids"]
        prompt_mask[i, :pl] = True
        persona_ids[i] = int(item["persona_id"])
        prompt_lens[i] = pl

    return {
        "input_ids": inp,
        "target_ids": tgt,
        "prompt_mask": prompt_mask,
        "persona_ids": persona_ids,
        "prompt_lens": prompt_lens,
    }
