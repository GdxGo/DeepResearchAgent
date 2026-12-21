"""Conservative Chinese permission checks. Topic similarity is NOT entailment."""

import re
from dataclasses import dataclass
from typing import Literal

Relation = Literal["entailment", "contradiction", "neutral", "unchecked"]

# Only complete policy clauses are eligible for a deterministic decision. Keep
# all qualifiers (including seller, date, product, cause) in the comparison key.
_ACTION = r"退款|退货|换货|退票|报销|提现|转让|取消订单|赔付|退费|改签|退订|退换货"
_MODAL = r"不可以|不允许|不支持|不得|禁止|不可|不能|无法|可以|允许|支持|能|即可|可"
_RULE = re.compile(
    rf"(?P<scope>.{{0,160}}?)(?P<double>并非|并不是|不是)?(?P<modal>{_MODAL})"
    rf"(?P<apply>申请)?(?P<kind>无理由|全额|部分|质量问题)?(?P<action>{_ACTION})"
)
_CITE = re.compile(r"\[S\d+\]")
_UNCERTAIN = re.compile(
    r"是否|能否|可否|不一定|可能|未必|不能说|不代表|并非|并不是|不是|除非|只有|据说|未明确|"
    r"不保证|不排除|不意味着|或许|不确定|不见得|未确认|疑似|[？?]|[“”「」]"
)
_NEGATIVE = re.compile(r"不|禁止|无法")
_SENTENCE = re.compile(r"(?<=[。！？；!?;])|\n+")


@dataclass(frozen=True)
class Policy:
    scope: str
    action: str
    allowed: bool

    @property
    def key(self) -> tuple[str, str]:
        return self.scope, self.action


def policy(text: str) -> Policy | None:
    text = _CITE.sub("", text).strip(" \t\n。；;.!！*")
    if len(text) > 256:
        return None
    text = re.sub(r"\s+", "", text)
    match = _RULE.fullmatch(text)
    if not match:
        return None
    scope = match["scope"].rstrip("，,：:")
    if (
        _UNCERTAIN.search(scope)
        or re.search(_MODAL, scope)
        or re.search(r"[。；;！!]|但|否则|而是|不$|未$|非$", scope)
    ):
        return None
    allowed = not _NEGATIVE.match(match["modal"])
    if match["double"]:
        if allowed:
            return None
        allowed = True
    scope = re.sub(r"(?<![十百千万])七天", "7天", scope).replace("天以内", "天内")
    scope = re.sub(r"(?<=[年月])0(?=[1-9][月日])", "", scope)
    return Policy(scope, (match["apply"] or "") + (match["kind"] or "") + match["action"], allowed)


def relation(claim: Policy | None, evidence: Policy | None) -> Relation:
    if not claim or not evidence:
        return "unchecked"
    if claim.key != evidence.key:
        return "neutral"
    return "entailment" if claim.allowed == evidence.allowed else "contradiction"


def policies(text: str):
    for sentence in _SENTENCE.split(text):
        if rule := policy(sentence):
            yield rule
        elif "，" in sentence or "," in sentence:
            # Only split independent clauses. "未拆封，才可以退款" is one restriction.
            parts = [policy(p) for p in re.split("[，,]", sentence)]
            if all(parts):
                yield from parts


def check_clause(claim: Policy | None, text: str) -> Relation:
    if not claim:
        return "unchecked"
    labels = {relation(claim, r) for r in policies(text)}
    for label in ("contradiction", "entailment", "neutral"):
        if label in labels:
            return label
    if claim.action in text and _UNCERTAIN.search(text):
        return "neutral"
    return "unchecked"


def safe_range(text: str, start: int, end: int) -> tuple[int, int]:
    """Drop partial policy sentences at chunk, overlap and budget boundaries."""
    for pos in (start, end):
        if pos <= 0 or pos >= len(text) or text[pos - 1] in "。！？；!?;\n":
            continue
        # Limit the scan to one short policy clause on either side.
        left = _SENTENCE.split(text[max(0, pos - 256) : pos])[-1]
        right = _SENTENCE.split(text[pos : pos + 256])[0]
        if not left.strip() or not right.strip(" 。！？；!?;\n"):
            continue
        if policy(left + right) or policy(left) or policy(right):
            if pos == start:
                start = min(end, pos + len(right))
            else:
                end = max(start, pos - len(left))
    return start, end


def query_key(question: str) -> tuple[str, str] | None:
    """Ask which policy applies, without presupposing a yes or no answer."""
    question = question.strip().rstrip("吗？?。")
    question = re.sub(r"^(请问一下|请问)[，, ]?", "", question)
    question = re.sub(r"是否(?=可以|允许|支持|能|可)|究竟|到底", "", question)
    question = re.sub(r"是否|能否|可否|能不能|可不可以", "可以", question)
    p = policy(question)
    return p.key if p else None


def prioritize(question: str, candidates):
    """Stable partition; reserve two slots for opposing evidence if available."""
    key = query_key(question)
    if not key:
        return candidates
    signs = [{r.allowed for r in policies(c.span.text) if r.key == key} for c in candidates]
    relevant = [i for i, s in enumerate(signs) if s]
    if not relevant:
        return candidates
    first = relevant[0]
    other = next((i for i in relevant if signs[i] - signs[first]), None)
    if other is not None:
        relevant.remove(other)
        relevant.insert(1, other)
    return [candidates[i] for i in relevant] + [
        c for c, s in zip(candidates, signs, strict=True) if not s
    ]
