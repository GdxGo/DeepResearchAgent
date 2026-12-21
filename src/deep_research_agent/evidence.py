"""Deterministic claim extraction and source-excerpt linking."""

import re
from collections.abc import Callable

from deep_research_agent.models import (
    CitationAssessment,
    CitationIssue,
    ClaimEvidenceRecord,
    ClaimEvidenceSummary,
    EvidenceExcerpt,
    EvidencePack,
    EvidenceSpan,
    ResearchReport,
    SourceRecord,
)
from deep_research_agent.semantic import check_clause, policies, policy, relation
from deep_research_agent.snapshots import SnapshotStore

_SCOPE_MISMATCH = "Policy conditions or action differ"
_CITATION_PATTERN = re.compile(r"\[(S\d+)\]")
_LEADING_CITATIONS = re.compile(r"^\[S\d+\](?:\s*(?:[,，、]|and|or|与|和|及)?\s*\[S\d+\])*")
_SOURCE_PREDICATE = re.compile(
    r"^(?:(?:is|are|was|were|has|have|says?|states?|shows?|reports?|notes?|describes?|"
    r"supports?|contains?|does|doesn't|do|did|can)\b|显示|指出|说明|认为|表明|是|均为|包含)",
    re.IGNORECASE,
)
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
_MARKDOWN_PREFIX_PATTERN = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)")
_MARKDOWN_HEADING_PATTERN = re.compile(r"^\s*#{1,6}\s+")
_ENGLISH_WORD_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]+")
_CHINESE_RUN_PATTERN = re.compile(r"[\u4e00-\u9fff]+")
_CLAIM_SPLIT_PATTERN = re.compile(r"(?<=[。！？；])|(?<=[.!?;])\s+")
_EVIDENCE_SPLIT_PATTERN = re.compile(r"(?<=[。！？；])|(?<=[.!?;])\s+|\n+")
_ENGLISH_STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "because",
    "been",
    "being",
    "from",
    "have",
    "into",
    "its",
    "that",
    "the",
    "their",
    "then",
    "these",
    "this",
    "those",
    "through",
    "using",
    "was",
    "were",
    "which",
    "with",
}
_CHINESE_STOP_CHARS = set("的是了和与及在为将把被有可也中对上一个这该其")
_MAX_EXCERPT_CHARACTERS = 360
_LINK_THRESHOLD = 0.12


def link_writing(
    answer: str,
    sources: list[SourceRecord],
    assessment: CitationAssessment,
    writing: EvidencePack | None,
    store: SnapshotStore | None,
):
    """Read each full page at most once, only if visible passages were insufficient."""
    cache = {}

    def full_text(source):
        if source.snapshot_id and store:
            if source.snapshot_id not in cache:
                try:
                    cache[source.snapshot_id] = store.load(source.snapshot_id).text
                except (OSError, ValueError):
                    cache[source.snapshot_id] = source.content
            return cache[source.snapshot_id]
        return source.content

    return build_claim_evidence(answer, sources, assessment, writing=writing, full_text=full_text)


def build_claim_evidence(
    answer_markdown: str,
    sources: list[SourceRecord],
    citation_assessment: CitationAssessment,
    *,
    writing: EvidencePack | None = None,
    full_text: Callable[[SourceRecord], str] | None = None,
) -> tuple[list[ClaimEvidenceRecord], ClaimEvidenceSummary]:
    """Build reproducible claim-to-source links without another model call."""

    sources_by_id = {source.id: source for source in sources}
    records: list[ClaimEvidenceRecord] = []
    for index, claim_text in enumerate(_extract_claims(answer_markdown), start=1):
        citation_ids = list(dict.fromkeys(_CITATION_PATTERN.findall(claim_text)))
        issues = _matching_issues(claim_text, citation_ids, citation_assessment.issues)
        evidence = [
            _locate(claim_text, sources_by_id[citation_id], writing, full_text)
            for citation_id in citation_ids
            if citation_id in sources_by_id
        ]
        missing_source = any(citation_id not in sources_by_id for citation_id in citation_ids)
        issues = list(issues)
        rule = policy(claim_text)
        if rule:
            for item in evidence:
                if item.origin not in {"writing", "legacy"}:
                    continue
                if item.relation in {"neutral", "contradiction"}:
                    reason = (
                        "Opposite policy polarity"
                        if item.relation == "contradiction"
                        else _SCOPE_MISMATCH
                    )
                    problem = CitationIssue(
                        claim=claim_text,
                        citation_id=item.source_id,
                        severity="high",
                        reason=reason,
                        repair_query=f"{rule.scope}{rule.action} 适用条件 官方政策",
                    )
                    if problem not in issues:
                        issues.append(problem)
            # Also inspect uncited passages, but only those actually shown to the writer.
            if writing and citation_ids:
                for span in writing.spans:
                    if span.source_id in citation_ids:
                        continue
                    if any(relation(rule, r) == "contradiction" for r in policies(span.text)):
                        problem = CitationIssue(
                            claim=claim_text,
                            severity="high",
                            reason=f"Conflicting visible policy in {span.source_id}",
                            repair_query=f"{rule.scope}{rule.action} 生效日期 适用范围",
                        )
                        if problem not in issues:
                            issues.append(problem)
        status = _status(
            citation_ids,
            evidence,
            issues,
            missing_source=missing_source,
            check_policy=rule is not None,
        )
        records.append(
            ClaimEvidenceRecord(
                claim_id=f"C{index}",
                claim_text=claim_text,
                citation_ids=citation_ids,
                evidence=evidence,
                status=status,
                verifier_issues=issues,
            )
        )
    return records, summarize_claim_evidence(records)


def summarize_claim_evidence(records: list[ClaimEvidenceRecord]) -> ClaimEvidenceSummary:
    total = len(records)
    counts = {
        status: sum(record.status == status for record in records)
        for status in ("linked", "weak_match", "uncited", "unknown_source", "flagged")
    }
    cited = total - counts["uncited"]
    return ClaimEvidenceSummary(
        total_claims=total,
        cited_claims=cited,
        linked_claims=counts["linked"],
        weak_match_claims=counts["weak_match"],
        uncited_claims=counts["uncited"],
        unknown_source_claims=counts["unknown_source"],
        flagged_claims=counts["flagged"],
        citation_coverage=_ratio(cited, total),
        lexical_link_rate=_ratio(counts["linked"], total),
    )


def unassigned_verifier_issues(report: ResearchReport) -> list[CitationIssue]:
    assigned = [issue for record in report.claim_evidence for issue in record.verifier_issues]
    return [issue for issue in report.citation_assessment.issues if issue not in assigned]


def _extract_claims(markdown: str) -> list[str]:
    claims: list[str] = []
    inside_code_fence = False
    last_claim_line = -2
    for line_index, raw_line in enumerate(markdown.splitlines()):
        line = raw_line.strip()
        if line.startswith("```"):
            inside_code_fence = not inside_code_fence
            continue
        if (
            inside_code_fence
            or not line
            or line.startswith("|")
            or _MARKDOWN_HEADING_PATTERN.match(line)
        ):
            continue
        line = _MARKDOWN_PREFIX_PATTERN.sub("", line)
        line = _MARKDOWN_LINK_PATTERN.sub(r"\1", line)
        line = line.replace("**", "").replace("__", "").replace("`", "")
        if last_claim_line == line_index - 1 and _LEADING_CITATIONS.fullmatch(line):
            claims[-1] += f" {line}"
            last_claim_line = line_index
            continue
        first_claim_on_line = len(claims)
        for candidate in _CLAIM_SPLIT_PATTERN.split(line):
            candidate = candidate.strip()
            if len(claims) > first_claim_on_line and (
                prefix := _LEADING_CITATIONS.match(candidate)
            ):
                tail = candidate[prefix.end() :].lstrip()
                # A leading source ID can itself be the subject of the next sentence.
                if not _SOURCE_PREDICATE.match(tail):
                    claims[-1] += f" {prefix.group().strip()}"
                    candidate = tail
            plain = _CITATION_PATTERN.sub("", candidate).strip(" -:：")
            if len(plain) >= 8 or policy(plain):
                claims.append(candidate)
                last_claim_line = line_index
    return claims


def _locate(claim, source, writing, full_text):
    if writing is None:
        return _best_excerpt(claim, source)
    rule = policy(claim)
    tokens = _tokens(_CITATION_PATTERN.sub("", claim))

    def match(text, span: EvidenceSpan | None):
        best = None
        offset = 0
        for part in _EVIDENCE_SPLIT_PATTERN.split(text):
            start = text.find(part, offset)
            offset = start + len(part)
            start += len(part) - len(part.lstrip())
            stripped = part.strip()
            for pos in range(0, len(stripped), _MAX_EXCERPT_CHARACTERS):
                snippet = stripped[pos : pos + _MAX_EXCERPT_CHARACTERS]
                score = _overlap(tokens, _tokens(snippet))
                label = (
                    check_clause(rule, stripped)
                    if len(stripped) <= _MAX_EXCERPT_CHARACTERS
                    else "unchecked"
                )
                if best is None or _priority(label, score) > _priority(
                    best.relation, best.lexical_overlap
                ):
                    absolute = start + pos + (span.start if span else 0)
                    best = EvidenceExcerpt(
                        source_id=source.id,
                        source_title=source.title,
                        source_url=source.url,
                        excerpt=snippet,
                        relation=label,
                        lexical_overlap=round(score, 4),
                        origin="writing" if span else "supplemental",
                        snapshot_id=span.snapshot_id if span else source.snapshot_id,
                        chunk_id=span.chunk_id if span else None,
                        start=absolute,
                        end=absolute + len(snippet),
                    )
        return best

    visible = [match(span.text, span) for span in writing.spans if span.source_id == source.id]
    best = max(
        (v for v in visible if v),
        key=lambda item: _priority(item.relation, item.lexical_overlap),
        default=None,
    )
    if best and (best.relation != "unchecked" or best.lexical_overlap >= _LINK_THRESHOLD):
        return best
    body = full_text(source) if full_text else source.content
    other = match(body, None)
    if other and other.lexical_overlap >= _LINK_THRESHOLD:
        return other
    return best or EvidenceExcerpt(
        source_id=source.id,
        source_title=source.title,
        source_url=source.url,
        excerpt="",
        lexical_overlap=0,
        origin="unavailable",
    )


def _priority(label, score):
    # An explicit counterexample must not disappear behind a lexical tie.
    return {"contradiction": 3, "entailment": 2, "neutral": 1, "unchecked": 0}[label], score


def _best_excerpt(claim: str, source: SourceRecord) -> EvidenceExcerpt:
    text = source.content.strip() or source.snippet.strip()
    candidates = [part.strip() for part in _EVIDENCE_SPLIT_PATTERN.split(text) if part.strip()]
    if not candidates:
        candidates = ["No extractable source text was available."]
    claim_tokens = _tokens(_CITATION_PATTERN.sub("", claim))
    scored = [(_overlap(claim_tokens, _tokens(candidate)), candidate) for candidate in candidates]
    rule = policy(claim)
    score, excerpt = max(
        scored, key=lambda item: (_priority(check_clause(rule, item[1]), item[0]), len(item[1]))
    )
    return EvidenceExcerpt(
        source_id=source.id,
        source_title=source.title,
        source_url=source.url,
        excerpt=_trim_excerpt(excerpt),
        relation=check_clause(rule, excerpt),
        lexical_overlap=round(score, 4),
    )


def _matching_issues(
    claim: str,
    citation_ids: list[str],
    issues: list[CitationIssue],
) -> list[CitationIssue]:
    claim_tokens = _tokens(_CITATION_PATTERN.sub("", claim))
    matches = []
    for issue in issues:
        if issue.citation_id and issue.citation_id not in citation_ids:
            continue
        if policy(claim) and policy(issue.claim):
            if policy(claim) == policy(issue.claim):
                matches.append(issue)
            continue
        issue_tokens = _tokens(_CITATION_PATTERN.sub("", issue.claim))
        if min(_overlap(claim_tokens, issue_tokens), _overlap(issue_tokens, claim_tokens)) >= 0.35:
            matches.append(issue)
    return matches


def _status(
    citation_ids: list[str],
    evidence: list[EvidenceExcerpt],
    issues: list[CitationIssue],
    *,
    missing_source: bool,
    check_policy: bool,
) -> str:
    if not citation_ids:
        return "uncited"
    if missing_source:
        return "unknown_source"
    if any(item.relation == "contradiction" for item in evidence):
        return "flagged"
    if any(item.relation == "neutral" for item in evidence) and all(
        issue.severity == "low" or issue.reason == _SCOPE_MISMATCH for issue in issues
    ):
        return "weak_match"
    if any(issue.severity in {"medium", "high"} for issue in issues):
        return "flagged"
    if (
        evidence
        and all(item.origin in {"writing", "legacy"} for item in evidence)
        and any(
            item.relation == "entailment"
            or (not check_policy and item.lexical_overlap >= _LINK_THRESHOLD)
            for item in evidence
        )
    ):
        return "linked"
    return "weak_match"


def _tokens(text: str) -> set[str]:
    lowered = text.lower()
    tokens = {
        token for token in _ENGLISH_WORD_PATTERN.findall(lowered) if token not in _ENGLISH_STOPWORDS
    }
    for run in _CHINESE_RUN_PATTERN.findall(lowered):
        cleaned = "".join(char for char in run if char not in _CHINESE_STOP_CHARS)
        if len(cleaned) == 1:
            tokens.add(cleaned)
        else:
            tokens.update(cleaned[index : index + 2] for index in range(len(cleaned) - 1))
    return tokens


def _overlap(left: set[str], right: set[str]) -> float:
    if not left:
        return 0.0
    return len(left & right) / len(left)


def _trim_excerpt(text: str) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= _MAX_EXCERPT_CHARACTERS:
        return normalized
    return normalized[: _MAX_EXCERPT_CHARACTERS - 1].rstrip() + "…"


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0
