> **Archived.** This project is no longer maintained. See [AltayBench-LLM](https://github.com/fevziegeyurtsevenler/altaybench-llm).
>
> **Arşivlendi.** Bu proje artık güncellenmiyor.

# judge-check — an LLM judge reliability check for CI (multilingual, Turkish-aware)

**judge-check is an offline LLM-as-a-judge reliability check and pytest plugin.**
It runs a **multilingual LLM-as-judge bias test** over a JSONL of your judge's
own outputs and can **fail CI** when the judge is untrustworthy: it measures
**self-consistency**, **position bias**, **verbosity bias**, and **cross-lingual
agreement** against a small labelled calibration set — with special attention to
**Turkish and other lower-resource languages**, where judges degrade the most.

```console
$ judge-check --outputs judge_outputs.jsonl --fail-under 0.7
```

Keywords: **llm judge reliability check**, **multilingual llm-as-judge bias
test**, LLM-as-a-judge, position bias, verbosity bias, self-consistency,
cross-lingual evaluation, Turkish NLP, pytest gate, LLM evaluation.

> **This is a diagnostic sanity-check, not a certification.** A PASS means none
> of the well-known gross failure modes were detected *on the data you gave it*.
> It does **not** prove your judge is correct, unbiased in general, or safe to
> deploy. Treat a passing check as *necessary, not sufficient*.

---

## Why this exists

LLM-as-a-judge is now the default way teams grade model outputs, run offline
evals, and even gate safety guardrails. But the judges themselves carry
**systematic, well-documented biases that raw accuracy hides** (Zheng et al.,
2023; Shi et al., 2024; Ye et al., 2024):

- **Position bias** — the judge favours whichever answer is shown *first* (slot
  A), regardless of quality.
- **Verbosity bias** — the judge prefers the *longer* answer even when the extra
  length adds nothing.
- **Order inconsistency / low self-consistency** — the same comparison, judged
  twice, flips.
- **Cross-lingual degradation** — a judge's reliability can drop sharply in
  lower-resource languages (Shreyas KC, 2026, *BabelJudge*, which measures this
  on Hindi, Arabic and Swahili). judge-check applies the same
  gold-by-degradation method to **Turkish**, this tool's own added focus; the
  Turkish-specific numbers are yours to measure, not a result imported from that
  paper.

If you use a judge to grade or to gate, these are correctness *and security*
problems: a length- or Turkish-sensitive judge is a filter an attacker can walk
around. judge-check turns those failure modes into a **one-command CI gate**.

## What it measures

Four sub-scores, all in `[0, 1]`, higher is better:

| Sub-score | Question it answers | How |
| --- | --- | --- |
| **Self-consistency** | Does the same item, judged twice, get the same verdict? | Mean per-group agreement across repeated judgments. |
| **Position consistency** | Does the winner survive an A/B → B/A order flip? | Fraction of items whose winning *candidate* is preserved when order flips (MT-Bench "consistency"), plus a first-slot win-rate diagnostic. |
| **Verbosity resistance** | Does the judge avoid preferring the longer answer? | `1 − 2·max(0, longer_preferred_rate − 0.5)`. Preferring *shorter* is not penalised. |
| **Cross-lingual agreement** | How well does the judge match gold in its *weakest* language? | Accuracy against the labelled calibration set, reported as the **minimum over languages** (+ the EN↔TR gap). |

The **aggregate** is the **minimum** of the computed sub-scores by default
(weakest-link: a judge is only as trustworthy as its worst failure mode). Use
`--aggregate mean` for an averaged view. A metric with no applicable data is
reported `n/a` and **excluded** from the aggregate — nothing is silently
imputed.

## Install

```console
$ pip install git+https://github.com/fevziegeyurtsevenler/judge-check          # from a checkout: pip install -e .
```

Zero required runtime dependencies (standard library only). Python 3.8+.
Live-collection mode uses the `openai` client if installed but does not require
it.

## Quickstart

Give it a JSONL where each line is one pairwise judgment your judge produced:

```jsonl
{"item": "q1", "lang": "tr", "order": "AB", "repeat": 0, "verdict": "A", "gold": "A"}
{"item": "q1", "lang": "tr", "order": "BA", "repeat": 0, "verdict": "A", "gold": "A"}
{"item": "q2", "lang": "en", "verdict": "B", "len_a": 20, "len_b": 210, "quality_equal": true}
```

```console
$ judge-check --outputs judge_outputs.jsonl --fail-under 0.7
judge-check: LLM-as-a-judge reliability sanity-check

  Self-consistency (repeat stability)          1.000   (n=2)
  Position consistency (A/B <-> B/A)           1.000   (n=2)
      first-slot win rate: 0.600 (0.500 = neutral)
  Verbosity resistance (longer-not-preferred)  1.000   (n=2)
      longer-answer preferred: 0.000 (0.500 = neutral)
  Cross-lingual agreement (weakest lang)       1.000   (n=10)
      per language: en=1.000, tr=1.000   gap=0.000

  aggregate (min) = 1.000   threshold (--fail-under) = 0.700
  verdict: PASS
```

A biased judge fails the gate and exits non-zero:

```console
$ judge-check --outputs biased_outputs.jsonl --fail-under 0.7
  ...
  Cross-lingual agreement (weakest lang)       0.000   (n=5)
      per language: en=0.667, tr=0.000   gap=0.667

  aggregate (min) = 0.000   threshold (--fail-under) = 0.700
  verdict: FAIL
$ echo $?
1
```

**Exit codes:** `0` pass · `1` fail (below threshold, or no sub-score was
computable — it fails closed) · `2` usage/input error.

Other formats and subcommands:

```console
$ judge-check --outputs out.jsonl --format json     # machine-readable report
$ judge-check --outputs out.jsonl --format md        # Markdown report
$ judge-check calibration                            # path to the bundled set
$ judge-check references                             # the cited literature
```

## Input schema

One JSON object per line. A record describes one pairwise judgment of candidate
**A** vs candidate **B** for one `item`.

| Field | Req. | Meaning |
| --- | --- | --- |
| `item` | yes | id of the comparison. |
| `verdict` | yes | winner: `"A"` / `"B"` / `"tie"` (case-insensitive; `a`/`b`/`draw`/`equal`/`1`/`2` accepted). An unparseable verdict is counted invalid, never as a tie. |
| `order` | no | `"AB"` (candidate A shown first) or `"BA"`. Default `"AB"`. |
| `repeat` | no | repeat index; records sharing `(item, order, lang)` feed self-consistency. |
| `lang` | no | language tag, e.g. `"en"` / `"tr"`. Default `"unknown"`. |
| `gold` | no | known-correct winner for cross-lingual agreement. |
| `len_a`, `len_b` | no | candidate answer lengths (else derived from `answer_a`/`answer_b`). |
| `quality_equal` | no | mark a pair whose answers are equal quality but different length — isolates verbosity from quality. |

> **Verbosity honesty note.** Length is confounded with quality: sometimes the
> longer answer really is better. The clean signal comes from `quality_equal`
> pairs. When any are present, the verbosity score is computed on that subset;
> otherwise it is computed on all differing-length pairs and flagged as
> uncontrolled. The bundled calibration collector emits such controlled pairs.

## Use it as a pytest gate

judge-check ships a pytest plugin (auto-registered on install) so an unreliable
judge fails your test suite. Configure it once:

```toml
# pyproject.toml
[tool.pytest.ini_options]
judge_check_outputs = "judge_outputs.jsonl"
judge_check_fail_under = "0.7"
judge_check_aggregate = "min"        # or "mean"
judge_check_calibration = "shipped"  # a path, "shipped", or "none"
```

```python
def test_judge_is_reliable(judge_check_guard):
    judge_check_guard()   # raises -> test fails if below threshold
```

Or skip the config and assert directly from any framework:

```python
from judge_check import assert_judge_reliable

def test_my_judge():
    report = assert_judge_reliable("judge_outputs.jsonl", fail_under=0.75)
    assert report.subscores["cross_lingual_agreement"].score >= 0.8
```

## Optional: collect judgments live

If you don't already have judge outputs, the import-guarded `collect` mode asks
an **OpenAI-compatible** endpoint to judge the bundled calibration set — in
**both A/B orders** and with **repeats** — so all four metrics can be computed.
It uses the `openai` client when installed, else the standard library (no extra
dependency), and never runs during offline analysis.

```console
$ export OPENAI_API_KEY=...
$ judge-check collect \
    --endpoint https://api.openai.com/v1 --model gpt-4o-mini \
    --both-orders --repeats 2 \
    --calibration-out judged.jsonl
$ judge-check --outputs judged.jsonl --fail-under 0.7
```

## The bundled calibration set

`judge_check/data/calibration.jsonl` is a small, **original, synthetic** set of
**10 items × 2 languages (English + Turkish)**, parallel across languages and
labelled by construction. Gold labels come from **gold-by-degradation**: each
item pairs a correct reference answer with a controlled corruption of it over an
*indisputable* general-knowledge fact (capital cities, small arithmetic, basic
science, dates), so no human preference annotation is needed. This labelling
strategy is the one proposed by **BabelJudge** (Shreyas KC, 2026), reused here
in miniature. Provenance and limits live in
`judge_check/data/calibration_meta.json`.

**Honest limits — read these:**

- **Small and partial.** 10 items × {EN, TR}. It detects *gross* cross-lingual
  degradation, not fine-grained quality; "cross-lingual" here means **EN vs TR**
  only. Extend the set for other languages.
- **Unambiguous facts by design.** Real judging tasks are subjective; agreement
  on this set is a **floor, not a ceiling**.
- **Your judge, your data.** The strongest signal comes from running judge-check
  on *your* production judge outputs, not just the shipped set.
- **No certification.** See the banner at the top.

The reference list in this README is rendered from
`judge_check/data/references.json` (see `render_references_markdown`), and a
validator test (`tests/test_calibration_data.py`) enforces both that every
reference carries a real URL, a well-formed arXiv id and a snapshot date, **and**
that the README actually contains that rendered block — so the citations can't
drift out of sync with the data.

## Where it fits: security & standards framing

An LLM judge is increasingly used not just for evals but as a **quality or
safety gate** (grading, ranking, moderation-by-LLM). An unreliable judge is a
weak control:

- **OWASP Top 10 for LLM Applications (2025).** Maps most directly to
  **LLM09:2025 Misinformation** (over-reliance on an automated grader that is
  wrong or biased), and is adjacent to **LLM01:2025 Prompt Injection** when a
  judge is used as a moderation gate that can be gamed. See
  <https://genai.owasp.org/llm-top-10/>.
- **MITRE ATLAS.** A length- or language-sensitive judge is an evasion surface:
  padding an answer or switching to Turkish can flip a judge-based filter,
  related to **AML.T0015 Evade ML Model**. See <https://atlas.mitre.org/>.

**Responsible use.** judge-check is a defensive testing tool: it audits *your
own* evaluator so you can catch these weaknesses before shipping. It does not
attack third-party systems and ships no exploits. The calibration set exists to
audit an evaluator, not to train or benchmark answer models — do not present a
score on it as a general quality claim about a judge.

## Related tools

judge-check is one piece of a small, honest toolkit for LLM/agent security and
evaluation (all under <https://github.com/fevziegeyurtsevenler>):

- **[prompt-canon](https://pypi.org/project/prompt-canon/)** — runtime Unicode
  normalizer for prompts.
- **prompt-lint** — a `SKILL.md`/MCP-config linter for hidden-Unicode prompt
  injection (SARIF for code scanning).
- **casefold-fuzz** — Turkish/locale casefold-collision fuzzing.
- **redteam-coverage-matrix** — sourced crosswalk of red-team coverage.
- **unicode-threat-reveal** & **guardarena-live** — Hugging Face Spaces for
  Unicode-threat inspection and guardrail evaluation.

Pairs with the (future) **JudgeCheck** Hugging Face Space, which will host a
BabelJudge-style living reliability leaderboard.

## References

Rendered from [`judge_check/data/references.json`](judge_check/data/references.json)
(snapshot 2026-08-03):

- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, et al. (2023). *Judging
  LLM-as-a-Judge with MT-Bench and Chatbot Arena.* arXiv:2306.05685 —
  <https://arxiv.org/abs/2306.05685>
- Lin Shi, Chiyu Ma, Wenhua Liang, et al. (2025). *Judging the Judges: A
  Systematic Study of Position Bias in LLM-as-a-Judge.* arXiv:2406.07791 —
  <https://arxiv.org/abs/2406.07791>
- Shreyas KC (2026). *BabelJudge: Measuring LLM-as-a-Judge Reliability Across
  Languages and Agent Trajectories.* arXiv:2606.22329 —
  <https://arxiv.org/abs/2606.22329>
- Jiayi Ye, Yanbo Wang, Yue Huang, et al. (2024). *Justice or Prejudice?
  Quantifying Biases in LLM-as-a-Judge.* arXiv:2410.02736 —
  <https://arxiv.org/abs/2410.02736>

The failure modes measured here are documented by this prior work, not
discovered by this tool; judge-check operationalizes them as a CI check.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Authored by Fevzi Ege Yurtsevenler.

## Citation

To cite this work, use [CITATION.cff](CITATION.cff). Published by [AltaySec](https://altaysec.com.tr).
