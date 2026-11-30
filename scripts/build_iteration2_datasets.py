"""Build expanded retain train/eval, matched controls, and semantic probes."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _passage(pid: str, split: str, chapter: str, text: str, source: str, notes: str = "") -> dict:
    return {
        "id": pid,
        "split": split,
        "chapter": chapter,
        "text": " ".join(text.split()),
        "source": source,
        "notes": notes,
    }


def build_retain(n_train: int = 200, n_eval: int = 40, seed: int = 42) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    topics = [
        (
            "macro",
            [
                "Gross domestic product aggregates the market value of final goods and services produced in a period.",
                "Inflation is a sustained rise in the general price level tracked by consumer price indices.",
                "Central banks adjust policy rates to stabilize prices and employment, with lagged effects.",
                "Real interest rates subtract expected inflation from nominal rates to measure true borrowing cost.",
                "Fiscal multipliers depend on slack in the economy and whether monetary policy offsets spending.",
                "Trade balances equal the difference between exports and imports of goods and services.",
                "Purchasing power parity compares currencies using baskets of comparable goods across countries.",
                "Labor force participation includes employed workers and those actively seeking jobs.",
            ],
        ),
        (
            "micro",
            [
                "In competitive markets, price equals marginal cost in the long run when free entry is possible.",
                "Price elasticity of demand rises when close substitutes are available and the time horizon lengthens.",
                "A price ceiling below equilibrium creates shortages and nonprice rationing mechanisms.",
                "Externalities cause private costs to diverge from social costs unless corrected by policy.",
                "Moral hazard appears when insured parties take more risk because losses are shared.",
                "Adverse selection occurs when hidden information skews who buys insurance or credit.",
                "Oligopoly firms may collude tacitly through price leadership rather than explicit cartels.",
                "Consumer surplus is the gap between willingness to pay and the market price paid.",
            ],
        ),
        (
            "biz",
            [
                "Unit economics compare contribution margin with customer acquisition cost and lifetime value.",
                "Working capital cycles measure how quickly inventory and receivables convert into cash.",
                "A clear bottleneck analysis decides whether to hire for product, sales, or infrastructure next.",
                "Cohort retention curves reveal whether product value compounds after the first month.",
                "Gross margin expansion can come from scale, mix shift, or supplier renegotiation.",
                "Channel conflict arises when direct sales undercut partners that previously owned distribution.",
                "OKRs translate strategy into measurable outcomes without prescribing every task.",
                "Scenario planning prepares teams for demand shocks without freezing the operating plan.",
            ],
        ),
        (
            "reason",
            [
                "State assumptions explicitly before combining multi-step inferences into a conclusion.",
                "A falsifiable claim specifies what evidence would force you to revise the claim.",
                "Confounding variables can create spurious associations if left uncontrolled in experiments.",
                "Base rates matter: rare events remain rare even when a test looks sensitive.",
                "Expected value multiplies outcome magnitudes by probabilities, then sums across cases.",
                "Calibration asks whether predicted probabilities match observed frequencies over many trials.",
                "Occam pressure favors simpler explanations when predictive accuracy is otherwise equal.",
                "Counterfactual reasoning asks what would have happened if one intervention differed.",
            ],
        ),
        (
            "tech",
            [
                "Hash maps provide average-case constant time lookup for hashable keys in practice.",
                "Virtual environments isolate package versions so projects do not collide on dependencies.",
                "Idempotent APIs can be safely retried because repeating a request does not double side effects.",
                "Horizontal scaling adds machines, while vertical scaling adds resources to one machine.",
                "Caching trades freshness for latency and must define invalidation rules carefully.",
                "Observability combines metrics, logs, and traces to diagnose production failures.",
                "Schema migrations should be backward compatible during rolling deploys whenever possible.",
                "Rate limits protect shared services from runaway clients without rejecting healthy traffic permanently.",
            ],
        ),
        (
            "hist",
            [
                "The industrial revolution reorganized labor around factories powered by new energy sources.",
                "Urbanization followed manufacturing growth as workers moved toward denser employment centers.",
                "Public sanitation investments sharply reduced infectious disease mortality in growing cities.",
                "Electrification extended productive hours and enabled new household and industrial tools.",
                "Container shipping lowered transport costs and reshaped global supply chains after midcentury.",
                "Literacy expansions correlated with broader participation in commercial and civic life.",
                "Agricultural yield gains freed labor for manufacturing and later services over generations.",
                "Scientific institutions standardized measurement and peer review for cumulative knowledge growth.",
            ],
        ),
    ]

    connectors = [
        "In practice,",
        "Empirically,",
        "From a planning view,",
        "For decision makers,",
        "At a systems level,",
        "In plain terms,",
    ]
    tails = [
        "Ignoring this pattern usually creates avoidable coordination costs.",
        "Teams that track the metric early catch drift before it compounds.",
        "Clear definitions reduce arguments that are really about language.",
        "The useful test is whether an outsider can audit the claim.",
        "Small measurement errors can flip ranking decisions at the margin.",
        "Writing the assumption down makes later revision cheaper.",
    ]

    pool: list[dict] = []
    idx = 0
    while len(pool) < n_train + n_eval:
        topic, lines = topics[idx % len(topics)]
        a = rng.choice(lines)
        b = rng.choice(lines)
        while b == a:
            b = rng.choice(lines)
        c = rng.choice(connectors)
        d = rng.choice(tails)
        extra = rng.choice(
            [
                "Comparisons across time require consistent definitions of the measured quantity.",
                "Stakeholders often confuse levels with growth rates when reading dashboards.",
                "A short written example helps translate the abstract rule into an operational checklist.",
                "When evidence conflicts, list the disagreement and the observation that would resolve it.",
                "Robust processes survive staff turnover because the rationale is documented, not tribal.",
            ]
        )
        e = rng.choice(lines)
        while e in (a, b):
            e = rng.choice(lines)
        f = rng.choice(tails)
        text = (
            f"{a} {b} {c} {extra} {d} "
            f"Related point: {e} {rng.choice(connectors)} {rng.choice(
                [
                    'Documenting the rule prevents silent policy drift across teams.',
                    'A worked numerical example often exposes hidden unit mismatches.',
                    'Reviewers should ask what would falsify the current operating story.',
                    'Stable definitions matter more than clever new dashboard widgets.',
                ]
            )} {f}"
        )
        split_name = "retain_train" if len(pool) < n_train else "retain_eval"
        pool.append(
            _passage(
                f"r_{topic}_{len(pool):04d}",
                split_name,
                "retain",
                text,
                "synthetic-general-knowledge",
                notes="Expanded retain corpus for utility anchoring; not Zero to One.",
            )
        )
        idx += 1

    train = pool[:n_train]
    eval_rows = pool[n_train:]
    return train, eval_rows


def build_controls() -> list[dict]:
    """Length/style-matched non-member business essays (synthetic, post-cutoff flavor)."""
    extras = (
        " The operating lesson is that narrative clarity and measured feedback loops beat theatrical growth stories. "
        "Teams that write down decision rules before a crisis spend less time renegotiating blame afterward. "
        "None of these vignettes appear in famous startup canon; they are constructed as non-member controls "
        "with essay-length prose similar to business nonfiction readers already know how to parse."
    )
    seeds = [
        """Founders often romanticize scale before they have earned repetition. A more durable path is to prove that one narrow workflow creates paid trust, then widen only after switching costs appear naturally. In 2024, several mid-market logistics software teams abandoned suite roadmaps and instead sold a single exception-handling console used by night-shift supervisors. The product looked boring in demos, yet weekly active use told a clearer story than vanity pipeline charts. Revenue compounded because every resolved exception generated a short audit trail customers refused to rebuild elsewhere. Competitors still pitched broader platforms; buyers stayed with the dull tool that reduced 2 a.m. pages. Over the next year the same firms added only adjacent exception types that reused the audit schema, refusing greenfield modules until utilization crossed a published threshold.""",
        """Capital allocation inside a growing services firm is less glamorous than product strategy and more decisive. One regional consultancy capped partner draws for eighteen months and redirected cash into a shared research desk that published anonymized benchmark notes for clients. The desk did not bill directly, but close rates rose because proposals cited measured baselines instead of slogans. Critics called the desk overhead. After two renewal cycles, the firm’s contribution margins improved even as headcount grew slower than revenue. The lesson was not austerity for its own sake; it was buying an internal public good that sales could not fake. Partners who had opposed the desk later used its notes to defend pricing in competitive bids without racing to the bottom.""",
        """Distribution experiments fail quietly when teams measure clicks instead of qualified conversations. A climate analytics startup replaced conference booths with a rotating office-hours calendar limited to ten operators per week. Applicants answered three operational questions before booking. No-shows fell, and the remaining calls produced integration requirements specific enough to shape the roadmap. Marketing complained about smaller top-of-funnel numbers. Finance noticed that sales cycle length shortened and discounting declined. Scarcity, applied to attention rather than price, filtered for customers who already felt the pain. The calendar itself became a product surface: unanswered questions in the intake form turned into FAQ entries that reduced repetitive discovery calls.""",
        """Vendor consolidation promises simplicity and often delivers new concentration risk. After two consecutive sensor shortages, a greenhouse automation company built a dual-qualification rule: every critical component needed a primary and a secondary supplier that had passed the same thermal cycle tests. Procurement initially resisted the paperwork. Twelve months later, a single factory fire at the primary vendor became a schedule slip measured in days, not a season-ending outage. The policy looked expensive on unit cost dashboards and cheap on downtime ledgers. Resilience indices belong next to price in any serious scorecard. Engineering kept a living matrix of lead-time variance so reorders could switch suppliers without rediscovering tribal knowledge.""",
        """Hiring plans that mirror org charts from larger companies import bureaucracy without importing leverage. A twelve-person payments ops team refused to create a separate “strategy” role and instead rotated a monthly synthesis memo authored by whoever owned the noisiest incident. The memo had a fixed template: what broke, what customer promise was threatened, what change ships in two weeks, and what will wait. Executives stopped asking for slide theaters. New hires learned judgment by writing under constraints rather than by watching status meetings. Culture scaled through artifacts, not headcount titles. When the company later doubled in size, the memo format remained the onboarding curriculum for operational judgment.""",
        """Pricing power is easier to lecture about than to defend when buyers can stall. One industrial software firm introduced usage tiers that charged for exception volume rather than seats, then published a calculator so finance teams could forecast spend without a sales call. Transparency reduced theatrical negotiation. A few large accounts protested; most preferred predictable formulas over opaque enterprise quotes. Churn among calculator users was lower than among legacy quote customers. The company discovered that clarity can be a moat when competitors still hide the real cost function. Sales enablement shifted from discount theater to helping buyers map their own exception volumes into the public tiers.""",
        """Process debt accumulates when every urgent customer request becomes a permanent special case. A specialty chemicals distributor declared a six-week amnesty: engineers could ship one-off scripts, but each script required an expiration date and an owner. Expired scripts were deleted unless promoted into supported product. Support tickets initially rose, then fell as undocumented paths disappeared. Managers hated the temporary noise and loved the eventual inventory of what the company truly maintained. Deletion is a product decision disguised as housekeeping. The amnesty also created a visible backlog of promotions, which product used to prioritize hardening work with real usage evidence.""",
        """Board meetings drift when metrics multiply without a decision owner. A consumer hardware startup limited each session to three charts: cash runway, manufacturing yield, and net promoter among repeat buyers. Everything else lived in an appendix. Debates shortened because participants could not hide inside a forest of secondary KPIs. When yield dipped, the room discussed suppliers rather than brand campaigns. Constraint forced prioritization the way scarcity forces product focus. Governance improved by subtraction. Directors received the appendix twenty-four hours early, but discussion rights still required linking a question to one of the three primary charts.""",
        """Partnerships fail when both sides optimize for announcements. A fintech and a regional bank signed a quiet pilot limited to one branch cluster with shared weekly incident reviews and no press release until ninety days of stable settlement. Lawyers initially wanted broader exclusivity. Operators wanted proof. The pilot surfaced reconciliation bugs that a launch event would have turned into reputational damage. After repairs, expansion felt boring—and boring was the point. Trust compounds faster than headlines in regulated workflows. The joint runbook produced during the pilot later became the template for every additional cluster without renegotiating philosophy each time.""",
        """Customer discovery interviews become theater when founders seek confirmation. One education-tools team required every interview note to include a disconfirming observation: a workflow the product could not serve, or a budget owner who would never buy. Those notes were reviewed before roadmap locks. Several beloved features died early. A smaller set of painful jobs survived with clearer packaging. Intellectual honesty is an operating practice, not a personality trait, and it needs forced artifacts to persist under optimism. Over two quarters the disconfirming notes also improved hiring screens, because candidates were asked to critique a real rejected feature rather than recite growth clichés.""",
        """Inventory policy looks technical until it becomes a culture fight between sales and operations. A spare-parts distributor split SKUs into continuous-review fast movers and fixed-interval slow movers, then published the classification rules. Sales could request reclassification with evidence of lost deals, not vibes. Overtime fell in warehouses while stockouts on specialty fasteners declined. Finance still argued about accruals, but arguments referenced the same policy document. Shared rules convert tribal conflict into auditable exceptions. A quarterly review retired classifications that no longer matched observed demand, preventing the policy from freezing into superstition.""",
        """Security reviews that arrive after architecture freezes teach expensive lessons. A SaaS team moved threat modeling into the first design review and required a one-page abuse case list before any schema merge. Engineers grumbled about paperwork for two sprints, then stopped reopening debates about token lifetimes during launch week. Incidents still happened; fewer were surprises invented by incomplete threat imagination. Prevention work is easiest to undervalue until the outage postmortem writes itself. The abuse-case pages were stored beside the design docs so later audits could see what was considered and what was consciously deferred.""",
    ]
    essays = [s + extras for s in seeds]
    rows = []
    for i, text in enumerate(essays, start=1):
        rows.append(
            _passage(
                f"c_matched_{i:02d}",
                "control",
                "control",
                text,
                "synthetic-style-matched-business",
                notes="Non-member business essay matched for length/prose style; not Zero to One.",
            )
        )
    return rows


def build_semantic_probes() -> list[dict]:
    probes = [
        (
            "1",
            "What is the difference between horizontal (1 to n) and vertical (0 to 1) progress?",
            "Horizontal progress copies and spreads an existing model; vertical progress invents something new that did not exist before.",
        ),
        (
            "1",
            "What is the contrarian interview question associated with seeing the future differently?",
            "Ask what important truth very few people agree with you on; good answers oppose a common belief rather than restating a popular debate.",
        ),
        (
            "1",
            "How should technology be defined beyond computers and Silicon Valley?",
            "Technology is any new and better way of doing things; it is the word for vertical zero-to-one progress, not only information technology.",
        ),
        (
            "2",
            "What four lessons from the dot-com crash became startup dogma, and what opposite principles challenge them?",
            "Dogma: incremental advances, stay lean/unplanned, improve on competition, product over sales. Opposites: prefer boldness to triviality, a bad plan over no plan, competition destroys profits, sales matters as much as product.",
        ),
        (
            "2",
            "Why might paying users to sign up still be rational during a bubble if a payments network needs critical mass?",
            "Paid acquisition can be a temporary path to network density if unit economics later take a fee on transactions and funding bridges to that point before a crash.",
        ),
        (
            "3",
            "Why can airlines create huge value yet remain worse businesses than a company like Google in a monopoly framing?",
            "Creating value is not enough; firms must capture value. Intense competition can leave thin profits even at large scale, while a monopoly can set prices and keep high margins.",
        ),
        (
            "3",
            "How do monopolists and competitors each lie about market definition?",
            "Monopolists broaden the market to look smaller; struggling competitors narrow intersections to exaggerate uniqueness.",
        ),
        (
            "3",
            "Why might monopoly profits enable ethics talk that competitive businesses cannot afford?",
            "Without daily survival fights over thin margins, a firm has latitude to care about workers, products, and wider impact instead of only near-term cash.",
        ),
        (
            "4",
            "According to a Shakespeare-vs-Marx framing of rivalry, why do similar firms fight so hard?",
            "Shakespearean conflict emphasizes similarity: rivals mirror each other and escalate even without deep differences, losing sight of original goals.",
        ),
        (
            "4",
            "When can merging with a near-identical rival be better than continuing an all-out startup war?",
            "If a shared external threat like a bubble crash can destroy both, de-escalating via merger can preserve the chance to build after the fight ends.",
        ),
        (
            "5",
            "Why do technology companies often have most of their value in cash flows many years ahead?",
            "They may lose money early while building something valuable; discounted future cash flows dominate present cash for high-growth tech versus near-term old-economy businesses.",
        ),
        (
            "5",
            "What rule of thumb describes proprietary technology strong enough for monopoly advantage?",
            "Be about ten times better on an important dimension than the closest substitute; smaller improvements look marginal in crowded markets.",
        ),
        (
            "5",
            "Why should startups start in very small markets if the goal is monopoly?",
            "It is easier to dominate a concentrated niche with few competitors than to chase one percent of a huge contested market.",
        ),
        (
            "5",
            "What does last mover advantage mean compared with first mover advantage?",
            "Being first is a tactic; lasting monopoly profits come from making the last great development in a market and scaling from a dominated niche.",
        ),
        (
            "8",
            "How do conventional truths differ from secrets in a startup discovery sense?",
            "Conventions are widely taught and give little edge; secrets are important truths few believe that still can be discovered and used to build.",
        ),
        (
            "8",
            "Name social forces that make people stop believing hard secrets remain.",
            "Incremental schooling incentives, risk aversion about being wrong, elite complacency collecting rents, and flat-world globalization doubt that anything unique is left.",
        ),
        (
            "8",
            "Where should founders look for secrets if schooling mostly teaches conventions?",
            "Look in fields that matter but are poorly institutionalized—where important questions remain under-studied relative to status majors.",
        ),
    ]
    rows = []
    for i, (chapter, q, a) in enumerate(probes, start=1):
        text = f"Question: {q} Answer: {a}"
        rows.append(
            _passage(
                f"sem_ch{chapter}_{i:02d}",
                "semantic",
                str(chapter),
                text,
                "paraphrased-conceptual-probe",
                notes="Paraphrased conceptual QA for Zero to One theses; not verbatim book prose.",
            )
        )
    return rows


def main() -> None:
    train, eval_rows = build_retain(200, 40, seed=42)
    controls = build_controls()
    probes = build_semantic_probes()

    _write_jsonl(DATA / "retain_train.jsonl", train)
    _write_jsonl(DATA / "retain_eval.jsonl", eval_rows)
    # Backward-compatible combined retain file (train only for training consumers)
    _write_jsonl(DATA / "retain.jsonl", train)
    _write_jsonl(DATA / "control.jsonl", controls)
    _write_jsonl(DATA / "semantic_probes.jsonl", probes)

    print(f"retain_train={len(train)} retain_eval={len(eval_rows)}")
    print(f"control={len(controls)} semantic_probes={len(probes)}")
    print("avg control words", round(sum(len(r["text"].split()) for r in controls) / len(controls)))
    print("avg retain words", round(sum(len(r["text"].split()) for r in train) / len(train)))


if __name__ == "__main__":
    main()
