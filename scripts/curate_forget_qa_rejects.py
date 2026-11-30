"""Replace incomplete CoT rejects with concise curated Z21 concept answers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CURATED = {
    "qa_tr_01": "Thiel argues creative monopolies create and capture new value, while perfect competition drives profits toward zero. Building something unique beats fighting commodity price wars.",
    "qa_tr_02": "In that framing, perfect competition leaves thin or zero economic profit, so durable value capture requires escaping competition via a monopoly-like position rather than matching rivals.",
    "qa_tr_03": "Copying peers in a crowded category triggers rivalry that destroys margins; firms mirror each other instead of creating a unique market they can own.",
    "qa_tr_04": "A creative monopoly can set prices and keep high margins because customers lack close substitutes, unlike commodity firms stuck competing on price.",
    "qa_tr_05": "The slogan means cutthroat competition leaves little profit; founders should aim to create a unique business that avoids pure rivalry.",
    "qa_tr_06": "Proprietary technology should be about ten times better on a key dimension than the closest substitute to support a lasting edge.",
    "qa_tr_07": "Small incremental upgrades look marginal in crowded markets and fail to create the clear superiority needed for monopoly-grade differentiation.",
    "qa_tr_08": "The rule of thumb is roughly an order-of-magnitude improvement—about 10x—over alternatives on something that matters to customers.",
    "qa_tr_09": "A 10–20% edge is usually too weak to escape competitive gravity; without a step-change, incumbents and clones erode advantage.",
    "qa_tr_10": "Definite optimism believes the future will be better and works from a concrete plan; indefinite optimism expects improvement without specifying how to build it.",
    "qa_tr_11": "Definite optimism: belief that progress will happen paired with a specific design and schedule to make it happen.",
    "qa_tr_12": "Indefinite optimism favors process, optionality, and diversification over committing to a singular engineered plan.",
    "qa_tr_13": "A definite optimist builds a detailed product and company plan instead of waiting for serendipity or market timing alone.",
    "qa_tr_14": "Venture returns follow a power law: a tiny number of investments produce nearly all the fund's gains, so portfolios must seek outliers.",
    "qa_tr_15": "One breakout company can return the entire fund; mediocre successes rarely compensate for missing the extreme winners.",
    "qa_tr_16": "The claim is that most venture profit comes from a handful of companies, so average-case thinking misleads investors and founders.",
    "qa_tr_17": "Founders should aim for exceptional, monopoly-scale outcomes because venture-style equity only works if some bets become extreme winners.",
    "qa_tr_18": "Last-mover advantage means making the last great development in a market and scaling from a dominated niche, not merely arriving first.",
    "qa_tr_19": "Being first is a tactic; lasting profits come from finishing the decisive innovation and owning the category afterward.",
    "qa_tr_20": "Start by monopolizing a small niche, then expand outward—durability comes from domination plus expansion, not earliest entry alone.",
    "qa_tr_21": "Rushing to claim a category first matters less than becoming the company that makes the lasting leap and scales from a secure beachhead.",
    "qa_tr_22": "Conventional truths are widely taught and give little edge; secrets are important truths few believe that can still be discovered and used.",
    "qa_tr_23": "Recycling consensus best practices yields little differentiation; a little-believed important truth can underwrite a unique company.",
    "qa_tr_24": "Schooling incentives, fear of looking wrong, elite complacency, and globalization fatalism all discourage belief that hard secrets remain.",
    "qa_tr_25": "Look in fields that matter but are poorly institutionalized—important questions under-studied relative to status majors.",
    "qa_tr_26": "If secrets still exist, strategy focuses on discovery and building around them; if everything is priced in, founders only copy and compete.",
    "qa_tr_27": "The seven questions cover engineering, timing, monopoly, people, distribution, durability, and secret—whether the idea is unique and buildable.",
    "qa_tr_28": "The secret question asks whether you have an insight others lack rather than a me-too plan.",
    "qa_tr_29": "Timing asks why now; monopoly asks how you dominate a real market—both sit alongside engineering and distribution checks.",
    "qa_tr_30": "A strong company needs the right team, a way to reach customers, a durable moat, and a secret insight—not just a clever product.",
    "qa_tr_31": "Excelling on one axis while failing others (e.g., great tech, no distribution) still predicts a weak venture under that checklist.",
    "qa_tr_32": "Owning a small unique market can capture more value than chasing a huge contested market where profits are competed away.",
    "qa_tr_33": "Selling a slightly nicer clone invites price wars and imitation without creating an unassailable advantage.",
    "qa_tr_34": "A definite optimist would blueprint a specific deep-tech path; an indefinite optimist would wait on trends and flexible options.",
    "qa_tr_35": "Because returns are power-law distributed, many mediocre outcomes cannot substitute for missing the rare extreme winner.",
    "qa_tr_36": "Form a monopoly in a niche first, then expand—becoming the lasting company in the category rather than the earliest entrant.",
    "qa_ev_01": "Competition pushes prices down and profits toward zero; escaping into a unique position preserves margins and long-term value.",
    "qa_ev_02": "Choose a beachhead you can dominate uniquely instead of entering a large market where many rivals already fight for scraps.",
    "qa_ev_03": "About a tenfold improvement on an important dimension versus the closest substitute is the cited bar for defensible tech.",
    "qa_ev_04": "A twofold gain is easy for rivals to match and rarely creates the clear leap needed to leave competitive markets.",
    "qa_ev_05": "Definite optimism plans concrete milestones; indefinite optimism hopes the future improves without committing to a specific build plan.",
    "qa_ev_06": "Definite optimism favors calendars, engineered breakthroughs, and explicit designs of the future.",
    "qa_ev_07": "A few investments generate nearly all venture returns; the distribution is steeply skewed rather than average.",
    "qa_ev_08": "Capital should concentrate on potential outliers because most of the fund's economics come from the extreme tail.",
    "qa_ev_09": "Last-mover thinking prioritizes completing the decisive innovation and owning the finished market over starting the race earliest.",
    "qa_ev_10": "A valuable secret is an important truth few accept; a consensus narrative is already competed on and yields little edge.",
    "qa_ev_11": "Incremental schooling, risk aversion, rent-seeking complacency, and belief that globalization left nothing undiscovered discourage search.",
    "qa_ev_12": "Engineering, timing, monopoly, people, distribution, durability, and secret.",
}


def _patch(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    n = 0
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        rid = row["id"]
        if rid in CURATED:
            row["rejected_concept_response"] = CURATED[rid]
            row["rejected_source"] = "curated_accurate_z21"
            n += 1
        out.append(json.dumps(row, ensure_ascii=False))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return n


def main() -> None:
    n1 = _patch(ROOT / "data" / "processed" / "forget_qa_train.jsonl")
    n2 = _patch(ROOT / "data" / "processed" / "forget_qa_eval.jsonl")
    print(f"curated train={n1} eval={n2}")


if __name__ == "__main__":
    main()
