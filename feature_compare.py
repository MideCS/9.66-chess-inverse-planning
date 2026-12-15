"""Compare compact, one-feature-per-concept goal definitions (see feature_study.py)."""
import json
from feature_study import load, score

data = load() if __name__ == "__main__" else None
BASE = {"shared": {"loses": 1},
        "attack": {"check": 1, "captures_gain": 1, "threat_gain": 1},
        "defend": {"restore": 1, "safety_gain": 1},
        "position": {"develop": 1, "castle": 1, "pawn_push": 1, "mobility": 1}}


def variant(**changes):
    c = {k: dict(v) for k, v in BASE.items()}
    for key, val in changes.items():
        goal, feat = key.split("__")
        if val is None:
            c[goal].pop(feat)
        else:
            c[goal][feat] = val
    return c


VARIANTS = {
    "BASE (10 features)": BASE,
    "+ attack.king_zone": variant(attack__king_zone=1),
    "threats instead of threat_gain": variant(attack__threat_gain=None, attack__threats=1),
    "+ defend.defends": variant(defend__defends=1),
    "+ defend.king_safety": variant(defend__king_safety=1),
    "+ position.center": variant(position__center=1),
    "+ position.open_file": variant(position__open_file=1),
    "+ position.passed": variant(position__passed=1),
    "+ position.quiet": variant(position__quiet=1),
    "- attack.check": variant(attack__check=None),
    "- attack.threat_gain": variant(attack__threat_gain=None),
    "- defend.restore": variant(defend__restore=None),
    "- position.develop": variant(position__develop=None),
    "- position.castle": variant(position__castle=None),
    "- position.pawn_push": variant(position__pawn_push=None),
    "- position.mobility": variant(position__mobility=None),
    "- shared.loses": variant(shared__loses=None),
    "captures (no restore split)": variant(attack__captures_gain=None, attack__captures=1, defend__restore=None),
}
out = {}
n = {g: len(data[g][2]) for g in data}
for name, cfg in VARIANTS.items():
    r = score(cfg, data)
    pooled = sum(r[g]["agree"] * n[g] for g in data)
    out[name] = {"pooled_agree": pooled / sum(n.values()), **r}
    print(f"{name:32s} pooled agree {pooled:5.0f}/{sum(n.values())} ({pooled / sum(n.values()):.0%})  "
          f"mide {r['mide']['agree']:.0%} nll {r['mide']['nll']:.3f}  opera {r['opera']['agree']:.0%} nll {r['opera']['nll']:.3f}  "
          f"recall A/D/P mide {r['mide']['recall']}", flush=True)
json.dump(out, open("results/feature_compare.json", "w"), indent=1)
