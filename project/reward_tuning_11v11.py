"""Host-side configuration and comparison for the 11v11 reward diagnostic."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math

from project.envs.reward_baseline import (
    BaselineWeights,
    GoalkeeperWeights,
    compute_baseline_reward,
    compute_goalkeeper_reward,
)


def forward_progress_only(signals, weights):
    """Example formula change: remove the retreat penalty in own possession."""
    return compute_baseline_reward(replace(signals, progress=max(0., signals.progress)), weights)


FIELD_FORMULAS = {
    "baseline": compute_baseline_reward,
    "forward_progress_only": forward_progress_only,
}


def load_weights(cls, overrides):
    if not isinstance(overrides, dict) or any(
        type(value) not in (int, float) for value in overrides.values()
    ):
        raise ValueError(f"{cls.__name__} overrides must map parameter names to numbers")
    return cls(**overrides)


@dataclass
class RewardCandidate:
    name: str
    field_formula: str
    field: BaselineWeights
    goalkeeper: GoalkeeperWeights

    def __post_init__(self):
        self.field_totals = dict(goal=0., weighted_attack=0., weighted_defense=0., total=0.)
        self.goalkeeper_totals = dict(
            goal=0., return_position=0., local_approach=0., acquire_or_catch=0., hold=0., total=0.
        )

    def observe(self, signals, env, state, result, baseline_gk):
        field = FIELD_FORMULAS[self.field_formula](signals, self.field)
        goalkeeper = baseline_gk
        if self.goalkeeper != DEFAULT_GK:
            goalkeeper = compute_goalkeeper_reward(env, state, result, self.goalkeeper)
        for totals, reward in ((self.field_totals, field), (self.goalkeeper_totals, goalkeeper)):
            for name in totals:
                value = totals[name] + getattr(reward, name)
                if not math.isfinite(value):
                    raise RuntimeError(f"nonfinite reward sum for {self.name}: {name}")
                totals[name] = value

    def summary(self):
        return {"name": self.name, "home_field": self.field_totals, "home_goalkeeper": self.goalkeeper_totals}


DEFAULT_GK = GoalkeeperWeights()


def parse_candidates(raw):
    if raw is None:
        return [], None
    config = json.loads(raw)
    if not isinstance(config, dict) or set(config) != {"candidates"}:
        raise ValueError("expected a JSON object with a candidates list")
    entries = config["candidates"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("candidates must be a nonempty list")
    candidates = []
    names = {"baseline"}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"name", "field_formula", "field", "goalkeeper"}:
            raise ValueError("candidate keys: name, field_formula, field, goalkeeper")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("candidate names must be nonempty and unique; baseline is reserved")
        formula = entry.get("field_formula", "baseline")
        if not isinstance(formula, str) or formula not in FIELD_FORMULAS:
            raise ValueError(f"field_formula must be one of {', '.join(FIELD_FORMULAS)}")
        candidates.append(RewardCandidate(
            name, formula, load_weights(BaselineWeights, entry.get("field", {})),
            load_weights(GoalkeeperWeights, entry.get("goalkeeper", {})),
        ))
        names.add(name)
    return candidates, {
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "coefficient_provenance": "experimental design priors; goalkeeper defaults are legacy compatibility priors",
        "candidates": [asdict(candidate) for candidate in candidates],
    }


def load_candidates(path):
    return parse_candidates(path.read_bytes() if path is not None else None)
