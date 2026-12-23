"""Shared input schema and validation for training, API and dashboard."""
from math import isfinite
from numbers import Real

COMMON_FIELDS = {
    "studytime": {"label": "Weekly study time", "type": "int", "allowed": [1, 2, 3, 4],
                  "options": {"1": "Under 2 hours", "2": "2–5 hours", "3": "5–10 hours", "4": "Over 10 hours"}, "default": 2},
    "failures": {"label": "Past class failures", "type": "int", "allowed": [0, 1, 2, 3],
                 "options": {"0": "None", "1": "1", "2": "2", "3": "3 or more"}, "default": 0},
    "schoolsup": {"label": "Extra school support", "type": "category", "allowed": ["yes", "no"], "default": "no"},
    "famsup": {"label": "Family educational support", "type": "category", "allowed": ["yes", "no"], "default": "yes"},
    "paid": {"label": "Extra paid math classes", "type": "category", "allowed": ["yes", "no"], "default": "no"},
    "activities": {"label": "Extracurricular activities", "type": "category", "allowed": ["yes", "no"], "default": "yes"},
    "internet": {"label": "Home internet access", "type": "category", "allowed": ["yes", "no"], "default": "yes"},
    "traveltime": {"label": "Travel time to school", "type": "int", "allowed": [1, 2, 3, 4],
                   "options": {"1": "Under 15 minutes", "2": "15–30 minutes", "3": "30–60 minutes", "4": "Over 60 minutes"}, "default": 1},
}
GRADE_FIELDS = {
    "G1": {"label": "First period grade", "type": "int", "min": 0, "max": 20, "default": 13},
    "G2": {"label": "Second period grade", "type": "int", "min": 0, "max": 20, "default": 14},
}
MODES = {"early": "Study profile", "grades": "With previous grades"}


def fields_for(mode):
    if mode not in MODES:
        raise ValueError("Choose either early or grades mode.")
    return {**COMMON_FIELDS, **(GRADE_FIELDS if mode == "grades" else {})}


def validate(values, mode, *, csv=False):
    if not isinstance(values, dict):
        raise ValueError("Student inputs must be an object.")
    clean = {}
    for name, spec in fields_for(mode).items():
        if name not in values or values[name] is None or values[name] == "":
            raise ValueError(f'{spec["label"]} is required.')
        v = values[name]
        if spec["type"] == "int":
            if csv:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f'{spec["label"]} must be a whole number.') from None
            if isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or int(v) != v:
                raise ValueError(f'{spec["label"]} must be a whole number.')
            v = int(v)
            if "allowed" in spec and v not in spec["allowed"]:
                raise ValueError(f'{spec["label"]} is outside the allowed options.')
            if "min" in spec and not spec["min"] <= v <= spec["max"]:
                raise ValueError(f'{spec["label"]} must be between {spec["min"]} and {spec["max"]}.')
        elif not isinstance(v, str) or v not in spec["allowed"]:
            raise ValueError(f'{spec["label"]} must be yes or no.')
        clean[name] = v
    return clean
