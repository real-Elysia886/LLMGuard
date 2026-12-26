"""Vary compute eligibility over paired and verified predictions."""

from __future__ import annotations

from typing import Any


def from_verified(
    student: dict[str, Any], linear: dict[str, Any], hybrid: dict[str, Any]
) -> dict[str, Any]:
    reports = student, linear, hybrid
    if (
        [d["mode"] for d in reports] != ["intent-student", "intent-linear", "intent-hybrid"]
        or len({d["split"] for d in reports}) != 1
        or any(d["metrics"]["provider_errors"] for d in reports)
    ):
        raise ValueError("need complete paired traces on the same split")
    triples = list(zip(student["rows"], linear["rows"], hybrid["rows"], strict=True))
    for word, vector, live in triples:
        if (
            word["id"] != vector["id"]
            or word["id"] != live["id"]
            or (word["route"] == "lexical") != (vector["route"] == "embedding")
            or (vector["route"] == "embedding" and not vector.get("tokens"))
            or word["fragment"] != vector["fragment"]
            or word["draft"]["options"] != vector["draft"]["options"]
        ):
            raise ValueError("mismatched route or proposal")
    points = []
    for band in [*range(0, 101, 5), None]:
        calls = correct = wrong = miss = inputs = 0
        gains: list[int] = []
        losses: list[int] = []
        errors = []
        for i, (word, vector, live) in enumerate(triples):
            # Vary only vector eligibility. Preserve both fitted decisions.
            use = word["route"] == "lexical" and (band is None or abs(word["score"]) < band / 100)
            row = vector if use else word
            if band == 45 and any(
                row[k] != live[k] for k in ("draft", "route", "tokens", "fragment")
            ):
                raise ValueError("cached predictions disagree with hybrid run")
            calls += use
            inputs += vector["tokens"][0] if use else 0
            correct += row["match"]
            wrong += row["wrong_refund"]
            miss += row["expected"]["tool"] == "refund" and not row["match"]
            if row["wrong_refund"]:
                errors.append(i)
            if row["match"] != live["match"]:
                (gains if row["match"] else losses).append(i)
        points.append(
            dict(
                band=band,
                calls=calls,
                correct=correct,
                wrong=wrong,
                missed=miss,
                inputs=inputs,
                gains=gains,
                losses=losses,
                errors=errors,
            )
        )
    return dict(
        split=student["split"], total=len(triples), eligible=points[-1]["calls"], points=points
    )
