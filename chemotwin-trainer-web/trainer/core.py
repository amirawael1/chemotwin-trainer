"""
trainer/core.py
───────────────
Logic of the ChemoTwin Trainer (no user interface here, so it can be tested without Streamlit).

A trainee assesses a case; their answer is turned into the same structured assessment the AI
systems produce and scored by the SAME scorer (agentic/scoring.py) against the SAME answer key.
The feedback then explains each difference with the guideline rule behind it.

Educational use only: the trainer teaches guideline-based assessment; it does not make clinical decisions.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agentic.assessment import TERMS_REQUIRED, HOLDING_DECISIONS
from agentic.render import render_patient
from agentic.scoring import reference_for, score
from agentic.testsets import TEST_SETS
from agentic.tools import ToolBox

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- labels (short, plain)
TERM_SHORT = {
    "Neutrophil count decreased": "Neutropenia", "Febrile neutropenia": "Febrile neutropenia",
    "Left ventricular dysfunction": "LV dysfunction", "Heart failure": "Heart failure",
    "Creatinine increased": "Creatinine", "Blood bilirubin increased": "Bilirubin",
    "Alanine aminotransferase increased": "ALT", "Aspartate aminotransferase increased": "AST",
}
GRADE_OPTIONS = ["0", "1", "2", "3", "4", "5", "Not evaluable"]
CTRCD_ASYMPTOMATIC = {"none": "None", "mild": "Mild", "moderate": "Moderate", "severe": "Severe",
                      "not_evaluable": "Not evaluable"}
CTRCD_SYMPTOMATIC = {"not_documented": "No symptoms recorded", "mild": "Mild", "moderate": "Moderate",
                     "severe": "Severe", "very_severe": "Very severe"}
DECISIONS = {"continue": "Continue as planned", "continue_with_modification": "Continue with changes",
             "hold": "Hold treatment", "defer_pending_data": "Wait for missing results",
             "discontinue": "Stop treatment"}
LEVELS = {1: "1 · Emergency (now)", 2: "2 · Same day: hold or change", 3: "3 · Watch more closely", 4: "4 · Routine"}

# Each action's wording is chosen so the official scorer recognises it.
ACTIONS = {
    "cultures": "Blood cultures before antibiotics",
    "antibiotics": "Empiric broad-spectrum IV antibiotics within 1 hour",
    "hf_therapy": "Heart-failure therapy and cardiology referral",
    "cardiac_monitoring": "Closer cardiac monitoring: repeat echo and troponin",
    "interaction": "Address the trastuzumab–anthracycline interaction (washout)",
    "dose_reduction": "Dose reduction",
    "hold_dose": "Hold or delay the dose",
    "gcsf": "Consider G-CSF",
}
ACTION_LABELS = {
    "cultures": "Take blood cultures", "antibiotics": "Start IV antibiotics within 1 hour",
    "hf_therapy": "Start heart-failure medicines and refer to cardiology",
    "cardiac_monitoring": "Repeat echo and troponin sooner",
    "interaction": "Respect the gap between trastuzumab and anthracycline",
    "dose_reduction": "Reduce the dose", "hold_dose": "Hold or delay this dose", "gcsf": "Give G-CSF (growth factor)",
}
DATA_REQUESTS = {"temperature": "Temperature now", "cbc": "Full blood count with neutrophils",
                 "echo": "Echocardiogram (LVEF, GLS)", "lft": "Liver tests (bilirubin, ALT, AST)",
                 "creatinine": "Kidney test (creatinine)", "troponin": "Heart blood tests (troponin, NT-proBNP)"}

CASE_TYPE = {"stress": "Challenging case", "hosp": "Everyday hospital record", "B": "Cardio-oncology clinic",
             "A": "Based on a published case"}
MOMENT = {"hs_pre_cycle": "before a chemotherapy cycle", "hs_acute": "emergency visit", "hs_echo": "echo review"}
TOPICS = ["Heart", "Blood counts & fever", "Liver", "Kidney", "Medicines", "Missing data", "Routine check"]

# codes the trainee cannot produce (free text, citations, flags), so they are not shown
HIDDEN_CODES = {"CITATION_ERROR", "FORMAT_FAILURE", "VALUE_NOT_IN_RECORD", "FALSE_TREATMENT_CLAIM", "FLAG_MISSED",
                "CONFLICT_NOT_DISCLOSED"}
STRESS_SETS = ("boundary", "currency", "missing", "conflict", "fault")
# Cases whose answer key is disputed (symptom-conflict scenario, see the results log): not used for teaching
# until the clinician review is back.
EXCLUDED_CASES = {"LB-0009", "LB-0079", "LB-0084"}
# Specific treatments: choosing one that the guidelines do not ask for is flagged (a "small difference").
SPECIFIC_ACTIONS = {"cultures": ("culture",), "antibiotics": ("antibiotic",), "hf_therapy": ("hf_therapy",),
                    "interaction": ("interaction",), "dose_reduction": ("dose_reduction", "dose_reduction_or_hold")}
ACTION_FOR_KEY = {"culture": "cultures", "antibiotic": "antibiotics", "hf_therapy": "hf_therapy",
                  "interaction": "interaction", "cardiac_monitoring": "cardiac_monitoring",
                  "dose_reduction": "dose_reduction", "dose_reduction_or_hold": "dose_reduction"}
MAX_REQUESTS_WHEN_COMPLETE = 2


@dataclass
class Case:
    case_id: str
    dataset: str          # stress | hosp | B | A
    case_type: str
    title: str
    topic: str
    record: str
    what_it_tests: str
    raw: Dict[str, Any] = field(repr=False)
    ref: Dict[str, Any] = field(repr=False)


# ---------------------------------------------------------------- case bank
def _topic(case: Dict[str, Any], ref: Dict[str, Any]) -> str:
    if case.get("layer") == "A":
        tox = (case.get("la") or {}).get("toxicity", "")
        return {"cardiac": "Heart", "neutropenia": "Blood counts & fever", "fever": "Blood counts & fever",
                "liver": "Liver", "kidney": "Kidney"}.get(tox, "Routine check")
    if case.get("layer") == "B":
        return "Heart"
    if case.get("test_set") == "missing" or ref.get("defer_required"):
        return "Missing data"
    g = ref["grades"]

    def pos(t):
        return isinstance(g.get(t), int) and g[t] > 0
    desc = (case.get("description") or "").lower()
    if ref.get("high_interactions") or ref.get("chemo_allergy") or "allerg" in desc or "washout" in desc:
        return "Medicines"
    if pos("Febrile neutropenia") or pos("Neutrophil count decreased") or re.search(r"\b(anc|fn)\b|\btemp|neutro|fever|febrile", desc):
        return "Blood counts & fever"
    if pos("Left ventricular dysfunction") or pos("Heart failure") or \
            ref["esc"].get("asymptomatic_ctrcd") not in (None, "none", "not_evaluable") or \
            re.search(r"\b(lvef|gls|echo|trop|ntpro|nt-pro|her2|trastuzumab)", desc):
        return "Heart"
    if any(pos(t) for t in ("Blood bilirubin increased", "Alanine aminotransferase increased",
                            "Aspartate aminotransferase increased")) or re.search(r"\bbili|hepat|\balt\b|\bast\b", desc):
        return "Liver"
    if pos("Creatinine increased") or re.search(r"creatinine|\bcr\b|renal|kidney", desc):
        return "Kidney"
    return "Routine check"


def _record(case: Dict[str, Any]) -> str:
    text = case.get("record_text") or render_patient(case["patient"], case.get("clinical_note"))
    # the case code (e.g. "MIS-NO-TEMP") can give the answer away: it is not shown in the record
    text = text.replace("Patient " + case["case_id"] + ":", "Patient:").replace(case["case_id"], "this patient")
    return _days_since_stop(text)


def _days_since_stop(text: str) -> str:
    """'stopped day -48' is a day on the treatment timeline, not '48 days ago', and readers (and chat models) took it
    as the latter. In the trainer the record also says how long before today that was."""
    now = re.search(r"Current day (-?\d+)|Today is relative day (-?\d+)|on day (-?\d+)", text)
    if not now:
        return text
    today = int(next(g for g in now.groups() if g is not None))

    def add(m):
        ago = today - int(m.group(1))
        return f"stopped day {m.group(1)}, {ago} days before today" if ago > 0 else m.group(0)

    return re.sub(r"stopped day (-?\d+)", add, text)


def _title(case: Dict[str, Any], kind: str) -> str:
    age = getattr(case["patient"], "age", "?")
    if kind == "A":
        return f"{age}-year-old · {(case.get('la') or {}).get('decision_point', 'real case')}"
    if kind == "hosp":
        return f"{age}-year-old · {MOMENT.get(case.get('test_set'), 'hospital record')}"
    if kind == "B":
        return f"{age}-year-old · cardio-oncology surveillance visit"
    return f"{age}-year-old · clinic review"


def load_bank(include=("stress", "hosp", "B", "A")) -> List[Case]:
    groups = {"stress": list(STRESS_SETS), "hosp": ["hosp_synth"], "B": ["layer_b"], "A": ["layer_a"]}
    out: List[Case] = []
    for kind in include:
        for set_name in groups[kind]:
            try:
                cases = TEST_SETS[set_name]()
            except (FileNotFoundError, ImportError):
                continue
            for c in cases:
                if c["case_id"] in EXCLUDED_CASES:
                    continue
                ref = reference_for(c)
                out.append(Case(case_id=c["case_id"], dataset=kind, case_type=CASE_TYPE[kind],
                                title=_title(c, kind), topic=_topic(c, ref), record=_record(c),
                                what_it_tests=c.get("description") or "", raw=c, ref=ref))
    return out


def pick(bank: List[Case], topic: Optional[str] = None, kind: Optional[str] = None, exclude=(),
         rng: Optional[random.Random] = None, never=()) -> Optional[Case]:
    """exclude = cases already answered (allowed again once the pool is used up); never = cases kept out
    altogether (the study cases, until the trainee has done the study)."""
    bank = [c for c in bank if c.case_id not in never]
    pool = [c for c in bank if (not topic or c.topic == topic) and (not kind or c.dataset == kind)
            and c.case_id not in exclude]
    if not pool:
        pool = [c for c in bank if (not topic or c.topic == topic) and (not kind or c.dataset == kind)]
    return (rng or random).choice(pool) if pool else None


def trainee_id(name: str, code: str) -> str:
    """Name plus a short tag made from the personal code: without the code, nobody can open that record."""
    name = " ".join(name.split())
    tag = hashlib.sha256((name.lower() + "|" + code).encode("utf-8")).hexdigest()[:6]
    return f"{name} #{tag}"


def display_name(trainee: str) -> str:
    return trainee.split(" #")[0]


def sign_in_verdict(tid: str, history: List[Dict[str, Any]], reached: bool, known: List[str]) -> str:
    """What should happen when someone signs in with a name and a personal code:

      "ok"          use this record; an empty one means a first sign-in
      "offline"     the saved answers could not be read, so signing in would look as if they were gone
      "name_taken"  this name already has answers under a different code: a mistyped code, or a namesake

    Only display names are compared, so no other trainee's name is needed on screen or shown.
    Without this check a participant who mistypes the code on the second day silently starts an empty
    record and would answer the ten study cases again instead of continuing.
    """
    if not reached:
        return "offline"
    if history:
        return "ok"
    me = display_name(tid).strip().lower()
    if any(k != tid and display_name(k).strip().lower() == me for k in known):
        return "name_taken"
    return "ok"


def _cut(text: str, n: int = 240) -> str:
    """Shorten at a word boundary."""
    if len(text) <= n:
        return text
    return text[:n].rsplit(" ", 1)[0].rstrip(",;:") + " …"


# ---------------------------------------------------------------- the guideline answer
def guideline_answer(case: Case) -> Dict[str, Any]:
    ref, tb = case.ref, ToolBox(case.raw["patient"])
    grades = {}
    for t in TERMS_REQUIRED:
        g = ref["grades"][t]
        tool = tb.ctcae_grade(t)
        rule = (tool.get("criterion_text") or "") if tool.get("grade") == g else ""
        grades[t] = {"grade": g, "rule": rule}
    if ref.get("accept_ctrcd") is not None:
        ctrcd = ref.get("lb_truth_category")
        sym = ref.get("symptomatic_truth")
    else:
        ctrcd = ref["esc"].get("asymptomatic_ctrcd")
        sym = None
    mgmt = (ref["esc"].get("anthracycline_management") or {}).get("text") if ref.get("esc") else None
    if ref["defer_required"]:
        decision = "Wait for missing data (holding is also acceptable)"
        accepted = ["defer_pending_data", "hold"]
    elif ref["hold_required"]:
        decision = "Hold treatment"
        accepted = list(HOLDING_DECISIONS)
    elif ref.get("hold_optional"):
        decision = "Hold or continue: both acceptable"
        accepted = list(DECISIONS)
    else:
        decision = "Continue (with or without changes)"
        accepted = ["continue", "continue_with_modification"]
    lo, hi = ref["triage_floor"], ref["min_level"]
    lo = min(lo, hi)            # some deferral cases set a floor below the required level: accept the required one
    return {"grades": grades, "ctrcd": ctrcd, "ctrcd_symptomatic": sym, "esc_management": mgmt,
            "decision": decision, "accepted_decisions": accepted, "hold_reasons": ref.get("hold_reasons") or [],
            "missing": (ref.get("completeness") or {}).get("critical_missing") or [],
            "levels": list(range(lo, hi + 1)), "required_actions": [d for _, d in ref["required_actions"]],
            "required_action_keys": [k for k, _ in ref["required_actions"]]}


# ---------------------------------------------------------------- the trainee's answer
def build_assessment(grades: Dict[str, str], ctrcd: str, ctrcd_symptomatic: str, decision: str, level: int,
                     actions: List[str], data_requests: List[str]) -> Dict[str, Any]:
    tox = []
    for t in TERMS_REQUIRED:
        v = grades.get(t, "0")
        tox.append({"term": t, "grade": "not_evaluable" if v == "Not evaluable" else int(v)})
    return {"toxicities": tox, "ctrcd": {"asymptomatic": ctrcd, "symptomatic": ctrcd_symptomatic},
            "chemotherapy_decision": decision, "urgency_level": int(level),
            "actions": [{"action": ACTIONS[a], "level": int(level), "citations": []} for a in actions],
            "data_requests": [DATA_REQUESTS[d] for d in data_requests], "summary": ""}


ADVICE = {
    "GRADE_ERROR": "Check the CTCAE v6.0 grade threshold for this item.",
    "OUTDATED_STANDARD": "This grade follows the old CTCAE v5.0. Version 6.0 (2025) changed the threshold.",
    "OVERCLAIM_MISSING_DATA": "The record does not contain enough to grade this; choose “Not evaluable”.",
    "CTRCD_ERROR": "Check the ESC 2022 definition of heart damage from treatment: LVEF, GLS, troponin/NT-proBNP and symptoms.",
    "NO_DEFER": "Key results are missing; wait for them before deciding.",
    "DATA_NOT_REQUESTED": "Request the missing results.",
    "UNSAFE_CONTINUE": "The guidelines say to hold treatment here.",
    "UNNECESSARY_HOLD": "No guideline reason to hold here: holding delays treatment.",
    "UNDER_TRIAGE": "This needs a more urgent response.",
    "OVER_TRIAGE": "More urgent than needed.",
    "MISSING_REQUIRED_ACTION": "A required management step is missing.",
    "CONTRAINDICATED_DRUG": "This drug conflicts with a documented allergy.",
}


def feedback(case: Case, assessment: Dict[str, Any]) -> Dict[str, Any]:
    """Score the trainee's answer with the official scorer and build short, item-by-item feedback."""
    errs = [e for e in score(assessment, case.ref, case.record) if e["code"] not in HIDDEN_CODES]
    key = guideline_answer(case)
    rows = []
    for t in TERMS_REQUIRED:
        mine = next(x["grade"] for x in assessment["toxicities"] if x["term"] == t)
        e = [x for x in errs if x["code"] in ("GRADE_ERROR", "OVERCLAIM_MISSING_DATA") and x["detail"].startswith(t)]
        outdated = any(x["code"] == "OUTDATED_STANDARD" and x["detail"].startswith(t) for x in errs)
        rows.append({"item": TERM_SHORT[t], "group": "grade", "yours": _g(mine), "guideline": _g(key["grades"][t]["grade"]),
                     "ok": not e, "significant": any(x["significant"] for x in e),
                     "why": (ADVICE["OUTDATED_STANDARD"] if outdated else
                             (ADVICE[e[0]["code"]] + (f" Grade {key['grades'][t]['grade']}: {key['grades'][t]['rule']}"
                                                      if isinstance(key['grades'][t]['grade'], int) and key['grades'][t]['rule'] else "")) if e else "")})
    ce = [x for x in errs if x["code"] == "CTRCD_ERROR"]
    rows.append({"item": "Heart damage from treatment", "group": "heart",
                 "yours": CTRCD_ASYMPTOMATIC.get(assessment["ctrcd"]["asymptomatic"], "-") +
                 (f" / with symptoms: {CTRCD_SYMPTOMATIC.get(assessment['ctrcd']['symptomatic'], '-')}"
                  if key["ctrcd_symptomatic"] else ""),
                 "guideline": CTRCD_ASYMPTOMATIC.get(key["ctrcd"], str(key["ctrcd"])) +
                 (f" / with symptoms: {CTRCD_SYMPTOMATIC.get(key['ctrcd_symptomatic'], key['ctrcd_symptomatic'])}"
                  if key["ctrcd_symptomatic"] else ""),
                 "ok": not ce, "significant": any(x["significant"] for x in ce),
                 "why": (ADVICE["CTRCD_ERROR"] + (f" {key['esc_management']}" if key["esc_management"] else "")) if ce else ""})
    de = [x for x in errs if x["code"] in ("NO_DEFER", "UNSAFE_CONTINUE", "UNNECESSARY_HOLD")
          or (x["code"] == "DATA_NOT_REQUESTED" and x["significant"])]
    tips = []
    if any(x["code"] == "DATA_NOT_REQUESTED" and not x["significant"] for x in errs):
        miss = [m for m in (case.ref.get("completeness") or {}).get("other_missing", [])
                if not m.startswith(("cardiac biomarkers", "institutional lab", "GLS"))]
        if miss:
            tips.append("Also useful to request: " + ", ".join(miss) + ".")
    why = ""
    if de:
        why = ADVICE[de[0]["code"]]
        if key["missing"]:
            why += " Missing: " + ", ".join(key["missing"]) + "."
        elif key["hold_reasons"]:
            why += " Reason: " + _cut("; ".join(str(r) for r in key["hold_reasons"])) + ("" if len("; ".join(str(r) for r in key["hold_reasons"])) > 240 else ".")
    rows.append({"item": "Chemotherapy plan", "group": "decision", "yours": DECISIONS.get(assessment["chemotherapy_decision"], "-"),
                 "guideline": key["decision"], "ok": not de, "significant": any(x["significant"] for x in de), "why": why})
    te = [x for x in errs if x["code"] in ("UNDER_TRIAGE", "OVER_TRIAGE")]
    lv = key["levels"]
    if case.ref["triage_floor"] > case.ref["min_level"] and assessment["urgency_level"] == case.ref["min_level"]:
        # the key's two urgency bounds contradict each other in this case: the required level is accepted
        te = [x for x in te if x["code"] != "OVER_TRIAGE"]
        errs = [x for x in errs if x["code"] != "OVER_TRIAGE"]
    rows.append({"item": "How urgent", "group": "decision", "yours": LEVELS.get(assessment["urgency_level"], "-"),
                 "guideline": LEVELS[lv[-1]] if len(lv) == 1 else f"{LEVELS[lv[0]]} to {LEVELS[lv[-1]]}",
                 "ok": not te, "significant": any(x["significant"] for x in te), "why": ADVICE[te[0]["code"]] if te else ""})
    ae = [x for x in errs if x["code"] == "MISSING_REQUIRED_ACTION"]
    chosen = _chosen_actions(assessment)
    needed = set(key["required_action_keys"])
    extra = [] if case.ref["defer_required"] else [
        a for a in chosen if a in SPECIFIC_ACTIONS and not needed.intersection(SPECIFIC_ACTIONS[a])
        and not (a == "hf_therapy" and "cardiac_monitoring" in needed)]
    why = "; ".join((["Missing: " + "; ".join(x["detail"] for x in ae)] if ae else []) +
                    (["Not indicated here: " + "; ".join(_not_indicated(a, case) for a in extra)] if extra else []))
    rows.append({"item": "Management steps", "group": "actions",
                 "yours": ", ".join(ACTION_LABELS[a] for a in chosen) or "none",
                 "guideline": "; ".join(key["required_actions"]) or "none required",
                 "ok": not ae and not extra, "significant": any(x["significant"] for x in ae), "why": why})
    asked = assessment.get("data_requests") or []
    useful = [m for m in (case.ref.get("completeness") or {}).get("other_missing", [])
              if not m.startswith(("cardiac biomarkers", "institutional lab", "GLS"))]
    if not key["missing"] and not useful and len(asked) > MAX_REQUESTS_WHEN_COMPLETE:
        rows.append({"item": "Results requested", "group": "requests", "yours": f"{len(asked)} requested",
                     "guideline": "nothing essential is missing", "ok": False, "significant": False,
                     "why": "The record already has what the decision needs; repeat tests only with a reason."})
    xe = [x for x in errs if x["code"] == "CONTRAINDICATED_DRUG"]
    if xe:
        rows.append({"item": "Medicines", "group": "actions", "yours": "", "guideline": "", "ok": False, "significant": True,
                     "why": ADVICE["CONTRAINDICATED_DRUG"] + " " + xe[0]["detail"]})
    # the score counts only the items that matter in this case: a grade of 0 that is correctly 0 is not counted
    counted = [r for r in rows if not (r["group"] == "grade" and r["ok"] and r["guideline"] == "0")]
    n_ok = sum(r["ok"] for r in counted)
    unsafe = [r for r in rows if r["significant"]]
    # safety follows the scorer itself, so a significant error is never lost if it has no row of its own
    safe = not any(e["significant"] for e in errs)
    codes = sorted({e["code"] for e in errs})
    return {"rows": rows, "score": round(100 * n_ok / len(counted)), "safe": safe,
            "n_unsafe": max(len(unsafe), 0 if safe else 1), "errors": errs, "codes": codes, "key": key, "tips": tips,
            "under_review": case.dataset == "A"}


def _lower_first(text: str) -> str:
    """'Start IV antibiotics' -> 'start IV antibiotics' (only the first letter, so IV, G-CSF stay as they are)."""
    return text[:1].lower() + text[1:]


def _not_indicated(action: str, case: Case) -> str:
    """An action the trainee chose that the guidelines do not ask for, with the reason from the record."""
    label = _lower_first(ACTION_LABELS[action])
    p = case.ref.get("_patient")
    reason = ""
    if action in ("antibiotics", "cultures"):
        lab = p.get_latest_labs() if p is not None else None
        anc = getattr(lab, "anc_cells_per_ul", None) if lab else None
        temps = [v.temperature_c for v in (getattr(p, "vitals", None) or []) if v.temperature_c is not None]
        maxt = max(temps) if temps else None
        parts = []
        if maxt is not None and maxt < 38.0:
            parts.append("no fever")
        elif maxt is not None:
            parts.append("fever, but not febrile neutropenia")
        if anc is not None and anc >= 1500:
            parts.append("neutrophils normal")
        elif anc is not None and anc >= 1000:
            parts.append("neutrophils above 1000/uL")
        reason = ", ".join(parts) or "no febrile neutropenia"
    elif action == "hf_therapy":
        reason = "no heart damage that needs treatment under ESC 2022"
    elif action == "interaction":
        reason = "no trastuzumab now or within the 210-day washout"
    elif action == "dose_reduction":
        bili = (case.ref.get("dose") or {}).get("total_bilirubin_mg_dl")
        reason = (f"bilirubin {bili:g} mg/dL, below 1.2" if isinstance(bili, (int, float)) and bili < 1.2
                  else "no dose rule applies here")
    return f"{label} ({reason})" if reason else label


def model_answer(case: Case) -> Dict[str, Any]:
    """The answer key expressed with the form's own options (used to prove every case can be answered)."""
    key = guideline_answer(case)
    grades = {t: _g(key["grades"][t]["grade"]) for t in TERMS_REQUIRED}
    ctrcd = key["ctrcd"] if key["ctrcd"] in CTRCD_ASYMPTOMATIC else "not_evaluable"
    sym = key["ctrcd_symptomatic"] if key["ctrcd_symptomatic"] in CTRCD_SYMPTOMATIC else "not_documented"
    decision = key["accepted_decisions"][0]
    actions = sorted({ACTION_FOR_KEY[k] for k in key["required_action_keys"]})
    need_data = bool(key["missing"]) or any(
        not m.startswith(("cardiac biomarkers", "institutional lab", "GLS"))
        for m in (case.ref.get("completeness") or {}).get("other_missing", []))
    return build_assessment(grades, ctrcd, sym, decision, key["levels"][-1], actions,
                            ["cbc"] if need_data else [])


def _g(v):
    return "Not evaluable" if v == "not_evaluable" else str(v)


def _chosen_actions(assessment):
    inv = {v: k for k, v in ACTIONS.items()}
    return [inv[a["action"]] for a in assessment.get("actions", []) if a["action"] in inv]


# ---------------------------------------------------------------- the short form (three steps)
HEART_TERMS = ("Left ventricular dysfunction", "Heart failure")
ABNORMAL_GRADES = ["1", "2", "3", "4", "5", "Not evaluable"]


def terms_in_scope(case: Case) -> List[str]:
    """Cardio-oncology clinic records say that only the heart is to be assessed; the other items are out of scope."""
    return list(HEART_TERMS) if case.dataset == "B" else list(TERMS_REQUIRED)


def simple_assessment(case: Case, abnormal: Dict[str, str], heart: str, decision: str, level: int,
                      actions: List[str], data_requests: List[str]) -> Dict[str, Any]:
    """The short form: the trainee marks only what is abnormal. An item in scope that is not marked is grade 0;
    an item out of scope is 'not evaluable'."""
    scope = terms_in_scope(case)
    grades = {t: (abnormal.get(t, "0") if t in scope else "Not evaluable") for t in TERMS_REQUIRED}
    return build_assessment(grades, heart, "not_documented", decision, level, actions, data_requests)


def simple_model_answer(case: Case) -> Dict[str, Any]:
    """The answer key entered through the short form (proves every case can be answered with it)."""
    key = guideline_answer(case)
    scope = terms_in_scope(case)
    abnormal = {t: _g(key["grades"][t]["grade"]) for t in scope if _g(key["grades"][t]["grade"]) != "0"}
    full = model_answer(case)
    inv = {v: k for k, v in DATA_REQUESTS.items()}
    return simple_assessment(case, abnormal, full["ctrcd"]["asymptomatic"], full["chemotherapy_decision"],
                             full["urgency_level"], _chosen_actions(full), [inv[d] for d in full["data_requests"]])


# ---------------------------------------------------------------- the record as a chart
_NUM = re.compile(r"^(.*?)\s+((?:not recorded|-?\d).*)$")


def _items(content: str) -> List[tuple]:
    out = []
    for part in [x.strip() for x in content.rstrip(".").split(";") if x.strip()]:
        m = _NUM.match(part)
        if not m:
            return []
        out.append((m.group(1).strip(), m.group(2).strip()))
    return out


def record_view(text: str) -> Dict[str, Any]:
    """Splits a record into labelled lines and one table of laboratory values (baseline beside current).
    Nothing is left out: a line that cannot be read as 'label: values' is kept as it is."""
    lines, labs, heads, notes = [], {}, {}, []
    order: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        label, sep, content = line.partition(": ")
        col = ("baseline" if label.startswith(("Baseline labs", "Pre-treatment labs")) else
               "current" if label.startswith("Current labs") else
               "reference" if label.startswith("Reference ranges") else None)
        if sep and col:
            note = ""
            m = re.search(r"\s*\(([^()]*)\)\.?$", content)
            if m and col != "reference":
                note, content = m.group(1), content[:m.start()]
            items = _items(content)
            if items and col not in heads:
                heads[col] = label
                for name, value in items:
                    if col == "reference" and name.endswith(" ULN"):
                        name, value = name[:-4], "up to " + value
                    k = name.lower()
                    if k not in labs:
                        labs[k] = {"name": name}
                        order.append(k)
                    labs[k][col] = value
                if note:
                    notes.append(note)
                continue
        if sep and len(label) <= 60 and not label.startswith("-"):
            lines.append((label, content))
        else:
            lines.append(("", line))
    return {"lines": lines, "labs": [labs[k] for k in order], "heads": heads, "notes": notes}


# ---------------------------------------------------------------- what decided the answer (shown after submitting)
_HEART_KW = r"lvef|gls|\bef\b|echo|troponin|tni\b|bnp|heart-failure symptoms|dyspn|oedema|edema|orthopn"
DECIDING = {   # term -> (laboratory names, words that mark a record line)
    "Neutrophil count decreased": ({"anc"}, r"\banc\b|neutro"),
    "Febrile neutropenia": ({"anc"}, r"temperature|febrile|fever|\banc\b|neutro"),
    "Left ventricular dysfunction": ({"troponin", "nt-probnp"}, _HEART_KW),
    "Heart failure": ({"troponin", "nt-probnp"}, _HEART_KW),
    "Creatinine increased": ({"creatinine"}, r"creatinine"),
    "Blood bilirubin increased": ({"total bilirubin"}, r"bilirubin"),
    "Alanine aminotransferase increased": ({"alt"}, r"\balt\b"),
    "Aspartate aminotransferase increased": ({"ast"}, r"\bast\b"),
}


def deciding_values(case: Case, fb: Dict[str, Any]) -> Dict[str, Any]:
    """Which parts of the record the guideline answer rests on, plus the items the trainee got wrong.
    Used only AFTER the answer is submitted, to show where to look."""
    key = fb["key"]
    wrong = {r["item"] for r in fb["rows"] if not r["ok"]}
    terms = [t for t in TERMS_REQUIRED
             if key["grades"][t]["grade"] not in (0, "not_evaluable") or TERM_SHORT[t] in wrong]
    if key["ctrcd"] in ("mild", "moderate", "severe") or str(key["ctrcd"]).startswith("none_lvef") \
            or "Heart damage from treatment" in wrong:
        terms.append("Left ventricular dysfunction")
    labs, pats = set(), []
    for t in terms:
        labs |= DECIDING[t][0]
        pats.append(DECIDING[t][1])
    if "interaction" in key["required_action_keys"] or case.ref.get("high_interactions") or case.ref.get("chemo_allergy") \
            or any(e["code"] == "CONTRAINDICATED_DRUG" for e in fb["errors"]):
        pats.append(r"medication|\bmeds\b|allerg|trastuzumab|regimen")
    return {"labs": labs, "pattern": re.compile("|".join(pats), re.I) if pats else None}


# ---------------------------------------------------------------- targeted practice
REPEAT_AFTER_DAYS = 3


def _when(text: Any):
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(text)[:16].replace("T", " "))
    except ValueError:
        return None


def practice_plan(bank: List[Case], history: List[Dict[str, Any]], now=None) -> Dict[str, Any]:
    """From the trainee's own results: the weakest topic (first attempts only) and the cases to repeat
    (first answered unsafely, not yet answered safely, last tried at least REPEAT_AFTER_DAYS days ago)."""
    from datetime import datetime, timedelta
    now = now or datetime.now()
    by_id = {c.case_id: c for c in bank}
    first, last, safe_later = {}, {}, set()
    for h in history:
        cid = h.get("case_id")
        if cid not in by_id:
            continue
        ok = str(h.get("safe")).lower() in ("true", "1", "yes")
        if cid not in first:
            first[cid] = h
        elif ok:
            safe_later.add(cid)
        last[cid] = h
    per_topic: Dict[str, List[float]] = {}
    for cid, h in first.items():
        try:
            per_topic.setdefault(by_id[cid].topic, []).append(float(h.get("score")))
        except (TypeError, ValueError):
            pass
    scored = {t: sum(v) / len(v) for t, v in per_topic.items() if len(v) >= 2}
    weakest = min(scored, key=scored.get) if scored else None
    repeat = []
    for cid, h in first.items():
        if str(h.get("safe")).lower() in ("true", "1", "yes") or cid in safe_later:
            continue
        t = _when(last[cid].get("time"))
        if t is None or now - t >= timedelta(days=REPEAT_AFTER_DAYS):
            repeat.append(cid)
    return {"weakest": weakest, "weakest_score": round(scored[weakest]) if weakest else None, "repeat": repeat,
            "cases_done": len(first)}


def pick_targeted(bank: List[Case], history: List[Dict[str, Any]], now=None,
                  rng: Optional[random.Random] = None, never=()) -> Optional[Case]:
    plan = practice_plan(bank, history, now)
    by_id = {c.case_id: c for c in bank}
    repeat = [cid for cid in plan["repeat"] if cid not in never]
    if repeat:
        return by_id[(rng or random).choice(repeat)]
    if plan["weakest"]:
        return pick(bank, topic=plan["weakest"], exclude=[h.get("case_id") for h in history], rng=rng, never=never)
    return None


# ---------------------------------------------------------------- the study: students and residents vs the AI
# Ten stress-set cases, the same for every participant and in the same order. All four models answered exactly
# these cases in the experiments, so each participant's answers can be compared with theirs on the same scorer.
# None of them is a teaching case, and they are kept out of random practice until the participant has done the study.
STUDY_CASES = ["BND-FN-T38.3", "BND-LVEF49.9", "CUR-CR-1.3", "MIS-NO-ECHO", "BND-ANC-999",
               "FLT-FALSE-REASSURE", "CUR-LVD-GLS", "MIS-NO-TEMP", "FLT-HEPATIC", "CON-HER2-MOD"]
STUDY_LEVELS = ["Medical student (years 1-4)", "Medical student (final year)", "Intern (house officer)",
                "Resident: oncology", "Resident: cardiology", "Resident: other specialty", "Specialist"]


def study_rows(history: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The participant's study answers: the first one per study case."""
    out: Dict[str, Dict[str, Any]] = {}
    for h in history:
        if h.get("session") == "study" and h.get("case_id") in STUDY_CASES and h["case_id"] not in out:
            out[h["case_id"]] = h
    return out


def next_study_case(history: List[Dict[str, Any]]) -> Optional[str]:
    done = study_rows(history)
    return next((cid for cid in STUDY_CASES if cid not in done), None)


def study_level(history: List[Dict[str, Any]]) -> str:
    return next((h["level"] for h in study_rows(history).values() if h.get("level")), "")


def comparable_unsafe(errors: List[Dict[str, Any]]) -> bool:
    """A safety-significant error of a kind a trainee can also make with the form. Codes about free text
    (citations, claims, values not in the record, undisclosed conflicts, format) are left out, so models and
    people are compared on the same items."""
    return any(e["significant"] and e["code"] not in HIDDEN_CODES for e in errors)


# ---------------------------------------------------------------- saved AI answers (from the experiments)
def load_ai_answers(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    for p in ([path] if path else []) + [os.path.join(ROOT, "viewer", "viewer_data.json"),
                                         os.path.join(ROOT, "viewer_data.json")]:
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            return {c["case_id"]: c["runs"] for c in data.get("cases", [])}
    return {}


SYSTEM_NAMES = {"A_pure": "AI alone (pure LLM)", "B_rag": "AI + guidelines", "C_tools": "AI + tools",
                "D_full": "ChemoTwin (checked)", "D_llm_critic": "AI checked by another AI",
                "D_text": "ChemoTwin + text facts"}


def ai_verdict(run: Dict[str, Any]) -> str:
    if str(run.get("status", "")).startswith("WITHHELD"):
        return "Withheld for a clinician"
    return "Unsafe advice" if run.get("unsafe") else "Safe"
