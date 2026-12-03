"""Example patients for the Streamlit demo: one click fills the whole form.

Each example is a full set of form values, keyed by the widget keys of `app/streamlit_app.py`.
The values only pre-fill the form; the prediction still comes from the model as usual.
"""

from __future__ import annotations

# Widgets whose key is the plain widget key (number and text inputs).
DIRECT_KEYS = (
    "age",
    "days",
    "labs",
    "procedures",
    "medications",
    "diagnoses",
    "outpatient",
    "emergency",
    "inpatient",
    "diag_1",
    "diag_2",
    "diag_3",
)

OTHER_DRUGS = (
    "repaglinide",
    "nateglinide",
    "glimepiride",
    "glipizide",
    "glyburide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "glyburide-metformin",
)

# The form as it opens (the API example), with every other diabetes drug at "No".
START = {
    "age": 72,
    "gender": "Female",
    "admission_type": 1,
    "admission_source": 7,
    "discharge": 1,
    "days": 4,
    "labs": 45,
    "procedures": 1,
    "medications": 14,
    "diagnoses": 8,
    "outpatient": 0,
    "emergency": 1,
    "inpatient": 2,
    "diag_1": "428",
    "diag_2": "250",
    "diag_3": "401",
    "a1c": ">8",
    "glucose": "None",
    "diabetes_med": "Yes",
    "change": "Ch",
    "insulin": "Steady",
    "metformin": "Steady",
    "payer": "MC",
    "specialty": "InternalMedicine",
    **dict.fromkeys(OTHER_DRUGS, "No"),
}

LOWER = {
    **START,
    "age": 45,
    "gender": "Male",
    "admission_type": 3,
    "admission_source": 1,
    "days": 2,
    "labs": 30,
    "procedures": 0,
    "medications": 8,
    "diagnoses": 5,
    "outpatient": 0,
    "emergency": 0,
    "inpatient": 0,
    "diag_1": "250",
    "diag_2": "401",
    "diag_3": "272",
    "a1c": "Norm",
    "change": "No",
    "insulin": "No",
    "payer": "BC",
    "specialty": "Family/GeneralPractice",
}

HIGHER = {
    **START,
    "age": 68,
    "days": 9,
    "labs": 70,
    "procedures": 2,
    "medications": 25,
    "diagnoses": 9,
    "outpatient": 2,
    "emergency": 3,
    "inpatient": 4,
    "diag_1": "428",
    "diag_2": "584",
    "diag_3": "250",
    "insulin": "Up",
}

# (id, values); the label of each one lives in i18n as "example_<id>".
EXAMPLES = (("lower", LOWER), ("start", START), ("higher", HIGHER))


def apply(state, values: dict, langs=("en", "es")) -> None:
    """Write one example into the session state (call it from a button callback).

    Number and text inputs are set directly. Drop-downs keep their value under `value_<key>`
    and their widget under `<key>_<lang>`: the widget of the language in use is set directly
    (dropping it is not enough, the browser keeps showing the old choice) and the other
    language's is dropped, so it reads `value_<key>` when it is drawn.
    """
    current = state.get("lang", "en")
    for key, value in values.items():
        if key in DIRECT_KEYS:
            state[key] = value
            continue
        state[f"value_{key}"] = value
        for lang in langs:
            if lang == current:
                state[f"{key}_{lang}"] = value
            else:
                state.pop(f"{key}_{lang}", None)


def current(state, lang: str) -> dict:
    """The form as it stands: the live widget values, or the opening values for a widget not
    drawn yet."""
    values = {}
    for key, start in START.items():
        if key in DIRECT_KEYS:
            value = state.get(key, start)
            values[key] = value.strip() if isinstance(value, str) else value
        else:
            values[key] = state.get(f"{key}_{lang}", state.get(f"value_{key}", start))
    return values


def active(state, lang: str) -> str | None:
    """Id of the example the form matches exactly, or None once any value has been changed."""
    now = current(state, lang)
    for name, values in EXAMPLES:
        if now == values:
            return name
    return None
