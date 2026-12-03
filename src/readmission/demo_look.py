"""Look of the Streamlit demo: the stylesheet and the risk bar.

Presentation only. Nothing here changes what the model predicts or which data the demo shows;
the bar draws the same three numbers the result already contains (the patient's probability,
the average risk and the high-risk threshold).
"""

from __future__ import annotations

from readmission import i18n

# One stylesheet for both themes: colours that must follow light/dark use the system keywords
# Canvas / CanvasText, which Streamlit switches together with its theme.
CSS = """
<style>
.block-container { padding-top: 2.4rem; max-width: 1240px; }
h1 { font-size: 2.05rem !important; letter-spacing: -0.02em; }
h3 { letter-spacing: -0.01em; }
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
}
[data-testid="stMetricValue"] { font-size: 3rem; font-weight: 700; color: #0D9488; }
[data-testid="stColumn"]:has(#result-anchor), [data-testid="column"]:has(#result-anchor) {
    position: sticky; top: 3.5rem; align-self: flex-start;
}
@media (max-width: 640px) {
    [data-testid="stColumn"]:has(#result-anchor), [data-testid="column"]:has(#result-anchor) {
        position: static;
    }
}
.rbar { position: relative; height: 4.4rem; margin: 0.4rem 0.6rem 0.2rem; }
.rtrack {
    position: absolute; top: 1.7rem; left: 0; right: 0; height: 0.7rem; border-radius: 0.4rem;
    background: linear-gradient(90deg, #34D399 0%, #FBBF24 50%, #F87171 100%);
}
.rtick { position: absolute; top: 1.45rem; width: 2px; height: 1.2rem; background: CanvasText; }
.rlabel {
    position: absolute; transform: translateX(-50%); white-space: nowrap;
    font-size: 0.72rem; line-height: 1.1;
    color: color-mix(in srgb, CanvasText 70%, transparent);
}
.rlabel.up { top: 0; }
.rlabel.down { top: 2.9rem; }
.rdot {
    position: absolute; top: 1.5rem; width: 1.1rem; height: 1.1rem; margin-left: -0.55rem;
    border-radius: 50%; background: CanvasText; border: 3px solid Canvas;
    box-shadow: 0 0 0 1px CanvasText;
}
</style>
"""

ANCHOR = '<div id="result-anchor"></div>'


def risk_bar_html(lang: str, probability: float, baseline: float, threshold: float) -> str:
    """HTML of a bar from 0 to 50% (to 100% if the risk is higher) with three marks:
    the average risk, the high-risk threshold and the patient."""
    text = i18n.TEXT[lang]
    top = 0.5 if probability <= 0.5 else 1.0

    def left(value: float) -> float:
        return round(min(max(value / top, 0.0), 1.0) * 100, 2)

    def pct(value: float) -> str:
        return i18n.decimal(lang, f"{value:.1%}")

    average = f"{text['bar_average']} {pct(baseline)}"
    limit = f"{text['bar_threshold']} {pct(threshold)}"
    description = f"{text['chance']}: {pct(probability)}. {average}. {limit}."
    return (
        f'<div class="rbar" role="img" aria-label="{description}">'
        '<div class="rtrack"></div>'
        f'<div class="rtick" style="left:{left(baseline)}%"></div>'
        f'<span class="rlabel up" style="left:{left(baseline)}%">{average}</span>'
        f'<div class="rtick" style="left:{left(threshold)}%"></div>'
        f'<span class="rlabel down" style="left:{left(threshold)}%">{limit}</span>'
        f'<div class="rdot" style="left:{left(probability)}%"></div>'
        "</div>"
    )
