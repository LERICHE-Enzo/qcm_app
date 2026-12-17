"""Style et composants partagés.

Le CSS s'appuie sur les classes `st-key-<clé>` (API officielle : st.container(key=...))
et sur des couleurs translucides, pour rester lisible en clair comme en sombre.
"""
from typing import Callable, List, Optional

import streamlit as st

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

CSS = """
<style>
:root { --acc: #5b5bd6; --acc-soft: rgba(91,91,214,.12); --line: rgba(128,128,140,.25);
        --ok: #1a9d5b; --ok-soft: rgba(26,157,91,.11); --ko: #d9483b; --ko-soft: rgba(217,72,59,.10); }
.block-container { max-width: 860px; padding-top: 2.6rem; padding-bottom: 5rem; }

button[kind^="primary"] { background: var(--acc) !important; border-color: var(--acc) !important; color: #fff !important; }
button[kind^="primary"]:hover { filter: brightness(1.1); }
button[kind^="primary"]:disabled { opacity: .4; }
button[kind^="secondary"]:hover:not(:disabled) { border-color: var(--acc) !important; color: inherit !important; }
button[kind="tertiary"]:hover:not(:disabled), button[kind="tertiary"]:hover:not(:disabled) * { color: var(--acc) !important; }
button[kind$="Active"] { background: var(--acc-soft) !important; border-color: var(--acc) !important; color: inherit !important; }
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button { border-radius: 10px; }

.st-key-topbar { border-bottom: 1px solid var(--line); padding-bottom: .6rem; margin-bottom: .6rem; }
.brand { font-weight: 650; letter-spacing: -.01em; padding-top: .45rem; }
.brand span { color: var(--acc); }
.eyebrow { font-size: .75rem; letter-spacing: .09em; text-transform: uppercase; opacity: .6; margin-top: .6rem; }
.muted { opacity: .65; font-size: .88rem; }

[class*="st-key-card-"] { border: 1px solid var(--line); border-radius: 16px; padding: 1.1rem 1.25rem; }

.bar { height: 6px; border-radius: 99px; background: var(--line); overflow: hidden; margin: .1rem 0 .4rem; }
.bar i { display: block; height: 100%; background: var(--acc); border-radius: 99px; transition: width .25s; }

.st-key-qtext p { font-size: 1.22rem; line-height: 1.6; font-weight: 500; }
.st-key-qtext { margin: .4rem 0 .6rem; }

[class*="st-key-choice-"] button { width: 100%; justify-content: flex-start; text-align: left;
    padding: .8rem 1rem; min-height: 3.2rem; border-radius: 12px; height: auto; }
[class*="st-key-choice-"] button > div { justify-content: flex-start; text-align: left; }
[class*="st-key-choice-"] button p { text-align: left; font-size: 1rem; line-height: 1.5; }
[class*="st-key-choice-on-"] button { background: var(--acc-soft) !important; border: 1.5px solid var(--acc) !important;
    color: inherit !important; box-shadow: inset 3px 0 0 var(--acc); }

[class*="st-key-ans-"] { border-radius: 12px; padding: .65rem 1rem .75rem; border: 1px solid var(--line); gap: .15rem; }
[class*="st-key-ans-ok-"] { background: var(--ok-soft); border: 1.5px solid var(--ok); box-shadow: inset 4px 0 0 var(--ok); }
[class*="st-key-ans-miss-"] { border: 1.5px dashed var(--ok); }
[class*="st-key-ans-bad-"] { background: var(--ko-soft); border: 1.5px solid var(--ko); box-shadow: inset 4px 0 0 var(--ko); }
[class*="st-key-ans-idle-"] { opacity: .7; }
.tag { font-size: .7rem; letter-spacing: .07em; text-transform: uppercase; font-weight: 650; }
.tag.ok, .tag.miss { color: var(--ok); } .tag.bad { color: var(--ko); }

.verdict { border-radius: 12px; padding: .65rem 1rem; font-weight: 600; margin-top: .4rem; }
.verdict.ok { background: var(--ok-soft); color: var(--ok); }
.verdict.bad { background: var(--ko-soft); color: var(--ko); }
[class*="st-key-explain-"] { background: var(--acc-soft); border-radius: 12px; padding: .8rem 1rem; }

.score { text-align: center; padding: .6rem 0 .2rem; }
.score b { font-size: 4rem; line-height: 1.1; letter-spacing: -.03em; color: var(--acc); }
.score div { opacity: .7; }
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def go(**params: str) -> None:
    st.query_params.from_dict(params)


def topbar() -> None:
    with st.container(key="topbar"):
        a, b, c = st.columns([5, 1.5, 1.7], vertical_alignment="center")
        a.html('<div class="brand">Révise tes QCM<span>.</span></div>')
        b.button("Matières", icon=":material/school:", type="tertiary", on_click=go, key="nav_home")
        c.button("Historique", icon=":material/history:", type="tertiary", on_click=go,
                 kwargs={"view": "historique"}, key="nav_history")


def eyebrow(text: str) -> None:
    st.caption(text.upper())


def progress(done: int, total: int) -> None:
    pct = 100 * done / total if total else 0
    st.html(f'<div class="bar"><i style="width:{pct:.1f}%"></i></div>')


def choice_buttons(uid: str, choices: List[str], perm: List[int], selected: List[int],
                   multi: bool, on_pick: Callable[[int], None]) -> None:
    """Choix cliquables. `selected` et la valeur passée à on_pick sont des indices d'origine."""
    for i, orig in enumerate(perm):
        on = orig in selected
        if multi:
            icon = ":material/check_box:" if on else ":material/check_box_outline_blank:"
        else:
            icon = ":material/radio_button_checked:" if on else ":material/radio_button_unchecked:"
        st.button(f"**{LETTERS[i]}**&emsp;{choices[orig]}", icon=icon, use_container_width=True,
                  key=f"choice-{'on' if on else 'off'}-{uid}-{i}", on_click=on_pick, args=(orig,))


def correction(uid: str, choices: List[str], perm: List[int], answer: List[int], given: List[int]) -> None:
    for i, orig in enumerate(perm):
        good, chosen = orig in answer, orig in given
        if good and chosen:
            state, tag = "ok", "✓ Bonne réponse · cochée"
        elif good:
            state, tag = "miss", "✓ Bonne réponse · non cochée"
        elif chosen:
            state, tag = "bad", "✕ Ta réponse · fausse"
        else:
            state, tag = "idle", ""
        with st.container(key=f"ans-{state}-{uid}-{i}"):
            if tag:
                st.html(f'<span class="tag {state}">{tag}</span>')
            st.markdown(f"**{LETTERS[i]}**&emsp;{choices[orig]}")


def verdict(ok: bool, answer: List[int], perm: List[int]) -> None:
    letters = ", ".join(LETTERS[i] for i, orig in enumerate(perm) if orig in answer)
    cls, txt = ("ok", "✓ Bonne réponse") if ok else ("bad", "✕ Mauvaise réponse")
    st.html(f'<div class="verdict {cls}">{txt} &nbsp;·&nbsp; Bonne(s) réponse(s) : {letters}</div>')


def explanation(uid: str, text: str) -> None:
    if text.strip():
        with st.container(key=f"explain-{uid}"):
            st.markdown(text)


def translation(tr, perm: List[int]) -> None:
    """Traduction dans le même ordre (et avec les mêmes lettres) que l'affichage mélangé."""
    if not isinstance(tr, dict):
        return
    ch = tr.get("choices") or []
    if len(ch) != len(perm):
        return
    with st.expander(str(tr.get("label") or "Traduction")):
        st.markdown(str(tr.get("question", "")))
        st.markdown("\n".join(f"- **{LETTERS[i]}**. {ch[k]}" for i, k in enumerate(perm)))


def image(path: Optional[object]) -> None:
    if path:
        st.image(str(path), use_container_width=True)


FICHES_REVISION = {
    "deep_learning": {
        "titre": "Tableau de révision : tâches ↔ modèles",
        "colonnes": ["Tâche", "Modèles"],
        "lignes": [
            ("Classification d’images", "CNN, ResNet, ViT"),
            ("Détection d’objets", "R-CNN, YOLO"),
            ("Segmentation", "FCN, U-Net"),
            ("Séquences (texte, temps)", "RNN, LSTM/GRU, Transformer"),
            ("Texte : générer / représenter", "GPT / BERT"),
            ("Génération d’images", "GAN, cGAN, VAE, diffusion"),
            ("Traduction d’images sans paires", "CycleGAN"),
        ],
    },
}


def fiche(subject_name: str) -> None:
    f = FICHES_REVISION.get(subject_name)
    if f:
        with st.expander(f["titre"], icon=":material/table_chart:"):
            md = "| " + " | ".join(f["colonnes"]) + " |\n|" + "---|" * len(f["colonnes"]) + "\n"
            st.markdown(md + "\n".join("| " + " | ".join(r) + " |" for r in f["lignes"]))
