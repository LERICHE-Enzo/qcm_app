"""Mode exercices guidés (exercices.json) : questions dans l'ordre, choix mélangés."""
import random

import streamlit as st

from . import data, store, ui


def _pick(state: dict, key, orig: int, multi: bool) -> None:
    cur = state["drafts"].get(key, [])
    if multi:
        state["drafts"][key] = sorted(set(cur) ^ {orig})
    else:
        state["drafts"][key] = [] if cur == [orig] else [orig]
    state["answers"].pop(key, None)


def _go(state: dict, key, step: int) -> None:
    state["answers"][key] = state["drafts"].get(key, [])
    state["step"] = step


def render(subj: data.Subject) -> None:
    try:
        exercices = data.load_exercices(subj)
    except data.DataError as e:
        st.error(str(e))
        return

    state = st.session_state.setdefault(
        f"exo_state_{subj.key}", {"exo": 0, "step": 0, "answers": {}, "drafts": {}, "perms": {}})
    labels = [f"Exercice {i + 1} : {e['titre']}" for i, e in enumerate(exercices)]
    exo_id = labels.index(st.selectbox("Exercice", labels, key=f"exo_pick_{subj.key}"))
    if exo_id != state["exo"]:
        state["exo"], state["step"] = exo_id, 0

    exo = exercices[exo_id]
    qs = exo["questions"]
    step = state["step"] = max(0, min(state["step"], len(qs) - 1))
    q = qs[step]
    key = (exo_id, step)
    perm = state["perms"].setdefault(key, random.sample(range(len(q["choices"])), len(q["choices"])))
    multi = len(q["answer"]) > 1

    if exo["intro_text"] or exo["intro_image"]:
        with st.expander("Contexte / données de l'exercice", expanded=True):
            if exo["intro_text"]:
                st.markdown(exo["intro_text"])
            if exo["intro_image"]:
                path = data.find_image(exo["intro_image"], subj)
                if path:
                    ui.image(path)
                else:
                    st.warning(f"Image introuvable : {exo['intro_image']}")

    st.caption(f"Question **{step + 1}** / {len(qs)} &nbsp;·&nbsp; {'Choix multiples' if multi else 'Choix unique'}")
    ui.progress(step + 1, len(qs))
    with st.container(key="qtext"):
        st.markdown(q["question"])
    ui.image(data.find_image(q["image"], subj))

    uid = f"exo-{exo_id}-{step}"
    given = state["answers"].get(key)
    if given is not None:
        ui.correction(uid, q["choices"], perm, q["answer"], given)
        ui.verdict(store.is_correct(given, q["answer"]), q["answer"], perm)
        ui.explanation(uid, q["explanation"])
    else:
        ui.choice_buttons(uid, q["choices"], perm, state["drafts"].get(key, []), multi,
                          lambda orig: _pick(state, key, orig, multi))

    st.write("")
    c1, c2, c3 = st.columns([1, 1.3, 1])
    c1.button("Précédent", icon=":material/arrow_back:", use_container_width=True, disabled=step == 0,
              key="exo_prev", on_click=_go, args=(state, key, step - 1))
    if given is None:
        c2.button("Valider", type="primary", icon=":material/check:", use_container_width=True,
                  key="exo_validate", on_click=_go, args=(state, key, step))
    else:
        c2.button("Modifier ma réponse", type="tertiary", use_container_width=True, key="exo_edit",
                  on_click=lambda: state["answers"].pop(key, None))
    c3.button("Suivant", icon=":material/arrow_forward:", use_container_width=True, disabled=step == len(qs) - 1,
              key="exo_next", on_click=_go, args=(state, key, step + 1))
    st.button("Revenir au début de cet exercice", type="tertiary", icon=":material/first_page:",
              key="exo_first", on_click=_go, args=(state, key, 0))

    answered = [(i, state["answers"][(exo_id, i)]) for i in range(len(qs)) if (exo_id, i) in state["answers"]]
    correct = sum(store.is_correct(g, qs[i]["answer"]) for i, g in answered)
    st.caption(f"Score sur « {exo['titre']} » : **{correct}/{len(qs)}** ({100 * correct / len(qs):.1f}%) "
               f"· répondu à {len(answered)}/{len(qs)} questions")
