"""Écrans : accueil, préparation, QCM, résultat, historique."""
import json
import random
from datetime import datetime
from typing import List, Optional

import pandas as pd
import streamlit as st

from . import data, store, ui


def _subject(key: str) -> Optional[data.Subject]:
    return next((s for s in data.list_subjects() if s.key == key), None)


def _missing(message: str) -> None:
    st.info(message)
    st.button("Retour aux matières", on_click=ui.go)


# ---------------------------------------------------------------- accueil
def home() -> None:
    subjects = data.list_subjects()
    if not subjects:
        st.error(f"Aucune matière trouvée dans {data.DATA_DIR} (attendu : data/École/Année/Matière/).")
        return

    db = store.read()
    ongoing = [(s, a) for s in db["series"] for a in s["attempts"] if a["status"] == "en_cours"]
    if ongoing:
        s, a = max(ongoing, key=lambda x: x[1]["started_at"])
        with st.container(key="card-resume"):
            left, right = st.columns([3, 1], vertical_alignment="center")
            left.markdown(f"**Reprendre : {s['name']}**")
            left.caption(f"Question {min(a['ptr'] + 1, len(a['order']))} sur {len(a['order'])}")
            right.button("Reprendre", type="primary", use_container_width=True, icon=":material/play_arrow:",
                         on_click=ui.go, kwargs={"view": "qcm", "essai": a["id"]}, key="resume_home")

    groups = {}
    for subj in subjects:
        groups.setdefault(f"{subj.school} · {subj.year}", []).append(subj)
    for group, items in groups.items():
        ui.eyebrow(group)
        cols = st.columns(2)
        for i, subj in enumerate(items):
            with cols[i % 2], st.container(key=f"card-subject-{subj.school}-{subj.year}-{subj.name}"):
                st.markdown(f"#### {subj.label}")
                parts = []
                if subj.questions_file.exists():
                    try:
                        qs = data.load_questions(subj)
                        parts.append(f"{len(qs)} questions")
                    except data.DataError:
                        parts.append("fichier à corriger")
                if subj.exercices_file.exists():
                    parts.append("exercices")
                mine = [s for s in db["series"] if s["subject"] == subj.key]
                parts.append(f"{len(mine)} série{'s' if len(mine) > 1 else ''}")
                st.caption(" · ".join(parts))
                st.button("Réviser", icon=":material/arrow_forward:", use_container_width=True,
                          key=f"open_{subj.key}", on_click=ui.go,
                          kwargs={"view": "preparer", "matiere": subj.key})


# ---------------------------------------------------------- préparation
def _set_count(k: str, value: int) -> None:
    st.session_state[k] = value


def _launch(subj, qcms, pool, n, shuffle, exam, timer) -> None:
    chosen = random.sample(pool, n)
    if not shuffle:
        chosen.sort(key=lambda q: q["idx"])
    source = " + ".join(qcms) if qcms else "Tous les QCM"
    if len(qcms) > 3:
        source = f"Mix de {len(qcms)} QCM"
    attempt = store.create_series(subj, qcms, chosen, f"{source} · {n} q.", shuffle, exam, timer)
    ui.go(view="qcm", essai=attempt)


def setup() -> None:
    subj = _subject(st.query_params.get("matiere", ""))
    if subj is None:
        return _missing("Cette matière n'existe pas (ou plus).")

    ui.eyebrow(f"{subj.school} · {subj.year}")
    st.markdown(f"## {subj.label}")

    kind = "QCM"
    if subj.exercices_file.exists():
        options = ["QCM", "Exercices"] if subj.questions_file.exists() else ["Exercices"]
        kind = st.segmented_control("Type d'entraînement", options, default=options[0],
                                    key=f"kind_{subj.key}", label_visibility="collapsed") or options[0]
    if kind == "Exercices":
        from . import exercices
        ui.fiche(subj.name)
        return exercices.render(subj)

    try:
        questions = data.load_questions(subj)
    except data.DataError as e:
        st.error(str(e))
        return
    if not questions:
        st.warning("Aucune question dans ce fichier.")
        return

    counts = {}
    for q in questions:
        if q["qcm"] is not None:
            counts[q["qcm"]] = counts.get(q["qcm"], 0) + 1
    available = sorted(counts, key=data.natural_key)
    qcms: List[str] = []
    if available:
        st.markdown("**1. Quels QCM ?**")
        qcms = st.pills("QCM", available, selection_mode="multi", key=f"qcms_{subj.key}",
                        format_func=lambda x: f"{x}  ({counts[x]})", label_visibility="collapsed")
        qcms = sorted(qcms, key=data.natural_key)
        st.caption("Aucun sélectionné = tous. Plusieurs = un mix.")
    pool = [q for q in questions if not qcms or q["qcm"] in qcms]

    flagged = store.flags(subj.key)
    missed = store.missed_keys(subj.key, questions)
    targets = [q for q in pool if q["key"] in flagged | missed]
    focus = st.pills("Révisions ciblées", ["Seulement mes questions ratées ou à revoir"],
                     key=f"focus_{subj.key}", label_visibility="collapsed") if (flagged or missed) else None
    if focus:
        pool = targets
        if not pool:
            st.info("Aucune question ratée ou marquée dans cette sélection.")
            return

    errors = data.validate(pool)
    if errors:
        st.error(f"{len(errors)} problème(s) détecté(s). Corrige le JSON puis relance.")
        st.markdown("\n".join(f"- {e}" for e in errors[:50]))
        return

    st.markdown("**2. Combien de questions ?**")
    ck = f"count_{subj.key}"
    total = len(pool)
    st.session_state[ck] = max(1, min(int(st.session_state.get(ck, 10)), total))
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [("5", 5), ("10", 10), ("20", 20), (f"Toutes ({total})", total)]):
        value = min(value, total)
        active = st.session_state[ck] == value
        col.button(label, key=f"quick_{label.split()[0]}", use_container_width=True,
                   type="primary" if active else "secondary", on_click=_set_count, args=(ck, value))
    n = st.number_input("Ou un nombre précis", min_value=1, max_value=total, key=ck)

    st.markdown("**3. Comment ?**")
    mode = st.segmented_control("Mode", ["Entraînement", "Examen blanc"], default="Entraînement",
                                key="mode", label_visibility="collapsed") or "Entraînement"
    st.caption("Correction après chaque question." if mode == "Entraînement"
               else "Aucune correction avant la fin.")
    opts = st.pills("Options", ["Mélanger les questions", "Minuteur"], selection_mode="multi",
                    default=["Mélanger les questions"], key="options", label_visibility="collapsed")

    st.button(f"Commencer · {n} question{'s' if n > 1 else ''}", type="primary", use_container_width=True,
              icon=":material/play_arrow:", key="start", on_click=_launch,
              args=(subj, qcms, pool, int(n), "Mélanger les questions" in opts,
                    mode == "Examen blanc", "Minuteur" in opts))

    ui.fiche(subj.name)
    if subj.errors_file.exists():
        try:
            saved = json.loads(subj.errors_file.read_text(encoding="utf-8"))
        except Exception:
            saved = []
        if saved:
            st.download_button("Exporter les erreurs enregistrées (CSV)", icon=":material/download:",
                               data=pd.DataFrame(saved).to_csv(index=False).encode("utf-8"),
                               file_name="erreurs.csv", mime="text/csv", type="tertiary")


# -------------------------------------------------------------------- QCM
def _pick(attempt_id: str, pos: int, orig: int, multi: bool) -> None:
    with store.attempt_tx(attempt_id) as a:
        if a is None:
            return
        cur = a["drafts"].get(str(pos), [])
        if multi:
            a["drafts"][str(pos)] = sorted(set(cur) ^ {orig})
        else:
            a["drafts"][str(pos)] = [] if cur == [orig] else [orig]


def _move(attempt_id: str, pos: int, action: str) -> None:
    done = False
    with store.attempt_tx(attempt_id) as a:
        if a is None or a["status"] != "en_cours":
            return
        k = str(pos)
        draft = a["drafts"].get(k)
        # « Précédent » garde le brouillon sans le valider ;
        # « Valider », « Suivant » et « Terminer » enregistrent, même une réponse vide.
        if k not in a["answers"] and action != "prev":
            a["answers"][k] = draft or []
        if action == "prev":
            a["ptr"] = max(0, a["ptr"] - 1)
        elif action == "next":
            a["ptr"] += 1
        if action == "finish" or a["ptr"] >= len(a["order"]):
            for other, ticked in a["drafts"].items():  # réponses cochées puis quittées via « Précédent »
                if ticked:
                    a["answers"].setdefault(other, ticked)
            a["status"] = "termine"
            a["finished_at"] = store._now()
            done = True
    if done:
        ui.go(view="resultat", essai=attempt_id)


def _edit(attempt_id: str, pos: int) -> None:
    with store.attempt_tx(attempt_id) as a:
        if a is not None:
            a["drafts"][str(pos)] = a["answers"].pop(str(pos), [])


def _restart(attempt_id: str) -> None:
    with store.attempt_tx(attempt_id) as a:
        if a is None:
            return
        a.update(answers={}, drafts={}, perms={}, ptr=0, started_at=store._now())
        if a["shuffle"]:
            random.shuffle(a["order"])


@st.fragment(run_every=1)
def _timer(started_at: str) -> None:
    s = int((datetime.now() - datetime.fromisoformat(started_at)).total_seconds())
    st.caption(f":material/timer: {s // 60:02d}:{s % 60:02d}")


def quiz() -> None:
    aid = st.query_params.get("essai", "")
    series, a = store.get_attempt(aid)
    if a is None:
        return _missing("Cette série n'existe plus.")
    if a["status"] == "termine":
        return result()
    subj = _subject(series["subject"])
    if subj is None:
        return _missing("La matière de cette série n'existe plus.")
    try:
        resolved = data.resolve_refs(series["questions"], data.load_questions(subj))
    except data.DataError as e:
        st.error(str(e))
        return

    order = [p for p in a["order"] if resolved[p] is not None]
    if not order:
        return _missing("Les questions de cette série ne sont plus dans le fichier de QCM.")
    if order != a["order"]:
        with store.attempt_tx(aid) as cur:
            cur["order"] = order
    ptr = min(a["ptr"], len(order) - 1)
    pos = order[ptr]
    q = resolved[pos]
    k = str(pos)
    errors = data.validate([q])
    if errors:
        st.error("\n".join(errors))
        return

    perm = a["perms"].get(k)
    if perm is None or sorted(perm) != list(range(len(q["choices"]))):
        perm = random.sample(range(len(q["choices"])), len(q["choices"]))
        with store.attempt_tx(aid) as cur:
            cur["perms"][k] = perm

    multi = len(q["answer"]) > 1
    recorded = a["answers"].get(k)
    reveal = recorded is not None and not a["exam"]
    selected = recorded if recorded is not None else a["drafts"].get(k, [])

    left, right = st.columns([3, 1], vertical_alignment="center")
    kind = "Choix multiples" if multi else "Choix unique"
    left.caption(f"Question **{ptr + 1}** / {len(order)} &nbsp;·&nbsp; {kind}"
                 + (" &nbsp;·&nbsp; Examen blanc" if a["exam"] else ""))
    with right:
        if a["timer"]:
            _timer(a["started_at"])
    ui.progress(ptr + 1, len(order))

    with st.container(key="qtext"):
        st.markdown(q["question"])
    ui.image(data.find_image(q["image"], subj))

    uid = f"{aid}-{pos}"
    if reveal:
        ui.correction(uid, q["choices"], perm, q["answer"], recorded)
        ui.verdict(store.is_correct(recorded, q["answer"]), q["answer"], perm)
        ui.explanation(uid, q["explanation"])
        ui.translation(q["translation"], perm)
    else:
        def on_pick(orig: int) -> None:
            if recorded is not None:  # examen : on peut changer une réponse déjà donnée
                _edit(aid, pos)
            _pick(aid, pos, orig, multi)

        ui.choice_buttons(uid, q["choices"], perm, selected, multi, on_pick)

    st.write("")
    c1, c2, c3 = st.columns([1, 1.3, 1])
    c1.button("Précédent", icon=":material/arrow_back:", use_container_width=True, disabled=ptr == 0,
              key="prev", on_click=_move, args=(aid, pos, "prev"))
    last = ptr == len(order) - 1
    if reveal or a["exam"]:
        c3.button("Voir le score" if last else "Suivant", type="primary", use_container_width=True,
                  icon=":material/flag:" if last else ":material/arrow_forward:",
                  key="next", on_click=_move, args=(aid, pos, "next"))
        if reveal:
            c2.button("Modifier ma réponse", use_container_width=True, type="tertiary",
                      key="edit", on_click=_edit, args=(aid, pos))
    else:
        c2.button("Valider", type="primary", use_container_width=True, icon=":material/check:",
                  disabled=not selected, key="validate", on_click=_move, args=(aid, pos, "validate"))
        c3.button("Voir le score" if last else "Suivant", use_container_width=True,
                  icon=":material/flag:" if last else ":material/arrow_forward:",
                  key="next", on_click=_move, args=(aid, pos, "next"))

    st.write("")
    f1, f2, f3 = st.columns([1.3, 1, 1])
    flagged = q["key"] in store.flags(subj.key)
    f1.button("Marquée à revoir" if flagged else "Marquer à revoir", type="tertiary", key="flag",
              icon=":material/bookmark_added:" if flagged else ":material/bookmark:",
              on_click=store.toggle_flag, args=(subj.key, q["key"]))
    with f2.popover("Recommencer", icon=":material/restart_alt:", use_container_width=True):
        st.caption("Les réponses de cet essai seront effacées.")
        st.button("Confirmer", key="restart", on_click=_restart, args=(aid,))
    f3.button("Terminer maintenant", use_container_width=True, icon=":material/stop:",
              key="finish", on_click=_move, args=(aid, pos, "finish"))
    ui.fiche(subj.name)


# --------------------------------------------------------------- résultat
def _replay(series_id: str, shuffle: bool, positions: Optional[List[int]] = None) -> None:
    aid = store.replay(series_id, shuffle, positions)
    if aid:
        ui.go(view="qcm", essai=aid)


def _save_errors(subj, rows: list) -> None:
    try:
        subj.errors_file.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        st.toast(f"Erreurs enregistrées dans {subj.errors_file.name}")
    except OSError as e:
        st.toast(f"Impossible d'enregistrer les erreurs : {e}")


def result() -> None:
    aid = st.query_params.get("essai", "")
    series, a = store.get_attempt(aid)
    if a is None:
        return _missing("Cette série n'existe plus.")
    if a["status"] != "termine":
        return quiz()
    subj = _subject(series["subject"])
    if subj is None:
        return _missing("La matière de cette série n'existe plus.")
    try:
        resolved = data.resolve_refs(series["questions"], data.load_questions(subj))
    except data.DataError as e:
        st.error(str(e))
        return

    correct, total, wrong = store.score(a, resolved)
    answered = sum(1 for p in a["order"] if str(p) in a["answers"] and resolved[p] is not None)
    pct = 100 * correct / total if total else 0
    line = f"{correct} bonne{'s' if correct > 1 else ''} réponse{'s' if correct > 1 else ''} sur {total}"
    if answered < total:
        line += f" · {total - answered} non répondue{'s' if total - answered > 1 else ''}"
    if a["timer"] and a["finished_at"]:
        s = int((datetime.fromisoformat(a["finished_at"]) - datetime.fromisoformat(a["started_at"])).total_seconds())
        line += f" · {s // 60} min {s % 60:02d} s"
    ui.eyebrow(series["name"])
    st.html(f'<div class="score"><b>{pct:.0f}%</b><div>{line}</div></div>')

    cols = st.columns(3)
    cols[0].button(f"Refaire mes erreurs ({len(wrong)})", type="primary", disabled=not wrong,
                   use_container_width=True, icon=":material/replay:", key="redo_errors",
                   on_click=_replay, args=(series["id"], True, wrong))
    cols[1].button("Rejouer, même ordre", use_container_width=True, icon=":material/repeat:",
                   key="redo_same", on_click=_replay, args=(series["id"], False))
    cols[2].button("Rejouer, mélangé", use_container_width=True, icon=":material/shuffle:",
                   key="redo_shuffle", on_click=_replay, args=(series["id"], True))

    st.markdown("### Correction")
    show = "Toutes"
    if wrong:
        show = st.segmented_control("Afficher", ["Toutes", "Mes erreurs"], default="Toutes",
                                    key=f"show_{aid}", label_visibility="collapsed") or "Toutes"

    flagged = store.flags(subj.key)
    rows = []
    for n, pos in enumerate(a["order"], 1):
        q = resolved[pos]
        given = a["answers"].get(str(pos))
        if q is None or (given is None and answered > 0 and answered < total):
            continue
        given = given or []
        perm = a["perms"].get(str(pos)) or list(range(len(q["choices"])))
        ok = store.is_correct(given, q["answer"])
        if pos in wrong:
            rows.append({
                "question": q["question"], "choices": "||".join(q["choices"][i] for i in perm),
                "correct": [perm.index(x) for x in q["answer"]], "given": [perm.index(x) for x in given],
                "explanation": q["explanation"], "qcm": q["qcm"], "theme": q["theme"],
            })
        if show == "Mes erreurs" and pos not in wrong:
            continue
        uid = f"r-{aid}-{pos}"
        with st.container(key=f"card-{uid}"):
            left, right = st.columns([4, 1], vertical_alignment="center")
            left.caption(f"Question {n} &nbsp;·&nbsp; " + ("✓ Correct" if ok else "✕ Faux"))
            is_flagged = q["key"] in flagged
            right.button("À revoir", type="tertiary", key=f"flag_{uid}",
                         icon=":material/bookmark_added:" if is_flagged else ":material/bookmark:",
                         on_click=store.toggle_flag, args=(subj.key, q["key"]))
            st.markdown(q["question"])
            ui.image(data.find_image(q["image"], subj))
            ui.correction(uid, q["choices"], perm, q["answer"], given)
            ui.explanation(uid, q["explanation"])
            ui.translation(q["translation"], perm)

    if rows:
        st.button("Enregistrer ces erreurs (pour l'export CSV)", type="tertiary", icon=":material/save:",
                  key="save_errors", on_click=_save_errors, args=(subj, rows))


# ------------------------------------------------------------- historique
def _rename(series_id: str) -> None:
    store.rename_series(series_id, st.session_state[f"name_{series_id}"])


def _fmt(attempt: Optional[dict], resolved) -> str:
    if attempt is None:
        return "—"
    c, t, _ = store.score(attempt, resolved)
    return f"{100 * c / t:.0f}%" if t else "—"


def history() -> None:
    st.markdown("## Historique")
    series_list = sorted(store.read()["series"], reverse=True,
                         key=lambda s: s["attempts"][-1]["started_at"] if s["attempts"] else s["created_at"])
    if not series_list:
        return _missing("Aucune série pour l'instant. Chaque série lancée apparaîtra ici.")

    subjects = {s.key: s for s in data.list_subjects()}
    keys = sorted({s["subject"] for s in series_list})
    chosen = None
    if len(keys) > 1:
        chosen = st.pills("Matière", keys, key="hist_subject", label_visibility="collapsed",
                          format_func=lambda x: subjects[x].label if x in subjects else x)

    for s in series_list:
        if chosen and s["subject"] != chosen:
            continue
        subj = subjects.get(s["subject"])
        resolved, available = [None] * len(s["questions"]), False
        if subj is not None:
            try:
                resolved = data.resolve_refs(s["questions"], data.load_questions(subj))
                available = any(q is not None for q in resolved)
            except data.DataError:
                pass

        done = store.finished(s)
        full = [a for a in done if a["kind"] == "complete"]
        last = full[-1] if full else None
        best = max(full, key=lambda a: (lambda c, t, _: c / t if t else 0)(*store.score(a, resolved)), default=None)
        wrong = store.score(done[-1], resolved)[2] if done else []
        running = next((a for a in reversed(s["attempts"]) if a["status"] == "en_cours"), None)
        sid = s["id"]

        with st.container(key=f"card-series-{sid}"):
            left, right = st.columns([3, 1.25], vertical_alignment="top")
            with left:
                st.markdown(f"**{s['name']}**")
                date = datetime.fromisoformat(s["created_at"]).strftime("%d/%m/%Y à %H:%M")
                n = len(s["questions"])
                st.caption(f"{subj.label if subj else s['subject']} · {n} question{'s' if n > 1 else ''} · {date}")
                st.caption("QCM : " + (", ".join(map(str, s["qcms"])) if s["qcms"] else "tous"))
            with right:
                st.markdown(f"Dernier **{_fmt(last, resolved)}**  \nMeilleur **{_fmt(best, resolved)}**")

            c = st.columns([1.15, 1.15, 1.25, .7])
            if running:
                c[0].button("Reprendre", type="primary", use_container_width=True, disabled=not available,
                            icon=":material/play_arrow:", key=f"resume_{sid}",
                            on_click=ui.go, kwargs={"view": "qcm", "essai": running["id"]})
            else:
                c[0].button("Rejouer", type="primary", use_container_width=True, disabled=not available,
                            icon=":material/repeat:", key=f"same_{sid}", help="Mêmes questions, même ordre",
                            on_click=_replay, args=(sid, False))
            c[1].button("Mélangé", use_container_width=True, disabled=not available, icon=":material/shuffle:",
                        key=f"shuffle_{sid}", help="Mêmes questions, ordre aléatoire",
                        on_click=_replay, args=(sid, True))
            c[2].button(f"Erreurs ({len(wrong)})", use_container_width=True, disabled=not wrong or not available,
                        icon=":material/replay:", key=f"errors_{sid}", help="Les erreurs du dernier essai terminé",
                        on_click=_replay, args=(sid, True, wrong))
            with c[3].popover("", icon=":material/more_horiz:", use_container_width=True):
                st.text_input("Nom de la série", value=s["name"], key=f"name_{sid}",
                              on_change=_rename, args=(sid,), help="Entrée pour enregistrer")
                if done:
                    st.button("Voir la dernière correction", key=f"view_{sid}", icon=":material/fact_check:",
                              on_click=ui.go, kwargs={"view": "resultat", "essai": done[-1]["id"]})
                st.caption("La suppression est définitive.")
                st.button("Supprimer cette série", key=f"delete_{sid}", icon=":material/delete:",
                          on_click=store.delete_series, args=(sid,))
