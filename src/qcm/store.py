"""Séries, tentatives et questions marquées, dans un JSON local (.revision/series.json)."""
import json
import os
import random
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, Iterator, List, Optional, Set, Tuple

from .data import BASE_DIR

STATE_DIR = BASE_DIR / ".revision"
STATE_FILE = STATE_DIR / "series.json"
_lock = threading.RLock()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read() -> dict:
    with _lock:
        if not STATE_FILE.exists():
            return {"series": [], "flags": {}}
        try:
            db = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # fichier illisible : on le met de côté plutôt que de l'écraser
            os.replace(STATE_FILE, STATE_FILE.with_name(f"series.corrompu-{datetime.now():%Y%m%d-%H%M%S}.json"))
            return {"series": [], "flags": {}}
        db.setdefault("series", [])
        db.setdefault("flags", {})
        return db


@contextmanager
def transaction() -> Iterator[dict]:
    with _lock:
        db = read()
        yield db
        STATE_DIR.mkdir(exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(db, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, STATE_FILE)


def _find(db: dict, attempt_id: str) -> Tuple[Optional[dict], Optional[dict]]:
    for s in db["series"]:
        for a in s["attempts"]:
            if a["id"] == attempt_id:
                return s, a
    return None, None


def get_attempt(attempt_id: str) -> Tuple[Optional[dict], Optional[dict]]:
    return _find(read(), attempt_id)


def _new_attempt(positions: List[int], kind: str, shuffle: bool, exam: bool, timer: bool) -> dict:
    order = list(positions)
    if shuffle:
        random.shuffle(order)
    return {
        "id": uuid.uuid4().hex[:12], "kind": kind, "exam": exam, "timer": timer,
        "shuffle": shuffle, "order": order, "perms": {}, "answers": {}, "drafts": {},
        "ptr": 0, "status": "en_cours", "started_at": _now(), "finished_at": None,
    }


def create_series(subject, qcms: List[str], questions: List[dict], name: str,
                  shuffle: bool, exam: bool, timer: bool) -> str:
    questions = list(questions)
    if shuffle:  # mélangé ici : l'ordre de la série est celui du premier essai, donc « même ordre » le rejoue
        random.shuffle(questions)
    refs = [{"id": q["id"], "h": q["h"], "idx": q["idx"]} for q in questions]
    attempt = _new_attempt(list(range(len(refs))), "complete", False, exam, timer)
    attempt["shuffle"] = shuffle
    with transaction() as db:
        db["series"].append({
            "id": uuid.uuid4().hex[:12], "name": name, "subject": subject.key,
            "qcms": qcms, "questions": refs, "created_at": _now(), "attempts": [attempt],
        })
    return attempt["id"]


def replay(series_id: str, shuffle: bool, positions: Optional[List[int]] = None) -> Optional[str]:
    with transaction() as db:
        s = next((s for s in db["series"] if s["id"] == series_id), None)
        if s is None:
            return None
        last = s["attempts"][-1] if s["attempts"] else {}
        kind = "complete" if positions is None else "erreurs"
        if positions is None:
            positions = list(range(len(s["questions"])))
        a = _new_attempt(positions, kind, shuffle, last.get("exam", False), last.get("timer", False))
        s["attempts"].append(a)
        return a["id"]


def delete_series(series_id: str) -> None:
    with transaction() as db:
        db["series"] = [s for s in db["series"] if s["id"] != series_id]


def rename_series(series_id: str, name: str) -> None:
    with transaction() as db:
        for s in db["series"]:
            if s["id"] == series_id and name.strip():
                s["name"] = name.strip()


@contextmanager
def attempt_tx(attempt_id: str) -> Iterator[Optional[dict]]:
    with transaction() as db:
        yield _find(db, attempt_id)[1]


def is_correct(given: List[int], answer: List[int]) -> bool:
    """Règle de correction : exactement les bonnes cases, ni plus ni moins."""
    return sorted(given) == sorted(answer)


def score(attempt: dict, resolved: List[Optional[dict]]) -> Tuple[int, int, List[int]]:
    """(bonnes, total, positions ratées). Les questions jamais atteintes ne sont pas des erreurs."""
    correct, total, wrong = 0, 0, []
    for pos in attempt["order"]:
        q = resolved[pos]
        if q is None:
            continue
        total += 1
        given = attempt["answers"].get(str(pos))
        if given is None:
            continue
        if is_correct(given, q["answer"] or []):
            correct += 1
        else:
            wrong.append(pos)
    return correct, total, wrong


def finished(series: dict) -> List[dict]:
    return [a for a in series["attempts"] if a["status"] == "termine"]


def flags(subject_key: str) -> Set[str]:
    return set(read()["flags"].get(subject_key, []))


def toggle_flag(subject_key: str, question_key: str) -> None:
    with transaction() as db:
        cur = set(db["flags"].get(subject_key, []))
        cur ^= {question_key}
        db["flags"][subject_key] = sorted(cur)


def missed_keys(subject_key: str, questions: List[dict]) -> Set[str]:
    """Questions dont la dernière réponse enregistrée (tentatives terminées) était fausse."""
    from .data import resolve_refs
    events = []
    for s in read()["series"]:
        if s["subject"] != subject_key:
            continue
        resolved = resolve_refs(s["questions"], questions)
        for a in finished(s):
            events.append((a["finished_at"] or "", a, resolved))
    last: Dict[str, bool] = {}
    for _, a, resolved in sorted(events, key=lambda e: e[0]):
        for pos, given in a["answers"].items():
            q = resolved[int(pos)]
            if q is not None:
                last[q["key"]] = is_correct(given, q["answer"] or [])
    return {k for k, ok in last.items() if not ok}
