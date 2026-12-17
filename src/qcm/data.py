"""Lecture des matières, questions et exercices. Aucune écriture dans les fichiers de QCM."""
import ast
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"  # data/<École>/<Année>/<Matière>/questions.json

SUBJECT_LABELS = {
    "deep_learning": "Deep Learning",
    "machine_learning": "Machine Learning",
    "gestion_risques_bancaires": "Gestion des risques bancaires",
}


class DataError(Exception):
    pass


@dataclass(frozen=True)
class Subject:
    school: str
    year: str
    name: str

    @property
    def key(self) -> str:
        return f"{self.school}/{self.year}/{self.name}"

    @property
    def label(self) -> str:
        return SUBJECT_LABELS.get(self.name, self.name.replace("_", " ").capitalize())

    @property
    def dir(self) -> Path:
        return DATA_DIR / self.school / self.year / self.name

    @property
    def questions_file(self) -> Path:
        return self.dir / "questions.json"

    @property
    def exercices_file(self) -> Path:
        return self.dir / "exercices.json"

    @property
    def errors_file(self) -> Path:
        return self.dir / "erreurs.json"


def _subdirs(p: Path) -> List[Path]:
    return sorted(d for d in p.iterdir() if d.is_dir() and not d.name.startswith((".", "__")))


def list_subjects() -> List[Subject]:
    if not DATA_DIR.exists():
        return []
    return [
        Subject(school.name, year.name, subj.name)
        for school in _subdirs(DATA_DIR)
        for year in _subdirs(school)
        for subj in _subdirs(year)
    ]


def natural_key(s: str):
    """Tri naturel : QCM2 avant QCM10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def parse_answer(x: Any) -> Optional[List[int]]:
    """Toujours une liste d'indices corrects, ou None si illisible."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    if isinstance(x, list):
        try:
            return [int(v) for v in x]
        except Exception:
            return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [int(x)]
    s = str(x).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            return [int(v) for v in ast.literal_eval(s)]
        except Exception:
            return None
    try:
        return [int(float(s))]
    except Exception:
        return None


_ALIASES = {
    "questions": "question", "choix": "choices", "propositions": "choices",
    "réponse": "answer", "reponse": "answer", "explication": "explanation",
    "tag": "tags", "thème": "theme",
}


def _read_json(path: Path) -> Any:
    if not path.exists():
        raise DataError(f"Fichier introuvable : {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise DataError(f"JSON invalide dans {path.name} : {e}")


@st.cache_data(show_spinner=False)
def _load_questions(path: str, mtime: float) -> List[Dict[str, Any]]:
    data = _read_json(Path(path))
    if isinstance(data, dict) and "questions" in data:
        items = data["questions"]
    elif isinstance(data, list):
        items = data
    else:
        raise DataError("Format JSON non reconnu. Attendu une liste ou {'questions': [...]}.")

    out = []
    for idx, raw in enumerate(items):
        q = {}
        for k, v in raw.items():
            k = str(k).replace("﻿", "").strip().lower()
            q[_ALIASES.get(k, k)] = v
        ch = q.get("choices")
        if isinstance(ch, list):
            choices = [str(c).strip() for c in ch]
        elif ch is None:
            choices = []
        else:
            choices = [c.strip() for c in str(ch).split("||")]  # ancien format "A||B||C"
        text = str(q.get("question") or "")
        h = hashlib.sha1(json.dumps([text, choices], ensure_ascii=False).encode()).hexdigest()[:16]
        qid = str(q.get("id") or "")
        out.append({
            "idx": idx, "id": qid, "h": h, "key": qid or h,
            "qcm": q.get("qcm"), "theme": q.get("theme"),
            "question": text, "choices": choices, "answer": parse_answer(q.get("answer")),
            "explanation": str(q.get("explanation") or ""),
            "image": str(q.get("image") or "").strip(),
            "translation": q.get("translation"),
        })
    return out


def load_questions(subject: Subject) -> List[Dict[str, Any]]:
    p = subject.questions_file
    return _load_questions(str(p), p.stat().st_mtime if p.exists() else 0.0)


def resolve_refs(refs: List[dict], questions: List[dict]) -> List[Optional[dict]]:
    """Retrouve les questions d'une série, même si le fichier a été complété ou réordonné."""
    by_id: Dict[str, List[dict]] = {}
    by_h: Dict[str, List[dict]] = {}
    for q in questions:
        if q["id"]:
            by_id.setdefault(q["id"], []).append(q)
        by_h.setdefault(q["h"], []).append(q)
    out = []
    for r in refs:
        i = r.get("idx", -1)
        same_id = by_id.get(r.get("id") or "", [])
        same_h = by_h.get(r.get("h"), [])
        if len(same_id) == 1:
            out.append(same_id[0])
        elif 0 <= i < len(questions) and questions[i]["h"] == r.get("h"):
            out.append(questions[i])
        elif same_h:
            out.append(same_h[0])
        else:
            out.append(None)
    return out


def validate(questions: List[dict]) -> List[str]:
    errors = []
    for q in questions:
        where = f"Question n°{q['idx'] + 1}" + (f" (`{q['id']}`)" if q["id"] else "")
        if not q["question"].strip():
            errors.append(f"{where} : question vide")
        n = len(q["choices"])
        if n == 0:
            errors.append(f"{where} : aucun choix")
        empty = [j for j, c in enumerate(q["choices"]) if not c]
        if empty:
            errors.append(f"{where} : options vides aux indices {empty}")
        if q["answer"] is None:
            errors.append(f"{where} : answer manquant ou illisible")
        else:
            bad = [a for a in q["answer"] if not 0 <= a < n]
            if bad:
                errors.append(f"{where} : indices de réponse invalides {bad} ({n} options)")
    return errors


def find_image(ref: str, subject: Subject) -> Optional[Path]:
    if not ref:
        return None
    rel = ref.lstrip("/")
    candidates = [BASE_DIR / rel, BASE_DIR / "public" / rel, subject.dir / rel, DATA_DIR / rel]
    return next((p for p in candidates if p.is_file()), None)


@st.cache_data(show_spinner=False)
def _load_exercices(path: str, mtime: float) -> List[Dict[str, Any]]:
    raw = _read_json(Path(path))
    if not isinstance(raw, list):
        raise DataError("Format JSON non reconnu dans exercices.json. Attendu une liste d'exercices.")
    out = []
    for i, exo in enumerate(raw):
        questions = exo.get("questions", [])
        if not isinstance(questions, list) or not questions:
            continue
        cleaned = []
        for q in questions:
            ch = q.get("choices", [])
            if not isinstance(ch, list):
                ch = [str(ch)]
            ans = q.get("answer")
            try:
                ans = [] if ans is None else [int(v) for v in (ans if isinstance(ans, list) else [ans])]
            except Exception:
                ans = []
            cleaned.append({
                "question": str(q.get("question", "")).strip(),
                "choices": [str(c).strip() for c in ch],
                "answer": ans,
                "explanation": str(q.get("explanation") or ""),
                "image": str(q.get("image") or "").strip(),
            })
        out.append({
            "titre": str(exo.get("titre", f"Exercice {i + 1}")).strip(),
            "intro_text": str(exo.get("intro_text") or exo.get("intro") or "").strip(),
            "intro_image": str(exo.get("intro_image") or "").strip(),
            "questions": cleaned,
        })
    if not out:
        raise DataError("Aucun exercice exploitable dans exercices.json.")
    return out


def load_exercices(subject: Subject) -> List[Dict[str, Any]]:
    p = subject.exercices_file
    return _load_exercices(str(p), p.stat().st_mtime if p.exists() else 0.0)
