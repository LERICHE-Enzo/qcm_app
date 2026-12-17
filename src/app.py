"""Révise tes QCM. Lancement : streamlit run src/app.py"""
import streamlit as st

from qcm import ui, views

st.set_page_config(page_title="Révise tes QCM", page_icon="📝", layout="centered",
                   initial_sidebar_state="collapsed")
ui.inject_css()
ui.topbar()

# La vue courante est dans l'URL : un rafraîchissement ramène au même endroit.
VIEWS = {
    "preparer": views.setup,
    "qcm": views.quiz,
    "resultat": views.result,
    "historique": views.history,
}
VIEWS.get(st.query_params.get("view", ""), views.home)()
