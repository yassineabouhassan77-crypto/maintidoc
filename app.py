"""Interface Streamlit de MaintiDoc — chargement PDF, questions, réponses sourcées."""
import uuid
from pathlib import Path

import streamlit as st

from maintidoc.config import settings

GRAPH_MODE = "Assistant maintenance (LangGraph + MCP)"

st.set_page_config(page_title="MaintiDoc — RAG multimodal agentique", page_icon="🔧", layout="wide")
st.title("🔧 MaintiDoc")
st.caption("Assistant documentaire pour techniciens de maintenance — RAG multimodal agentique "
           f"(LlamaIndex · PGVector · CLIP · {settings.llm_model} via Ollama · LangChain)")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    from maintidoc import auth
    from maintidoc.maintenance import ROLES_CREATION

    st.header("Connexion")
    account, db_error = None, None
    try:
        # relu à chaque action : une session expirée ou fermée ne permet plus rien
        account = auth.session_user(st.session_state["token"]) if "token" in st.session_state else None
    except Exception as e:  # noqa: BLE001
        db_error = e
        st.error("Base de données injoignable : `docker compose up -d`")
    if account:
        st.write(f"Connecté : **{account['nom']}** ({account['role']})")
        if st.button("Code pour Telegram", use_container_width=True):
            st.code(f"/start {auth.new_code(account['nom'])}", language=None)
            st.caption(f"À envoyer au bot dans les {auth.CODE_MINUTES} minutes. Valable une seule fois.")
        if st.button("Se déconnecter", use_container_width=True):
            auth.logout(st.session_state.pop("token"))
            st.rerun()
    elif not db_error:
        with st.form("connexion", clear_on_submit=True):
            name = st.text_input("Nom", placeholder="S. Moreau")
            password = st.text_input("Mot de passe", type="password")
            if st.form_submit_button("Se connecter", use_container_width=True):
                try:
                    st.session_state["token"] = auth.login(name.strip(), password)["token"]
                    st.rerun()
                except auth.AuthError as e:
                    st.error(str(e))
                except Exception:  # noqa: BLE001
                    st.error("Base de données injoignable : `docker compose up -d`")

    st.header("1. Documents")
    role = account["role"] if account else ""
    if role not in ROLES_CREATION:
        st.caption("Ajouter un manuel : réservé aux techniciens et responsables connectés.")
    else:
        up = st.file_uploader("Charger un PDF", type=["pdf"])
        use_sample = st.checkbox("Utiliser l'exemple « Attention is all you need »", value=up is None)
        caption = st.checkbox("Décrire les images avec le VLM (plus lent)", value=True)
        # réindexer un document remplace déjà son ancienne version : vider tout l'index est rarement utile
        reset = role == "responsable" and st.checkbox("Effacer TOUS les documents indexés avant", value=False)

        if st.button("📥 Indexer", type="primary", use_container_width=True):
            from maintidoc.ingestion import ingest_pdf
            from maintidoc.store import reset_tables

            if up is not None:
                if not up.getvalue().startswith(b"%PDF-"):
                    st.error("Ce fichier n'est pas un PDF.")
                    st.stop()
                path = settings.data_dir / "pdfs" / Path(up.name).name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(up.getvalue())
            elif use_sample:
                path = settings.data_dir / "pdfs" / "attention_is_all_you_need.pdf"
            else:
                st.error("Choisis un PDF.")
                st.stop()
            if reset:
                reset_tables()
            bar = st.progress(0.0, text="Démarrage…")
            stats = ingest_pdf(path, caption=caption, progress=lambda m, f: bar.progress(min(f, 1.0), text=m))
            st.session_state["stats"] = stats
            st.success("Indexation terminée")

    if "stats" in st.session_state:
        s = st.session_state["stats"]
        st.metric("Pages", s["pages"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Passages", s["text_chunks"])
        c2.metric("Tableaux", s["tables"])
        c3.metric("Images", s["images"])

    st.header("2. Mode")
    mode = st.radio("Pipeline", ["Agent LangChain (outils)", "RAG simple", GRAPH_MODE], index=0)
    if mode == GRAPH_MODE:
        st.caption("Nécessite une connexion et le serveur MCP : `python -m maintidoc.mcp_server`")
    photo = st.file_uploader("Joindre une photo (optionnel)", type=["png", "jpg", "jpeg"])
    if st.button("🗑️ Effacer la conversation", use_container_width=True):
        st.session_state["history"] = []
        st.session_state.pop("pending", None)

# ------------------------------------------------------------------ chat
st.session_state.setdefault("history", [])


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for h in sources:
            st.markdown(f"**{h.ref()}** — score {h.score:.2f}")
            if h.image_path and Path(h.image_path).exists():
                st.image(h.image_path, width=380)
            st.text(h.text[:700])
            st.divider()


def render_quotes(points):
    if points:
        from maintidoc.answers import quotes

        with st.expander("🔎 Extraits qui justifient la réponse", expanded=True):
            for line in quotes(points):
                st.text(line)  # st.text : le contenu des manuels est affiché tel quel


for m in st.session_state["history"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps"):
            st.caption("🛠️ Outils : " + " → ".join(f"`{s['tool']}`" for s in m["steps"]))
        render_quotes(m.get("points"))
        render_sources(m.get("sources"))


def graph_message(state):
    return {"role": "assistant", "content": state["answer"], "sources": [],
            "steps": [{"tool": r["tool"]} for r in state.get("results", [])]}


# Ticket en attente : le graphe est en pause, rien n'est créé sans clic sur « Approuver ».
if pending := st.session_state.get("pending"):
    from langgraph.types import Command

    from maintidoc.graph import run_turn

    ticket = pending["ticket"]
    with st.container(border=True):
        st.subheader("Ticket à valider")
        # st.text et non st.markdown : le contenu approuvé est affiché tel quel
        st.text(f"Équipement : {ticket['equipment_id']}\nTitre : {ticket['title']}\n"
                f"Description : {ticket['description']}")
        with st.expander("Tickets déjà ouverts sur cet équipement"):
            st.text(pending["existing"])
        name = account["nom"] if account else ""
        if not name:
            st.info("Choisis le mode Assistant maintenance et connecte-toi pour approuver.")
        c1, c2 = st.columns(2)
        approve = c1.button("✅ Approuver", type="primary", disabled=not name, use_container_width=True)
        refuse = c2.button("❌ Refuser", use_container_width=True)
    if approve or refuse:
        try:
            state = run_turn(Command(resume={"approved": approve, "user": name}), pending["thread_id"],
                             st.session_state["checkpointer"])
        except Exception as e:  # noqa: BLE001
            st.error(f"Erreur : {e}\n\nVérifie que le serveur MCP tourne, puis réessaie.")
            st.stop()
        del st.session_state["pending"]
        st.session_state["history"].append(graph_message(state))
        st.rerun()

question = st.chat_input("Pose ta question (ex. « Que montre la figure de l'architecture du Transformer ? »)",
                         disabled="pending" in st.session_state or (mode == GRAPH_MODE and not account))
if question:
    with st.chat_message("user"):
        st.markdown(question)
        img_path = None
        if photo is not None:
            from maintidoc.photos import save_photo

            try:
                img_path = str(save_photo(photo.getvalue()))
            except ValueError as e:
                st.error(str(e))
                st.stop()
            st.image(photo.getvalue(), width=250)

    with st.chat_message("assistant"):
        with st.spinner("Recherche et génération…"):
            try:
                if mode.startswith("Agent"):
                    from maintidoc.agent import build_agent, run

                    if "agent" not in st.session_state:
                        st.session_state["agent"] = build_agent()
                    res = run(st.session_state["agent"], question, st.session_state["history"], img_path)
                elif mode == GRAPH_MODE:
                    from langgraph.checkpoint.memory import InMemorySaver

                    from maintidoc.graph import run_turn

                    saver = st.session_state.setdefault("checkpointer", InMemorySaver())
                    thread_id = str(uuid.uuid4())
                    state = run_turn({"question": question, "image_path": img_path or ""}, thread_id, saver)
                    if interrupts := state.get("__interrupt__"):
                        value = interrupts[0].value
                        st.session_state["pending"] = {"thread_id": thread_id, "ticket": value["ticket"],
                                                       "existing": value["tickets_ouverts"]}
                        st.session_state["history"].append({"role": "user", "content": question})
                        st.rerun()
                    msg = graph_message(state)
                    res = {"answer": msg["content"], "steps": msg["steps"], "sources": []}
                else:
                    from maintidoc.rag import answer

                    res = answer(question, image_path=img_path)
                    res["steps"] = []
            except Exception as e:  # noqa: BLE001
                st.error(f"Erreur : {e}\n\nVérifie que PostgreSQL (docker compose up -d) et Ollama "
                         "tournent, ainsi que le serveur MCP en mode Assistant maintenance.")
                st.stop()
            finally:
                if img_path:
                    Path(img_path).unlink(missing_ok=True)
        st.markdown(res["answer"])
        if res["steps"]:
            st.caption("🛠️ Outils : " + " → ".join(f"`{s['tool']}`" for s in res["steps"]))
        render_quotes(res.get("points"))
        render_sources(res["sources"])

    st.session_state["history"] += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": res["answer"], "steps": res["steps"], "sources": res["sources"],
         "points": res.get("points")},
    ]
