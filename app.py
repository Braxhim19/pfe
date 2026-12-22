import json
import os

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

REPORTS_DIR = "reports"

st.set_page_config(page_title="Reconstruction d'incidents", layout="wide")
st.title("Plateforme PFE - Detection et reconstruction d'incidents cyber")

json_path = os.path.join(REPORTS_DIR, "incident_reconstruction.json")
timeline_path = os.path.join(REPORTS_DIR, "incident_timeline.csv")

if not os.path.exists(json_path):
    st.warning("Executez d'abord: python src/06_reconstruct_incidents.py")
    st.stop()

with open(json_path, "r", encoding="utf-8") as f:
    report = json.load(f)

timeline = pd.read_csv(timeline_path)
incidents = report["incidents"]

tab_overview, tab_reconstruction, tab_rl, tab_forensic = st.tabs(
    ["Vue globale", "Reconstruction", "Decision RL", "Synthese forensique"]
)

with tab_overview:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Incidents candidats", len(incidents))
    col2.metric("Evenements chronologiques", len(timeline))
    col3.metric("Regles documentees", len(report["rules"]))

    phase1_path = os.path.join(REPORTS_DIR, "phase1_metrics.json")
    phase1_path_exists = os.path.isfile(phase1_path)
    if phase1_path_exists:
        with open(phase1_path, "r", encoding="utf-8") as f:
            phase1 = json.load(f)
        best_text = max(
            (item for item in phase1 if item["dataset"] == "ZeroTrust_Text_Logs"),
            key=lambda item: item["f1_score"],
        )
        col4.metric("Meilleur F1 logs texte", best_text["f1_score"])

    st.subheader("Regles de correlation")
    st.json(report["rules"])

with tab_reconstruction:
    col1, col2 = st.columns([1, 3])
    options = [
        f"{item['incident_id']} ({item['period']['start']} -> {item['period']['end']})"
        for item in incidents
    ]
    if not options:
        col1.info("Aucun incident candidat.")
    else:
        selected_label = col1.selectbox("Incident", options)
        selected = incidents[options.index(selected_label)]

        col2.subheader("Synthese")
        col2.write(
            {
                "Periode": selected["period"],
                "Entites": selected["entities"],
                "Confiance moyenne": selected["confidence"],
                "Statut": selected["status"],
            }
        )

        st.subheader("Chronologie")
        incident_timeline = timeline[timeline["incident_id"] == selected["incident_id"]]
        st.dataframe(incident_timeline, use_container_width=True)

        st.subheader("Relations")
        relations = pd.DataFrame(selected["relations"])
        st.dataframe(relations, use_container_width=True)

        st.subheader("Graphe")
        graph_path = os.path.join(REPORTS_DIR, "incident_graph.graphml")
        if os.path.exists(graph_path):
            graph = nx.read_graphml(graph_path)
            subgraph_nodes = set()
            for event in selected["events"]:
                subgraph_nodes.add(event["event_id"])
            subgraph_nodes.add(selected["incident_id"])
            subgraph = graph.subgraph(subgraph_nodes)
            fig, ax = plt.subplots(figsize=(10, 6))
            pos = nx.spring_layout(subgraph, seed=42)
            nx.draw(
                subgraph,
                pos,
                ax=ax,
                with_labels=False,
                node_size=180,
                node_color="#9BD3F7",
                edge_color="#9AA1A8",
                alpha=0.9,
            )
            ax.set_title(selected["incident_id"])
            st.pyplot(fig)

        st.subheader("Informations manquantes")
        for item in selected["missing_information"]:
            st.write(f"- {item}")

        st.download_button(
            "Exporter le dossier d'incident JSON",
            data=json.dumps(selected, indent=2),
            file_name=f"{selected['incident_id']}.json",
            mime="application/json",
        )

with tab_rl:
    rl_path = os.path.join(REPORTS_DIR, "phase2_rl_comparison.csv")
    if os.path.exists(rl_path):
        rl = pd.read_csv(rl_path)
        st.subheader("Comparaison des politiques")
        st.dataframe(rl, use_container_width=True)

        scenario = st.selectbox("Scenario", rl["Scenario"].unique())
        scenario_data = rl[rl["Scenario"] == scenario]
        chart = scenario_data.set_index("Approach")[["Mean_Reward", "Decision_Reliability"]]
        st.bar_chart(chart)
    else:
        st.warning("Executez python src/04_phase2_rl_decision.py")

with tab_forensic:
    forensic_path = os.path.join(REPORTS_DIR, "phase2_forensic_summary.json")
    if os.path.exists(forensic_path):
        with open(forensic_path, "r", encoding="utf-8") as f:
            forensic = json.load(f)
        st.subheader("Indicateurs forensiques")
        col1, col2 = st.columns(2)
        col1.metric("Evenements analyses", forensic["total_events_analyzed"])
        col2.metric("Incidents detectes", forensic["total_incidents_detected"])
        st.write("Categories")
        st.bar_chart(pd.Series(forensic["incident_categories"]))
        st.write("Principales IP suspectes")
        st.dataframe(pd.DataFrame(list(forensic["top_attacker_ips"].items()), columns=["IP", "Nombre"]))
    else:
        st.warning("Executez python src/05_phase2_forensic_report.py")
