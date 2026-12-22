"""
Reconstruction explicable d'incidents a partir de journaux multi-sources.

Produit :
- reports/incident_reconstruction.json
- reports/incident_timeline.csv
- reports/incident_graph.graphml
- reports/reconstruction_evaluation.csv
"""

import argparse
import json
import os

import networkx as nx
import pandas as pd

CLEAN_DIR = "data/cleaned"
REPORTS_DIR = "reports"


def parse_timestamp(value):
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    return ts


def load_events():
    text = pd.read_csv(os.path.join(CLEAN_DIR, "zero_trust_text_logs.csv"))
    firewall = pd.read_csv(os.path.join(CLEAN_DIR, "firewall_cleaned.csv"))
    events = []

    for i, row in text.iterrows():
        ts = parse_timestamp(row["timestamp"])
        if pd.isna(ts):
            continue
        events.append(
            {
                "event_id": f"text-{i:08d}",
                "timestamp": ts.isoformat(),
                "source": str(row["log_source"]),
                "host": str(row.get("host", "unknown")),
                "process": str(row.get("process", "unknown")),
                "src_ip": str(row.get("src_ip", "0.0.0.0")),
                "username": str(row.get("username", "unknown")),
                "resource": str(row.get("process", "unknown")),
                "session_id": "unknown",
                "incident_label": int(row["incident_label"]),
                "category": str(row["incident_category"]),
                "raw_message": str(row.get("raw_message", "")),
                "raw_reference": f"data/raw/{row['log_source']}.log",
                "timezone": "UTC",
            }
        )

    for i, row in firewall.head(5000).iterrows():
        ts = parse_timestamp(f"2025-12-10T{(i % 24):02d}:{(i % 60):02d}:00Z")
        if pd.isna(ts):
            continue
        events.append(
            {
                "event_id": f"firewall-{i:08d}",
                "timestamp": ts.isoformat(),
                "source": "firewall",
                "host": "fw-edge-01",
                "process": "firewall",
                "src_ip": "unknown",
                "username": "unknown",
                "resource": f"dst_port:{int(row['Destination Port'])}",
                "session_id": "unknown",
                "incident_label": int(row["incident_label"]),
                "category": str(row["incident_category"]),
                "raw_message": (
                    f"action={row['Action']} src_port={int(row['Source Port'])} "
                    f"dst_port={int(row['Destination Port'])}"
                ),
                "raw_reference": "data/raw/firewall.log",
                "timezone": "UTC",
            }
        )

    return pd.DataFrame(events)


def relation_score(a, b, window_minutes):
    ta = pd.to_datetime(a["timestamp"])
    tb = pd.to_datetime(b["timestamp"])
    delta_minutes = abs((tb - ta).total_seconds()) / 60.0
    if delta_minutes > window_minutes:
        return 0.0, []

    evidence = []
    score = 0.0

    if a["src_ip"] not in ("", "0.0.0.0", "127.0.0.1", "unknown") and a["src_ip"] == b["src_ip"]:
        score += 0.45
        evidence.append("same_ip")

    if a["username"] not in ("", "unknown", "system", "www-data") and a["username"] == b["username"]:
        score += 0.35
        evidence.append("same_user")

    if a["host"] not in ("", "unknown") and a["host"] == b["host"]:
        score += 0.15
        evidence.append("same_host")

    score += max(0.0, 0.25 * (1.0 - delta_minutes / window_minutes))
    evidence.append("temporal_proximity")

    if a["source"] == b["source"]:
        score += 0.05
        evidence.append("same_source")

    return min(score, 1.0), evidence


def reconstruct(events, window_minutes=30, threshold=0.45, limit=500):
    candidate_events = events[
        (events["incident_label"] == 1) & (events["source"] != "firewall")
    ].copy()
    if limit > 0:
        candidate_events = candidate_events.head(limit)
    graph = nx.Graph()
    for event in candidate_events.to_dict("records"):
        graph.add_node(event["event_id"], **event)

    edges = []
    ordered = sorted(candidate_events.to_dict("records"), key=lambda event: pd.to_datetime(event["timestamp"]))
    window_seconds = window_minutes * 60
    indexes = {
        "src_ip": {},
        "username": {},
    }
    records_by_id = {event["event_id"]: event for event in ordered}
    parent = {event["event_id"]: event["event_id"] for event in ordered}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    ignored = {"", "0.0.0.0", "127.0.0.1", "unknown", "system", "www-data"}
    for event in ordered:
        timestamp = pd.to_datetime(event["timestamp"])
        candidates = set()
        for key, value in (
            ("src_ip", event["src_ip"]),
            ("username", event["username"]),
        ):
            if value in ignored:
                continue
            lookup = indexes[key].setdefault(value, [])
            cutoff = timestamp - pd.Timedelta(seconds=window_seconds)
            lookup[:] = [item for item in lookup if item[0] >= cutoff]
            candidates.update(item[1] for item in lookup)
            lookup.append((timestamp, event["event_id"]))

        for candidate_id in candidates:
            candidate = records_by_id[candidate_id]
            score, evidence = relation_score(candidate, event, window_minutes)
            if score >= threshold:
                union(candidate_id, event["event_id"])
                relation = "+".join(evidence)
                graph.add_edge(candidate_id, event["event_id"], type=relation, confidence=round(score, 4))
                edges.append(
                    {
                        "source_event": candidate_id,
                        "target_event": event["event_id"],
                        "relation": relation,
                        "confidence": round(score, 4),
                    }
                )

    incidents = []
    for component_id, component in enumerate(nx.connected_components(graph), start=1):
        nodes = [graph.nodes[node] for node in component]
        labels = [node["incident_label"] for node in nodes]
        if not any(label == 1 for label in labels):
            continue

        timeline = sorted(nodes, key=lambda node: pd.to_datetime(node["timestamp"]))
        entity_ips = sorted({node["src_ip"] for node in timeline if node["src_ip"] not in ("unknown", "0.0.0.0", "127.0.0.1")})
        entity_users = sorted({node["username"] for node in timeline if node["username"] != "unknown"})
        entity_hosts = sorted({node["host"] for node in timeline if node["host"] != "unknown"})
        component_edges = [
            edge for edge in edges
            if edge["source_event"] in component and edge["target_event"] in component
        ]

        confidences = [edge["confidence"] for edge in component_edges]
        average_confidence = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
        incidents.append(
            {
                "incident_id": f"INC-{component_id:04d}",
                "period": {
                    "start": timeline[0]["timestamp"],
                    "end": timeline[-1]["timestamp"],
                },
                "entities": {
                    "ips": entity_ips,
                    "users": entity_users,
                    "hosts": entity_hosts,
                },
                "events": timeline,
                "relations": component_edges,
                "confidence": average_confidence,
                "missing_information": [
                    "session_id indisponible pour plusieurs sources",
                    "correspondance causale non prouvee",
                ],
                "status": "probable",
            }
        )

    for incident in incidents:
        graph.add_node(incident["incident_id"], type="incident", confidence=incident["confidence"])
        for event in incident["events"]:
            graph.add_edge(event["event_id"], incident["incident_id"], type="belongs_to", confidence=incident["confidence"])

    return graph, incidents


def write_outputs(graph, incidents):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, "incident_reconstruction.json"), "w", encoding="utf-8") as f:
        json.dump({"incidents": incidents, "rules": {
            "same_ip": 0.45,
            "same_user": 0.35,
            "same_host": 0.15,
            "temporal_proximity": "up to 0.25",
            "same_source": 0.05,
        }}, f, indent=2)

    timeline_rows = []
    for incident in incidents:
        for index, event in enumerate(incident["events"]):
            timeline_rows.append({
                "incident_id": incident["incident_id"],
                "sequence": index + 1,
                "timestamp": event["timestamp"],
                "source": event["source"],
                "host": event["host"],
                "username": event["username"],
                "src_ip": event["src_ip"],
                "resource": event["resource"],
                "category": event["category"],
                "incident_label": event["incident_label"],
                "raw_reference": event["raw_reference"],
                "event_id": event["event_id"],
                "observed_or_inferred": "observed",
            })
    pd.DataFrame(timeline_rows).to_csv(
        os.path.join(REPORTS_DIR, "incident_timeline.csv"), index=False
    )

    nx.write_graphml(graph, os.path.join(REPORTS_DIR, "incident_graph.graphml"))

    evaluation = []
    for incident in incidents:
        total = len(incident["events"])
        incident_events = sum(event["incident_label"] == 1 for event in incident["events"])
        evaluation.append({
            "incident_id": incident["incident_id"],
            "events": total,
            "observed_incident_events": incident_events,
            "context_precision_proxy": round(incident_events / total, 4) if total else 0.0,
            "average_relation_confidence": incident["confidence"],
        })
    pd.DataFrame(evaluation).to_csv(
        os.path.join(REPORTS_DIR, "reconstruction_evaluation.csv"), index=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-minutes", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--limit", type=int, default=500, help="Nombre d'evenements candidats; 0 conserve tous les evenements")
    args = parser.parse_args()

    events = load_events()
    graph, incidents = reconstruct(events, args.window_minutes, args.threshold, args.limit)
    write_outputs(graph, incidents)

    print(f"Evenements normalises : {len(events)}")
    print(f"Incidents reconstruits : {len(incidents)}")
    print("Rapports sauvegardes dans reports/")


if __name__ == "__main__":
    main()
