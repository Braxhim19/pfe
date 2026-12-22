"""
Phase 2 - Etape 2 : Correlation forensique multi-sources (authentication, system, server, firewall)
Extrait les indicateurs de compromission (IoCs), IPs suspectes, comptes cibles,
heures critiques et ports attaques pour l'investigation forensique.
"""

import json
import os
import pandas as pd

CLEAN_DIR = "data/cleaned"
REPORTS_DIR = "reports"


def main():
    df_text = pd.read_csv(os.path.join(CLEAN_DIR, "zero_trust_text_logs.csv"))
    df_fw = pd.read_csv(os.path.join(CLEAN_DIR, "firewall_cleaned.csv"))

    inc_text = df_text[df_text["incident_label"] == 1]
    inc_fw = df_fw[df_fw["incident_label"] == 1]

    # Top IPs suspectes dans les logs d'authentification / systeme
    top_ips = (
        inc_text[inc_text["src_ip"].isin(["0.0.0.0", "127.0.0.1"]) == False]["src_ip"]
        .value_counts()
        .head(10)
        .to_dict()
    )

    # Top comptes cibles
    top_users = (
        inc_text[inc_text["username"].isin(["unknown", "system", "www-data"]) == False]["username"]
        .value_counts()
        .head(10)
        .to_dict()
    )

    # Repartition par categorie d'incident
    cat_counts = inc_text["incident_category"].value_counts().to_dict()
    cat_counts["Network_Firewall_Threat"] = int(len(inc_fw))

    # Top heures d'incidents (analyse temporelle)
    peak_hours = inc_text["hour"].value_counts().head(5).to_dict()
    peak_hours = {int(k): int(v) for k, v in peak_hours.items()}

    # Top ports cibles dans firewall.log
    top_fw_ports = inc_fw["Destination Port"].value_counts().head(10).to_dict()
    top_fw_ports = {int(k): int(v) for k, v in top_fw_ports.items()}

    # Repartition des actions firewall sur incidents
    fw_actions = inc_fw["Action"].value_counts().to_dict()

    summary = {
        "total_events_analyzed": int(len(df_text) + len(df_fw)),
        "total_incidents_detected": int(len(inc_text) + len(inc_fw)),
        "incident_categories": cat_counts,
        "top_attacker_ips": top_ips,
        "top_targeted_accounts": top_users,
        "peak_incident_hours_utc": peak_hours,
        "top_targeted_firewall_ports": top_fw_ports,
        "firewall_incident_actions": fw_actions,
    }

    out_path = os.path.join(REPORTS_DIR, "phase2_forensic_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== SYNTHESE FORENSIQUE MULTI-SOURCES (PHASE 2) ===")
    print(f"Total evenements analyses : {summary['total_events_analyzed']}")
    print(f"Total incidents detectes  : {summary['total_incidents_detected']}")
    print(f"Categories d'incidents    : {cat_counts}")
    print(f"Top 5 IPs suspectes       : {dict(list(top_ips.items())[:5])}")
    print(f"Top 5 comptes cibles      : {dict(list(top_users.items())[:5])}")
    print(f"Top 5 ports firewall      : {dict(list(top_fw_ports.items())[:5])}")
    print(f"Actions firewall (menaces): {fw_actions}")
    print(f"Rapport sauvegarde dans   : {out_path}")


if __name__ == "__main__":
    main()
