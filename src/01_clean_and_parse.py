"""
Phase 1 - Etape 1 : Nettoyage des donnees, parsing et structuration Zero Trust
Sources :
  - data/raw/authentication.log (OpenSSH Loghub)
  - data/raw/firewall_uci.csv -> data/raw/firewall.log (UCI Internet Firewall Data)
  - data/raw/server.logs (Apache Loghub)
  - data/raw/system.logs (Linux Syslog Loghub)
"""

import ipaddress
import os
import re
from datetime import datetime
import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
CLEAN_DIR = "data/cleaned"
os.makedirs(CLEAN_DIR, exist_ok=True)


def is_external_ip(ip_str: str) -> int:
    """Retourne 1 si l'IP est publique/externe (non RFC1918), 0 sinon."""
    if not ip_str or pd.isna(ip_str):
        return 0
    try:
        ip_obj = ipaddress.ip_address(ip_str.strip())
        return int(not (ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_reserved))
    except ValueError:
        return 0


def mask_message(msg: str) -> str:
    """Normalise et masque les variables dynamiques (IPs, ports, PIDs, nombres) pour le NLP."""
    msg = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", msg)
    msg = re.sub(r"\bport\s+\d+\b", "port <PORT>", msg, flags=re.IGNORECASE)
    msg = re.sub(r"\[\d+\]", "[<PID>]", msg)
    msg = re.sub(r"\b\d+\b", "<NUM>", msg)
    msg = re.sub(r"\s+", " ", msg).strip()
    return msg


def parse_authentication_log(filepath: str) -> pd.DataFrame:
    """Parse et nettoie authentication.log (OpenSSH)."""
    pattern = re.compile(
        r"^([A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2})\s+(\S+)\s+([^\[:]+)(?:\[(\d+)\])?:\s+(.*)$"
    )
    rows = []
    raw_lines = 0
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_lines += 1
            m = pattern.match(line)
            if not m:
                continue
            ts_str, host, process, pid, msg = m.groups()
            dt = datetime.strptime(f"2025 {ts_str}", "%Y %b %d %H:%M:%S")

            ip_match = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", msg)
            src_ip = ip_match.group(1) if ip_match else None

            user_match = re.search(
                r"(?:Invalid user|for invalid user|for|user=)\s*([A-Za-z0-9._-]+)",
                msg,
            )
            username = user_match.group(1) if user_match else "unknown"

            # Detection d'incident basee sur les signatures forensiques SSH
            msg_lower = msg.lower()
            if any(
                k in msg_lower
                for k in [
                    "failed password",
                    "authentication failure",
                    "invalid user",
                    "possible break-in attempt",
                    "did not receive identification",
                    "bad protocol version",
                    "too many authentication failures",
                ]
            ):
                incident_label = 1
                category = "Brute_Force_Auth"
            else:
                incident_label = 0
                category = "Normal"

            rows.append(
                {
                    "timestamp": dt,
                    "hour": dt.hour,
                    "log_source": "authentication",
                    "host": host,
                    "process": process.strip(),
                    "src_ip": src_ip if src_ip else "0.0.0.0",
                    "username": username,
                    "raw_message": msg,
                    "clean_message": mask_message(msg),
                    "incident_label": incident_label,
                    "incident_category": category,
                }
            )

    df = pd.DataFrame(rows)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["timestamp", "src_ip", "raw_message"]).reset_index(drop=True)
    print(f"[authentication.log] Lignes brutes: {raw_lines} | Parsees: {before_dedup} | Apres dedup: {len(df)}")
    return df


def parse_system_log(filepath: str) -> pd.DataFrame:
    """Parse et nettoie system.logs (Linux syslog)."""
    pattern = re.compile(
        r"^([A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2})\s+(\S+)\s+([^\[:]+)(?:\[(\d+)\])?:\s*(.*)$"
    )
    rows = []
    raw_lines = 0
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_lines += 1
            m = pattern.match(line)
            if not m:
                continue
            ts_str, host, process, pid, msg = m.groups()
            dt = datetime.strptime(f"2025 {ts_str}", "%Y %b %d %H:%M:%S")

            ip_match = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", msg)
            src_ip = ip_match.group(1) if ip_match else "127.0.0.1"

            user_match = re.search(r"user=([A-Za-z0-9._-]+)", msg)
            username = user_match.group(1) if user_match else "system"

            msg_lower = msg.lower()
            if any(
                k in msg_lower
                for k in [
                    "authentication failure",
                    "check pass; user unknown",
                    "failed",
                    "error",
                    "alert",
                    "segfault",
                    "refused",
                    "illegal",
                    "attack",
                ]
            ):
                incident_label = 1
                category = "System_Security_Anomaly"
            else:
                incident_label = 0
                category = "Normal"

            rows.append(
                {
                    "timestamp": dt,
                    "hour": dt.hour,
                    "log_source": "system",
                    "host": host,
                    "process": process.strip(),
                    "src_ip": src_ip,
                    "username": username,
                    "raw_message": msg,
                    "clean_message": mask_message(msg),
                    "incident_label": incident_label,
                    "incident_category": category,
                }
            )

    df = pd.DataFrame(rows)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["timestamp", "process", "raw_message"]).reset_index(drop=True)
    print(f"[system.logs]        Lignes brutes: {raw_lines} | Parsees: {before_dedup} | Apres dedup: {len(df)}")
    return df


def parse_server_log(filepath: str) -> pd.DataFrame:
    """Parse et nettoie server.logs (Apache server logs)."""
    pattern = re.compile(
        r"^\[([A-Za-z]{3}\s+[A-Za-z]{3}\s+\d{2}\s+\d{2}:\d{2}:\d{2}\s+\d{4})\]\s+\[(\w+)\]\s+(.*)$"
    )
    rows = []
    raw_lines = 0
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_lines += 1
            m = pattern.match(line)
            if not m:
                continue
            ts_str, level, msg = m.groups()
            dt = datetime.strptime(ts_str, "%a %b %d %H:%M:%S %Y")

            ip_match = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", msg)
            src_ip = ip_match.group(1) if ip_match else "127.0.0.1"

            level_lower = level.lower()
            msg_lower = msg.lower()
            if level_lower in ("error", "crit", "alert", "emerg") or any(
                k in msg_lower for k in ["error", "fail", "denied", "invalid", "timeout", "refused"]
            ):
                incident_label = 1
                category = "Server_Service_Anomaly"
            else:
                incident_label = 0
                category = "Normal"

            rows.append(
                {
                    "timestamp": dt,
                    "hour": dt.hour,
                    "log_source": "server",
                    "host": "web-server-01",
                    "process": f"apache-{level_lower}",
                    "src_ip": src_ip,
                    "username": "www-data",
                    "raw_message": msg,
                    "clean_message": mask_message(msg),
                    "incident_label": incident_label,
                    "incident_category": category,
                }
            )

    df = pd.DataFrame(rows)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["timestamp", "process", "raw_message"]).reset_index(drop=True)
    print(f"[server.logs]        Lignes brutes: {raw_lines} | Parsees: {before_dedup} | Apres dedup: {len(df)}")
    return df


def prepare_and_clean_firewall(csv_path: str, log_out_path: str) -> pd.DataFrame:
    """Nettoie firewall_uci.csv, genere firewall.log brut et extrait les features Zero Trust."""
    df = pd.read_csv(csv_path)
    raw_count = len(df)

    # Nettoyage : suppression des doublons, valeurs manquantes et valeurs negatives aberrantes
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    numeric_cols = [
        "Source Port",
        "Destination Port",
        "NAT Source Port",
        "NAT Destination Port",
        "Bytes",
        "Bytes Sent",
        "Bytes Received",
        "Packets",
        "Elapsed Time (sec)",
        "pkts_sent",
        "pkts_received",
    ]
    for col in numeric_cols:
        df = df[df[col] >= 0]
    df["Action"] = df["Action"].astype(str).str.strip().str.lower()
    df = df[df["Action"].isin(["allow", "deny", "drop", "reset-both"])].reset_index(drop=True)

    # Generation du fichier firewall.log (format syslog lisible pour l'architecture PFE)
    sample_for_log = df.head(5000)
    with open(log_out_path, "w", encoding="utf-8") as f:
        for idx, row in sample_for_log.iterrows():
            f.write(
                f"2025-12-10T{(idx % 24):02d}:{(idx % 60):02d}:00Z fw-edge-01 "
                f"action={row['Action']} src_port={row['Source Port']} dst_port={row['Destination Port']} "
                f"nat_src={row['NAT Source Port']} nat_dst={row['NAT Destination Port']} "
                f"bytes={row['Bytes']} packets={row['Packets']} elapsed={row['Elapsed Time (sec)']}s\n"
            )

    # Feature engineering reseau sans fuite de donnees
    df["bytes_per_packet"] = df["Bytes"] / df["Packets"].replace(0, 1)
    df["send_receive_ratio"] = (df["Bytes Sent"] + 1) / (df["Bytes Received"] + 1)
    df["is_well_known_dst_port"] = (df["Destination Port"] <= 1024).astype(int)
    df["is_nat_used"] = ((df["NAT Source Port"] > 0) | (df["NAT Destination Port"] > 0)).astype(int)

    # Label binaire : allow = 0 (Normal), deny/drop/reset-both = 1 (Incident reseau)
    df["incident_label"] = (df["Action"] != "allow").astype(int)
    df["incident_category"] = np.where(df["incident_label"] == 1, "Network_Firewall_Threat", "Normal")

    print(f"[firewall.log]       Lignes brutes: {raw_count} | Apres nettoyage/dedup: {len(df)}")
    return df


def add_zero_trust_features(df: pd.DataFrame) -> pd.DataFrame:
    """Enrichit les logs textuels unifies avec des indicateurs contextuels Zero Trust."""
    df = df.copy()
    df["is_off_hours"] = ((df["hour"] < 8) | (df["hour"] > 18)).astype(int)
    df["is_external_ip"] = df["src_ip"].apply(is_external_ip)
    df["is_privileged_user"] = df["username"].str.lower().isin(
        ["root", "admin", "administrator", "webmaster", "oracle", "postgres"]
    ).astype(int)

    ip_counts = df["src_ip"].value_counts().to_dict()
    df["ip_event_frequency"] = df["src_ip"].map(ip_counts).fillna(1).astype(int)
    df["msg_length"] = df["clean_message"].str.len()
    df["digit_count"] = df["raw_message"].str.count(r"\d")
    return df


def main():
    print("=== PHASE 1 : NETTOYAGE ET STRUCTURATION ZERO TRUST ===")
    auth_df = parse_authentication_log(os.path.join(RAW_DIR, "authentication.log"))
    sys_df = parse_system_log(os.path.join(RAW_DIR, "system.logs"))
    srv_df = parse_server_log(os.path.join(RAW_DIR, "server.logs"))
    fw_df = prepare_and_clean_firewall(
        os.path.join(RAW_DIR, "firewall_uci.csv"),
        os.path.join(RAW_DIR, "firewall.log"),
    )

    auth_df = add_zero_trust_features(auth_df)
    sys_df = add_zero_trust_features(sys_df)
    srv_df = add_zero_trust_features(srv_df)

    auth_df.to_csv(os.path.join(CLEAN_DIR, "auth_cleaned.csv"), index=False)
    sys_df.to_csv(os.path.join(CLEAN_DIR, "system_cleaned.csv"), index=False)
    srv_df.to_csv(os.path.join(CLEAN_DIR, "server_cleaned.csv"), index=False)
    fw_df.to_csv(os.path.join(CLEAN_DIR, "firewall_cleaned.csv"), index=False)

    # Dataset unifie pour l'entrainement multi-sources (auth + system + server)
    unified_logs = pd.concat([auth_df, sys_df, srv_df], ignore_index=True)
    unified_logs.to_csv(os.path.join(CLEAN_DIR, "zero_trust_text_logs.csv"), index=False)

    print("\n--- Resume des donnees nettoyees ---")
    for name, d in [
        ("authentication", auth_df),
        ("system", sys_df),
        ("server", srv_df),
        ("firewall", fw_df),
        ("unified_text_logs", unified_logs),
    ]:
        pos = int(d["incident_label"].sum())
        tot = len(d)
        print(f"{name:18s}: {tot:6d} lignes | Incidents: {pos:6d} ({pos/tot*100:5.2f}%)")


if __name__ == "__main__":
    main()
