"""
Phase 1 - Etape 3 : Demonstration de detection d'incidents Zero Trust
Charge les modeles entraines (texte + firewall) et calcule :
  - La probabilite d'incident (0.0 a 1.0)
  - Le Score de Confiance Zero Trust (Trust Score = 100 * (1 - prob_incident))
  - La decision adaptative (ALLOW / STEP_UP_MFA / BLOCK_AND_ISOLATE)
"""

import os
import joblib
import pandas as pd

MODELS_DIR = "models"


def zero_trust_decision(prob_incident: float) -> tuple[float, str]:
    """Calcule le Trust Score (0-100) et la decision adaptative Zero Trust."""
    trust_score = round((1.0 - prob_incident) * 100.0, 2)
    if prob_incident >= 0.80:
        return trust_score, "BLOCK_AND_ISOLATE (Incident Critique)"
    if prob_incident >= 0.40:
        return trust_score, "STEP_UP_MFA / QUARANTINE (Suspect)"
    return trust_score, "ALLOW (Normal)"


def main():
    text_model = joblib.load(os.path.join(MODELS_DIR, "zero_trust_text_detector.joblib"))
    fw_model = joblib.load(os.path.join(MODELS_DIR, "zero_trust_firewall_detector.joblib"))

    # Exemples realistes issus des 3 fichiers logs textuels
    sample_text_logs = pd.DataFrame(
        [
            {
                "clean_message": "Accepted password for alice from <IP> port <PORT> ssh2",
                "log_source": "authentication",
                "hour": 10,
                "is_off_hours": 0,
                "is_external_ip": 0,
                "is_privileged_user": 0,
                "ip_event_frequency": 2,
                "msg_length": 55,
                "digit_count": 6,
            },
            {
                "clean_message": "Invalid user webmaster from <IP>",
                "log_source": "authentication",
                "hour": 3,
                "is_off_hours": 1,
                "is_external_ip": 1,
                "is_privileged_user": 1,
                "ip_event_frequency": 45,
                "msg_length": 32,
                "digit_count": 11,
            },
            {
                "clean_message": "authentication failure; logname= uid=<NUM> euid=<NUM> tty=NODEVssh ruser= rhost=<IP> user=root",
                "log_source": "system",
                "hour": 2,
                "is_off_hours": 1,
                "is_external_ip": 1,
                "is_privileged_user": 1,
                "ip_event_frequency": 30,
                "msg_length": 92,
                "digit_count": 12,
            },
            {
                "clean_message": "mod_jk child workerEnv in error state <NUM>",
                "log_source": "server",
                "hour": 4,
                "is_off_hours": 1,
                "is_external_ip": 0,
                "is_privileged_user": 0,
                "ip_event_frequency": 5,
                "msg_length": 43,
                "digit_count": 1,
            },
        ]
    )

    probs_text = text_model.predict_proba(sample_text_logs)[:, 1]
    print("=== DETECTION D'INCIDENTS ZERO TRUST (Logs Auth / System / Server) ===")
    for idx, row in sample_text_logs.iterrows():
        trust, decision = zero_trust_decision(probs_text[idx])
        print(
            f"[{row['log_source']:14s}] Prob={probs_text[idx]:.4f} | Trust={trust:6.2f}/100 | "
            f"Decision={decision} | Msg='{row['clean_message'][:55]}...'"
        )

    # Exemples issus de firewall.log
    sample_fw_logs = pd.DataFrame(
        [
            {
                "Source Port": 57222,
                "Destination Port": 53,
                "NAT Source Port": 54587,
                "NAT Destination Port": 53,
                "Bytes": 177,
                "Bytes Sent": 94,
                "Bytes Received": 83,
                "Packets": 2,
                "Elapsed Time (sec)": 30,
                "pkts_sent": 1,
                "pkts_received": 1,
                "bytes_per_packet": 88.5,
                "send_receive_ratio": 1.13,
                "is_well_known_dst_port": 1,
                "is_nat_used": 1,
            },
            {
                "Source Port": 44312,
                "Destination Port": 445,
                "NAT Source Port": 0,
                "NAT Destination Port": 0,
                "Bytes": 66,
                "Bytes Sent": 66,
                "Bytes Received": 0,
                "Packets": 1,
                "Elapsed Time (sec)": 0,
                "pkts_sent": 1,
                "pkts_received": 0,
                "bytes_per_packet": 66.0,
                "send_receive_ratio": 67.0,
                "is_well_known_dst_port": 1,
                "is_nat_used": 0,
            },
        ]
    )

    probs_fw = fw_model.predict_proba(sample_fw_logs)[:, 1]
    print("\n=== DETECTION D'INCIDENTS ZERO TRUST (Logs Firewall) ===")
    for idx, row in sample_fw_logs.iterrows():
        trust, decision = zero_trust_decision(probs_fw[idx])
        print(
            f"[DstPort={int(row['Destination Port']):5d}] Prob={probs_fw[idx]:.4f} | "
            f"Trust={trust:6.2f}/100 | Decision={decision}"
        )


if __name__ == "__main__":
    main()
