"""
Phase 2 - Etape 1 : Prise de decision adaptative par Apprentissage par Renforcement (Q-Learning)
et comparaison avec des approches de reference (seuils statiques).

Critères evalues (conformement au sujet PFE) :
  - Qualite de detection & Fiabilite des decisions
  - Taux de fausses alertes (FPR bloquant) et taux d'attaques manquees (FNR)
  - Recompense cumulee / moyenne (compromis securite vs cout operationnel)
  - Cout computationnel (temps d'entrainement et latence par decision)
"""

import json
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CLEAN_DIR = "data/cleaned"
MODELS_DIR = "models"
REPORTS_DIR = "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

ACTIONS = {
    0: "ALLOW",
    1: "STEP_UP_MFA_QUARANTINE",
    2: "BLOCK_AND_ISOLATE",
}


def discretize_state(prob: float, source_type: int, severity_ctx: int) -> tuple:
    """Discretise l'observation Zero Trust en un etat MDP (risk_bin, source_type, severity_ctx)."""
    if prob < 0.20:
        risk_bin = 0
    elif prob < 0.40:
        risk_bin = 1
    elif prob < 0.60:
        risk_bin = 2
    elif prob < 0.80:
        risk_bin = 3
    else:
        risk_bin = 4
    return (risk_bin, source_type, severity_ctx)


def compute_reward(action: int, y_true: int, severity_ctx: int) -> float:
    """
    Fonction de recompense Zero Trust :
      - Penalise fortement les attaques manquees (Faux Negatifs) et les blocages abusifs (Faux Positifs).
      - Recompense la neutralisation d'incidents et l'absence de friction sur le trafic normal.
    """
    if y_true == 1:  # Incident reel
        if action == 2:
            return 10.0 + (2.0 if severity_ctx == 2 else 0.0)
        elif action == 1:
            return 4.0
        else:  # ALLOW sur un incident reel
            return -25.0 - (5.0 if severity_ctx == 2 else 0.0)
    else:  # Trafic normal
        if action == 0:
            return 3.0
        elif action == 1:
            return -2.0
        else:  # BLOCK sur trafic normal (fausse alerte bloquante)
            return -15.0


def build_rl_dataset():
    """Construit le jeu de donnees d'etats hors-echantillon (test sets Phase 1) pour le RL."""
    text_model = joblib.load(os.path.join(MODELS_DIR, "zero_trust_text_detector.joblib"))
    fw_model = joblib.load(os.path.join(MODELS_DIR, "zero_trust_firewall_detector.joblib"))

    # 1. Text logs (test split identique a Phase 1)
    df_text = pd.read_csv(os.path.join(CLEAN_DIR, "zero_trust_text_logs.csv"))
    text_cols = [
        "clean_message",
        "log_source",
        "hour",
        "is_off_hours",
        "is_external_ip",
        "is_privileged_user",
        "ip_event_frequency",
        "msg_length",
        "digit_count",
    ]
    _, X_t_test, _, y_t_test = train_test_split(
        df_text[text_cols], df_text["incident_label"], test_size=0.20, random_state=42, stratify=df_text["incident_label"]
    )
    probs_t = text_model.predict_proba(X_t_test)[:, 1]

    # Contexte de severite : 2 si privileged/freq>10, 1 si off_hours/external_ip, 0 sinon
    sev_t = np.where(
        (X_t_test["is_privileged_user"] == 1) | (X_t_test["ip_event_frequency"] > 10),
        2,
        np.where((X_t_test["is_off_hours"] == 1) | (X_t_test["is_external_ip"] == 1), 1, 0),
    )

    df_rl_text = pd.DataFrame(
        {
            "prob": probs_t,
            "source_type": 0,  # 0 = Host/Server Text Logs
            "severity_ctx": sev_t,
            "y_true": y_t_test.values,
        }
    )

    # 2. Firewall logs (test split identique a Phase 1)
    df_fw = pd.read_csv(os.path.join(CLEAN_DIR, "firewall_cleaned.csv"))
    fw_cols = [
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
        "bytes_per_packet",
        "send_receive_ratio",
        "is_well_known_dst_port",
        "is_nat_used",
    ]
    _, X_f_test, _, y_f_test = train_test_split(
        df_fw[fw_cols], df_fw["incident_label"], test_size=0.20, random_state=42, stratify=df_fw["incident_label"]
    )
    probs_f = fw_model.predict_proba(X_f_test)[:, 1]

    sev_f = np.where(
        (X_f_test["is_well_known_dst_port"] == 1) & (X_f_test["is_nat_used"] == 0),
        2,
        np.where(X_f_test["is_well_known_dst_port"] == 1, 1, 0),
    )

    df_rl_fw = pd.DataFrame(
        {
            "prob": probs_f,
            "source_type": 1,  # 1 = Network Firewall
            "severity_ctx": sev_f,
            "y_true": y_f_test.values,
        }
    )

    df_all = pd.concat([df_rl_text, df_rl_fw], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df_all


def train_q_learning(df_train: pd.DataFrame, episodes: int = 20, alpha: float = 0.15, gamma: float = 0.90):
    """Entraine un agent Q-Learning tabulaire sur l'environnement Zero Trust."""
    q_table = {}
    rng = np.random.default_rng(42)

    def get_q(state):
        if state not in q_table:
            q_table[state] = np.zeros(len(ACTIONS), dtype=float)
        return q_table[state]

    t0 = time.perf_counter()
    episode_rewards = []
    eps = 0.35

    probs = df_train["prob"].values
    srcs = df_train["source_type"].values
    sevs = df_train["severity_ctx"].values
    ys = df_train["y_true"].values
    n = len(df_train)

    for ep in range(episodes):
        total_r = 0.0
        indices = rng.permutation(n)
        for idx_pos, i in enumerate(indices):
            state = discretize_state(probs[i], int(srcs[i]), int(sevs[i]))
            q_vals = get_q(state)

            if rng.random() < eps:
                action = int(rng.integers(0, len(ACTIONS)))
            else:
                action = int(np.argmax(q_vals))

            reward = compute_reward(action, int(ys[i]), int(sevs[i]))
            total_r += reward

            next_i = indices[(idx_pos + 1) % n]
            next_state = discretize_state(probs[next_i], int(srcs[next_i]), int(sevs[next_i]))
            best_next_q = np.max(get_q(next_state))

            q_vals[action] += alpha * (reward + gamma * best_next_q - q_vals[action])

        episode_rewards.append(round(total_r / n, 4))
        eps = max(0.02, eps * 0.75)

    train_time = time.perf_counter() - t0
    return q_table, episode_rewards, train_time


def evaluate_policy(name: str, df_eval: pd.DataFrame, policy_fn) -> dict:
    """Evalue une politique de decision sur l'ensemble d'evaluation."""
    t0 = time.perf_counter()
    actions = [policy_fn(row) for _, row in df_eval.iterrows()]
    infer_time = time.perf_counter() - t0

    ys = df_eval["y_true"].values
    sevs = df_eval["severity_ctx"].values
    actions_arr = np.array(actions)

    rewards = [compute_reward(int(actions_arr[i]), int(ys[i]), int(sevs[i])) for i in range(len(df_eval))]
    total_reward = float(np.sum(rewards))
    mean_reward = float(np.mean(rewards))

    # Fiabilite des decisions :
    # - Sur incident (y=1) : action 1 ou 2 est consideree comme detectee/mitigee (action 2 optimale)
    # - Sur normal (y=0) : action 0 est optimale ; action 2 est une fausse alerte bloquante
    normal_mask = ys == 0
    incident_mask = ys == 1

    false_block_rate = float(np.mean(actions_arr[normal_mask] == 2)) if np.any(normal_mask) else 0.0
    false_mfa_rate = float(np.mean(actions_arr[normal_mask] == 1)) if np.any(normal_mask) else 0.0
    missed_attack_rate = float(np.mean(actions_arr[incident_mask] == 0)) if np.any(incident_mask) else 0.0
    mitigation_rate = float(np.mean(actions_arr[incident_mask] >= 1)) if np.any(incident_mask) else 0.0

    # Decision fiable = (y==0 & action==0) ou (y==1 & action>=1)
    reliable_decisions = np.mean(((ys == 0) & (actions_arr == 0)) | ((ys == 1) & (actions_arr >= 1)))

    return {
        "Approach": name,
        "Events_Evaluated": int(len(df_eval)),
        "Total_Reward": round(total_reward, 2),
        "Mean_Reward": round(mean_reward, 4),
        "Decision_Reliability": round(float(reliable_decisions), 4),
        "Attack_Mitigation_Rate": round(mitigation_rate, 4),
        "Missed_Attack_Rate_FNR": round(missed_attack_rate, 4),
        "False_Block_Rate_FPR": round(false_block_rate, 4),
        "False_MFA_Rate": round(false_mfa_rate, 4),
        "Eval_Latency_ms_per_event": round((infer_time / len(df_eval)) * 1000.0, 5),
    }


    """Scenario de derive/bruit (Concept Drift) : attaques furtives et fausses alertes reseau."""
    rng = np.random.default_rng(123)
    df_drift = df_eval.copy()
    # 1) Attaques furtives (probabilite ML degradee vers zone grise 0.32-0.48 sur contexte critique)
    stealth_mask = (df_drift["y_true"] == 1) & (df_drift["severity_ctx"] == 2)
    stealth_idx = df_drift[stealth_mask].index
    chosen_stealth = rng.choice(stealth_idx, size=int(len(stealth_idx) * 0.45), replace=False)
    df_drift.loc[chosen_stealth, "prob"] = rng.uniform(0.32, 0.48, size=len(chosen_stealth))

    # 2) Trafic normal bruyant (probabilite ML faussement elevee 0.52-0.74 sur contexte normal)
    noisy_mask = (df_drift["y_true"] == 0) & (df_drift["severity_ctx"] == 0)
    noisy_idx = df_drift[noisy_mask].index
    chosen_noisy = rng.choice(noisy_idx, size=int(len(noisy_idx) * 0.30), replace=False)
    df_drift.loc[chosen_noisy, "prob"] = rng.uniform(0.52, 0.74, size=len(chosen_noisy))
    return df_drift


def main():
    print("=== PHASE 2 : PRISE DE DECISION ADAPTATIVE (Q-LEARNING) ===")
    df_all = build_rl_dataset()
    df_rl_train, df_rl_eval = train_test_split(df_all, test_size=0.40, random_state=42, stratify=df_all["y_true"])
    print(f"Donnees RL : {len(df_rl_train)} entrainement | {len(df_rl_eval)} evaluation")

    q_table, ep_rewards, rl_train_time = train_q_learning(df_rl_train)
    print(f"Q-Learning entraine en {rl_train_time:.3f}s | Etats appris: {len(q_table)}")
    print(f"Progression recompense moyenne par episode: {ep_rewards}")

    # Sauvegarde de la Q-table
    joblib.dump(q_table, os.path.join(MODELS_DIR, "zero_trust_q_table.joblib"))

    # Politiques de reference vs Agent RL
    def baseline_binary_ml(row):
        return 2 if row["prob"] >= 0.50 else 0

    def baseline_static_3tier(row):
        if row["prob"] >= 0.70:
            return 2
        elif row["prob"] >= 0.30:
            return 1
        return 0

    def make_rl_policy(qt):
        def _policy(row):
            st = discretize_state(row["prob"], int(row["source_type"]), int(row["severity_ctx"]))
            if st in qt:
                return int(np.argmax(qt[st]))
            return 2 if row["prob"] >= 0.50 else 0
        return _policy

    results_clean = [
        evaluate_policy("Baseline 1: Binary Static (p>=0.5)", df_rl_eval, baseline_binary_ml),
        evaluate_policy("Baseline 2: 3-Tier Static (0.3/0.7)", df_rl_eval, baseline_static_3tier),
        evaluate_policy("Proposed: RL Adaptive (Q-Learning)", df_rl_eval, make_rl_policy(q_table)),
    ]

    # Evaluation sur scenario de derive (Concept Drift & attaques furtives)
    df_drift_train = df_rl_train.copy()
    rng_d = np.random.default_rng(99)
    sm = (df_drift_train["y_true"] == 1) & (df_drift_train["severity_ctx"] == 2)
    si = df_drift_train[sm].index
    cs = rng_d.choice(si, size=int(len(si) * 0.45), replace=False)
    df_drift_train.loc[cs, "prob"] = rng_d.uniform(0.32, 0.48, size=len(cs))

    nm = (df_drift_train["y_true"] == 0) & (df_drift_train["severity_ctx"] == 0)
    ni = df_drift_train[nm].index
    cn = rng_d.choice(ni, size=int(len(ni) * 0.30), replace=False)
    df_drift_train.loc[cn, "prob"] = rng_d.uniform(0.52, 0.74, size=len(cn))

    q_table_drift, _, drift_train_time = train_q_learning(df_drift_train)

    # Creation du jeu d'evaluation drift
    df_drift_eval = df_rl_eval.copy()
    sm_e = (df_drift_eval["y_true"] == 1) & (df_drift_eval["severity_ctx"] == 2)
    si_e = df_drift_eval[sm_e].index
    cs_e = rng_d.choice(si_e, size=int(len(si_e) * 0.45), replace=False)
    df_drift_eval.loc[cs_e, "prob"] = rng_d.uniform(0.32, 0.48, size=len(cs_e))

    nm_e = (df_drift_eval["y_true"] == 0) & (df_drift_eval["severity_ctx"] == 0)
    ni_e = df_drift_eval[nm_e].index
    cn_e = rng_d.choice(ni_e, size=int(len(ni_e) * 0.30), replace=False)
    df_drift_eval.loc[cn_e, "prob"] = rng_d.uniform(0.52, 0.74, size=len(cn_e))

    results_drift = [
        evaluate_policy("Baseline 1: Binary Static (p>=0.5)", df_drift_eval, baseline_binary_ml),
        evaluate_policy("Baseline 2: 3-Tier Static (0.3/0.7)", df_drift_eval, baseline_static_3tier),
        evaluate_policy("Proposed: RL Adaptive (Q-Learning)", df_drift_eval, make_rl_policy(q_table_drift)),
    ]

    comp_clean = pd.DataFrame(results_clean)
    comp_drift = pd.DataFrame(results_drift)
    comp_clean["Scenario"] = "Clean_Telemetry"
    comp_drift["Scenario"] = "Concept_Drift_Stealth"
    comp_all = pd.concat([comp_clean, comp_drift], ignore_index=True)
    comp_all.to_csv(os.path.join(REPORTS_DIR, "phase2_rl_comparison.csv"), index=False)

    with open(os.path.join(REPORTS_DIR, "phase2_rl_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "rl_train_time_sec": round(rl_train_time, 4),
                "rl_drift_train_time_sec": round(drift_train_time, 4),
                "states_learned_clean": len(q_table),
                "states_learned_drift": len(q_table_drift),
                "episode_mean_rewards": ep_rewards,
                "clean_comparison": results_clean,
                "drift_comparison": results_drift,
            },
            f,
            indent=2,
        )

    print("\n--- 1. Comparaison (Donnees propres) ---")
    print(comp_clean[["Approach", "Mean_Reward", "Decision_Reliability", "Missed_Attack_Rate_FNR", "False_Block_Rate_FPR", "Eval_Latency_ms_per_event"]].to_string(index=False))
    print("\n--- 2. Comparaison (Scenario Concept Drift & Attaques Furtives) ---")
    print(comp_drift[["Approach", "Mean_Reward", "Decision_Reliability", "Missed_Attack_Rate_FNR", "False_Block_Rate_FPR", "Eval_Latency_ms_per_event"]].to_string(index=False))


if __name__ == "__main__":
    main()
