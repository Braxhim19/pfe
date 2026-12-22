# PFE - Reconstruction d'incidents de cybersecurite

Ce prototype couvre:
- le nettoyage et la normalisation des journaux d'authentification, systeme, serveur et firewall;
- la detection statistique et l'evaluation des modeles;
- la decision adaptative par apprentissage par renforcement;
- la reconstruction probabiliste des incidents par correlation temporelle/contextuelle;
- la chronologie, le graphe NetworkX et la generation d'un rapport explicable;
- une interface Streamlit de consultation.

## Executions

```powershell
python src/01_clean_and_parse.py
python src/02_train_and_evaluate.py
python src/03_detect_incidents.py
python src/04_phase2_rl_decision.py
python src/05_phase2_forensic_report.py
python src/06_reconstruct_incidents.py
streamlit run app.py
```

Options de reconstruction:

```powershell
python src/06_reconstruct_incidents.py --window-minutes 30 --threshold 0.45
python src/06_reconstruct_incidents.py --limit 500
```

## Sorties de reconstruction

- `reports/incident_reconstruction.json`: dossier d'incident, entites, relations et limites.
- `reports/incident_timeline.csv`: chronologie des evenements.
- `reports/incident_graph.graphml`: graphe NetworkX exploitable.
- `reports/reconstruction_evaluation.csv`: indicateurs descriptifs de regroupement.

La reconstruction reste probabiliste. Une relation partagee ou une proximite temporelle ne prouve pas une relation causale.
