# stockmaxxers — HRT Synthetic Market Prediction Challenge

## Aufgabe
- Pro **Session** eine synthetische Aktie mit 100 Bars + fiktiven News-Headlines.
- Sichtbar: Bars 0–49 (`HALFWAY_BAR`) + Headlines bis Bar 49. Position bei Close Bar 49, gehalten `HORIZON_BARS=10` bis Close Bar 59.
- Ziel: Funktion `fn(row: pd.Series) -> float`, die den **marktbereinigten** Return 49→59 vorhersagt.
- Score: Sharpe `sqrt(252) * mean(pred*ret) / std(pred*ret)` über alle Sessions (1 Session = 1 Tag).
- Daten: 10.000 In-Sample-Sessions (`ins_*`, mit Returns), 10.000 Out-of-Sample (`oos_*`, ohne Returns).
- Row-Spalten: `open/high/low/close` (Arrays à 50, Start bei 1.0), `headlines` (Liste), `headline_bars` (Liste), in-sample zusätzlich `returns`.

## Dateien
- `algoarena.ipynb` — Arbeitsnotebook (Kernel: `.venv`).
- `sessions.py` — vorgegebenes Framework (Daten laden, Backtest, Submission-Export).
- `*.parquet` — Rohdaten, gitignored.

## Quellen
- Original-Notebook (Colab): https://colab.research.google.com/drive/1r-w0rWHt5SiQ_l3zrUfvj_uc3jSoTkZ6
- Daten + `sessions.py` (Drive): https://drive.google.com/drive/folders/1mYOtE9R-XtdcJ4cPVpQYAxiPLD1Dm4vX
- Daten nach frischem Clone holen (Parquet ist gitignored):
  `.venv/bin/gdown --folder https://drive.google.com/drive/folders/1mYOtE9R-XtdcJ4cPVpQYAxiPLD1Dm4vX -O dl && mv dl/*.parquet . && rm -r dl`

## Submission
- CSV mit Header `headline_id,pred`, eine Zeile pro OOS-Session (`headline_id` = Session-Nummer). `sessions.write_submission(...)` erzeugt genau das als `predictions.csv`.
- Upload in Arcade → „Submit". Score = OOS-Sharpe (kann negativ sein), erscheint im Live-Leaderboard.

## Befehle
- Pakete: `uv pip install --python .venv/bin/python <pkg>` (nur ins Projekt-venv, nie global).
- Jupyter: `.venv/bin/jupyter lab` bzw. VS Code mit Kernel `.venv`.
- Headless-Test von Code: `MPLBACKEND=Agg .venv/bin/python script.py`.
- In-Sample-Backtest: `sessions.run_ins_backtest(fn, subsample_fraction=..., subsample_seed=...)`.
- OOS-Predictions: `sessions.get_oos_predictions(fn)` → `sessions.write_submission(prediction_df=...)` → `predictions.csv`.

## Harte Regeln
- `sessions.py` und `*.parquet` **nie ändern** — Submission-Format hängt daran.
- **Kein Lookahead:** Prediction-Funktion nutzt nur ihre `row`. `get_ins_full_bars()` / `get_ins_full_headlines()` und `returns` nur für Research, nie in einer Prediction oder einem Feature, das in die Prediction fließt.
- **Nur 10 Uploads:** `write_submission` und Upload auf arcade nur nach Pauls OK.

## Git-Workflow (GitHub-Ruleset `main-schutz`, gilt auch für Admins)
- Kein direkter Push auf `main`, kein Force-Push, kein Löschen. Alles über Branch → PR.
- PR braucht 1 Approval von jemand anderem als dem letzten Pusher; neue Pushes verwerfen alte Approvals; alle Review-Threads müssen resolved sein.
- Nur Squash-Merge (PR-Titel = Commit-Message), lineare History, Branch muss aktuell mit `main` sein; Branch wird nach Merge automatisch gelöscht.
- CI-Check `checks` (`.github/workflows/checks.yml`) muss grün sein: `sessions.py` unverändert (SHA256), keine `*.parquet`/`*.csv` im Repo, Notebooks ohne Outputs, Python-Syntax.
- Branch-Namen: `<name>/<thema>`, z. B. `paul/headline-sentiment`.
- Notebook-Outputs: nach dem Klonen einmal `uv pip install --python .venv/bin/python nbstripout && .venv/bin/nbstripout --install` — entfernt Outputs beim `git add`, lokal bleiben sie erhalten.

## Methodik
- Nie auf den vollen In-Sample-Sharpe optimieren: Train/Holdout-Split oder K-Fold **über Sessions**. Sessions sind unabhängige synthetische Aktien — Walk-forward unnötig.
- Konstanter Bias bringt nichts (Returns marktbereinigt). Positionsgröße = Prediction, also zählt Kalibrierung/Skalierung, nicht nur das Vorzeichen.
- Features möglichst vektorisiert vorab berechnen; `get_*_predictions` läuft per `progress_apply` zeilenweise.
- Funktion muss float liefern; NaN/inf werden von `sessions` zu 0.
- Fehler debuggen: `sessions.get_last_error().sample`.
- Große DataFrame-/Parquet-Outputs über context-mode (`ctx_execute`), nicht in den Chat.

## Ergebnis-Log
| Hypothese | Sharpe Train | Sharpe Holdout | Hochgeladen (OOS-Sharpe) |
|---|---|---|---|
| `keyword_predictor` (Vorlage: „secures" +1, „decline" −1), voller INS | 0.57 | – | nein |
