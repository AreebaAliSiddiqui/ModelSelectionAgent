# Intelligent ML Model Selection Agent
Prolog (knowledge base + reasoning) + Python (dataset analysis) + Streamlit (dashboard).

## How it works
CSV upload -> `dataset_analyzer.py` (Pandas) -> facts such as `problem_type(classification).`
-> asserted into SWI-Prolog via PySWIP -> `selection_rules.pl` scores every candidate algorithm
(`reason/3` rules add/subtract points and carry the explanation) -> ranked list, reasons,
pre-processing advice -> dashboard / chatbot.

> Scores = how many knowledge-base rules match the dataset. They are heuristics, **not**
> proof of higher accuracy. The *Comparison* page trains the models to verify this.

## Setup
1. Install **SWI-Prolog** (https://www.swi-prolog.org/download/stable) and make sure `swipl` is on PATH
   (use the 64-bit build with 64-bit Python).
2. `pip install -r requirements.txt`
3. `streamlit run app.py`  (do NOT use `python app.py`; on Windows you can double-click `run_app.bat`)

If PySWIP cannot load, the connector automatically falls back to calling `swipl` directly.

## Pages
- **Dataset Analyzer** - upload CSV, choose target, see stats, charts, the Prolog facts sent and the top pick.
- **AI Recommender** - ranked algorithms, reasons that fired, advice, a **Why / why not?** panel for any
  algorithm (even ruled-out ones) and downloads of a Markdown report and a CSV ranking.
- **Ask AI** - chatbot; every answer comes from Prolog queries.
- **Prolog Explorer** - run your own Prolog queries and read the `.pl` knowledge base files.
- **Comparison** - 5-fold cross-validation of the recommended models (or K-Means silhouette).

See `USER_GUIDE.md` for a step-by-step walkthrough.

## Prolog files
| File | Content |
|---|---|
| `knowledge_base.pl` | algorithms, `supports/2`, `property/2`, `recommend/2`, `best_for_*` |
| `selection_rules.pl` | dynamic dataset facts, `reason/3`, `score/2`, recursive `sum_points/2`, `ranked/1`, `ranked_row/3`, why / why-not rules (`excluded/2`, `bonus/3`, `penalty/3`, `missing_vs_top/3`), `advice/1` |
| `explanations.pl` | `explain/2`, `pros/2`, `cons/2` |

Try directly: `swipl prolog/load.pl` then `?- recommend(A, classification).`

## Testing
`python tests/test_agent.py` (or `pytest tests`). Sample data (synthetic): `datasets/`.

## Extending
Add a new algorithm = add `algorithm/1`, `supports/2`, `property/2`, `explain/2`, `pros/cons`
facts (and an estimator in `model_evaluator.py`). Add a rule = add a `reason/3` clause.

## Contributors 
Abdullah Haroon 
https://github.com/abdullahbajeer -Contributor
