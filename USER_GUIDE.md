# User Guide - ML Model Selection Agent

An AI agent that looks at your dataset, reasons over a **Prolog knowledge base** and tells you which
machine-learning algorithm to try first - and why.

## 1. Install and run (Windows, VS Code)

1. Install **SWI-Prolog** (64-bit) from https://www.swi-prolog.org/download/stable and tick "Add to PATH".
2. Open this folder in VS Code and open the terminal (Ctrl + `).
3. Install the packages (once):
   ```
   pip install -r requirements.txt
   ```
4. Check everything works:
   ```
   swipl --version
   python tests/test_agent.py
   ```
   Every line should say `PASS`.
5. Start the app:
   ```
   streamlit run app.py
   ```
   It opens at http://localhost:8501. Press Ctrl + C in the terminal to stop it.
   Do not use `python app.py`.

## 2. How the agent works

```
CSV file -> Python analyses it -> facts (problem_type(classification). ...)
         -> asserted into Prolog -> rules score every algorithm
         -> ranking + reasons + advice -> dashboard
```

Prolog does the thinking: the knowledge base (`prolog/*.pl`) holds the facts about algorithms and the
rules that add or remove points. Python only reads the CSV and draws the screens.

## 3. Quick tour (2 minutes)

1. **Dataset Analyzer** - click *Load sample (diabetes)*. You see rows, columns, problem type, a preview,
   the *Prolog facts sent*, and the agent's top pick.
2. **AI Recommender** - read the summary, the ranked list and the advice.
3. Scroll to **Why / why not?** and pick *K-Means*. It is ruled out for classification and Prolog says why.
   Pick another algorithm to see points gained, points lost and what the top choice has that it lacks.
4. Click **Download report (.md)** or **Download ranking (.csv)**.
5. **Comparison** - click *Train and compare* to test the recommended models with 5-fold cross-validation.
   Download the report again to include these measured results.
6. **Ask AI** - try *Can I use KNN for classification?* or *Which algorithm is easy to understand?*
7. **Prolog Explorer** - run the example queries and read the `.pl` files.

## 4. Using your own data

- Upload a CSV on the **Dataset Analyzer** page (the first row must be the column names).
- Choose the **Target column** (the thing you want to predict). Choose *(none - clustering)* if there is none.
- **Problem type** and **Non-linear relationships?** are set to `auto`; change them only if you know better.
- Tick **Interpretable model** if you need a model that is easy to explain.
- Changing any of these re-runs the Prolog reasoning straight away.

## 5. Prolog Explorer - queries to try

Type a query without the final dot, or pick an example.

| Query | What it asks |
|---|---|
| `recommend(A, classification)` | Which algorithms support classification? |
| `property(A, interpretable)` | Which algorithms are interpretable? |
| `pros(svm, P), cons(svm, C)` | Strengths and weaknesses of SVM |
| `algorithms_with(handles_missing, L)` | Which handle missing values? |
| `score(A, S)` | Score of every algorithm (needs a dataset first) |
| `ranked_row(Rank, A, S)` | The final ranking (needs a dataset first) |
| `penalty(A, Points, Reason)` | Where points were lost (needs a dataset first) |
| `excluded(A, Reason)` | Which algorithms are ruled out and why (needs a dataset first) |
| `supports(kmeans, classification)` | Yes/no question - shows `true.` or `false.` |

Only predicates from the project's own `.pl` files are allowed, so the box cannot run anything else.

## 6. Reading the scores

A score is the number of knowledge-base rules that match your dataset (each rule adds or subtracts points).
It is a **heuristic, not proof of accuracy**. The **Comparison** page trains the models so you can check.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `Could not start SWI-Prolog` | Install SWI-Prolog and make sure `swipl --version` works; restart VS Code after installing. |
| `requirements.txt` not found | You are in the wrong folder. `cd` into the folder that contains `app.py`. |
| Streamlit prints "This is a Streamlit app" | Start it with `streamlit run app.py`, not `python app.py`. |
| Sidebar says `swipl-subprocess` instead of `pyswip` | Fine - the app still works. It means PySWIP could not load and it calls `swipl` directly. |
| XGBoost is skipped on the Comparison page | `pip install xgboost` (optional). |
| Port already in use | `streamlit run app.py --server.port 8502` |

## 8. Extending the knowledge base

Add `algorithm/1`, `supports/2`, `property/2`, `explain/2`, `pros/2` and `cons/2` facts, and an estimator in
`modules/model_evaluator.py`. Add a rule by writing a new `reason/3` clause in `prolog/selection_rules.pl`.
Run `python tests/test_agent.py` afterwards.
