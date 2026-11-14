% ============================================================
%  selection_rules.pl - Rule-based reasoning over dataset facts
%  Python asserts the dataset facts below at run time.
% ============================================================

:- dynamic problem_type/1, dataset_type/1, dataset_size/1, target_classes/1,
           has_missing_values/1, class_imbalance/1, feature_level/1,
           has_categorical/1, nonlinear/1, need_interpretable/1.

% ---- Candidate gate: algorithm must support the problem type
candidate(A) :- problem_type(P), supports(A, P).

% ---- reason(Algorithm, Points, Explanation) ---------------
reason(A, 3, Text) :-
    problem_type(P), supports(A, P),
    format(atom(Text), 'Supports ~w problems', [P]).

reason(A, 2, 'Strong performer on tabular data') :-
    dataset_type(tabular), problem_type(P), P \== clustering,
    property(A, tabular_strong), candidate(A).

reason(A, 2, 'Scales well to large datasets') :-
    dataset_size(large), property(A, scales_large), candidate(A).
reason(A, -2, 'Training/prediction becomes slow on large datasets') :-
    dataset_size(large), property(A, slow_on_large), candidate(A).
reason(A, 1, 'Works well on small datasets') :-
    dataset_size(small), property(A, good_small), candidate(A).

reason(A, 2, 'Well suited to binary classification') :-
    problem_type(classification), target_classes(2),
    property(A, binary_strong), candidate(A).
reason(A, 2, 'Handles multi-class targets well') :-
    problem_type(classification), target_classes(N), N > 2,
    property(A, multiclass_strong), candidate(A).

reason(A, 2, 'Handles missing values natively') :-
    has_missing_values(yes), property(A, handles_missing), candidate(A).
reason(A, -1, 'Needs missing values imputed first') :-
    has_missing_values(yes), \+ property(A, handles_missing), candidate(A).

reason(A, 2, 'Can cope with class imbalance (class weights)') :-
    class_imbalance(yes), property(A, handles_imbalance), candidate(A).

reason(A, 3, 'Highly interpretable (requested)') :-
    need_interpretable(yes), property(A, interpretable), candidate(A).
reason(A, -1, 'Black-box model - harder to interpret') :-
    need_interpretable(yes), \+ property(A, interpretable), candidate(A).

reason(A, 2, 'Captures non-linear relationships') :-
    nonlinear(yes), property(A, handles_nonlinear), candidate(A).
reason(A, 2, 'Linear relationships are enough - a simple model fits well') :-
    nonlinear(no), property(A, linear_ok), candidate(A).

reason(A, 1, 'Handles categorical features well (after encoding)') :-
    has_categorical(yes), property(A, handles_categorical), candidate(A).

reason(A, 2, 'Good for high-dimensional data') :-
    feature_level(high), property(A, good_high_dim), candidate(A).

reason(A, 1, 'Fast, simple baseline to start with') :-
    property(A, baseline), candidate(A).

% ---- Score and ranking ------------------------------------
score(A, Score) :-
    candidate(A),
    findall(P, reason(A, P, _), Ps),
    sum_list(Ps, Score).

reasons(A, Texts) :-
    findall(T, reason(A, _, T), Texts0),
    list_to_set(Texts0, Texts).

% ranked(-List): Score-Algorithm pairs, best first
ranked(Sorted) :-
    findall(S-A, score(A, S), Pairs),
    keysort(Pairs, Asc),
    reverse(Asc, Sorted).

% ---- Pre-processing / strategy advice ---------------------
advice('Missing values detected: impute (median/mode) or use XGBoost, which handles them natively.') :-
    has_missing_values(yes).
advice('Class imbalance detected: use class weights or resampling, and judge models with F1/recall instead of accuracy.') :-
    class_imbalance(yes).
advice('Small dataset: prefer simple models and use cross-validation to avoid overfitting.') :-
    dataset_size(small).
advice('Large dataset: start with fast models; avoid KNN/SVM unless you subsample.') :-
    dataset_size(large).
advice('Categorical features detected: one-hot encode them before using linear or distance-based models.') :-
    has_categorical(yes).
advice('Many features: consider regularisation or feature selection.') :-
    feature_level(high).
advice('Clustering is unsupervised: scale features and choose k with the elbow/silhouette method.') :-
    problem_type(clustering).

all_advice(L) :- findall(T, advice(T), L0), list_to_set(L0, L).

strategy('Start with a Logistic Regression baseline, then compare Random Forest and XGBoost.') :-
    problem_type(classification).
strategy('Start with a Linear Regression baseline, then compare Random Forest and XGBoost.') :-
    problem_type(regression).
strategy('Run K-Means for several values of k and compare silhouette scores.') :-
    problem_type(clustering).

% ---- Reset ------------------------------------------------
clear_dataset_facts :-
    retractall(problem_type(_)), retractall(dataset_type(_)),
    retractall(dataset_size(_)), retractall(target_classes(_)),
    retractall(has_missing_values(_)), retractall(class_imbalance(_)),
    retractall(feature_level(_)), retractall(has_categorical(_)),
    retractall(nonlinear(_)), retractall(need_interpretable(_)).
