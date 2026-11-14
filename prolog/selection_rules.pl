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
% sum_points(+Points, -Total): recursive sum of a list of integers
%   sum_points([], 0).
%   sum_points([3,2,-1], T)  gives  T = 4
sum_points([], 0).
sum_points([P|Ps], Total) :-
    sum_points(Ps, Rest),
    Total is P + Rest.

score(A, Score) :-
    candidate(A),
    findall(P, reason(A, P, _), Ps),
    sum_points(Ps, Score).

reasons(A, Texts) :-
    findall(T, reason(A, _, T), Texts0),
    list_to_set(Texts0, Texts).

% ranked(-List): Score-Algorithm pairs, best first.
% Ties are broken alphabetically, so the order is always the same.
% (Scores are negated so that msort/2 puts the highest score first.)
ranked(Sorted) :-
    findall(NegScore-A, (score(A, S), NegScore is -S), Negated),
    msort(Negated, NegSorted),
    restore_scores(NegSorted, Sorted).

% restore_scores(+NegPairs, -Pairs): recursively flips -Score back to Score
restore_scores([], []).
restore_scores([NegScore-A|T], [S-A|T2]) :-
    S is -NegScore,
    restore_scores(T, T2).

% ranked_row(?Rank, ?Algorithm, ?Score): one solution per ranked algorithm,
% e.g.  ?- ranked_row(1, A, S).  gives the top choice.
ranked_row(Rank, A, S) :-
    ranked(Sorted),
    nth_rank(Sorted, 1, Rank, S, A).

% nth_rank(+Pairs, +Position, ?Rank, ?Score, ?Algorithm): walks down the list
nth_rank([S-A|_], N, N, S, A).
nth_rank([_|T], N, Rank, S, A) :-
    N1 is N + 1,
    nth_rank(T, N1, Rank, S, A).

% ---- Why / why not ----------------------------------------
% top_algorithm(-Best): the algorithm ranked #1
top_algorithm(Best) :- ranked([_-Best|_]).

% excluded(?A, -Reason): A cannot be used for the current problem type
excluded(A, Reason) :-
    algorithm(A), problem_type(P),
    \+ supports(A, P),
    findall(T, supports(A, T), Ts),
    atomic_list_concat(Ts, ', ', Supported),
    format(atom(Reason),
           'Not a candidate: it does not support ~w problems (it supports: ~w).',
           [P, Supported]).

% bonus/3 and penalty/3: the reason/3 rules that add or remove points
bonus(A, Pts, Text)   :- reason(A, Pts, Text), Pts > 0.
penalty(A, Pts, Text) :- reason(A, Pts, Text), Pts < 0.

% missing_vs_top(+A, -Pts, -Text): positive reasons the #1 algorithm has
% that A does not have (uses negation as failure)
missing_vs_top(A, Pts, Text) :-
    candidate(A),
    top_algorithm(Best), A \== Best,
    reason(Best, Pts, Text), Pts > 0,
    \+ reason(A, _, Text).

% points_behind_top(+A, -Gap): how many points A is behind the #1 algorithm
points_behind_top(A, Gap) :-
    top_algorithm(Best),
    score(Best, BestScore),
    score(A, Score),
    Gap is BestScore - Score.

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
