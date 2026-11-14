% ============================================================
%  knowledge_base.pl  -  Facts about ML algorithms
% ============================================================

% ---- Algorithms -------------------------------------------
algorithm(linear_regression).
algorithm(logistic_regression).
algorithm(decision_tree).
algorithm(random_forest).
algorithm(knn).
algorithm(svm).
algorithm(naive_bayes).
algorithm(xgboost).
algorithm(kmeans).

% ---- Supported problem types ------------------------------
supports(linear_regression,   regression).
supports(logistic_regression, classification).
supports(decision_tree,       classification).
supports(decision_tree,       regression).
supports(random_forest,       classification).
supports(random_forest,       regression).
supports(knn,                 classification).
supports(knn,                 regression).
supports(svm,                 classification).
supports(svm,                 regression).
supports(naive_bayes,         classification).
supports(xgboost,             classification).
supports(xgboost,             regression).
supports(kmeans,              clustering).

% ---- Algorithm properties (heuristic domain knowledge) ----
% property(Algorithm, Property).

property(random_forest,       tabular_strong).
property(xgboost,             tabular_strong).
property(decision_tree,       tabular_strong).
property(logistic_regression, tabular_strong).
property(linear_regression,   tabular_strong).

property(random_forest,       scales_large).
property(xgboost,             scales_large).
property(logistic_regression, scales_large).
property(linear_regression,   scales_large).
property(naive_bayes,         scales_large).
property(kmeans,              scales_large).

property(knn, slow_on_large).
property(svm, slow_on_large).

property(logistic_regression, good_small).
property(linear_regression,   good_small).
property(naive_bayes,         good_small).
property(decision_tree,       good_small).
property(knn,                 good_small).
property(svm,                 good_small).

property(logistic_regression, binary_strong).
property(random_forest,       binary_strong).
property(decision_tree,       binary_strong).
property(xgboost,             binary_strong).
property(svm,                 binary_strong).
property(random_forest,       multiclass_strong).
property(xgboost,             multiclass_strong).
property(naive_bayes,         multiclass_strong).
property(decision_tree,       multiclass_strong).
property(knn,                 multiclass_strong).

property(decision_tree,       interpretable).
property(logistic_regression, interpretable).
property(linear_regression,   interpretable).
property(naive_bayes,         interpretable).

property(random_forest, handles_nonlinear).
property(xgboost,       handles_nonlinear).
property(decision_tree, handles_nonlinear).
property(svm,           handles_nonlinear).
property(knn,           handles_nonlinear).

property(linear_regression,   linear_ok).
property(logistic_regression, linear_ok).

property(xgboost, handles_missing).

property(random_forest,       handles_imbalance).
property(xgboost,             handles_imbalance).
property(logistic_regression, handles_imbalance).
property(svm,                 handles_imbalance).
property(decision_tree,       handles_imbalance).

property(decision_tree, handles_categorical).
property(random_forest, handles_categorical).
property(xgboost,       handles_categorical).
property(naive_bayes,   handles_categorical).

property(logistic_regression, good_high_dim).
property(svm,                 good_high_dim).
property(naive_bayes,         good_high_dim).
property(linear_regression,   good_high_dim).

property(logistic_regression, baseline).
property(linear_regression,   baseline).
property(naive_bayes,         baseline).

property(knn,                 needs_scaling).
property(svm,                 needs_scaling).
property(logistic_regression, needs_scaling).
property(linear_regression,   needs_scaling).
property(kmeans,              needs_scaling).

% ---- Simple "best for" views (derived from properties) ----
best_for_binary_classification(A) :- property(A, binary_strong).
best_for_large_dataset(A)         :- property(A, scales_large), supports(A, classification).
best_for_large_dataset(A)         :- property(A, scales_large), supports(A, regression).
best_for_interpretability(A)      :- property(A, interpretable).
best_for_clustering(kmeans).

% ---- Basic recommendation by problem type -----------------
recommend(Algorithm, Type) :-
    algorithm(Algorithm),
    supports(Algorithm, Type).

recommend_binary(A)        :- best_for_binary_classification(A).
recommend_large(A)         :- best_for_large_dataset(A).
recommend_interpretable(A) :- best_for_interpretability(A).

% ---- Generic helpers used by the chatbot ------------------
algorithms_with(Property, List) :-
    findall(A, property(A, Property), L0),
    sort(L0, List).

algorithms_for(Type, List) :-
    findall(A, recommend(A, Type), L0),
    sort(L0, List).
