% ============================================================
%  explanations.pl - Natural-language knowledge
% ============================================================

explain(linear_regression,
  'Fits a straight-line relationship between features and a numeric target. Fast, simple and interpretable, but weak on non-linear patterns.').
explain(logistic_regression,
  'Linear model that outputs class probabilities. A strong, interpretable baseline for binary and multi-class classification.').
explain(decision_tree,
  'Splits data with if-then rules. Easy to read and visualise, handles mixed data, but can overfit.').
explain(random_forest,
  'Ensemble of many decision trees. Robust, handles non-linear relationships and tabular data, and needs little tuning.').
explain(knn,
  'Predicts using the K most similar training samples. Simple and non-parametric, but slow on large data and sensitive to feature scaling.').
explain(svm,
  'Finds the maximum-margin boundary, optionally with kernels for non-linear data. Strong on small/medium data, slow on large data.').
explain(naive_bayes,
  'Probabilistic classifier assuming independent features. Very fast and good with small data and text, but the independence assumption is rarely true.').
explain(xgboost,
  'Gradient-boosted trees. Often top-performing on structured data and handles missing values, but needs more tuning and is less interpretable.').
explain(kmeans,
  'Groups unlabeled data into K clusters by distance to centroids. Fast and simple; requires choosing K and scaled numeric features.').

pros(linear_regression,   [simple, fast, interpretable]).
pros(logistic_regression, [simple, fast, interpretable, probabilistic_output]).
pros(decision_tree,       [interpretable, no_scaling_needed, handles_nonlinear]).
pros(random_forest,       [accurate, robust, handles_nonlinear, little_tuning]).
pros(knn,                 [no_training_phase, simple, handles_nonlinear]).
pros(svm,                 [effective_in_high_dimensions, kernels_for_nonlinear]).
pros(naive_bayes,         [very_fast, works_with_small_data, good_for_text]).
pros(xgboost,             [very_accurate, handles_missing_values, regularised]).
pros(kmeans,              [fast, simple, scalable]).

cons(linear_regression,   [only_linear_patterns, sensitive_to_outliers]).
cons(logistic_regression, [linear_decision_boundary]).
cons(decision_tree,       [overfits_easily, unstable]).
cons(random_forest,       [less_interpretable, larger_models]).
cons(knn,                 [slow_on_large_data, needs_scaling, sensitive_to_noise]).
cons(svm,                 [slow_on_large_data, needs_scaling, hard_to_tune]).
cons(naive_bayes,         [independence_assumption, weaker_accuracy]).
cons(xgboost,             [more_hyperparameters, less_interpretable]).
cons(kmeans,              [must_choose_k, assumes_spherical_clusters]).
