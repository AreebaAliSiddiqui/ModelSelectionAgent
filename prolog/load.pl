% Loads the whole knowledge base:  swipl prolog/load.pl
:- discontiguous reason/3.
:- consult('knowledge_base.pl').
:- consult('selection_rules.pl').
:- consult('explanations.pl').
