% Helper used only by the subprocess fallback: prints a Prolog list as JSON.
jv(X) :- is_list(X), !, write('['), jl(X), write(']').
jv(X) :- number(X), !, write(X).
jv(X) :- atom(X), !, atom_codes(X, Cs), write('"'), forall(member(C, Cs), jc(C)), write('"').
jv(X) :- term_to_atom(X, A), jv(A).
jl([]).
jl([H]) :- !, jv(H).
jl([H|T]) :- jv(H), write(','), jl(T).
jc(0'") :- !, write('\\"').
jc(0'\\) :- !, write('\\\\').
jc(10)  :- !, write('\\n').
jc(C)   :- put_char_code(C).
put_char_code(C) :- char_code(Ch, C), write(Ch).
