(* A small typed language for European payoffs, as a function of the terminal price S.

   Syntax:   expr := term (('+' | '-') term)*
             term := unary ('*' unary)*
             unary := '-' unary | atom
             atom := number | S | '(' expr ')'
                   | max(expr, expr) | min(expr, expr)
                   | call(K) | put(K) | fwd(K)          (K a positive number)

   Example:  call(95) - 2*call(100) + call(105)        a butterfly
             max(S - 100, 0) + max(100 - S, 0)         a straddle

   Types: every expression is either Scalar (a constant) or Payoff (depends on S).
   Payoff * Payoff is a type error: a product of two S-dependent terms is not
   piecewise-linear, so it could not be replicated exactly by calls. Everything that
   type-checks therefore compiles to a Pl.t, and replicates exactly. *)

type expr =
  | Num of float
  | Spot
  | Add of expr * expr
  | Sub of expr * expr
  | Mul of expr * expr
  | Neg of expr
  | Max of expr * expr
  | Min of expr * expr
  | Call of float
  | Put of float
  | Fwd of float

type ty = Scalar | Payoff

exception Error of string

let fail fmt = Printf.ksprintf (fun s -> raise (Error s)) fmt

(* ---------- lexer ---------- *)

type tok = TNum of float | TId of string | TOp of char | TEnd

let lex s =
  let n = String.length s in
  let rec go i acc =
    if i >= n then List.rev (TEnd :: acc)
    else
      match s.[i] with
      | ' ' | '\t' | '\n' | '\r' -> go (i + 1) acc
      | ('+' | '-' | '*' | '(' | ')' | ',') as c -> go (i + 1) (TOp c :: acc)
      | '0' .. '9' | '.' ->
          let j = ref i in
          while
            !j < n
            && (match s.[!j] with
               | '0' .. '9' | '.' | 'e' | 'E' -> true
               | ('+' | '-') when !j > i && (s.[!j - 1] = 'e' || s.[!j - 1] = 'E') -> true
               | _ -> false)
          do
            incr j
          done;
          let lit = String.sub s i (!j - i) in
          let v = match float_of_string_opt lit with Some v -> v | None -> fail "bad number %S" lit in
          go !j (TNum v :: acc)
      | 'a' .. 'z' | 'A' .. 'Z' | '_' ->
          let j = ref i in
          while !j < n && (match s.[!j] with 'a' .. 'z' | 'A' .. 'Z' | '_' | '0' .. '9' -> true | _ -> false) do
            incr j
          done;
          go !j (TId (String.sub s i (!j - i)) :: acc)
      | c -> fail "unexpected character %C at position %d" c i
  in
  go 0 []

(* ---------- parser (recursive descent) ---------- *)

let parse s =
  let toks = ref (lex s) in
  let peek () = List.hd !toks in
  let advance () = toks := List.tl !toks in
  let expect c =
    match peek () with
    | TOp c' when c' = c -> advance ()
    | _ -> fail "expected %C" c
  in
  let rec expr () =
    let lhs = ref (term ()) in
    let continue = ref true in
    while !continue do
      match peek () with
      | TOp '+' -> advance (); lhs := Add (!lhs, term ())
      | TOp '-' -> advance (); lhs := Sub (!lhs, term ())
      | _ -> continue := false
    done;
    !lhs
  and term () =
    let lhs = ref (unary ()) in
    while peek () = TOp '*' do
      advance ();
      lhs := Mul (!lhs, unary ())
    done;
    !lhs
  and unary () =
    match peek () with
    | TOp '-' -> advance (); Neg (unary ())
    | _ -> atom ()
  and strike name =
    expect '(';
    let k = match peek () with TNum k -> advance (); k | _ -> fail "%s(K) needs a number" name in
    expect ')';
    if k <= 0.0 then fail "%s strike must be positive, got %g" name k;
    k
  and atom () =
    match peek () with
    | TNum v -> advance (); Num v
    | TId "S" -> advance (); Spot
    | TOp '(' -> advance (); let e = expr () in expect ')'; e
    | TId (("max" | "min") as f) ->
        advance (); expect '(';
        let a = expr () in
        expect ',';
        let b = expr () in
        expect ')';
        if f = "max" then Max (a, b) else Min (a, b)
    | TId "call" -> advance (); Call (strike "call")
    | TId "put" -> advance (); Put (strike "put")
    | TId "fwd" -> advance (); Fwd (strike "fwd")
    | TId id -> fail "unknown name %S (use S, max, min, call, put, fwd)" id
    | TOp c -> fail "unexpected %C" c
    | TEnd -> fail "unexpected end of input"
  in
  let e = expr () in
  if peek () <> TEnd then fail "trailing input after expression";
  e

(* ---------- type checker ---------- *)

let join a b = if a = Scalar && b = Scalar then Scalar else Payoff

let rec typeof = function
  | Num _ -> Scalar
  | Spot | Call _ | Put _ | Fwd _ -> Payoff
  | Neg e -> typeof e
  | Add (a, b) | Sub (a, b) | Max (a, b) | Min (a, b) -> join (typeof a) (typeof b)
  | Mul (a, b) -> (
      match (typeof a, typeof b) with
      | Payoff, Payoff ->
          fail "type error: product of two S-dependent terms is not piecewise-linear"
      | ta, tb -> join ta tb)

(* ---------- compile to a piecewise-linear function ---------- *)

let rec scalar = function
  | Num v -> v
  | Neg e -> -.scalar e
  | Add (a, b) -> scalar a +. scalar b
  | Sub (a, b) -> scalar a -. scalar b
  | Mul (a, b) -> scalar a *. scalar b
  | Max (a, b) -> Float.max (scalar a) (scalar b)
  | Min (a, b) -> Float.min (scalar a) (scalar b)
  | Spot | Call _ | Put _ | Fwd _ -> fail "internal: not a scalar"

let rec compile e =
  match e with
  | Num v -> Pl.const v
  | Spot -> Pl.spot
  | Neg a -> Pl.neg (compile a)
  | Add (a, b) -> Pl.add (compile a) (compile b)
  | Sub (a, b) -> Pl.add (compile a) (Pl.neg (compile b))
  | Mul (a, b) -> (
      match (typeof a, typeof b) with
      | Scalar, _ -> Pl.scale (scalar a) (compile b)
      | _, Scalar -> Pl.scale (scalar b) (compile a)
      | _ -> fail "type error")
  | Max (a, b) -> Pl.max_ (compile a) (compile b)
  | Min (a, b) -> Pl.min_ (compile a) (compile b)
  | Call k -> Pl.max_ (Pl.add Pl.spot (Pl.const (-.k))) (Pl.const 0.0)
  | Put k -> Pl.max_ (Pl.add (Pl.const k) (Pl.neg Pl.spot)) (Pl.const 0.0)
  | Fwd k -> Pl.add Pl.spot (Pl.const (-.k))

(* ---------- static replication ---------- *)

(* f(S) = cash + units * S + sum_i w_i * max(S - K_i, 0), exactly, for all S >= 0. *)
type replication = { cash : float; units : float; calls : (float * float) list }

let replicate (f : Pl.t) =
  let pts = f.pts in
  let seg_slope (x1, y1) (x2, y2) = (y2 -. y1) /. (x2 -. x1) in
  let rec slopes = function
    | a :: (b :: _ as rest) -> seg_slope a b :: slopes rest
    | _ -> [ f.slope ]
  in
  let ss = slopes pts in
  let cash = snd (List.hd pts) in
  let units = List.hd ss in
  (* Kink at each interior breakpoint x_i (i >= 1): slope change there. *)
  let rec kinks xs ss =
    match (xs, ss) with
    | (x, _) :: xs', s_left :: (s_right :: _ as ss') ->
        let w = s_right -. s_left in
        (if Float.abs w > 1e-12 then [ (x, w) ] else []) @ kinks xs' ss'
    | _ -> []
  in
  { cash; units; calls = kinks (List.tl pts) ss }

let of_string s =
  let e = parse s in
  ignore (typeof e);
  let f = compile e in
  (typeof e, f, replicate f)
