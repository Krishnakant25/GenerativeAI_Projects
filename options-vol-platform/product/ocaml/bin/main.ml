(* volpayoff: JSON in on stdin, JSON out on stdout.

   {"cmd": "replicate", "payoff": "call(95) - 2*call(100) + call(105)"}
     -> {"ok": true, "type": "payoff", "cash": 0, "units": 0, "calls": [[95, 1], ...],
         "breakpoints": [[0, 0], ...], "tail_slope": 0}

   {"cmd": "arb_check", "tol": 1e-8,
    "expiries": [{"t": 0.5, "df": 0.99, "fwd": 101, "strikes": [...], "calls": [...]}]}
     -> {"ok": true, "violations": [{"kind": "butterfly", "expiry": 0, "strike": 100,
                                     "amount": 0.01}, ...]}

   Errors (parse, type or input) -> {"ok": false, "error": "..."}, exit code 0, so the
   caller always gets JSON back. *)

open Volpayoff
module J = Yojson.Safe
module U = Yojson.Safe.Util

let num j = U.to_number j
let floats j = U.to_list j |> List.map num |> Array.of_list
let pair (a, b) = `List [ `Float a; `Float b ]

let replicate req =
  let ty, f, r = Dsl.of_string (U.member "payoff" req |> U.to_string) in
  `Assoc
    [
      ("ok", `Bool true);
      ("type", `String (match ty with Dsl.Scalar -> "scalar" | Dsl.Payoff -> "payoff"));
      ("cash", `Float r.cash);
      ("units", `Float r.units);
      ("calls", `List (List.map pair r.calls));
      ("breakpoints", `List (List.map pair f.Pl.pts));
      ("tail_slope", `Float f.Pl.slope);
    ]

let arb_check req =
  let tol = match U.member "tol" req with `Null -> 1e-8 | j -> num j in
  let exp j =
    Arb.
      {
        t = num (U.member "t" j);
        df = num (U.member "df" j);
        fwd = num (U.member "fwd" j);
        strikes = floats (U.member "strikes" j);
        calls = floats (U.member "calls" j);
      }
  in
  let es = U.member "expiries" req |> U.to_list |> List.map exp |> Array.of_list in
  let vs = Arb.check ~tol es in
  let v (x : Arb.violation) =
    `Assoc
      [
        ("kind", `String x.kind);
        ("expiry", `Int x.expiry);
        ("strike", `Float x.strike);
        ("amount", `Float x.amount);
      ]
  in
  `Assoc [ ("ok", `Bool true); ("violations", `List (List.map v vs)) ]

let () =
  let input = In_channel.input_all stdin in
  let out =
    try
      let req = J.from_string input in
      match U.member "cmd" req |> U.to_string with
      | "replicate" -> replicate req
      | "arb_check" -> arb_check req
      | c -> `Assoc [ ("ok", `Bool false); ("error", `String ("unknown cmd " ^ c)) ]
    with
    | Dsl.Error msg -> `Assoc [ ("ok", `Bool false); ("error", `String msg) ]
    | e -> `Assoc [ ("ok", `Bool false); ("error", `String (Printexc.to_string e)) ]
  in
  print_string (J.to_string out)
