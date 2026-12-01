open Volpayoff

let feq = Alcotest.float 1e-9

let contains s sub =
  let n = String.length s and m = String.length sub in
  let rec go i = i + m <= n && (String.sub s i m = sub || go (i + 1)) in
  go 0

(* The replication must reproduce the payoff at every S, not just at the kinks. *)
let replicates src payoff () =
  let _, _, r = Dsl.of_string src in
  for i = 0 to 400 do
    let s = float_of_int i in
    let v =
      r.cash +. (r.units *. s)
      +. List.fold_left (fun acc (k, w) -> acc +. (w *. Float.max (s -. k) 0.0)) 0.0 r.calls
    in
    Alcotest.check feq (Printf.sprintf "%s at S=%g" src s) (payoff s) v
  done

let butterfly () =
  let _, _, r = Dsl.of_string "call(95) - 2*call(100) + call(105)" in
  Alcotest.check feq "cash" 0.0 r.cash;
  Alcotest.check feq "units" 0.0 r.units;
  Alcotest.(check (list (pair (float 1e-9) (float 1e-9))))
    "calls" [ (95.0, 1.0); (100.0, -2.0); (105.0, 1.0) ] r.calls

let put_is_bond_short_stock_long_call () =
  (* put(K) = K - S + call(K): put-call parity, discovered by the compiler. *)
  let _, _, r = Dsl.of_string "put(100)" in
  Alcotest.check feq "cash" 100.0 r.cash;
  Alcotest.check feq "units" (-1.0) r.units;
  Alcotest.(check (list (pair (float 1e-9) (float 1e-9)))) "calls" [ (100.0, 1.0) ] r.calls

let rejects_nonlinear () =
  match Dsl.of_string "S * max(S - 100, 0)" with
  | exception Dsl.Error msg ->
      Alcotest.(check bool) "mentions piecewise-linear" true
        (contains msg "piecewise-linear")
  | _ -> Alcotest.fail "S * payoff should be a type error"

let rejects_garbage () =
  List.iter
    (fun s ->
      match Dsl.of_string s with
      | exception Dsl.Error _ -> ()
      | _ -> Alcotest.failf "%S should not parse" s)
    [ "call(-5)"; "max(S, )"; "foo(3)"; "S +"; "call(100) )" ]

let arb_clean_and_broken () =
  let open Arb in
  let ks = [| 80.; 90.; 100.; 110.; 120. |] in
  (* Convex, decreasing, within bounds: clean. *)
  let good = { t = 1.0; df = 0.97; fwd = 100.0; strikes = ks; calls = [| 21.0; 13.0; 7.0; 3.4; 1.5 |] } in
  Alcotest.(check int) "clean" 0 (List.length (check [| good |]));
  (* Bump the middle strike: a butterfly that costs less than zero. *)
  let bad = { good with calls = [| 21.0; 13.0; 9.0; 3.4; 1.5 |] } in
  let kinds = List.map (fun v -> v.kind) (check [| bad |]) in
  Alcotest.(check bool) "butterfly found" true (List.mem "butterfly" kinds);
  (* A later expiry cheaper than an earlier one at the same moneyness. *)
  let later = { good with t = 2.0; calls = Array.map (fun c -> c *. 0.9) good.calls } in
  let kinds = List.map (fun v -> v.kind) (check [| good; later |]) in
  Alcotest.(check bool) "calendar found" true (List.mem "calendar" kinds)

let () =
  Alcotest.run "volpayoff"
    [
      ( "dsl",
        [
          Alcotest.test_case "butterfly" `Quick butterfly;
          Alcotest.test_case "put parity" `Quick put_is_bond_short_stock_long_call;
          Alcotest.test_case "straddle replicates" `Quick
            (replicates "max(S - 100, 0) + max(100 - S, 0)" (fun s -> Float.abs (s -. 100.0)));
          Alcotest.test_case "collar replicates" `Quick
            (replicates "min(max(S, 90), 120)" (fun s -> Float.min (Float.max s 90.0) 120.0));
          Alcotest.test_case "capped call spread" `Quick
            (replicates "2*min(call(100), 10) - 0.5*put(80) + 3"
               (fun s -> (2.0 *. Float.min (Float.max (s -. 100.0) 0.0) 10.0)
                         -. (0.5 *. Float.max (80.0 -. s) 0.0) +. 3.0));
          Alcotest.test_case "rejects nonlinear" `Quick rejects_nonlinear;
          Alcotest.test_case "rejects garbage" `Quick rejects_garbage;
        ] );
      ("arb", [ Alcotest.test_case "clean and broken" `Quick arb_clean_and_broken ]);
    ]
