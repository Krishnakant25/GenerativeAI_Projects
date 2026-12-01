(* Static no-arbitrage checks on a grid of European call prices.

   Per expiry (discount factor df = e^{-rT}, forward F):
     bounds     max(df (F - K), 0) <= C(K) <= df F
     monotone   C is non-increasing in K                  (else: buy low strike, sell high)
     slope      dC/dK >= -df                              (a call spread pays at most K2 - K1)
     butterfly  C is convex in K: slopes non-decreasing   (else: a butterfly costs < 0)
   Across expiries, at the same forward moneyness k = K/F:
     calendar   c(k) = C / (df F) is non-decreasing in T  (a later expiry is worth more) *)

type expiry = { t : float; df : float; fwd : float; strikes : float array; calls : float array }
type violation = { kind : string; expiry : int; strike : float; amount : float }

let check_expiry ~tol i e =
  let n = Array.length e.strikes in
  if n <> Array.length e.calls then invalid_arg "strikes and calls differ in length";
  let v = ref [] in
  let add kind strike amount = if amount > tol then v := { kind; expiry = i; strike; amount } :: !v in
  for j = 0 to n - 1 do
    let k = e.strikes.(j) and c = e.calls.(j) in
    add "lower_bound" k (Float.max (e.df *. (e.fwd -. k)) 0.0 -. c);
    add "upper_bound" k (c -. (e.df *. e.fwd))
  done;
  let slope j = (e.calls.(j + 1) -. e.calls.(j)) /. (e.strikes.(j + 1) -. e.strikes.(j)) in
  for j = 0 to n - 2 do
    add "monotone" e.strikes.(j + 1) (e.calls.(j + 1) -. e.calls.(j));
    add "slope" e.strikes.(j + 1) (-.e.df -. slope j)
  done;
  for j = 0 to n - 3 do
    (* Convexity per unit strike, so the tolerance does not depend on strike spacing. *)
    add "butterfly" e.strikes.(j + 1) (slope j -. slope (j + 1))
  done;
  List.rev !v

let interp xs ys x =
  let n = Array.length xs in
  if x < xs.(0) || x > xs.(n - 1) then None
  else begin
    let j = ref 0 in
    while !j < n - 2 && x > xs.(!j + 1) do incr j done;
    let x1 = xs.(!j) and x2 = xs.(!j + 1) in
    let w = if x2 = x1 then 0.0 else (x -. x1) /. (x2 -. x1) in
    Some (ys.(!j) +. (w *. (ys.(!j + 1) -. ys.(!j))))
  end

let check_calendar ~tol (es : expiry array) =
  let v = ref [] in
  let norm e = (Array.map (fun k -> k /. e.fwd) e.strikes, Array.map (fun c -> c /. (e.df *. e.fwd)) e.calls) in
  for i = 0 to Array.length es - 2 do
    let a = es.(i) and b = es.(i + 1) in
    if b.t > a.t then begin
      let ka, ca = norm a and kb, cb = norm b in
      Array.iteri
        (fun j k ->
          match interp kb cb k with
          | Some c_later ->
              let amount = ca.(j) -. c_later in
              if amount > tol then
                v := { kind = "calendar"; expiry = i + 1; strike = a.strikes.(j); amount } :: !v
          | None -> ())
        ka
    end
  done;
  List.rev !v

let check ?(tol = 1e-8) (es : expiry array) =
  let es = Array.copy es in
  let idx = Array.init (Array.length es) Fun.id in
  Array.sort (fun i j -> compare es.(i).t es.(j).t) idx;
  let sorted = Array.map (fun i -> es.(i)) idx in
  let per = List.concat (List.mapi (fun i e -> check_expiry ~tol idx.(i) e) (Array.to_list sorted)) in
  let cal = check_calendar ~tol sorted |> List.map (fun v -> { v with expiry = idx.(v.expiry) }) in
  per @ cal
