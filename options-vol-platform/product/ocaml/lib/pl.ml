(* Piecewise-linear functions of the terminal price S on [0, +inf).

   A function is a list of breakpoints (x, y), sorted by x and starting at x = 0, plus the
   slope after the last breakpoint. Between breakpoints it is the straight line joining them.
   Every operation here (add, scale, max, min) maps piecewise-linear functions to
   piecewise-linear functions, which is what makes exact static replication possible. *)

type t = { pts : (float * float) list; slope : float }

let const c = { pts = [ (0.0, c) ]; slope = 0.0 }
let spot = { pts = [ (0.0, 0.0) ]; slope = 1.0 }

let eval f x =
  let rec go = function
    | [ (xl, yl) ] -> yl +. (f.slope *. (x -. xl))
    | (x1, y1) :: ((x2, y2) :: _ as rest) ->
        if x <= x2 then y1 +. ((y2 -. y1) /. (x2 -. x1) *. (x -. x1)) else go rest
    | [] -> invalid_arg "Pl.eval: empty"
  in
  go f.pts

let last_x f = fst (List.nth f.pts (List.length f.pts - 1))
let xs f = List.map fst f.pts

let union_xs a b =
  List.sort_uniq compare (a @ b)

let of_points xs g slope = { pts = List.map (fun x -> (x, g x)) xs; slope }

(* Drop breakpoints where the slope does not change, so kinks are genuine. *)
let simplify f =
  let rec go acc = function
    | a :: b :: c :: rest ->
        let (x1, y1), (x2, y2), (x3, y3) = (a, b, c) in
        let s1 = (y2 -. y1) /. (x2 -. x1) and s2 = (y3 -. y2) /. (x3 -. x2) in
        if Float.abs (s1 -. s2) <= 1e-12 *. (1.0 +. Float.abs s1) then go acc (a :: c :: rest)
        else go (a :: acc) (b :: c :: rest)
    | [ a; (x2, y2) ] ->
        let x1, y1 = a in
        let s1 = (y2 -. y1) /. (x2 -. x1) in
        if Float.abs (s1 -. f.slope) <= 1e-12 *. (1.0 +. Float.abs s1) then List.rev (a :: acc)
        else List.rev ((x2, y2) :: a :: acc)
    | rest -> List.rev_append acc rest
  in
  { f with pts = go [] f.pts }

let add f g =
  simplify (of_points (union_xs (xs f) (xs g)) (fun x -> eval f x +. eval g x) (f.slope +. g.slope))

let scale a f = { pts = List.map (fun (x, y) -> (x, a *. y)) f.pts; slope = a *. f.slope }
let neg f = scale (-1.0) f

let max_ f g =
  let base = union_xs (xs f) (xs g) in
  let d x = eval f x -. eval g x in
  (* Crossing points strictly inside each segment. *)
  let rec crossings = function
    | x1 :: (x2 :: _ as rest) ->
        let d1 = d x1 and d2 = d x2 in
        let c = if d1 *. d2 < 0.0 then [ x1 +. (d1 /. (d1 -. d2) *. (x2 -. x1)) ] else [] in
        c @ crossings rest
    | _ -> []
  in
  let xl = List.nth base (List.length base - 1) in
  let dl = d xl and ds = f.slope -. g.slope in
  let tail = if dl *. ds < 0.0 then [ xl -. (dl /. ds) ] else [] in
  let all = union_xs base (crossings base @ tail) in
  let xend = List.nth all (List.length all - 1) in
  (* After the last point no more crossings: the larger function there wins the tail. *)
  let dend = d xend in
  let slope =
    if dend > 0.0 then f.slope
    else if dend < 0.0 then g.slope
    else Float.max f.slope g.slope
  in
  simplify (of_points all (fun x -> Float.max (eval f x) (eval g x)) slope)

let min_ f g = neg (max_ (neg f) (neg g))
