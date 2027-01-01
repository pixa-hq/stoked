/*{
  "min": [-2.35, -7.4, 0], "size": [4.7, 10.1, 2.4], "open": [true, true, true, false, false, true],
  "cell": 0.05, "detail": 2, "pools": ["/Set/Water"],
  "spray": 0.4, "foam": 1.8, "aerate": 0.45, "mist": 0.15, "drop": 0.0022,
  "clear": [1.6, 3.2, 3.4], "murk": [0.030, 0.045, 0.040]
}*/
// Water that stands behind a wall and breaks it: `pushed_by` of the rigid step in the shot. How hard it presses is its depth, `DEEP` in build_set.py.
// Finer water: a smaller `cell`. The wall is 0.2 m thick; keep it at two cells or more.
