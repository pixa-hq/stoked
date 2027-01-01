# What is still wrong

Judged beside the film on 11 frames between 97 and 230, at half size, and on single frames of the whole shot (L40S, 29 December 2026).
Not judged in motion.

* **The side spill is one sheet.** In the film several streaks run over the side with yellow paint between them. Ours start on time, near
  frame 105, but close up by 113: 44% of the rear side shows there, 66% in the film.
* **The spill ends too early.** At frame 190 86% of the rear side shows, 52% in the film, which still has dark streaks there.
* **The heap reaches too far to the front of the rear wheel**, as a flat tongue: 1.3 m out beside the wheel at frame 190, 0.6 m in the film.
* **The end of the bed stays too open.** At 140 and 160 the film's soil hides 81% and 69% of the last meter of the side, ours 19% and 44%.
* **Some orange and dark speckles** are left on the bed's side where the spill is thin. More paths per pixel do not remove them (64 and 256 look alike).
* **The bed empties in a burst**: 10 t lie in it at frame 175, 3 t at 205. The film seems to pour more evenly; that is judged by eye.

# What decides what

* `grain` and `fine` are crumbs of moist soil, 8 to 1.5 mm. With the 3 to 0.1 mm of plain `soil` the 0.3 t that go over the side hide the whole
  side and hang in the air before the wheel. Share of the rear wheel's face that differs from the picture without soil:

| frame | film | 3 to 0.1 mm | 8 to 1.5 mm |
|---|---|---|---|
| 140 | 0.54 | 0.88 | 0.70 |
| 175 | 0.09 | 0.98 | 0.53 |
| 190 | 0.04 | 0.93 | 0.38 |
| 230 | 0.01 | 0.78 | 0.09 |

  The dust was turned down in the same step (`fines` 1.2 to 0.3, `threads` 3 to 1): crumbs fall faster and give off more. Dust alone is not the cause:
  without any, at 3 mm, the wheel stayed 0.90 covered at frame 190.
* **What goes over the side covers the wheel.** Two gaps in the load's edge along the near rail, 0.35 m deep at x -2.4 and -1.85, with the edge between them
  8 cm higher, bring frame 190 to 0.20, but the spill then starts at about 121 instead of 105. The next thing to try is a higher edge, in `heap` of `match/shape.py`.
* Narrow crests 0.3 m high on that edge hold together and fall as one block. `flowing` 38 to 42 keeps the wheel clearer and starts the spill later.
