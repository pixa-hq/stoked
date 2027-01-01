# Writing a gas program

Dust, smoke, steam, fire and blasts are small programs that run in every cell. Begin with one that works: `stoked new x --from wall` (dust), `blast` or `fire`.
`stoked steps header` lists the settings at the top; `stoked steps program` prints what a program sees and every function it may use. Both come from the engine itself.

    /*{
      "min": [-4, -4, 0], "size": [8, 8, 6], "open": [true, true, true, true, false, true],
      "cell": 0.05, "ratio": 4, "churn": 1, "smoke_color": [0.9, 0.9, 0.9],
      "controls": {"much": 4, "up": 3, "thick": 3}
    }*/
    void react(thread Gas &g, Point at, constant Params &P) {                      // what is let out, and what becomes of it
        g.smoke += P.much * ball(at.p, float3(0, 0, 0.3), 0.4) * at.dt;
        g.heat = max(g.heat, ball(at.p, float3(0, 0, 0.3), 0.4));
        g.heat *= exp(-at.dt / 2);
    }
    void push(thread float3 &v, Gas g, Point at, constant Params &P) { v.z += P.up * g.heat * at.dt; }      // what drives the air
    void look(thread Look &l, Gas g, Point at, constant Params &P) { l.density = P.thick * g.smoke; }       // what is seen

- Meters, seconds, Z up. `at.p` is the place, `at.time` the seconds since the first frame, `at.dt` the step. Whatever happens over time is multiplied by `at.dt`.
- `controls` are numbers to turn without touching the program; it sees them as `P.name`. A shot may set them: `{"do": "gas", "program": "dust.metal", "controls": {"thick": 2}}`.
- `open`: which sides of the box let air through, -x +x -y +y -z +z. A closed side is a wall; the ground is one. At least one must be open.
- Broken pieces: `at.broke` (area torn open), `at.hit` (energy of impacts), `at.blast` (gas of charges, belongs in `g.expand` too), `at.crush` (air pressed out of rubble; never in `g.expand`).
- With `"bits": 60000` a program also defines `shed` and `fly`: single lit specks, for grit, embers, ice.
- A speck leaves smoke along its way: in `fly` set `b.trail`, cubic meters of smoke 1 for each meter flown, and `b.dye`, the dyed share of it. That is how thrown clods draw threads.
  A trail is spread over about two cells of `cell` across, however thin it is: 0.002 in cells of 0.17 m is smoke of about 0.03. `stoked new x --from blast` shows it.
- With `"falling": 60000` a program also defines `lose`: what falls out of smoke. It goes down as specks (at most that many) and is given back along their way, so dust settles in threads and none of it vanishes:

  ```metal
  Loss lose(Parent w, Point at, constant Params &P) {
      if (w.kind != SMOKE) return Loss{0, 0, 0, 0, 0};
      return Loss{0, 0.3f * w.holds, 0.0005, 6, 0};   // dust, grit, size, back, dye: a third each second, in grains of 0.5 mm radius, given back over 6 m
  }
  ```

  `load` in the header (cubic meters of smoke 1) is what one speck carries: smaller means more and finer threads. The specks themselves are not drawn: each stands for very many grains.
  What rises faster than the grains fall keeps them up, so give `size` 0.003 (11 m/s) for threads under a rising cloud; with a short `back` they fill the space below with haze. What finds no free speck waits in the account and falls later. `fell_out_m3` in the answer of `shoot` tells where it all is;
  if `most_waited` is a large part of it, raise `falling` or `load`. If nothing shows under the cloud, look at `specks_born`: some hundred are too few, so lower `load`; and `back` should be about the height they fall from, or they take the dust with them into the ground. Without `falling` nothing of this is computed.
  The same `lose` is asked for what moves by itself: `w.kind` is `PIECE`, `DEBRIS`, `GRAIN` or `DROP`, with its radius `w.size`, its cubic meters `w.holds`, its speed `w.v` and its speed against the air `w.wind`. There `dust` stays
  in the air along its way, and `grit` falls as from smoke; both are cubic meters of smoke 1 each second, for that one body: `if (w.kind == PIECE) return Loss{0.6f * w.size * w.size * length(w.wind), 0, 0, 0, 0};`.
  These are real volumes of soil, and a little fine soil hides a lot: 1.5 / d per meter for a share of 1, some 15000 for grains 0.1 mm wide. With `thick` near 1 such dust cannot be seen, however much is let go. `shots/dump` uses 200.
  With `DROP` and 1.5 in place of 0.6 spray leaves mist: add a gas step with such a program beside the `water` step. A gas step sees the pieces of every `rigid` step, and a program cannot ask which step a piece is from.
  Of more than 100000 grains or drops a sample is asked, in which each stands for several. `given_by_things_that_move` is the total; `shut_in` is what had no open air around it.

**What goes wrong**

- `push` sees `g.dye` and `g.age` only with `"marks": true`; otherwise both are 0 there. The answer of `shoot` warns.
- Gas in a cell that a solid fills is thrown away: what a program makes there is not seen. Put a source in front of a wall, not in it.
- Where smoke and flame are both below 0.0001, `look` is not asked and nothing shows.
- A cut-off in `look`, such as `g.smoke * smoothstep(0.02, 0.35, g.smoke)`, takes thin dust away and leaves hard edges. Threads 0.4 m thick in cells of 0.1 m, by the light they should take: of 10% there was 96% left,
  of 3% only 13%, of 1% nothing. Without that line the engine shows all of them, down to 0.03%. Begin with `P.thick * g.smoke`.
- Dust that a program lets settle with `g.smoke *= exp(-P.settle * at.dt)` is deleted, not dropped: nothing falls out of the cloud. A fifth of a cloud can be gone that way after 90 frames. To let it fall, take `lose` in its place (above), as `shots/fieldblast` does.
- A source may be narrower than a cell of the motion (`cell` times `ratio`): smoke, flame and heat are looked for in every cell of smoke, an eighth of them each step, so one that begins late may be found up to 8 steps late. Narrower than a cell of smoke it falls between them and gives nothing; the answer of `shoot` then warns.
  `g.expand` works on the coarse cells only: a narrow source that gives nothing but gas is still missed.
- No cap in `react`: `g.smoke = min(g.smoke, 5)` makes the amount of dust depend on the size of the cells. Hide what must not show in `look`. More under
  "How much smoke a source gives" in [foundation.md](foundation.md#how-much-smoke-a-source-gives).
- Noise fixed in space makes smoke boil. Mark the smoke when it is born (`dye`) and let the mark travel.
- `frames` in the header may begin before the shot (`[-60, 120]`), for a fire that already burns in the first picture. `at.time` is negative until then.
- A mistake in the program is told with file and line. `stoked shoot --check` looks for answers that are no number in every step.

**Fire.** Use its physics, not colors: `burn_in_air` burns where fuel meets air, `burning(g)` is the density of flame in `look`, `cool` cools it, `blackbody` gives its light.
One multiplier for all the fire of a shot. Orange, yellow and white then come from how the camera burns out. `stoked new x --from fire` shows it.

**Black smoke from oil, rubber, plastic.** `burn_in_air` makes soot only where air is short, and burns it off again where there is plenty: a small fire in the open
stays clean whatever `sooty` says, and nothing warns. For a fire that smokes even in good air, put these lines in place of the call of `burn_in_air`; the soot they make stays:

```metal
    float used = min(max(g.flame, 0.0f), air_in(g)) * (1 - exp(-at.dt / P.burn));
    g.flame -= used; g.smoke += used * P.sooty; g.dye += used * (1 - P.sooty);
    g.heat += P.hot * used; g.expand += 0.7 * used / at.dt;
```

Then make it black: `"smoke_color": [0.05, 0.05, 0.05]` in the header, and in `look` `l.glow = sheet * light;` without the dull red that the template gives its soot.

**A gust.** Drive the air only where the wind comes from. In a shot from `stoked new x --from fire`, whose front wall stands at y = 0, add `"gust": 8, "gust_at": 60` (m/s, frame)
to the `controls` in the header and this at the end of `push`:

```metal
    float outside = smoothstep(-0.8, -1.6, at.p.y), on = smoothstep(P.gust_at, P.gust_at + 6, at.frame);
    v.y += (P.gust * on - v.y) * outside * min(1.0f, 12 * on * at.dt);
```

In that shot the air sets in 4 frames after `gust_at`; after 11 frames half of the smoke in front of the wall is gone, after 15 nine tenths. A softer gust comes later: in the door of a
warehouse the smoke was halved after 9 frames with these lines, after 14 with a rise of 14 frames and 6 in place of 12. For another place change the two numbers in `outside` (where the push begins and where it is
full, in meters) and, for wind along -y, the sign of `P.gust`. A room needs a second opening, or the air has nowhere to go.

**Light for black smoke.** Two choices, for `light` in the header:

| | Default (leave `light` out) | `"light": "followed"` |
|---|---|---|
| Black smoke under a ceiling, a lamp in it | one flat black: 1 to 3 of 255 in our test, folds and lamp gone | 10 to 30 of 255: folds show, the lamp glows through |
| Black smoke against the sky | a black shape; good enough | the same shape, with a little more form |
| What it costs | smoke darker than real | experimental, no finished shot yet; a fifth to a quarter more drawing time: 82 ms a picture instead of 68, and 140 instead of 111 indoors (1920x1080, idle L40S, middle of three); colors tuned to the default come out too bright: begin with `smoke_color` 0.03 to 0.05 |

So: `"followed"` indoors and near lamps, the default for smoke against the sky. Both preview and final change with it.

**Lists.** A program may keep a list of sources and go through it with `for (int i = 0; i < 17; i++) burst(g, at, all[i], ...)`. The engine writes such a loop out, up to 64 rounds, so that the list costs no memory. A list that is picked from
by a number the program works out as it runs, `all[int(at.p.x)]`, lies in slow memory once for every cell: put it outside the functions as `constant float4 ALL[] = {...}` if its numbers are fixed. `stoked shoot` warns of it with the line and the bytes.

**What `fastest_mps` is fine.** It is the fastest air anywhere in the box, and no number is wrong by itself. What counts is how many cells of wind the air crosses in a step:
`fastest_mps / (24 * steps * cell * ratio)`, at 24 frames a second. Between 1 and 4 is fine: in two shots, `fire` with 2, 4 and 8 steps and `blast` with 3 and 6, the amount of smoke stayed within about 12%.
Above 4 is not tested. More steps cost time and change little: from 4 to 32 steps a frame the energy of motion, the amount of smoke and its height stay within 9% in `fire`, `blast` and `wall`,
as long as your program counts per second: `g.smoke += rate * at.dt`, `1 - exp(-rate * at.dt)`. A share *per step* gave 22% more smoke and a cloud 17% lower at 32 steps than at 4 in our test. More in
[foundation.md](foundation.md#carrying-smoke). If the wind ever turns into noise of the grid, the report says from which frame on.

**Clouds that live long.** `churn` 1 with `ratio` 4, `wisps` 0, `mix` 0. Swells that blow it up into balls come from too much `g.expand`.
More about small swirls, ageing dust and what each setting costs: [foundation.md](foundation.md#small-swirls-and-soft-edges-in-gas).
