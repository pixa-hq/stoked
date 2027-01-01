# Instruments: ask the running solver

A picture shows that something is wrong long after it went wrong. These commands ask the solver itself, in numbers. Each answer is a few
lines: what was found, the numbers that show it, the next command, and what was not checked.

    stoked probe WHAT [options] -- ANY COMMAND THAT USES THE CARD
    stoked spread SHOT --last FRAME

They work on NVIDIA cards under Linux, for every kernel of every solver. There are none under Metal yet, except `stoked check`, which runs on every card. Without an instrument on, a launch costs one
test of a flag.

Words: a *kernel* is a small program that runs on the card once for every element, such as a particle or a cell. One start of it is a *launch*; a
simulation step is some hundred launches. A *thread* is the run of a kernel for one element.

## Which question, which command

| Question | Command |
|---|---|
| Is the shot still as it should be? Which setting first, if not? | `stoked check shots/NAME` (any card) |
| Something explodes, vanishes, is exactly 0, or a test fails. Where did it begin? | `stoked probe first -- COMMAND` |
| Who wrote this value, and from what? | `stoked probe why --at NAME@LAUNCH -- COMMAND` |
| Two runs, builds or cards end differently. Is that a fault, or chance? | `stoked spread SHOT --last F` |
| Did my change cure it, or do harm? | `stoked spread` before and after, with `--as` and `--against` |
| The outcome falls into groups. Which kernel decides? | `stoked probe jumps --window KERNEL:A-B -- COMMAND` |
| The same build and input give other bits each time. Why? | `unset`, then `own`, `repeat`, `races` |
| It began with another compiler, or another option of it. Which kernel? | `stoked probe unset --with OTHER`, then `builds --with OTHER` |
| Does a kernel read or write outside its buffers? | `stoked probe outside -- COMMAND` |
| Wrong in every run and nothing explodes. Are digits lost? | `stoked probe wide -- COMMAND` |
| Is a solve done, or did it only stop at its limit? | `stoked probe launches -- COMMAND`, the lines LOOPS |
| How does a solve go, step by step? | `stoked probe trail --kernels A,B -- COMMAND` |
| Which kernels run at all? | `stoked probe launches -- COMMAND` |
| Why is it slow? | `stoked probe time -- COMMAND` |

**Start with `first`, whatever the symptom.** A value that is not a number (NaN) wears disguises: a highest speed of exactly 0, too little of something, a
loop that ends at once or never. `max` drops NaN, `while x > limit` ends on it, `!(x > limit)` is true for it.

Two rules for every one of them:
- **Set `STOKED_CACHE` to an empty folder.** Stored results hide launches; `NOTHING RAN` means this. (`time` does it by itself.)
- **Read the last lines.** `DONE 20 of 9000` with `0 findings` means that 20 were looked at. `NOTHING CHECKED`, `UNFINISHED`, `WRONG PROGRAM` and
  `FAILED` are not results. `CARE` says what to doubt. `NOT CHECKED` says what the instrument cannot see.

## check: is the shot still sound?

    stoked check shots/flag

It runs the shot to the last frame that a check needs, without pictures, and holds the numbers against `checks.json` beside the shot. One line for each check; for one that fails also the first
setting to try. The exit code is 0 if all hold, 1 if one fails, 2 if it could not be told (no checks, a name that is not there, a run that failed): 2 is no pass. `stoked new` writes a `checks.json`.

    CHECK wall/wall.json to frame 40: 8 checks, 4 s
    ok    nothing that breaks or bends crosses anything in the first frame
    ok    the wall stands until the first charge: breaks amount in frame 11 is 0, must be 0 or less (physics)
    FAIL  the charges open it: breaks amount is 0, must be 50 or more (physics)
          FIRST TRY the box of the `charges` (`min`, `max`) must reach past the wall; then `push`
    ...
    FAILED 2 of 8. Change one setting, then check again; keep the change only if this got better and nothing else worse.
    NOT LOOKED AT: the picture, the gas, which no check names

**Two checks need no line in the file.** Every number is a number. And nothing that breaks or bends crosses anything in the first frame: solids of a `rigid` step that share space by more than 2 mm,
cloth, rope and soft solids that go through each other, themselves or what is in `on`. It names the objects, how deep and where. No solver can cure that. Parts modeled into each other on
purpose are joined there; name them: `"may_cross": [["/Set/Beam*", "/Set/Column*"]]`. For cloth `stoked shoot` and `stoked fall` warn of it too.

**To write checks.** `stoked check SHOT.json --values --last 60` prints every name with its number.

    {"shot": "flag.json", "last": 60, "checks": [
      {"what": "it flies", "value": "cloth height", "frame": 40, "min": 4.1, "max": 4.6, "from": "spread", "if_not": "`speed` of `wind`"}]}

- `value`: a number that `spread` prints too (`pieces height`, `pieces moved` (by more than 5 cm), `breaks amount`, `gas dust.metal amount`), in one `frame` or at the end (of a `fastest` the highest ever); or a path into what the
  steps report (`fall/standing/hardest`, `flag/crossed`, `water/fullest_cell`), of the whole run; or `warnings`, their number. A list counts as its length.
- `points` beside `shot` names places followed in film (`tracks.json`, see [match.md](match.md#the-fall-without-pictures)); what `stoked fall` says of them is then under `film/`: `film/mean_miss_px`.
- `from`: `physics`, `film` or `spread`. `if_not`: the first setting to try, in words.
- Gas and water are run only if a check names them: they take longest. `spread` and `--values` leave them out with `--skip gas`, `--skip water`.

**Limits of anything that breaks, tumbles or folds come from many runs, never from one.** On an NVIDIA machine:

    stoked spread shots/flag/flag.json --last 60 --as flag
    stoked check shots/flag --runs flag

The second holds every check against the 8 kept runs and says which limits they allow: their range, widened by half of it to either side. `NARROW` means that a limit
marked `spread` is tighter than that. It refuses runs of a shot that was changed since. A limit from `physics` (nothing overloaded, no edge through a surface) needs no spread, but every one of the runs must hold it.

**A check that cannot fail is worth nothing.** Break the shot once on purpose, a copy of it, and see that the right line fails.

## first: where did it begin?

    stoked probe first -- stoked shoot SHOT --draft

    FIRST a whole-number sum has passed half its limit; past the limit it changes its sign
      gather/sum in launch 64578, number 139 of `gather`, program a3002d53ed93 (1 such values)
      `sum` (atomic_int) element 150274: found 0
        left 1078414463
      thread [22208, 0, 0] looked at 38 elements, as it found them:
        m400+400576:16  `spot` (Spot) element 25036: x.x=33.784496 x.y=0.68202066 x.z=10.051993 id=1893537547
        ...

Read it so: kernel `gather`, output `sum`, element 150274. The list below is everything that thread had read. If one of those inputs is already wrong, take
its name and go back with `why`. If all are right, the fault is in this kernel.
- It stops at hard findings: a value that is not a number, or a whole-number sum past half its limit.
- `--go` runs to the end, names each kind once and adds a list MAYBE: infinite values, sudden growth, elements far above the average. These are often right.
- `--fill 255` fills new private buffers with values that are not numbers. Then it finds who reads what nobody wrote. Use it when only the first frames are
  wrong, or the frames after a resize.
- Cannot see: wrong numbers of ordinary size. Where something grows for long before it breaks, the finding is only the end of the story: use `trail` or `--go`.
- Cost: it reads back after every launch, 0.4 ms each on an idle L40S. Narrow it with `--window`.

## why: who wrote this value?

    stoked probe why --at m400+400576:16@64578 -- (the same command)

A name is the buffer's number, the byte, `:` the size, `@` the launch before which you look. Copy it from any finding; without the size it looks at 4 bytes.
The answer names the last kernel that changed the element and everything its thread had read, and a `NEXT` line. Go back until the inputs are right and the
output is not: that kernel is at fault. `--back N` looks further back than 3000 launches. A name holds only for the same command on the same build, and only if the run repeats;
`CARE: launch N ... does not have` says that it did not.

## spread: is this difference chance?

    stoked spread SHOT --last 12 --seeds 8
    stoked spread --watch 'peak ([0-9.]+)' -- (a test that prints "peak 5.5")

    cloth fastest (highest ever): 4.710 5.255 5.759 6.308 7.513 7.747   middle 6.033, range 50 % of it; the plain run 4.710 is number 1
    cloth height (at the end): 4.317 4.338 4.339 4.343 4.352 4.366   middle 4.341, range 1 % of it; the plain run 4.352 is number 5

Every run changes the last digit of a few early numbers, which no one could call wrong. The range is what chance does. Here a change that moves the highest
speed from 4.7 to 7 has shown nothing; one that moves the height by 5 % has.
- Another card or build: `--other 'breaks=8143'` says whether that number lies inside.
- A change: `--as before` on the old build; then on the new one `--as after --against before --must 'KERNEL:TEXT OF THE CHANGE'`. `--must` stops the run
  unless the changed program is really the one that runs.
- 8 runs show a range, 16 begin to show groups. Inside the range is no proof of health: a fault that is in every run does not show.

## jumps: which kernel turns a last digit into another outcome?

    stoked probe jumps --window settle:330-340 -- COMMAND

It moves the inputs of each launch by a last digit and names outputs that change by far more. Look in the steps before the frame that `spread` names. Most
jumps do not matter: look for tests that lie right on a value (`if (d < 0)`). Lists in another order are set apart, but not the order within one struct.

## unset, own, repeat, races: why does it not repeat?

In this order; the first takes seconds.

| Command | Asks | Finding reads |
|---|---|---|
| `unset` | by the compiled text alone: may a kernel read its own memory before it writes it? | `MAY READ UNWRITTEN kernel: bytes ..` |
| `own` | does an output depend on what lay in the threads' own memory? | `OWN MEMORY read before it was written: kernel/output` |
| `repeat` | does the same launch leave the same bits the second time? | the kernel, the output and how many elements |
| `races` | does one thread change an element while another touches it? | `RACE kernel/output: elements, found, left` |

- `unset` names what is possible, not what happens. An array filled up to a counter and read up to the same counter is named though it is right: look for
  the counter. It cannot see values that stay in registers.
- `own` proves it, but only for paths that this run takes.
- `repeat` with no finding does not clear a kernel of a race: a card can settle it the same way each time. Then use `races`.
- `races` does not see an order that matters, such as a list filled by `atomic_fetch_add`: there use `repeat`.

## builds: what does another compiler do differently?

    stoked probe unset --with /PATH/libnvrtc.so.13 -- COMMAND
    stoked probe builds --with /PATH/libnvrtc.so.13 --window KERNEL:A-B -- COMMAND

`--with` takes the path of another compiler library, options of the compiler (`--with=--Ofast-compile=max`), or both. `unset --with` takes seconds and names kernels
that only one of the builds leaves unset. `builds` runs every launch of the window by both builds from the same memory: `BUILDS DIFFER kernel/output` names what
differs by more than rounding. It is slow, and the window must hold the first bad step.
- `in no fixed order` or MAYBE: most likely a list in the order the threads came, which is no fault.
- Differences in the last digits are normal between builds and only counted.

## outside: who leaves its buffer?

`OUTSIDE name in kernel: thread .. touches element 5000, the buffer holds 4096`. It does not see pointers taken from an element (`&x[i]`), constants,
threadgroup memory and textures.

## wide: are digits lost?

Runs each launch again from the same floats, reckoned in double. An output that differs by far more than a last digit has lost digits on the way: a small number added
to a large one, the difference of two near ones. `decide otherwise in double` marks a test that lies right on a value. It does not see digits lost in earlier
launches, nor a wrong formula.

## launches and trail: does the solve finish?

    stoked probe launches --per KERNEL -- COMMAND
    stoked probe trail --kernels part_rz,settle_all -- COMMAND

`launches` lists the kernels and their number. Under LOOPS stand loops that end again and again at one highest count: these stop at their limit, done or not.
Slow, soft or creeping results come from there. `trail` prints what small outputs hold (256 bytes or less), launch by launch: the numbers that steer a solve. Look for
the launch where they begin to grow; that is before the first value that is not a number.

## time: where does the time go?

    stoked probe time -- stoked shoot SHOT --frames 40,80,120
    stoked probe time --first -- COMMAND      one more run before the others, with no kernel compiled yet, as on a new machine

It runs the command bare, then once more with a trace, each time with an empty store of results. It needs `nsys` (NVIDIA Nsight Systems), `cc`, `addr2line` and
`python3`; no special rights. **Nothing else may run on the card.** Name the program itself, not a script that starts it.

    TIME 16.50 s traced, 15.43 s without instruments
    card works 73.7 %, copies  1.0 %, idle 25.3 %. If the card were never idle: 12.32 s. Not explained: 0.0 ms
    STAGES, seconds
                                all   works  copies | card idle: processor  others   pages  launch    wait    rest
      cloth                   14.14   12.07    0.12 |                 0.93    0.07    0.11    0.16    0.06    0.62
    LOST, the card idle, largest first
          542 ms  3.3 %  read the scene: processor works, stoked_core::scene::Bvh::split, 1.6 cores, core/src/scene.rs:254
    GAPS, the card idle between two kernels: what the processor did, and what went down before and up after
         8194 ms 20.4 %  grains: after gather, before lift, 88 x, longest 112.4 ms; 11505.5 MB down, 25.8 MB up
                 4642 ms  processor works, stoked_sim::grains::Grains::grains > [libc.so.6]
    KERNELS (why each is not faster: reason not measured)
         3669 ms 22.2 %  cloth: pool, 21845 x 167.96 us, 64 threads. FEW THREADS for 3658 ms: does one thread walk a long list?

All rows of a stage add up, and all stages add up to the clock. Read it in this order:
1. **The gap between the two times of the first line** is what measuring costs. Judge a cure by the time without instruments.
2. **idle** large: read LOST. `processor works`: speed up that function or do it while the card works. `waits for other threads`: the work of others holds it up.
   `pages`: shared memory moves in small pieces, see PAGES for the two kernels around it. `launch`, `wait`: too many small launches or read-backs.
   Then read GAPS: which two kernels stand round the lost time, how long the processor worked there and in what, how much memory came down for it and how much went up
   after it. Much down and much up is work that wants to be a kernel. `nothing goes up`: only the processor needs the result, so it can run while the card works on.
   The bytes are counted; that they are this function's result is not proven: look at the code. Copies between two places on the card count as neither.
   Shared memory that the processor only read goes up again as well, often launches later: PAGES shows where.
3. **works** large: read KERNELS. `FEW THREADS` marks launches of under 4096 threads that last over 10 us: most of the card stands still. Else look for many launches of a short
   kernel, or for work that need not be done.
4. **The line `If the card were never idle`** is all that better launching can win. More needs faster kernels.

`time.json`, named in the last line, holds every row. Stages are told by the names of functions, `cores` by samples every few milliseconds. For better names build with
`RUSTFLAGS='-C force-frame-pointers=yes'`. Not measured: why a kernel is not faster, and how much of its work was needed.

## How a structure stands

A `rigid` step tells how it stands before anything may break: `standing` in its report has the hardest loaded joint (`hardest`, 1 is all it can bear), how many are
`over` that, and the five hardest by name. A warning says when some cannot bear the weight on them: their concrete breaks by itself, before any charge. What that means:

- **None over, hardest well below 1** (`collapse`: 0.69): the building stands, and the charges bring it down.
- **Some over, and it still stands:** where a joint has `steel`, the bars take over once the concrete has cracked. `unstaged` has 5,920 of 19,243 over at rest. Many of its joints are weak on
  purpose, and 2,300 crack in the first frame that lets them, long before the first charge in frame 21.
- **Some over, and it falls by itself:** a strength, a joint or a support in the scene is wrong. Do not raise the strength until it looks right; start from the material's own numbers.

The number says what the joints would have to bear while all of them hold. It does not say what is left once the first have gone: for that, let the shot run without its charges.

`STOKED_JOINTS=FILE` writes the load on every joint at rest (`joint NUMBER LOAD`), how many break in each frame (`frame F COUNT`), and the rounds each stress
solve took (`solve ROUNDS`). Two runs side by side show whether a change in the scene or the engine changed the loads, the start of the fall or only its course.

## Options

- `--window settle:330-340`: only from the 330th to the 340th launch of `settle`, then stop. Count steps by a kernel that runs once a step. A window that ends before the
  fault finds nothing.
- `--kernels touch,solve`: only these. `--skip gather/sum`: go on past a finding you know.
- `--thin 4`: the first 4 launches of each kernel, then number 8, 16, 32 and so on. For `jumps`, `repeat`, `wide` and `builds` on large shots.
- `--must 'touch:most > 0 && len <= most'` or `--must touch:-prec-div=false`: stop unless the program that runs `touch` holds this text or option. Put it on every run of a variant.
- `STOKED_KEEP_SHADERS=FOLDER` writes the CUDA text of each program there; `STOKED_SHADERS=FOLDER` names another store of compiled programs.
- On a machine with a queue, give each run of `spread` its turn: `--by 'QUEUE COMMAND --'`.

## Before you conclude

- **One run against one run proves nothing.** Get the range first, with `spread`.
- **A control run beats any reading.** Copy the shot, switch the suspected term off by a setting (`"curl": 0`), look again.
  `stoked record SHOT LAST OUT.json` writes what a shot made, frame by frame: amount, height, highest speed.
- **Totals can agree where places do not.** Ask where and when.
- **Passing a test is not health.** A run can be calm by luck and hold the same fault.
- **None of them sees** ray kernels (except `unset` and `time`) or, except `time`, what the processor does.

`nvidia/tests/probe.rs` plants known faults and runs a healthy program that must give no finding. `time` has no such test yet. When a fault escapes an
instrument, plant it there first.
