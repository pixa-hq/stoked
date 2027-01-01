# Working from footage

Two commands turn real footage into numbers and pictures. Both need `ffmpeg`, take a video or a folder of numbered pictures, and answer in seconds. Neither uses the GPU.

## Before making anything: `stoked study`

    stoked study film.mp4
    stoked study film.mp4 --start 4.15 --seconds 7 --crop 0,270,720,720 --region roof=0.2,0.1,0.4,0.1

It reports the shots (cuts are found, flashes are not taken for cuts), how the picture pans, zooms and shakes, a timeline of events with times and boxes, how far each part of the subject has moved at even times, how much of the picture new material covers and how it looks, and which parts never change. Times are seconds of the footage. Places are pixels of the crop in the first frame, with camera motion taken out.

A slow failure has two starts: when the first small part goes (four neighboring patches or more), with its box, and when a quarter of the
subject is on its way. `subject.starts` lists when each part of the picture sets off, which shows how the failure travels. `streams` gives for
each cell of a 5 by 5 grid the half second in which it streams fastest; `curves.json` has them all.

`moments.png` shows the key moments, and under each the same picture with what was measured drawn on it. `curves.json` has every curve, frame by frame.

Without `--start` the longest shot is used, up to 20 s. Start a little before anything happens: the first quarter second serves as the picture of "nothing yet".

## After making something: `stoked compare`

    stoked compare out/shot/clip.mp4 film.mp4
    stoked compare out/shot film.mp4 --start 4.15 --crop 0,270,720,720

(With two takes, `stoked compare t1 t2` still compares them particle by particle.)

`streams` comes first, because stills cannot show it: which way the picture streams in each cell of a 5 by 5 grid, in stretches of half a
second (`--window`). Over a whole clip a passing event averages to nothing.

    "by_window": [{"s": [4.5, 5.0], "both": 13, "differ": 9, "film_only": 2, "render_only": 0}, ...]
    "worst": [{"s": [7.0, 7.5], "place": "20-40% from the left, 60-80% from the top", "film": [69, -10], "render": [-117, -53], "degrees_apart": 147, "strays": 11}, ...]

Smoke, water and crowds seldom hold a shape long enough to be followed as "motion", so read this for them, every time: a cloud that rises
where the film's blows sideways looks fine in every still. `strays` is how far single patches depart from the common way: where it is as
large as the speed, distrust the row. Real footage pulls these numbers toward zero (blocks, noise, blur), so check a fast cell by
following one lump by eye.

Then the other differences, biggest first, each a sentence with what, where, when and by how much. The answer is short;
`differences.json` (or `--full`) has all of it, streams of every place and time and the events of both clips included:

    {"no": 11, "what": "motion", "place": "upper right of what moves", "at_s": 2.83, "film_s": 6.98,
     "film": 70, "render": 43, "unit": "px down", "noise": 3.4, "size": 2.4,
     "say": "By 2.83 s the upper right of what moves has moved 70 px down and 10 px right in the film and 43 px down and 10 px right in the render."}

- `at_s` counts from the start of the render, `film_s` from the start of the footage. Pixels are the render's own.
- `noise` is what the same measure gives for the footage against a worn copy of itself: one frame later, cut 1% tighter and squeezed hard. Only differences of more than twice that are listed.
- `size` is the difference divided by the smallest one a viewer would likely notice. It orders the list and nothing else. There is no overall score, on purpose.
- `alike_or_within_noise` names what was measured and gave no listed difference.
- A steady fire or a standing cloud, already there in the first frame, breaks the parts of `compare` that wait for something to begin: `start of motion`, `new material`,
  and with them size, color and lumps of "the material", mean little then. Read the streams, and measure color and flicker (change from frame to frame) in a few boxes of your own.
- `shimmer` is how strongly single places jump back and forth between frames, where film and render differ most in it. Motion does not count, only what comes back, unless something with a fine pattern streams by for most of the clip, by more than the size of that pattern each frame. In a render it is leftover noise: see [finals.md](finals.md#shimmer). `flicker` is the same for large patches.
- `careful` says what may be wrong with this very run.

No causes are given: a difference in brightness may be light, density or exposure, and the numbers cannot tell which.

### The outline of a cloud

`outline` gives the left, right, top and foot of the cloud at eight times, `[film, render]`, in percent of the picture; every other frame is in `curves.json`. It is measured on blocks of pixels evened out over five frames, so
film grain does not count. `null` means it cannot be told, and `cannot_tell` says why: the scenery beyond has the cloud's own color (snow before snow), the cloud fades out too slowly, the lowest part has no shapes of its own and may be
its shadow, or nothing has grown past where the cloud was in the first picture. Such places give no difference. If something solid moves as well, only what churns counts as cloud.

### The rim of a cloud: `stoked rim`

    stoked rim film.png render.png --box 0.33,0.18,0.52,0.52 --from top --cell-px 2

How many pixels a cloud takes to fade out, from 20% to 80% of the way between background and cloud, on lines through one part of the picture; median and middle half.
An edge needs an even color on both sides. Where brightness goes on changing, as in a long fade or in the cloud's own shading, there is no width: `width_px` is `null` and `careful` says so. That is an answer, not a zero:
widths of 10 to 150 pixels (at 1080 lines) are told, longer ones are not. A film whose background changes behind the rim, from trees to sky, gives different widths for the same dust.
`careful` also says when the lines of one picture disagree. Give a frame of the film and the same frame of renders, at the same size. The box must begin in the background and end well inside the cloud. **Look at the marked pictures first**: the first lasting change
of color counts, so a tree line or a wall in the box is taken for the rim.

`cells` (with `--cell-px`: cell size / distance x picture height / (2 tan(half the vertical angle of view))) tells what to change. A rim of one or two cells is as sharp as the grid can be: use smaller cells. A rim of many cells that is still too narrow comes from how
density falls off, or from the light. The number alone does not say which.

### Lining up

- **Time.** Without `--start` the best start is found from where and when each picture changes. It is always reported (`best_start_s`, in `differences.json`), with how well it fits and how well the next best start does. It is a suggestion. When the render's timing is badly off, the best fit is not the true start; check it and give `--start`.
- **Picture.** The default crop is the middle of the footage in the render's shape. It is shifted and zoomed a little if that clearly makes the first frames more alike; `framing` says by how much and `--keep-crop` turns it off.
- **A part.** `--part x,y,w,h` (shares of the render's picture) compares that part alone, cut from both clips after `--crop`. Use it when water, trees or people move elsewhere, or when the effect fills a small part of the picture. `--crop` only says which part of the footage the whole render shows.
- **Camera.** Background patches are followed and their motion removed. If something large moves and too little stands still, name a part that does with `--still x,y,w,h` (shares of the picture, 0 to 1).

### Pictures

`worst-moments.png` has film and render side by side at the moments of the largest differences, numbered as in the list. `what-was-measured.png` shows both clips with green over what was taken for new material, and trails on followed patches: red for the subject, yellow for others, blue for still ones. **Where the marks are wrong, so are the numbers.**

## Side by side: `stoked side`

    stoked side pairs film.mp4 out/shot sheet.png --frames 6,12,20 --crop 0.2,0.3,0.4,0.4
    stoked side curves film.mp4 out/shot/clip.mp4 --frames 1-60
    stoked side motion film.mp4 out/shot/clip.mp4 --frames 60-200

For the loop, where `compare` is too much: any frames, any part, in seconds. `pairs` makes a sheet of film and render, `curves` gives contrast, area, width and height by frame, `motion` the direction of travel in each part of the picture. Crops are shares of the picture.

## What it cannot see

- Whether something looks real, or the shape and style of smoke beyond size, contrast and edges.
- What things are. The *subject* is the largest group of patches that moves; *material* is anything that newly covers the picture and churns.
- Small first puffs, below about 1% of the picture.
- A subject that bends, breaks or turns away is followed only in part, and some of it is then counted as material. The outline of the material suffers most.
- Depth, and motion toward the camera. `study` reports picture motion, not a 3D camera.
