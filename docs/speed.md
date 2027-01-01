# Speed

Total time for three frames at half size, including the simulation, on one NVIDIA L40S. The last column is the cost of each further frame in a clip.

| Shot | Three frames | Per further frame |
|---|---|---|
| `grains/step`: foot in snow | 2.8 s | 0.12 s |
| `flag`: cloth in the wind | 6.0 s | 0.09 s |
| `surge`: water with foam, 9 mm cells | 17.7 s | 0.20 s |
| `implosion/unstaged`: collapse, 6,220 pieces | 27.1 s | 0.04 s |
| `ttower`: steel tower demolition | 29.4 s | 0.25 s |
| `fieldblast`: explosion, 102 million cells | 30.2 s | 0.34 s |

Median of three runs, 31 December 2026, `final` build; the last column is from 29 December. The first run of a shot takes longer because its programs are compiled for your card.

## The solvers alone

| Solver | Size | NVIDIA L40S | Apple M5 Max |
|---|---|---|---|
| Loose rubble | 110,000 pieces | 6.1 ms a step | 9.3 ms a step |
| Cloth | 103,000 points | 150 ms a frame | 326 ms a frame |
| Sand | 16.4 million grains | 8.4 ms a step | 18.9 ms a step |
| Water | 3.1 million cells, 5.2 million particles | 28 ms a frame | 67 ms a frame |
| Gas | 10.6 million cells | 12 ms a step | 24 ms a step |

Measure your own card with the tests that print these tables:

    cargo test --release -p stoked-sim -- --ignored --nocapture --test-threads 1 tests::bench grains_speed speed
