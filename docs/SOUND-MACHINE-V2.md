# Sound machine v2 (experimental, not in PR 22)

Aimed at character: a drive curve on the kick and snare tone (a squashed sine adds the odd
harmonics that give weight and grit), a "ring" number that swaps part of the hat noise for six
square waves at analogue hi-hat ratios (turned up three times on the way out), a 12 number code
instead of 10, and a lighter pull toward the average (KL weight 0.8 instead of 2).

Measured against version 1 with the same scripts (300 sounds per family):

| | v1 (PR 22) | v2 |
|---|---|---|
| kick pitch / length / brightness vs code-made | close | close |
| kick drive (visible in `docs/sound-machine/sheet.png`) | none, pure sine | early harmonics on some kicks |
| hat ring, median / 95th percentile | none | 0.09 / 0.98 (code-made hats 0.17 / 0.41) |
| hat length, 95th percentile | 355 ms | 196 ms (code-made 327 ms): long open hats are lost |
| snare brightness, 5th to 95th percentile | 436 to 5,374 Hz | 363 to 7,011 Hz (wider) |
| hearing network calls snares a snare | 96% | 62% (code-made snares 84%) |
| hearing network calls kicks / hats right | 100% / 100% | 100% / 99% |
| levels, clipping, tail, JS against Python | clean | clean (2e-6) |

So it is more characterful on kicks and on some hats, and worse on snares and on long hats.
I did not swap it in. Versions 1 and 2 are separate previews so you can judge by ear. The ring
gain also reaches snares, which probably explains part of the snare drop; applying it to hats
only would be the first thing to try.
