# Hunters and hiders page

A single-page game. Watch the networks at any stage of training, or play a hider or a hunter yourself with a touch stick, arrow keys or WASD.

```bash
python web/hunt/build.py models/hunt/seed-2028 --check   # writes web/hunt/dist/index.html and fixture.json
node --test web/hunt/test/engine.test.cjs
```

`engine.js` repeats the arithmetic of `src/atlas_model_lab/hunt`. The test replays Python games through it and requires matching positions to 1e-6 for the first 90 steps. A fresh trained-brain game is chaotic: a last-bit difference between `Math.tanh` and NumPy's grows about tenfold every 15 steps, so later steps are not compared. Instead the test runs 150 new JavaScript arenas and requires the final brains' average survival to be within 0.08 of the Python evaluation. Hand-written players must match for all 360 steps.

Humans steer toward the stick direction, bounded by the same turn rate and top speed as the networks. Nothing is sent anywhere and the page works offline. `?skip=200` starts a game 200 steps in, and `?mode=hider&go=1` opens a play mode, both for testing.
