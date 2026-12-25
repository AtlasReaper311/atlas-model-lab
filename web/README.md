# Watch it think

A single-page demo of the Stage 4 network. You draw a digit with a finger or mouse, the page crops and centres it the way MNIST digits were made, runs the real trained weights in JavaScript, and lights up every layer with the network's own values.

```bash
python web/build.py --check   # writes web/dist/index.html (weights embedded) and check data
node --test web/test/engine.test.cjs
```

`web/engine.js` repeats the arithmetic of `src/atlas_model_lab/mnist.py` (Dense, ReLU, Dense, ReLU, Dense, softmax). The test loads the same weights and 400 real test digits and requires the JavaScript logits to match the Python logits within 0.001. It also checks that a digit scaled up and moved is still read after normalisation.

What is real on screen: every cell's brightness is that unit's activation, scaled to the strongest unit in its layer for the current drawing. Every line is one of the strongest activation x weight products into the next layer. The unit lens shows a first-layer unit's actual weights.

Nothing is sent anywhere. The page works offline. It is a local experiment build, not a deployed service.
