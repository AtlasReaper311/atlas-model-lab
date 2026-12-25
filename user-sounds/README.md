# Your own sounds

Put your own drum sounds here and the network learns them too. Nothing in this folder is ever committed: `.gitignore` here ignores everything except this note.

```text
user-sounds/
├── kick/   *.wav
├── snare/  *.wav
└── hat/    *.wav
```

One hit per file, any sample rate, mono or stereo, 8, 16, 24 or 32 bit PCM WAV. A few dozen per drum is plenty. Each file is placed over random music backdrops in different volumes and rooms, so a single sound becomes many training pictures.

Then train as usual. Your pictures are added to the generated ones:

```bash
python scripts/train_hearing.py --out models/hearing-mine.npz
```

Use `--out` with a new name for a model made from your sounds, so the committed `models/hearing-mlp.npz` (made from generated sounds only) is not replaced. Do not commit models trained on your sounds if the sounds are not yours to share: a model keeps some trace of what it heard.
