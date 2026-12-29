# What Was Left to Fill

**Shuyi Yin** · Architectural conservation and AI · December 2026

What should an AI keep in a repair record so that the next conservator can question it?

[Explore the mosaic wing](https://aegisherit.github.io/what-was-left-to-fill/#wing) · [Explore the column capitals](https://aegisherit.github.io/what-was-left-to-fill/#capitals) · [Download both studies for offline use](./Yin-Evidence-Pilots.zip)

## The mosaic wing

Three pieces of a mosaic angel’s wing were returned to Stanford Memorial Church. Did they go back into the wing? A photograph can show that a feather is whole again. It takes a different kind of record to show which glass the conservators used.

Twelve model searches examined a closed set of sources. The historical question remains open. I then tested how a note, a simulated tracing and a simulated work log shaped a model’s decision to keep looking. Each reader was a fresh model session.

| Timing of the tracing | “All” | “Only” |
|---|---:|---:|
| Before resetting | 0/10 | 0/10 |
| After resetting, before infill | 10/10 | 3/10 |

The table counts sessions that identified new glass at the feather tip and stopped. These 40 follow-up sessions concern a single example. The 56 pilot sessions are separate.

[Study design](wing/README.md) · [Twelve searches](wing/search.csv) · [Reader decisions](wing/readers.csv) · [Experimental materials](wing/materials/) · [Scoring code](wing/score.py)

## The column capitals

A survey dated 1980 appears to postdate a repair in 1978. If the date is corrected to 1962, can a reader still recover the measurement?

I compared three ways to fill the same thirty-word form. A deterministic rule checked whether the note supported the same judgments as the full archive about the rim, leaf count and metal. The writer saw one simulated history at a time and never saw its future correction.

| Method | Histories before correction | Histories after correction | Pairs after correction |
|---|---:|---:|---:|
| Fixed rule | 432/432 | 392/432 | 546/648 |
| Linear selector with individual rewards | 432/432 | 426/432 | 633/648 |
| Linear selector with paired rewards | 432/432 | 428/432 | 638/648 |

The 648 pairs overlap within 108 groups. All five additional successful pairs came from one group, T108. The comparison provides little evidence for a general advantage of paired rewards.

[Study design](capitals/README.md) · [Worked examples](capitals/EXAMPLES.md) · [Data and weights](capitals/data/) · [Training code](capitals/original/) · [Scoring code](capitals/score.py)

## Reproduce the checks

From the repository root, run these commands with Python 3.12. They use the standard library and work offline.

```sh
python3 -B wing/score.py
python3 -B capitals/score.py
python3 -B capitals/rebuild.py
```

The first command recounts coded decisions from the recorded sessions. The second scores the saved notes. The third regenerates the histories and corrections, then checks all 1,296 notes against those selected with the saved weights. Compare the output with the [wing results](wing/results.txt) and [capital results](capitals/results.txt).

For a full refit in a separate Python 3.12 environment, run the following.

```sh
python3 -m pip install -r capitals/requirements.txt
python3 -B capitals/rebuild.py --refit
```

I developed these pilots with AI coding assistance. The [wing study guide](wing/README.md) identifies the model sessions and their limitations. Original photographs and private transcripts are excluded. The code recounts the wing decisions without contacting a model. All capital histories are simulated.
