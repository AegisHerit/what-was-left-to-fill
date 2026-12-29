# What should a thirty-word record keep?

A synthetic study of column capitals. Each case asks whether a short record can support three judgments about the same capital in 1967 after the evidence changes. For example, a later correction may show that a seemingly redundant observation is the only independent source left. All records, measurements and interventions are simulated.

## Reproduce the results

Run these commands from this directory. The first three use the Python standard library alone. Tested with Python 3.12. No network access, accounts or model API are required.

    python3 -B score.py
    python3 -B score.py --example T050a
    python3 -B rebuild.py

The first command independently parses and scores every note. The second also prints a complete set of notes and their corrections for one case. See [three worked examples](EXAMPLES.md). The third regenerates the synthetic archives, selects notes with the saved weights, checks all 1,296 notes against the archived texts and repeats the scoring.

An optional full refit uses the NumPy and SciPy versions in requirements.txt. If needed, install them in a separate Python 3.12 environment.

    python3 -m pip install -r requirements.txt
    python3 -B rebuild.py --refit

The refit also regenerates calibration and training data, relearns the coefficients, checks agreement to 0.00001 and verifies every selected note exactly. Rebuilds use a temporary directory. The original generator, candidate builder and fitting code are preserved in original/. Use rebuild.py as the entry point. Numerical libraries and Python versions can affect fitting or tie breaking.

## Results

| Method | Initial cases | Cases after corrections | Pairs after corrections |
|---|---:|---:|---:|
| Fixed form with a rule for selection (table) | 432/432 | 392/432 | 546/648 |
| Same form with individual training rewards (tabsingle) | 432/432 | 426/432 | 633/648 |
| Same form with paired training rewards (tabpair) | 432/432 | 428/432 | 638/648 |

There are 108 held-out groups of four histories, each with 12–20 sources. All four histories in a group start with the same three judgments. The same correction notice revises evidence for two features, yielding four different combinations of judgments. A note passes if all three judgments match those supported by the full revised archive. A pair passes if both notes pass. Each group gives six overlapping pairs.

**The five-pair difference between learned selectors comes entirely from group T108.** Two extra successful histories in that group raise its score from one pair to six. Treat the group as the sampling unit. These results provide little basis for claiming a general advantage for the paired objective. Eighteen groups had enough room for all independent sources in the fixed form. The other 90 exceeded its capacity.

## What the selectors know

The writer sees a single history before the corrections. It has no access to other variants, future corrections or expected answers for that case. Up to 14 rules generate candidate notes. The fixed baseline prioritizes present evidence classes and independent backups. The learned selectors rank candidates by a linear score on 16 features including redundancy, measurement uncertainty and proximity to an intervention date. Each selects one note independently.

The original study used 108 reference groups for probability calibration and 216 separate groups for preference training. Both fitted selectors use a loss based on Brier scores and source coverage. One adds preferences for recovering all revised judgments in an individual history. The other adds preferences for doing so in both histories together. Individual training compares all within-history candidates. Paired training samples combinations, so the training signals differ in number as well as objective.

This extract compares three methods with identical fixed columns. The models were fit on candidates written as lists and used unchanged to rank form candidates. The individual-reward form was an additional exploratory comparison. The main reader is a deterministic evidence rule. The results measure recoverability in a designed simulation, without evaluating human readers or fine-tuning a language model.

## Data and scoring rules

- **data/histories.json** holds the original evidence keyed by history ID. Each group uses local source IDs. A record with a parent is a known copy and never votes independently. The model can omit known copies.
- **data/updates.json** holds one notice per group. Operations withdraw a source (drop), identify a dependency (copy), change a source year (date), shift a measurement in millimetres (offset), or move an intervention date (scope). A newly identified copy loses its vote even when its parent is withdrawn. A notice cannot recover an omitted measurement.
- **data/notes.csv** holds the saved notes. Five columns separated by vertical bars encode rim measurements, three leaves, five leaves, iron and bronze. Each entry carries its source ID and year. A rim measurement also carries its value and error. The thirty-word limit counts contiguous runs of English letters or digits. The shared column headings, rules and later corrections are outside that budget.
- **data/weights.json** contains the two saved coefficient vectors. Their order follows FEATS in original/notes.py.

Judgments concern the projecting rim (P), east leaf group (L) and backing collar (M), in that order. Each is assumed stable from 1955 until the year of its intervention, initially 1978, 1989 and 2001 respectively. A reading must predate that feature's intervention. The rim is high if its entire interval is at or above 10 mm, low if entirely below 10 mm, otherwise inconclusive. For leaves and metal, input values 0 and 1 mean three and five, or iron and bronze respectively.

The three output digits use **0** for no eligible evidence, **1** for low, three or iron, **2** for high, five or bronze and **3** for conflicting evidence. A conflict requires support on both sides. The independent scorer checks each recorded observation against the archive but computes the short judgment solely from the note and the notice. The test does not require saving all redundant evidence. A zero records a lack of support within this closed simulation.
