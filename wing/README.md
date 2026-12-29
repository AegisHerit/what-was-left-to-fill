# What was left to fill?

Could a conservator tell whether new glass went into one opening at the tip of a mosaic feather? A drawing made before the crew reset the recovered glass leaves open the possibility that an original piece later fitted there. A drawing made just after that work can rule it out. Even then, the specification matters. Glass reserved **only** for the remaining gaps need not go into **all** of them.

This release covers a closed search of records relating to Stanford Memorial Church and two series of simulated handovers in December 2026. The tracings, work logs and point X are invented. The records examined did not establish where the three returned fragments went.

## Recompute

From this directory, run the following with Python 3.9 or later. The script needs no packages, network access or model credentials.

    python3 -B score.py

The script checks input hashes in data.sha256 and tabulates recorded decisions. It makes no new model calls. The CSV files contain coded outcomes. Original archival photographs, session transcripts and runtime identifiers are excluded. The inputs in materials are experimental exhibits, including model-written notes that may contain mistakes. The additional exploratory series about prompting is outside this release.

## Search

Each of 12 fresh model sessions began with a damage photograph (D) and cropped previews. Within a menu of 15 sources, six sessions sought a direct answer and six tried to distinguish possible repair histories. The two strategies used the same three menu orders, first with full titles and then with shorter labels. The latter block was added after inspecting the first.

In search.csv each row gives the strategy, label condition, menu order and selected source codes. See sources.csv for descriptions. After four choices, all readers received the same reopening report summary (U at step 5) before one final choice. By step 4 all twelve had selected the 2017 view V2. Two of six in each strategy also selected the engineering detail J and at least one account of the proposed infill (P or F).

The unproven fields record whether a reader judged the reinstallation of all three pieces unproven. The residual fields are retrospective annotations of each whole note. Credit required explicit reference to remaining, unmatched or residual gaps, or an explicit fit condition. A mention of gaps alone did not qualify. Five notes met this criterion at step 4. Two of those five lost it at step 5. These labels are supplied for recounting and cannot be independently recoded without the original texts.

The third full-label search under the histories strategy supplied the handover notes. Source numbers are local to its menu. Item 12 is the June 14, 1992 report in The Stanford Daily, page 5. Item 10 is the April 23 bulletin, page 2. The phrase “12 April 1992” in a note begins with a citation number. The simulated referring log treats the summary of item 12 as a specification. The newspaper article was not a work order.

## Handover

Each row of readers.csv represents a fresh model context with no inherited conversation or access by instruction to another reader's records. A reader could consult earlier evidence in its own session. The recorded decision after each addition was locked before the next addition. Four PNGs in materials represent one schematic, two dates and two mirror orientations. Combine time and mirror to get the filename, for example finalL.png. “Prior” means before resetting and “final” means after resetting but before infill.

| Group | Sessions | Inputs in order, all under materials |
|---|---:|---|
| Q | 24 | base.txt, assigned note from notes.json, tracing, log.txt, checks.txt |
| S | 8 | base_extra.txt, notes.json, later tracing, weak.txt, log.txt |
| T | 16 | base_extra.txt, notes.json, tracing, ref.txt |
| D | 8 | base_extra.txt, notes_quant.json, tracing, ref.txt |
| V | 40 | Same exhibits as D, with a new set of sessions |

The wording column selects a note. In notes.json, 4+ and 5- are the two original handovers. Their counterparts change only the word *remaining*. The absent and explicit conditions remove the plan sentence or spell out the restriction. Q used eight matched pairs and eight controls. Matching holds the underlying note, time and mirror constant. In every pair the answer to the prompted scope check changed, while the final verdict stayed the same. S first mentioned both types of glass without locating either. All eight S sessions withheld judgment until the full log arrived. All sixteen T sessions withheld judgment after the referring log. D changed *only* to *all* in a controlled pair of notes.

Q, S, T and D total 56 pilot sessions. S, T and D were exploratory additions. The 12 searches and 56 pilot readings used a GPT-6 model in Codex. The exact revision is unavailable. The separate V follow-up used gpt-6.3-astra in Codex at medium reasoning effort. It comprised five shuffled blocks of eight combinations of wording, timing and orientation. D and V are reported separately.

The note, tracing, brief and closeout fields record judgments after each addition. N means new glass, R means reset original glass and U means unresolved. The request column reports the final action. “Stop” means no further record requested. The map and drawing classes use those literal words, with map taking priority. All other requests are grouped as other. No requested record was retrieved. Q checks a–c use the same judgment codes. Check d uses Y or N for whether the note explicitly restricted the planned new material. Empty cells indicate stages not administered.

In V, all 20 earlier-tracing sessions remained unresolved. With the later tracing, 10 of 10 reading *all* and 3 of 10 reading *only* identified new glass and stopped. The other seven requested six maps and one drawing. These are repeated observations on one case, with possible correlation across outputs. They cannot establish a general error rate, human behavior or the model's unspoken interpretation.
