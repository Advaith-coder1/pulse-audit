# Selected-answer reader

Finds the marked answers on a page and writes out their text, then scores the
result on [PulseBench-Select](https://huggingface.co/datasets/pulse-ai/PulseBench-Select).

It does **not** beat Pulse's reported score (F1 0.772).

| Pages | Words and marks | Split on spaces | Words, marks ignored |
|---|---|---|---|
| Held-out test, 243 pages | 0.696 | 0.660 | 0.728 |
| Tuning, 242 pages | 0.760 | 0.726 | 0.785 |
| All 485 | 0.731 | 0.696 | 0.760 |

- The held-out row is the fair one. It was scored once, after all settings were
  frozen. A bootstrap over pages gives 0.64 to 0.75 for its first column.
- Pages that share most of their words were kept in the same half.
- Tuning exam pages are scored by models that did not train on them, but rules
  and thresholds were chosen on those pages, so that row is optimistic.
- Pulse's scorer was not reachable, so `score.py` rebuilds it from the dataset
  card. The card does not say how text is split into tokens, hence three columns.
- During early exploration, before the final split, a small random sample of
  labels was printed. Some of those pages may have ended up in the test half.

## Label problems

On the tuning forms, 60 answers that count as wrong (and do not match any label
even when position is ignored) were drawn at random from 115 and checked by eye.
59 are real marks on the page; 1 is part of a logo. The text written beside the
mark was wrong in a few of them. This was one reader's check, on forms only.

## Running it

The dataset is CC BY-NC-ND, so it is not included here, and neither are the
trained weights or anything else made from its pages.

Work in an empty folder holding `d.parquet`, and run each script by its path:

1. `load.py`, `split.py`, then `runocr.py 0` to `runocr.py 3` (reads the text)
2. Forms: `bx.py 0`, `bx.py 1`, `bd.py`, `bf.py`, `bneg.py`, `bnet.py` (box model),
   `boxes3.py all`, `ticks.py`, `t2.py`, `forms.py`
3. Exam pages: `clean.py 2400` (removes pen strokes), `ocr2.py`, `merge.py`,
   `cnn.py FOLD EPOCHS SEED` (marked-answer model)
4. `final.py forms`, `final.py exam WEIGHTS...`, `scoreall.py`

`scoreall.py` also reads `cv0.json` to `cv2.json`: the seed 0 fold predictions,
which were made with an earlier version of `cnn.py` (12 epochs, no averaging over
small shifts). Rename `cv_FOLD_0.json` to reproduce them approximately. The test
pages used seven models: one trained on all tuning pages and the six fold models.

`opts.py` also reads `voc.json`, a plain list of English words. These are the
research scripts as they were run, not a packaged tool. Needs opencv, torch,
timm, rapidocr, onnxruntime, scikit-learn, pyarrow and wordfreq.
