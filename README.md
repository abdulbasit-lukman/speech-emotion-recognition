# Speech Emotion Recognition with Actor-Independent Evaluation

**Question:** How well can classic acoustic features (MFCCs, pitch, energy,
spectral shape) recognise eight acted emotions in speech — and how well does
that hold up on **speakers the model has never heard**?

Many RAVDESS projects split recordings randomly, so the same actor's voice
appears in both training and test data and the model partly learns *who* is
speaking rather than *how* the emotion sounds. I made the evaluation the
point of this project: **actor-independent train/validation/test splits with
zero actor overlap**, model selection on validation actors only, and a
same-protocol random-split comparison that quantifies the leakage effect
instead of hiding it.

## Headline results (held-out actors)

Test set: 240 recordings from 4 actors (2 female, 2 male) never seen in
training or model selection. Eight classes; a majority-class guess scores
13.3% accuracy and chance balanced accuracy is 12.5%.

| Metric | Actor-independent split (honest) | Random recording split (leaky, for comparison) |
|---|---|---|
| Accuracy | **0.554** | 0.583 |
| Balanced accuracy | **0.539** | 0.574 |
| Macro F1 | **0.532** | 0.567 |
| Weighted F1 | 0.546 | 0.582 |

Selected model: an MLP (256→128 hidden units) on 186 summary acoustic
features, chosen by validation-actor macro F1 (0.504) over an RBF SVM
(0.493), logistic regression (0.467), histogram gradient boosting (0.454)
and a random forest (0.437), then retrained on train+validation actors
(20 actors, 1,200 recordings) before the single test evaluation. Full
numbers, actor lists and the confusion matrix are in
[`results/metrics.json`](results/metrics.json).

**Reading the leakage comparison honestly:** the random split inflates
accuracy by only ~2.9 points and macro F1 by ~3.5 points here. That gap is
smaller than the 80–90% accuracies often reported on RAVDESS might suggest,
for two reasons I can see in my own numbers: (1) utterance-level summary
features carry less speaker identity than raw spectrograms or deep
embeddings, so there is less identity to leak; and (2) actor-to-actor
variance is large — my validation actors scored 0.508 accuracy with the same
model class that scored 0.554 on the test actors, so a single 4-actor test
set has wide error bars and the two test sets are not the same recordings.
The actor-independent numbers are the ones that estimate performance on a
new speaker, and they are far below the headline figures commonly reported
with recording-level splits. That gap is the point.

Per-class F1 on held-out actors: happy 0.70, calm 0.63, fearful 0.59,
angry 0.59, disgust 0.57, sad 0.44, surprised 0.42, neutral 0.32. The
confusions are acoustically sensible: sad is most often heard as calm
(8/32) or neutral (5/32), neutral and calm blur into each other, and
surprised (a high-arousal emotion) is scattered across angry, fearful and
happy. Neutral is hardest partly because it has half the training data
(no "strong" intensity exists for neutral) and sits between calm and sad
in arousal.

![Split comparison](figures/split_comparison.svg)
![Confusion matrix](figures/confusion_matrix.svg)
![Per-class F1](figures/per_class_f1.svg)

## Dataset

RAVDESS — the Ryerson Audio-Visual Database of Emotional Speech and Song
(Livingstone & Russo, 2018). I used only the audio-only **speech** subset
(`Audio_Speech_Actors_01-24.zip`): 1,440 recordings from 24 professional
actors (12 female, 12 male) speaking two lexically matched statements in a
neutral North American accent, in eight emotions (neutral, calm, happy,
sad, angry, fearful, disgust, surprised) at normal and strong intensity
(neutral: normal only, hence 96 neutral vs 192 of every other class).
16-bit, 48 kHz WAV. Filenames encode modality, channel, emotion, intensity,
statement, repetition and actor, e.g. `03-01-05-02-01-02-12.wav`; parsing
lives in `src/data.py`. Verified on download: 1,440 WAVs, 24 actors,
60 recordings per actor, MD5 matching the Zenodo record.

- Landing page: https://zenodo.org/record/1188976
- Direct download used here:
  https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content
- Source paper: Livingstone & Russo (2018), *PLoS ONE* 13(5): e0196391,
  https://doi.org/10.1371/journal.pone.0196391
- **Licence: CC BY-NC-SA 4.0** as recorded in the Zenodo metadata. The
  record's description asks for attribution/citation and notes that
  commercial licences are sold separately, so treat any commercial use as
  needing the authors' permission. Raw recordings are **not redistributed**
  in this repo (`data/` is gitignored); download them from the link above.

## Method

1. **Actor-independent split (seed 42), sex-balanced:** train 16 actors /
   960 recordings · validation 4 / 240 · test 4 / 240. Zero actor overlap,
   asserted in code; actor lists are recorded in `results/metrics.json`.
2. **Features (186 per recording), implemented directly with NumPy/SciPy**
   (`src/features.py`) rather than librosa, so every step is visible:
   silence trimming, decimation 48→16 kHz, pre-emphasis, 25 ms frames /
   10 ms step, 26-band mel filterbank, 13 MFCCs plus delta and delta-delta
   coefficients, log energy, spectral centroid/bandwidth/rolloff/flatness,
   zero-crossing rate, and autocorrelation pitch (F0) statistics over
   voiced frames. Frame features are summarised per utterance by mean,
   standard deviation and 10th/90th percentiles, plus duration and voiced
   fraction.
3. **Model selection on validation actors only:** logistic regression,
   RBF SVM, random forest, MLP and histogram gradient boosting (class
   weighting where supported, because neutral is half-size). The winner
   (MLP) was retrained on train+validation actors and evaluated once on
   the test actors.
4. **Leakage comparison:** the same model class retrained on a naive random
   recording-level split of the same test size, clearly labelled as leaky.

![Waveform and MFCC examples](figures/mfcc_examples.svg)

## Limitations

- **Acted, studio, two sentences.** RAVDESS emotions are performed by
  professional actors reading the same two statements in a quiet studio.
  Nothing here estimates performance on spontaneous speech, other
  languages/accents (including Nigerian English), phone microphones, or
  noisy rooms. The split is actor-independent but **not**
  statement-independent — both statements appear in every split, so the
  model never has to generalise to new words.
- **Small speaker sample.** 24 actors total and only 4 test actors means
  the headline numbers have wide uncertainty; the validation/test gap
  (0.508 vs 0.554 accuracy) shows how much the choice of actors moves the
  score. Repeated actor-group cross-validation would give a tighter
  estimate and is the first thing I would add.
- **Summary features discard time.** Mean/std/percentile pooling loses the
  temporal contour of an emotion; sequence models (or pretrained speech
  embeddings such as wav2vec 2.0) would very likely score higher. This is
  deliberately the interpretable, CPU-only, hand-built-feature baseline.
- **No augmentation, modest tuning.** No noise/pitch/speed augmentation and
  only light, validation-guided model choice; hyperparameters were not
  exhaustively searched.
- **Emotion labels are performed categories, not felt states.** Acted
  "disgust" or "surprise" may not match how those states sound in daily
  life, and an 8-way forced choice ignores mixed or ambiguous emotion.
  This is a research baseline, not a product for judging people's feelings.
- **Licence:** CC BY-NC-SA 4.0 (above) — non-commercial, share-alike,
  attribution required; commercial use needs the authors' licence.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && cd data
curl -L -o Audio_Speech_Actors_01-24.zip \
  "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
unzip Audio_Speech_Actors_01-24.zip && cd ..
.venv/bin/python train.py --smoke   # 6 actors, verifies the pipeline
.venv/bin/python train.py           # full run; features cached in data/
```

Compute note: the full run here was CPU-only and took about 2.5 minutes
wall-clock on a shared VM (feature extraction for 1,440 recordings
dominated; the cached rerun is faster). Exact runtime is recorded in
`results/metrics.json`.

## Key takeaways

- Evaluation design can matter more than model choice: who is allowed to
  leak across the split changes what the score means, and reporting both
  numbers is more credible than reporting the bigger one.
- Hand-built MFCC/prosody features with a small MLP reach ~55% on unseen
  speakers for 8 acted emotions — well above chance, far below
  recording-level-split headlines, and honest about the difference.
- The confusion pattern (sad↔calm/neutral, surprised→other high-arousal
  emotions) is more informative than the single accuracy figure.
- With only 24 speakers, *which* actors land in the test set moves the
  score by several points; small-corpus results should always carry that
  caveat.

Design notes: [`NOTES.md`](NOTES.md).

## Possible next steps

Repeated actor-group cross-validation for tighter error bars; a
statement-independent split; augmentation (noise, pitch, speed); and a
comparison against frozen pretrained speech embeddings under the identical
actor-independent protocol, so any gain is attributable to the
representation rather than to leakage.
