# Design notes

## The one-sentence version
I built a speech emotion classifier from hand-made acoustic features
(MFCCs, pitch, energy, spectral shape) and — the important part — I
evaluated it on actors the model had never heard, because that is the only
honest estimate of how it would do on a new speaker.

## Why actor-independent splitting matters (the core idea)
Each actor contributes 60 recordings of the same two sentences. A voice is
a fingerprint: pitch range, timbre and speaking habits identify the actor
across recordings. If you split randomly by recording, the test set is
full of voices the model trained on, and it can partly memorise how *this
person* sounds angry instead of learning what anger sounds like in
general. Accuracy looks great and means little for a new user. Splitting
by actor ID (parsed from the filenames), sex-balanced 16/4/4 with zero
overlap asserted in code, guarantees every test recording comes from a
person absent from training. The README reports the random-split number
too, so the size of the leakage effect is visible, not hidden. In my run
the inflation was modest (~3 points) — summary features carry less speaker
identity than spectrograms, and with only 4 test actors the actor-to-actor
variance is large (validation actors: 0.508 accuracy; test actors: 0.554).
Both facts are worth stating plainly rather than cherry-picking the split
that tells a cleaner story.

## Why hand-built MFCC features instead of a deep model
- MFCCs summarise the spectral envelope on a mel (perceptual) frequency
  scale — roughly, the shape of the vocal tract over each 25 ms frame.
  Deltas and delta-deltas add how that shape is *changing*, which is where
  a lot of emotional expression lives. Pitch (F0), energy and spectral
  shape add prosody: angry and happy speech is typically louder, higher
  and brighter than sad or calm speech.
- I implemented the pipeline myself with NumPy/SciPy (pre-emphasis,
  framing, mel filterbank, log, DCT; autocorrelation pitch) instead of
  importing librosa. The dependency list stays tiny, every step is
  inspectable, and I can explain exactly what each of the 186 features is.
- Utterance pooling (mean, std, 10th/90th percentiles per frame feature)
  turns variable-length clips into fixed vectors for classic classifiers.
  The trade-off is real: pooling discards temporal contour, so this is a
  baseline, not the ceiling. A sequence model or pretrained speech
  embedding under the *same* actor-independent protocol is the natural
  next comparison.
- Model choice was empirical and validation-only: logistic regression,
  RBF SVM, random forest, MLP and histogram gradient boosting were
  compared on 4 validation actors; the MLP won on macro F1 (0.504 vs SVM
  0.493) and was retrained on train+validation actors before one test
  evaluation. Neutral has half the data (no "strong" neutral exists), so
  class weighting is used where the estimator supports it.

## Why these metrics
- Accuracy alone hides the class imbalance (neutral is half-size), so I
  report balanced accuracy and macro F1 alongside it; macro F1 weights
  every emotion equally, which matches the question "can it tell these
  eight apart?"
- The confusion matrix is the most informative output: sad→calm/neutral
  and surprised→angry/fearful/happy confusions follow arousal, which is
  acoustically sensible and tells me where better features would help.
- Chance is 12.5% balanced accuracy for 8 classes; 0.539 is well above
  chance and well below recording-level-split headlines. Both halves of
  that sentence matter.

## Limitations to state before anyone asks
1. Acted studio speech, two sentences, neutral North American accent.
   No claim about spontaneous speech, Nigerian English, other languages,
   phone audio or noise. The split is actor-independent, not
   statement-independent — both sentences appear in every split.
2. Only 24 actors, 4 in test: error bars are wide. Repeated actor-group
   cross-validation is the first improvement I would make.
3. Summary features lose time structure; no augmentation; light tuning.
   Higher scores are available, at the cost of interpretability and
   compute — and only meaningful under the same honest split.
4. Labels are performed categories, not felt emotions; 8-way forced
   choice ignores mixed states. Not a tool for judging real people's
   feelings.
5. RAVDESS is CC BY-NC-SA 4.0 per the Zenodo metadata (attribution,
   non-commercial, share-alike; commercial licences sold separately).
   Raw audio is not redistributed in this repo.

## Likely questions and short answers
- "Why is your accuracy lower than papers reporting 85–90% on RAVDESS?"
  — Those usually split by recording, leaking actors across splits, and
  often use deep spectrogram models. My random-split comparison shows the
  leakage direction on identical features; my actor-independent number
  estimates performance on a new speaker, which is the deployment
  question.
- "Why did the MLP beat the SVM only narrowly?" — With 186 pooled
  features and ~1,000 training recordings, several classic models land in
  the same band; the validation gap (0.504 vs 0.493 macro F1) is within
  actor-sampling noise, which is why I report all candidates.
- "What would you do next?" — Repeated actor-group CV for tighter
  estimates, a statement-independent split, augmentation, then frozen
  pretrained speech embeddings under the identical protocol so gains are
  attributable to representation, not leakage.
