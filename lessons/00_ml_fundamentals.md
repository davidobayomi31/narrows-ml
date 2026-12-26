# Checkpoint 0: ML Fundamentals (before we touch real data)

**Goal of this checkpoint:** understand the ideas well enough that, when we use real data in Checkpoint 1, you know *why* every step exists. By the end you should be able to answer every question in §11 out loud, without notes.

**Practice script:** `lessons/cp0_toy_lake.py`. Run it with:

```bash
cd ~/Desktop/Narrows/narrows-ml && .venv/bin/python lessons/cp0_toy_lake.py
```

> Every number the script prints comes from a **fake lake** we invented. It says nothing about Lake Simcoe. We use a fake lake because it's the only place where we know the true answer, so we can check whether our methods actually work.

---

## 1. The plan and the deadline (honest version)

You want a working, evaluated prototype by **Dec 26, 2026**. That's 5 days, and two of them are Christmas Eve and Christmas Day. It's doable only with a tight scope:

| Day | Checkpoint | Output |
|---|---|---|
| Dec 21 | **0: Fundamentals** (this doc) | You can explain the concepts; quiz passed |
| Dec 22 | **1: Data** | One clean table: lake cells + features + labels |
| Dec 23 | **2: Look at the data + baselines + spatial CV** | Baseline scores you can trust |
| Dec 24–25 | **3: Train + evaluate models** (light days) | Logistic regression + gradient boosting results vs baselines |
| Dec 26 | **4: Write-up** (+ basic deployment *only if time*) | README with real results + limitations |

**Scope:** one lake (**Lake Simcoe**), one species, historical data only.

**Which species?** We'll decide at the start of Checkpoint 1 by **counting the real records** that exist, not by guessing. Likely candidates are **yellow perch** and **walleye**. If neither has enough records, the honest move is to say so and pick the species that does.

---

## 2. What machine learning actually is

**Machine learning (ML)** means getting a computer to learn a rule from examples instead of you writing the rule by hand.

- **Normal programming:** you write `if depth > 5 and depth < 12: good_spot = True`.
- **ML:** you give it thousands of examples ("this spot: depth 8, slope 0.3 → fish seen") and it works out the rule itself, often a better and more detailed one than you'd write.

Core vocabulary:

| Term | Plain English | In our project |
|---|---|---|
| **Example / row / sample** | One thing we know about | One patch of lake water (a "cell") |
| **Feature** (written **X**) | A measurable fact about the example | Depth, slope (how steep the drop-off is), distance to shore |
| **Label / target** (written **y**) | The answer we want to predict | 1 = species observed here, 0 = background (explained in §6) |
| **Model** | The learned rule: a function from features to a prediction | Logistic regression, gradient boosting |
| **Training** (or **fitting**) | Letting the model adjust itself to match the examples | `model.fit(X_train, y_train)` |
| **Prediction / inference** | Using the trained model on new examples | `model.predict_proba(X_new)` |
| **Supervised learning** | Learning from examples that come with answers | ✅ our case |
| **Classification** | Predicting a category (yes/no) | ✅ ours is **binary** classification (two classes) |
| **Regression** | Predicting a number (e.g. fish weight) | Not our case. Careful: "logistic *regression*" is a classification model despite the name. |

The model outputs a **score between 0 and 1** for each cell. Section 7 covers what that score does and doesn't mean, which is the most important point in this whole project.

---

## 3. Training vs testing: why we hide data from the model

**Analogy:** if you study using the exact practice exam that will be on the real test, you can score 100% by memorising it without understanding anything. Your score tells nobody how you'd do on new questions.

So we split the data:

- **Training set** (~70%): the model learns from this.
- **Test set** (~30%): locked away. Used **once**, at the end, to estimate how the model does on data it has never seen.
- **Validation set:** a slice of training data used to choose settings (like tree depth) without peeking at the test set.

**Generalisation** = doing well on new data. That's the only thing we care about.

### Overfitting and underfitting

- **Overfitting:** the model memorises the training data, noise included. It scores great on training and badly on test.
- **Underfitting:** the model is too simple to capture the pattern. It scores badly on both.

**What to look for in the script (Lesson 1):** the "Decision tree, unlimited depth" row. Its train AUC is a perfect 1.000, but its test AUC is far lower, worse even than the baseline rule. That's overfitting. Limiting the tree to `max_depth=4` closes most of the gap.

### Cross-validation (CV)

One split might be lucky or unlucky. **K-fold cross-validation** splits the data into K parts (e.g. 5), trains 5 times with a different part held out each time, and averages the 5 scores. It gives a more stable estimate.

---

## 4. Baselines: "compared to what?"

A **baseline** is the simplest reasonable prediction, made without ML. Ours will be:

- **Rule baseline:** what an experienced angler would say ("medium-depth water").
- **Density baseline:** "fish are where fish were seen before."

**If your model can't beat a simple rule, it isn't useful, however fancy it is.** Saying "my model gets 0.85 AUC" means nothing until you also say "and the depth rule gets 0.80." Interviewers check for this.

**In the script:** the baseline rule scores well (around 0.80), and the best models beat it by a modest margin. That's a realistic picture, not a failure.

---

## 5. How to measure a model (metrics)

### Why "accuracy" is a trap
If fish are in 7% of cells, a model that always says "no fish" is **93% accurate** and completely useless. This problem is called **class imbalance**.

### The confusion matrix (when you pick a cut-off, e.g. "score > 0.5 = yes")
|  | Really yes | Really no |
|---|---|---|
| **Predicted yes** | True positive (TP) | False positive (FP): sent you to an empty spot |
| **Predicted no** | False negative (FN): missed a good spot | True negative (TN) |

- **Precision** = TP / (TP + FP): *when it says "good spot", how often is it right?*
- **Recall** = TP / (TP + FN): *of all the good spots, how many did it find?*

### ROC-AUC (our main metric)
**AUC** answers: *if I pick one random cell that really had fish and one random cell that didn't, what's the chance the model gave the fish cell a higher score?*
- **0.5** = coin flip (useless)
- **1.0** = perfect ranking
- It measures **ranking**, not whether the scores are "true probabilities." That matters a lot for us (§7).

### PR-AUC
Like AUC but focused on the positives. It's more informative when positives are rare. We'll report it as well.

### Top-10% capture rate (our product metric)
*"Of the held-out observations, what % fell inside the model's top 10% of cells?"* A random map would capture about 10%, so anything well above that is useful. It's easy to explain to a non-technical person, and to a boater.

---

## 6. The three problems specific to our data

### Problem 1: Presence-only data
We only get records of **where fish were seen**. Nobody records "I looked here and there were no fish." Without "no" examples, we can't train a normal yes/no classifier.

**Fix: background points (sometimes called "pseudo-absences").** We sample cells from the lake and label them 0. They aren't saying "no fish here." They describe **what the lake looks like in general**. The model then learns: *how are the places where fish were seen different from the lake overall?*

### Problem 2: Sampling bias
Observations pile up where **people** are (near marinas, launches and towns), not necessarily where **fish** are. With random background points, the model learns "fish live near towns."

**Fix: target-group background.** Draw background points from where people made *any* fish observation, of any species. Both groups (the species and the background) then share the same "people bias," so it largely cancels out.

**In the script (Lesson 3):** with random background, the `dist_marina` coefficient is strongly negative (−2.13). The model believes fish cluster at the marina, which is false in our fake lake. With target-group background, it shrinks to about −0.38 and the AUC against the true fish map goes up. It doesn't fully disappear, and that's worth saying in an interview: the fix reduces bias, it doesn't remove it.

⚠️ That lesson uses only **39 observations**. With so few, results would wobble if you changed the random seed. That's a preview of our real-data problem.

### Problem 3: Spatial autocorrelation → data leakage
**Spatial autocorrelation** means nearby places are similar. If cell #500 is a weedy drop-off, cell #501 probably is too.

**Data leakage** means information from the test set sneaks into training, so your score looks better than it really is.

Together: with a random split, almost every test cell has a near-identical neighbour in the training set. The model can "look up" the answer from the neighbour instead of learning a real pattern.

**Fix: spatial block cross-validation.** Cut the lake into big squares (blocks) and hold out **whole blocks**. Then the model is tested on water it has truly never seen.

**In the script (Lesson 2):** the fake lake has hidden weed beds that fish love but that aren't a feature. With random folds the model scores **0.841**. With spatial blocks it scores **0.805**. The 0.805 is the honest number. **We will only ever report spatial-CV numbers for the real project.**

---

## 7. ⚠️ Habitat suitability ≠ catch probability

Our model will produce a **habitat suitability score**: *"how much does this place resemble the places where this species has been observed?"*

It is **NOT** *"the probability you will catch a fish if you fish here."* To predict that, you'd need data we don't have:
- **Effort:** how long people fished, and where they fished and caught *nothing*
- **Gear, bait and skill**
- **Time of day, season, weather on that day, fish behaviour** (fish can be present and simply not bite)
- **Detection:** whether the fish being there was even noticed and recorded

**Proof in the script (Lesson 4):** we change one setting *we chose* (300 vs 3,000 background points). The average score drops from 0.112 to 0.015, but the AUC barely moves (0.853 vs 0.851). If the scores were real probabilities, an arbitrary choice of ours couldn't shift them that much. **Only the ranking means something.**

**How we'll talk about it, in the app and in interviews:**
- ✅ "Higher-ranked habitat for yellow perch, based on depth and drop-offs where they've been observed."
- ❌ "70% chance of catching perch here."

In the app we'd show it as **relative tiers** (e.g. "top 10% habitat"), never as a percentage chance of catching. The "Fished here — no luck" button from the roadmap is exactly how Narrows could one day collect the effort data needed to move toward real catch probability.

---

## 8. The models we'll use (preview)

| Model | How it works, in one breath | Strength | Weakness |
|---|---|---|---|
| **Logistic regression** | Multiply each feature by a weight, add them up, squash the total into 0–1 with an S-shaped curve (the **sigmoid**) | Very explainable: each weight says "this feature pushes up/down" | Only straight-line effects unless you engineer features |
| **Decision tree** | A flowchart of yes/no questions ("depth > 6.5?") | Easy to read | Overfits easily when deep |
| **Gradient boosting** (sklearn's `HistGradientBoostingClassifier`; LightGBM is a faster version) | Builds hundreds of small trees, each one fixing the mistakes of the ones before | Usually the best choice for table data | Less explainable; needs tuning |

**Feature engineering** = creating better features from raw ones. In Lesson 1, logistic regression can't express "not too shallow, not too deep" from raw depth. Adding the feature `(depth − 8)²` lets it, and its test AUC jumps from 0.820 to 0.861. That's feature engineering paying off.

---

## 9. Walking through the script's important code

```python
rng = np.random.default_rng(42)
```
A **seed** makes randomness repeatable: the same results every run. Reproducibility is expected in industry ML.

```python
idx_train, idx_test = train_test_split(np.arange(x.size), test_size=0.3, random_state=0)
```
Holds back 30% of cells as the test set.

```python
model.fit(X[idx_train], yv[idx_train])
model.predict_proba(X[idx_test])[:, 1]
```
`fit` = train. `predict_proba` returns two columns, P(class 0) and P(class 1). `[:, 1]` takes the "fish" column.

```python
blocks = (np.floor(x * 5.999) * 6 + np.floor(y * 5.999)).astype(int)
GroupKFold(5).split(X, y, blocks)
```
Gives each cell a block number on a 6×6 grid. `GroupKFold` makes sure a block is **never split** between train and test. That's spatial CV in two lines.

```python
target_bg = rng.choice(x.size, n_bg, replace=False, p=effort / effort.sum())
```
Picks background cells **weighted by fishing effort** (target-group background) instead of uniformly at random.

---

## 10. How this maps to industry ML roles

| What you're learning | What it's called at a company |
|---|---|
| Train/test split, spatial CV | **Offline evaluation / validation strategy**. Leakage bugs are the #1 way real ML projects fool themselves. |
| Baselines | Every ML team compares to a "heuristic" or the "current production model" before shipping |
| Sampling bias, presence-only data | **Selection bias** in logged data, e.g. recommenders only see clicks on items they already showed |
| Suitability vs catch probability | **Calibration**, and being clear about what a model's output means |
| Fixed seeds, scripts not ad-hoc clicking | **Reproducibility** |

AI-engineering roles test the same instincts with LLMs: *"how do you know your prompt change actually helped?"* is the same question as *"how do you know your model beats the baseline?"*

---

## 11. ✍️ Check your understanding (answer before Checkpoint 1)

Reply with your answers in your own words. Short is fine. I'll correct anything that's off before we touch real data.

1. What's the difference between a **feature** and a **label**? Give one of each from our project.
2. In Lesson 1, the unlimited-depth decision tree scored 1.000 on training. Why is that a **bad** sign, not a good one?
3. Why can't we just report **accuracy**? Make up a quick example.
4. Explain **AUC = 0.80** in one sentence, using two lake cells.
5. Our data is **presence-only**. What are background points, and what are they *not* saying?
6. Why does random background make a model think fish live near marinas? How does target-group background help?
7. Why did random CV (0.841) beat spatial CV (0.805) in Lesson 2, and which number would you put on your resume?
8. A friend says: "The app says this spot scores 0.7, so I have a 70% chance of catching a walleye." What do you tell them?
9. Your model gets 0.83 AUC and the depth rule gets 0.82. Is your model a success? What would you say in an interview?
10. *(Bonus)* In Lesson 4, the mean score changed a lot but AUC didn't. What does that tell you about what the score means?

**Try it:** change `random_state=0` in the train/test split to `1`, `2` and `3` and re-run. How much do the test AUCs move? What does that tell you about trusting a single split?
