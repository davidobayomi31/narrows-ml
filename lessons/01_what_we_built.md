# Checkpoints 1-4: what we built, and how to explain it

Finish [00_ml_fundamentals.md](00_ml_fundamentals.md) first. Then read each step below with its file open beside you.

## The 30-second version (learn this one)

> "I built a pipeline that ranks yellow perch habitat on Lake Simcoe from public sightings and a county depth map. The hard part was the data: sightings only show where fish were seen, and they cluster where people go. I handled that by comparing perch against places where other fish were recorded, and by testing on whole areas of the lake the model never saw. With only 27 usable locations, my models did not beat a simple depth rule, so I didn't ship it. The main fix is better data, and Narrows can collect it."

A clear "it didn't work, here's how I know, and here's what I'd do" is a strong interview answer.

## Step 1: get the data (`src/fetch_observations.py`)

**What:** ask GBIF, a public species database, for every fish record near the lake.
**New term, API:** a web address that returns data instead of a page.
**Key code:** the `while True` loop. The server returns 300 records at a time, so we keep asking for the next page. This is called **pagination**.
**In industry:** data ingestion.

## Step 2: get depth (`src/build_depth.py`)

**What:** the county's depth map is a picture. We learn which colour means which depth, then read the whole lake from one image.
**Why:** asking for every cell one at a time would take about 20 minutes. This takes under one.
**Key code:** `checks`. These 40 random pixels are not used to build the colour key, so they test it fairly. It is the train/test idea applied to data cleaning.
**In industry:** data validation.

## Step 3: make the table (`src/build_table.py`)

**What:** cut the lake into 500 m squares, one row each, with depth, slope, distance to shore and a label.
**Why 500 m:** we accept sightings that may be off by up to 500 m, so smaller cells would be false precision.
**Why one row per cell:** one dock has over 20 perch photos. Counting each one would teach the model about that dock, not about perch.
**In industry:** feature engineering and label design.

The funnel, which you should know by heart:

| | Perch records |
|---|---|
| Downloaded | 144 |
| Location known to within 500 m | 81 |
| In Lake Simcoe | 67 |
| Different cells | **27** |

## Step 4: baselines, models, evaluation (`src/train.py`)

**Labels:** 1 = perch recorded, 0 = only other fish recorded. A 0 is *not* "no perch here".
**Only three features:** with 27 positives, more features give the model more ways to memorise.
**Key code:** `cross_validate`. `fold != k` trains, `fold == k` tests, and `groups` keeps every 5 km block entirely on one side.
**New term, 95% range (confidence interval):** we re-draw the blocks at random 1,000 times and see how much the AUC moves. A wide range means "we don't really know".
**New term, bootstrap:** the name for that re-drawing trick.

How to read the results:

- **Depth rule 0.614, logistic 0.551, boosting 0.560.** The models lost to one line of code.
- **The ranges include 0.5,** so we can't even be sure the models beat guessing.
- **Past-sightings map: 0.588 with a random split, 0.499 with whole areas held out.** This is Lesson 2 (leakage) happening in real data.
- **Number of records alone: 0.676.** Cells with more reports are more likely to include a perch. That is human effort, not habitat, and we can't use it to recommend spots.

**Why not keep tuning until it wins?** Try enough settings on 27 examples and one will look good by luck. That is overfitting to the test.

## Check your understanding

1. Why did 144 perch records become 27 positives?
2. What does a 0 label mean here? What does it *not* mean?
3. Why hold out 5 km blocks instead of random cells?
4. The logistic model's range is 0.37-0.74. What does that tell you?
5. Why does "number of records" predict perch, and why is it useless in the app?
6. An interviewer asks: "Your model lost to a rule. Why should I be impressed?" Answer in three sentences.
7. You get one improvement: a neural network, or 500 "no luck" reports. Which, and why?
