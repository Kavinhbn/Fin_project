# Triad: one-page summary

**What it is.** A computer program that looks at a person's basic details and routine test results and estimates the chance that the person already has **diabetes, high blood pressure or heart disease**. It also explains each answer in plain words and says "I am not sure" when it should.

**What it is not.** It is a research prototype. It finds disease that is already there; it does not predict who will get ill in future. It is not for use on real patients without a doctor's review.

## 1. What we used

| | |
|---|---|
| Data | The US national health survey (CDC NHANES), 2005 to 2018 |
| People | 39,492 adults |
| Used to teach the program | 33,967 adults (2005 to 2016) |
| Used to test it (never seen before) | 5,525 adults (2017 to 2018) |
| What it is given | Age, sex, BMI, cholesterol, family history, routine blood and urine tests, a few lifestyle answers (27 items) |
| Fair-test rule | It is **not** shown blood sugar when guessing diabetes, nor blood pressure when guessing high blood pressure. Showing them would be cheating (diabetes score would look like 0.97 instead of 0.87). |

**How to read the scores.** The score is called AUROC. 0.5 means a coin toss. 1.0 means perfect. A score of 0.8 to 0.9 is usually called good.

## 2. How good is it (the main result)

| Method | Score (average of the 3 diseases) |
|---|---|
| Age, sex and BMI only (a very simple rule) | 0.789 |
| Logistic regression (the usual textbook method) | 0.836 |
| Random forest | 0.846 |
| Neural networks (4 kinds, tried by us) | 0.841 to 0.856 |
| **Our program** | **0.856** |

Per disease, our program scores: diabetes 0.873, high blood pressure 0.843, heart disease 0.853.

- It is clearly better than logistic regression and random forest. This was checked with a proper statistical test, not by eye.
- It is **not** better than a plain XGBoost model (also 0.856). We say this openly. The extra value of our design is the explanations and the "not sure" answers (section 4), not extra accuracy.
- The first version scored 0.823. Adding 15 routine blood, urine and family-history items raised it to 0.856. That was the only thing that improved accuracy.

## 3. Does it hold up on other people? (tested once each, rules written in advance)

| Test | People | Score | Result |
|---|---|---|---|
| Later survey, 2021 to 2023 | US adults | 0.830 | Still beats the textbook method, but accuracy is lower |
| Earlier survey, 1999 to 2004 | US adults | 0.850 | Holds |
| Korea national survey (smaller 17-item version) | Korean adults | 0.841 | Still beats the textbook method; heart-disease risk came out too high |

Against two standard heart-risk scores doctors know (Pooled Cohort, Framingham), on the same adults: ours 0.80 and 0.83 against their 0.72 and 0.73. Those scores were made for a different job (future risk), so this is a ranking comparison only.

## 4. What the program adds beyond a number

1. **Why.** For heart disease it shows how much of the risk comes straight from the person's details and how much comes through diabetes or high blood pressure.
2. **A written note per patient.** Every statement in the note is checked against the model's own numbers and against medical guidelines. Anything that does not match is thrown away. Orders about drugs or doses are blocked. A doctor-sign-off warning is always added.
3. **"I am not sure" answers.** The program promises that its answer is right at least 90% of the time and says "not sure" otherwise. On the test it kept that promise (91%, 92%, 94%). It says "not sure" for about 30% to 40% of people.

## 5. Limits, and what we did about each (we report these on purpose)

| Limit | What we did | Result |
|---|---|---|
| Accuracy is a little lower on later survey years (0.830 vs 0.856) | Nothing can fix this without newer training data. Plan: re-train when new survey years are added. | Not fixed. Expect about 0.83 on future data. |
| Weaker at finding people who do **not yet know** they are ill | Trained a second model only on adults without a diagnosis | **Fixed in part.** Diabetes 0.835 to 0.858, high blood pressure 0.807 to 0.837 on 2005 to 2016, and again on 2017 to 2018 (0.823 to 0.844 and 0.806 to 0.836). Tested with rules written in advance. **Now in the website** as a separate "screening estimate", shown only when the user says the adult has no known diagnosis. Tested on survey data only; its probabilities run a little low for high blood pressure on 2017 to 2018. |
| The "90% right" promise fails when test results are left blank | The website now lists the blank inputs and warns that the promise was only checked on complete records. We also tried new calibration that expects blank inputs. | **Warning done, new calibration switched on.** It worked well in the checks (worst case on 2017 to 2018 went from 0.86 up to 0.91) but missed one of our own pre-set rules by 0.003 (one age group lost a little coverage). We switched it on anyway **after seeing the result**, and say so in the website text and in our records. Those 2017 to 2018 results are no longer an independent check. Inputs that are only partly filled in were not tested. |
| The promise is missed for adults aged 60 and over | Same new calibration, with a special rule for 60 and over | Every age and body-size group reached at least 0.90 on 2017 to 2018 (60 and over was 0.85 and 0.88 before). Same after-the-fact decision as above. |
| Only survey data, not hospital records | Needs hospital data access (a training course and approval). | Not done. |
| Not online | Needs hosting accounts (yours). | Not done. |

Also, still true: the model is not more accurate than plain XGBoost, and neural networks, balancing tricks and eight more groups of inputs gave nothing extra.

## 6. Where it stands

| Done | Not done |
|---|---|
| Program trained and tested; website (login, patient forms, notes); automatic tests pass | Not put online yet (hosting not set up) |
| Three outside tests (later years, earlier years, Korea), each with written rules before testing | Hospital data test |
| Paper draft in the department format | Doctor review of the notes and guideline files |
| New calibration and the screening estimate are in the website (new calibration was chosen after seeing the result, and is disclosed) | Test of the new calibration on data nobody has used yet |
