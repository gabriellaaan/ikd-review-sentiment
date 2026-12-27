# Sentiment Analysis of Indonesia's Digital ID App (IKD) Reviews

Scrapes Google Play reviews of the *Identitas Kependudukan Digital* (IKD) app, preprocesses the Indonesian text, labels every review with its star rating and with two Indonesian sentiment lexicons, and compares how well a linear SVM learns each labelling under three feature representations.

## Notebooks

| Notebook | Question | Status |
|---|---|---|
| `ikd_review_sentiment_analysis.ipynb` | Baseline: can lexicon labels (InSet, SentiWords-ID) stand in for star ratings? | done |
| `02_complaint_topics_and_trends.ipynb` | What do users complain about, and how do ratings and complaints change by month and app version? | done |
| `03_label_validity.ipynb` | Do star ratings and lexicon labels agree with a human reading of the text? (manually labelled sample) | code ready, needs manual labels |

The notebooks share the preprocessing module in `src/preprocessing.py`. The baseline notebook keeps its own inline copy so that it stays self-contained.

## Baseline pipeline

| Step | What happens |
|---|---|
| Scraping | 1,000 reviews of [`gov.dukcapil.mobile_id`](https://play.google.com/store/apps/details?id=gov.dukcapil.mobile_id) with `google-play-scraper` (language and country `id`, sorted by "most relevant") |
| Preprocessing | Regex cleaning, slang normalisation (Colloquial Indonesian Lexicon), Sastrawi stop-word removal, Sastrawi stemming; each step reads the output of the previous one |
| Labelling | `label` from the star rating (above 3 = positive), `label_inset` from the InSet lexicon, `label_senti` from the SentiWords-ID lexicon |
| Classification | Linear SVM with Term Presence, Bag-of-Words and TF-IDF features |
| Evaluation | 70/30 hold-out and 5-fold cross-validation (SVMSMOTE on training folds only), always scored against the star-rating label |
| Exploration | Word frequencies and positive/negative word clouds |

Slang is normalised before stop-word removal and stemming because the Sastrawi stop-word list and stemmer only recognise standard Indonesian.

## Baseline results

All numbers come from one scrape of 1,000 reviews. By star rating, 40.8% of the reviews are negative and 59.2% positive; InSet labels 23.5% of them positive and SentiWords-ID 60.4%. The positive class is `pos`.

**Reference values.** A classifier that always answers "positive" scores accuracy 0.592, precision 0.592, recall 1.000 and F1 0.744 against the star-rating label. Results should be read against these values, not against 0.5.

5-fold cross-validation (SVMSMOTE on the training folds), positive class, scored against the star-rating label:

| Trained on | Features | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Star rating | Term Presence | 0.829 | 0.862 | 0.848 | 0.854 |
| Star rating | Bag-of-Words | 0.823 | 0.848 | 0.855 | 0.851 |
| Star rating | TF-IDF | 0.857 | 0.921 | 0.831 | **0.873** |
| SentiWords-ID | Term Presence | 0.678 | 0.736 | 0.714 | 0.724 |
| SentiWords-ID | Bag-of-Words | 0.679 | 0.734 | 0.719 | 0.726 |
| SentiWords-ID | TF-IDF | 0.708 | 0.770 | 0.723 | 0.746 |
| InSet | Term Presence | 0.581 | 0.825 | 0.372 | 0.512 |
| InSet | Bag-of-Words | 0.587 | 0.822 | 0.387 | 0.525 |
| InSet | TF-IDF | 0.582 | 0.920 | 0.323 | 0.478 |

70/30 hold-out (300 test reviews), accuracy only:

| Trained on | Term Presence | Bag-of-Words | TF-IDF |
|---|---|---|---|
| Star rating | 80.3% | 81.3% | 81.7% |
| SentiWords-ID | 69.0% | 70.3% | 71.7% |
| InSet | 52.3% | 54.7% | 52.7% |

What this shows:

* **Models trained on the star rating clearly beat the always-positive reference** (accuracy 0.82-0.86 against 0.59; best F1 0.873 against 0.744). TF-IDF gives the highest precision (0.92) and F1.
* **SentiWords-ID labels carry some signal but not enough to replace the rating.** Accuracy is 9 to 12 points above the reference, but F1 (0.72-0.75) is no better than always answering "positive".
* **InSet labels do worse than the reference.** Accuracy (0.58-0.59 in cross-validation, 52-55% in the hold-out) is at or below 0.592. Precision is high (0.82-0.92) but recall is low (0.32-0.39): InSet marks only 23.5% of the reviews as positive against 59.2% by rating, so a model trained on it misses most positive reviews.
* The 70/30 hold-out has only 300 test reviews, so its accuracies carry an uncertainty of a few points; the cross-validation figures are more stable. Both rank the three labellings the same way.

## Complaint topics and trends (notebook 02)

**Data.** The 10,000 newest Google Play reviews, from 2 September to 4 December 2026 (December covers four days only). By star rating, 77.4% are five-star and 12.8% are complaints (1-2 stars; 1,280 reviews); 3.1% are three-star. Only the aggregated tables in `results/` are published, not the reviews.

**The baseline sample is not representative.** The baseline notebook's 1,000 reviews were sorted by relevance and were 41% negative (three stars counted as negative). In this newest-first sample only 15.9% are negative by the same definition. The two samples differ in sort order and in scrape date, so the gap cannot be attributed to one cause, but the baseline's class balance does not describe the app's reviews as a whole.

**Over time and across versions, little changes.**

* Monthly mean rating stays between 4.34 and 4.42, and the complaint share between 12.1% and 13.5%.
* Six app versions have at least 30 reviews. The four large ones (1,400 to 2,900 reviews each) have complaint shares of 8.8% to 10.6%, differences of about the size of the sampling noise. Version 2.0.6 shows 19.2%, but on 125 reviews. There is no evidence that any version is worse than another. Versions overlap in time, so this is not a before/after comparison.
* **Reviews without an app version (9.9%) complain far more:** 36.2% are complaints against 10.2% for reviews that have a version. The per-version tables leave this group out, so they understate the overall complaint share of 12.8%.

**What users complain about.** Twelve keyword-based categories cover 76.9% of the complaints; a complaint can fall in several. Approximate shares of complaints (read from the chart):

| Category | Share |
|---|---|
| In-person steps (office visit, officer, QR scan) | about 21% |
| Activation and registration | about 20% |
| Login, PIN and OTP | about 19% |
| ID data and documents | about 17% |
| Hard to use | about 14% |
| Install and device compatibility | about 14% |
| Face verification | about 11% |
| Update and version | about 11% |
| General dissatisfaction | about 8-9% |
| Errors and crashes | about 5% |
| Slow performance | about 4% |
| Server and network | about 2% |

* In this keyword view, complaints are mostly about **process requirements** (an "online" app that still needs an office visit or QR scan, activation, login and PIN) and much less about technical failure (crashes about 5%, server and network about 2%).
* The in-person-steps category is the steadiest: 21-22% of complaints in every month.
* Across versions, only one difference is larger than sampling noise: in-person steps are 11% of the complaints of version 2.0.10 and 25% of those of version 2.1.1. The other category shares differ by amounts that a few hundred complaints per version can produce.

**Topic model (NMF, 6 topics).** Labels are my reading of each topic's top words and example reviews.

| Topic | Share of complaints |
|---|---|
| Online app, but registration still needs an office visit or QR scan | 29.9% |
| General dissatisfaction and abuse | 19.6% |
| Cannot open the app or log in | 16.9% |
| Forced updates ("asks for an update all the time") | 15.8% |
| Install and device compatibility | 11.5% |
| Forgot PIN, no reset option | 6.3% |

**Developer replies.** The scraped data contains no developer replies (reply rate 0% in every rating group). Whether the developer replies on Google Play at all was not checked.

**Limits of this analysis.** Three months of reviews cannot show long-term trends. The categories are keywords, not a trained classifier, and were refined once after reading unmatched complaints. Many reviews are in regional slang or are abusive. The rating is not a clean label: among 15 unmatched complaints, two read as praise ("terbaik dan praktis", "sangat puas"). Notebook 03 measures this with a manually labelled sample.

## Limitations (baseline)

* **Small, non-random sample.** 1,000 reviews sorted by Google Play's "most relevant" ranking, from one scrape. A new scrape returns different reviews. An earlier scrape of the same app was about 91% negative by star rating, the one reported here is 59% positive, so scores from different scrapes are not comparable.
* **Rating as ground truth.** A 3-star review counts as negative, and a rating does not always match the tone of the text.
* **Lexicon labels are an approximation.** They are scored on the stemmed text and evaluated against the star rating, which is not the same thing as sentiment.
* **Imbalanced classes.** Oversampling (SVMSMOTE) is used only in cross-validation, not in the 70/30 hold-out.
* **Not examined:** whether Sastrawi's stop-word list removes negation words (for example `tidak`, `bukan`, `belum`) that matter for sentiment, and whether labelling the unstemmed text would match the lexicons better.

## Data and lexicons

The repository contains neither the scraped reviews nor the lexicons. Reviewer names and profile-picture URLs are dropped before the data is saved. To reproduce the analysis, run the scraping section yourself (or set `USE_SAVED_SCRAPE = True` to reuse a `ktpdigital.xlsx` from an earlier run).

The notebook clones [onpilot/sentimen-bahasa](https://github.com/onpilot/sentimen-bahasa) at run time and copies four files from it into the working directory:

* `_json_colloquial-indonesian-lexicon.txt` (Colloquial Indonesian Lexicon, Salsabila et al.)
* `_json_inset-neg.txt` and `_json_inset-pos.txt` (InSet lexicon, Koto and Rahmaningtyas, 2017)
* `_json_sentiwords_id.txt` (SentiWords-ID, see references)

The lexicons remain under the licenses of their original authors and are not redistributed here.

## Running it

Open `notebooks/ikd_review_sentiment_analysis.ipynb` in Google Colab and run the cells in order; the lexicon files are fetched by the notebook. For a local run: `pip install -r requirements.txt` and start Jupyter (git must be installed for the lexicon download).

## Repository structure

```
notebooks/
  ikd_review_sentiment_analysis.ipynb   baseline: scraping, labelling, classification, evaluation
  02_complaint_topics_and_trends.ipynb  complaint topics, monthly and per-version trends
  03_label_validity.ipynb               rating and lexicon labels against a manually labelled sample
results/                                aggregated tables from notebooks 02 and 03 (no review text)
src/
  preprocessing.py                      shared text preprocessing and PII masking
requirements.txt
```

## Acknowledgements and references

The lexicon-comparison design of this project (InSet and SentiWords-ID labels; Term Presence, Bag-of-Words and TF-IDF features; SVM-SMOTE; linear SVM; k-fold validation) follows Abdillah, Premana and Bhakti (2021) and their code at [onpilot/sentimen-bahasa](https://github.com/onpilot/sentimen-bahasa) (MIT license). Here the approach is applied to a new dataset, Google Play reviews of the IKD app, and scored against the star rating.

Differences from the original, judging by its README: this project uses Sastrawi for stemming and for the stop-word list (the original lists Kamus Alay and ID-Stopwords for slang and stop words and has no stemming step), a different dataset, and the star rating of each review as the reference label.

* Abdillah, W. F., Premana, A., & Bhakti, R. M. H. (2021). Analisis Sentimen Penanganan Covid-19 dengan Support Vector Machine: Evaluasi Leksikon dan Metode Ekstraksi Fitur. *Jurnal Ilmiah Intech*, 3(2), 160-170. https://doi.org/10.46772/intech.v3i02.556
* Koto, F., & Rahmaningtyas, G. Y. (2017). InSet Lexicon: Evaluation of a Word List for Indonesian Sentiment Analysis in Microblogs. *IALP 2017*. https://github.com/fajri91/InSet
* Salsabila, N. A., et al. Colloquial Indonesian Lexicon (Kamus Alay). https://github.com/nasalsabila/kamus-alay
* SentiStrength_ID, the source of the SentiWords-ID word scores as described by Abdillah et al. https://github.com/masdevid/sentistrength_id
* Sastrawi, Indonesian stemmer and stop-word list. https://github.com/sastrawi/sastrawi

## Author

Gavi
