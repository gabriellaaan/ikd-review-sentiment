# Sentiment Analysis of Indonesia's Digital ID App (IKD) Reviews

Scrapes Google Play reviews of the *Identitas Kependudukan Digital* (IKD) app, preprocesses the Indonesian text, labels every review with its star rating and with two Indonesian sentiment lexicons, and compares how well a linear SVM learns each labelling under three feature representations.

## Pipeline

| Step | What happens |
|---|---|
| Scraping | 1,000 reviews of [`gov.dukcapil.mobile_id`](https://play.google.com/store/apps/details?id=gov.dukcapil.mobile_id) with `google-play-scraper` (language and country `id`, sorted by "most relevant") |
| Preprocessing | Regex cleaning, slang normalisation (Colloquial Indonesian Lexicon), Sastrawi stop-word removal, Sastrawi stemming; each step reads the output of the previous one |
| Labelling | `label` from the star rating (above 3 = positive), `label_inset` from the InSet lexicon, `label_senti` from the SentiWords-ID lexicon |
| Classification | Linear SVM with Term Presence, Bag-of-Words and TF-IDF features |
| Evaluation | 70/30 hold-out and 5-fold cross-validation (SVMSMOTE on training folds only), always scored against the star-rating label |
| Exploration | Word frequencies and positive/negative word clouds |

Slang is normalised before stop-word removal and stemming because the Sastrawi stop-word list and stemmer only recognise standard Indonesian.

## Results

Section 5 of the notebook prints, for every labelling (star rating, InSet, SentiWords-ID) and every feature method (Term Presence, Bag-of-Words, TF-IDF), the accuracy on a 70/30 hold-out and the accuracy, precision, recall and F1 of the positive class in 5-fold cross-validation.

In the original scrape about **91% of the reviews were negative** by star rating, so a classifier that always answers "negative" already reaches about 91% accuracy. Read the positive-class F1 rather than accuracy.

A results table will be added here after the notebook has been re-run with the corrected preprocessing order.

## Limitations

* **Small, non-random sample.** 1,000 reviews sorted by Google Play's "most relevant" ranking, from one scrape. A new scrape returns different reviews.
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
  ikd_review_sentiment_analysis.ipynb   scraping, preprocessing, labelling, classification, evaluation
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
