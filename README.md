# Markov Chain Text Generation with BLEU Evaluation (PySpark)

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/PySpark-RDD-E25A1C?logo=apachespark&logoColor=white)
![Databricks](https://img.shields.io/badge/Databricks-FF3621?logo=databricks&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-BLEU-154F5B)

Big Data course project by **Trung Nguyen Van**. A word-level **Markov chain** built
with Spark RDDs generates text from an essay on public fears about AI. The generated
text is then scored against reference sentences with **BLEU**.

📓 **[Open the notebook](markov_bleu_evaluation.ipynb)**

## Pipeline

```
 essay.txt ──► clean & tokenize ──► word bigrams ──► groupByKey ──► Markov model (RDD)
                (flatMap)            (prev, next)                   word → [next words]
                                                                          │
 reference sentences ──► BLEU (NLTK, smoothed) ◄── generated text ◄── random walk
```

1. **Preprocessing:** strip non-letters, lowercase, and split each paragraph into consecutive word pairs.
2. **Model:** `flatMap` the pairs and `groupByKey` them so that every word maps to the list
   of words that followed it in the source text. Duplicates are kept, so common transitions
   are proportionally more likely.
3. **Generation:** start from a random word and repeatedly sample a next word from its
   list, stopping at the target length or at a word with no successors.
4. **Evaluation:** sentence-level BLEU (NLTK, smoothing method 1) against five reference
   sentences about AI, plus lexical diversity (unique words / total words).

## Results

### Baseline (about 900-word generations)

| Reference sentence | BLEU |
|---|---:|
| "Artificial intelligence has been a fascinating field of research." | 0.0115 |
| "Many people are concerned about the ethical implications of AI." | 0.0019 |
| "The rapid advancement in technology brings both opportunities and challenges." | 0.0032 |
| "AI is being used in healthcare, finance, and many other industries." | 0.0000 |
| "Understanding AI requires a blend of computer science and philosophy." | 0.0011 |

**Lexical diversity of the generated text: 0.48**

### Does text length matter?

Three generations at each length, each scored against a randomly chosen reference:

| Words generated | Mean BLEU |
|---:|---:|
| 50 | **0.0057** |
| 200 | 0.0025 |
| 300 | 0.0019 |

<p align="center">
  <img src="images/chart1.png" alt="Box plot of BLEU scores by generated text length" width="48%">
  <img src="images/chart3.png" alt="Line chart of mean BLEU score falling as generated text gets longer" width="48%">
</p>
<p align="center">
  <img src="images/chart2.png" alt="Histogram of BLEU scores by text length" width="60%">
</p>

## Key findings

- **BLEU scores are near zero across the board.** A first-order Markov chain only knows
  which word follows which, so it produces locally plausible but globally incoherent text.
  It rarely reproduces the 3- and 4-word sequences that BLEU rewards.
- **Longer generations score lower.** The references are single sentences of about 10 words,
  so every extra generated word that doesn't match lowers BLEU's n-gram precision.
- **Some walks end early.** One generation stopped after the single word *"awareness"* and
  scored 0. This happens when the walk reaches a word that never has a successor in the
  source text.
- **Diversity is reasonable.** A lexical diversity of 0.48 means the chain doesn't get stuck
  repeating a few words, even though coherence is poor.

## Possible improvements

- Use higher-order chains (trigrams or 4-grams of context) for more coherent phrases.
- Use references from the same source as the training text, or match generation
  length to reference length.
- Collect transitions once with `collectAsMap()` instead of filtering the RDD for every
  generated word, which launches one Spark job per word.
- Compare against a neural language model as a stronger baseline.

## Running it

The notebook was written for **Databricks**, where `sc` and `spark` are predefined. It reads
the training text from `/FileStore/tables/Many_People_Fear_AI.txt`, so upload your own text
file to that path (or change the path) before running. The source essay isn't included in
this repo.

```bash
pip install nltk matplotlib seaborn pyspark
```
