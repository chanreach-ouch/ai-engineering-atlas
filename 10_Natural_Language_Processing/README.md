# Module 10 — Natural Language Processing

## Overview
Builds Natural Language Processing from raw Unicode code points and normalization up through subword tokenization, statistical vectorization, classical text classification, dense word embeddings, recurrent sequence models, attention-based Sequence-to-Sequence architectures, and core NLP applications—with first-class treatment of **Khmer (`U+1780`–`U+17FF`)** zero-space word segmentation and stacked diacritic challenges alongside English text.

## Prerequisites
- [Module 00 — Python and Environment](../00_Python_and_Environment/README.md)
- [Module 03 — Data Science and Preprocessing](../03_Data_Science_and_Preprocessing/README.md)
- [Module 04 — Supervised Machine Learning](../04_Supervised_Machine_Learning/README.md)
- [Module 08 — Deep Learning and PyTorch](../08_Deep_Learning_and_PyTorch/README.md)

## Recommended Study Order
1. [01_Text_Preprocessing_Unicode_and_Khmer_Challenges.ipynb](01_Text_Preprocessing_Unicode_and_Khmer_Challenges.ipynb)
2. [02_Tokenization_Stemming_and_Lemmatization.ipynb](02_Tokenization_Stemming_and_Lemmatization.ipynb)
3. [03_Bag_of_Words_TFIDF_and_NGrams.ipynb](03_Bag_of_Words_TFIDF_and_NGrams.ipynb)
4. [04_Text_Classification_and_Sentiment_Analysis.ipynb](04_Text_Classification_and_Sentiment_Analysis.ipynb)
5. [05_Word_Embeddings_Word2Vec_CBOW_SkipGram.ipynb](05_Word_Embeddings_Word2Vec_CBOW_SkipGram.ipynb)
6. [06_GloVe_FastText_and_Semantic_Similarity.ipynb](06_GloVe_FastText_and_Semantic_Similarity.ipynb)
7. [07_RNNs_and_Backpropagation_Through_Time.ipynb](07_RNNs_and_Backpropagation_Through_Time.ipynb)
8. [08_LSTM_GRU_and_Bidirectional_Networks.ipynb](08_LSTM_GRU_and_Bidirectional_Networks.ipynb)
9. [09_Seq2Seq_Encoder_Decoder_and_Attention.ipynb](09_Seq2Seq_Encoder_Decoder_and_Attention.ipynb)
10. [10_NER_Summarization_and_Machine_Translation.ipynb](10_NER_Summarization_and_Machine_Translation.ipynb)
11. [11_Mini_Project_Multilingual_Khmer_NLP_System.ipynb](11_Mini_Project_Multilingual_Khmer_NLP_System.ipynb)

## Learning Objectives
- Handle UTF-8 encoding, Unicode normalization (`NFC` vs `NFD`), combining diacritics, and Khmer syllable/word segmentation without whitespace delimiters.
- Implement Byte-Pair Encoding (BPE), regex tokenization, stemming, Bag-of-Words, TF-IDF, and smoothed $N$-gram language models from scratch and compare with `scikit-learn`.
- Derive and implement Multinomial Naive Bayes, Logistic Regression text classifiers, Word2Vec (Skip-gram with Negative Sampling and CBOW), GloVe, and FastText character $n$-gram embeddings.
- Implement Vanilla RNNs with Backpropagation Through Time (BPTT) and gradient clipping in NumPy, and understand why LSTM/GRU gating solves vanishing gradients.
- Build Encoder-Decoder Seq2Seq models with Bahdanau (additive) and Luong (multiplicative) attention, Viterbi/CRF sequence tagging for NER, TextRank + ROUGE summarization, and BLEU machine translation evaluation.
- Deliver a reproducible offline multilingual English + Khmer text classification and subword embedding pipeline.

## Completion Checklist
- [ ] Completed Lessons 01–10 and exercises (checked against [solutions/10_Natural_Language_Processing/EXERCISE_SOLUTIONS.md](../solutions/10_Natural_Language_Processing/EXERCISE_SOLUTIONS.md))
- [ ] Completed Multilingual Khmer NLP Mini-Project (`11_Mini_Project_Multilingual_Khmer_NLP_System.ipynb`)
- [ ] Passed [Module 10 Assessment](ASSESSMENT.md)
