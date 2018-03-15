논문: [Distributed Representations of Sentences and Documents, Quoc V. Le and Tomas Kikolov, 2014, 구글](https://arxiv.org/abs/1405.4053)

> Many machine learning algorithms require the input to be represented as a fixed-length feature vector. When it comes to texts, one of the most common fixed-length features is bag-of-words. Despite their popularity, bag-of-words features have two major weaknesses: they lose the ordering of the words and they also ignore semantics of the words. For example, "powerful," "strong" and "Paris" are equally distant. In this paper, we propose Paragraph Vector, an unsupervised algorithm that learns fixed-length feature representations from variable-length pieces of texts, such as sentences, paragraphs, and documents. Our algorithm represents each document by a dense vector which is trained to predict words in the document. Its construction gives our algorithm the potential to overcome the weaknesses of bag-of-words models. Empirical results show that Paragraph Vectors outperform bag-of-words models as well as other techniques for text representations. Finally, we achieve new state-of-the-art results on several text classification and sentiment analysis tasks.

- BOG 는 단어의 순서를 잃어버린다. 단어들의 semantics 를 무시한다.
> [Semantics (from Ancient Greek: σημαντικός sēmantikos, "significant")[1][2] is the linguistic and philosophical study of meaning, in language, programming languages, formal logics, and semiotics. It is concerned with the relationship between signifiers—like words, phrases, signs, and symbols—and what they stand for, their denotation.](https://en.wikipedia.org/wiki/Semantics) 여러 단어들의 배열이 제공하는 의미 [examples of semantics](http://examples.yourdictionary.com/examples-of-semantics.html)

- **doc2vec** converts variable-length pieces of texts (sentences, paragraphs, documents) into a fixed-length feature vector through an unsupervised learning.

- doc2vec = paragraph2vec = sentence embedding

- `gensim` 패키지에 포함되어 있다.