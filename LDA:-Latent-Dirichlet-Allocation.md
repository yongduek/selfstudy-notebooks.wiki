소스: [LDA: Latent Dirichlet Allocation](https://en.wikipedia.org/wiki/Latent_Dirichlet_allocation)

두 개의 논문이 있다.
- [Inference of Population Structure Using Multilocus Genotype Data, J.K. Pritchard, M. Stephens, P. Donnelly, 2000]()
- [Latent Dirichlet Allocation, David Blei, Andrew Ng, J. Michael, 2003]()

```
A document = a mixture of various topics.
The set of topics (mixture) in a doc is assigned via LDA.
This is identical to pLSA (probabilistic Latent Semantic Analysis).
Only difference is that the topic distribution in LDA is assumed to have a sparse Dirichlet prior.
```
```
The sparse Dirichlet priors encode the intuition that 
   documents cover only a small set of topics
      and the topics use only a small set of words.

This results in a better disambiguation of words and
      a more precise assignment of documents to **topics**.
```

```
An LDA model might have topics that can be classified as 
     **CAT_related** and **DOG_related**. 

A topic (e.g. CAT_related) has probabilities of generating various words, 
      such as milk, meow, and kitten, 
      which can be classified and interpreted by the viewer as "CAT_related". 

Naturally, the word _cat_ itself will have high probability given this topic. 

The DOG_related topic likewise has probabilities of generating each word: 
      puppy, bark, and bone 
might have high probability. 

Words without special relevance, 
      such as _the_ (a function word), 
will have roughly even probability between classes (or can be placed into a separate category).
```

```
A topic is not strongly defined, neither semantically nor epistemologically. 
It is identified on the basis of automatic detection of 
      the likelihood of term co-occurrence. 

A lexical word may occur in several topics with a different probability, however, 
with a different typical set of neighboring words in each topic.
```