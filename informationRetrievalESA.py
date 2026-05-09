from util import *
from Wikifetcher import build_aerospace_corpus

import math
from collections import defaultdict


class InformationRetrieval:

    def __init__(self):

        self.docIDs = None
        self.doc_concept_vectors = {}
        self.wiki_vectors = {}

    # -----------------------------------
    # Build TF-IDF vectors for wiki pages
    # -----------------------------------
    def build_wiki_vectors(self, wiki_corpus):

        print("Building wikipedia vectors...\n")

        N = len(wiki_corpus)

        # document frequency
        df = defaultdict(int)

        for article_tokens in wiki_corpus.values():

            unique_words = set(article_tokens)

            for word in unique_words:
                df[word] += 1

        # inverse document frequency
        idf = {}

        for word in df:
            idf[word] = math.log((N + 1) / (df[word] + 1)) + 1

        wiki_vectors = {}

        # build tf-idf for each wiki article
        for article_title, tokens in wiki_corpus.items():

            tf_counts = defaultdict(int)

            for token in tokens:
                tf_counts[token] += 1

            total_words = len(tokens)

            if total_words == 0:
                total_words = 1

            vector = {}

            for word in tf_counts:

                tf = tf_counts[word] / total_words
                vector[word] = tf * idf[word]

            wiki_vectors[article_title] = vector

        return wiki_vectors

    # -----------------------------------
    # Convert text into ESA concept vector
    # -----------------------------------
    def text_to_concept_vector(self, tokens):

        token_counts = defaultdict(int)

        for token in tokens:
            token_counts[token] += 1

        total_words = len(tokens)

        if total_words == 0:
            total_words = 1

        concept_scores = {}

        for concept, wiki_vector in self.wiki_vectors.items():

            score = 0

            for word in token_counts:

                if word in wiki_vector:
                    tf = token_counts[word] / total_words
                    score += tf * wiki_vector[word]

            if score > 0:
                concept_scores[concept] = score

        return concept_scores

    # -----------------------------------
    # Cosine similarity
    # -----------------------------------
    def cosine_similarity(self, vec1, vec2):

        if not vec1 or not vec2:
            return 0

        dot_product = 0

        for key in vec1:
            if key in vec2:
                dot_product += vec1[key] * vec2[key]

        mag1 = math.sqrt(sum(value * value for value in vec1.values()))
        mag2 = math.sqrt(sum(value * value for value in vec2.values()))

        if mag1 == 0 or mag2 == 0:
            return 0

        return dot_product / (mag1 * mag2)

    # -----------------------------------
    # Build ESA index
    # -----------------------------------
    def buildIndex(self, docs, docIDs):

        print("===== BUILDING ESA INDEX =====\n")

        self.docIDs = docIDs

        # load wiki articles
        wiki_corpus = build_aerospace_corpus()

        # build wiki tf-idf vectors
        self.wiki_vectors = self.build_wiki_vectors(wiki_corpus)

        print("Building document vectors...\n")

        for doc, doc_id in zip(docs, docIDs):

            tokens = []

            for sentence in doc:
                tokens.extend(sentence)

            concept_vector = self.text_to_concept_vector(tokens)

            self.doc_concept_vectors[doc_id] = concept_vector

            

        print("\nESA indexing complete!\n")

    # -----------------------------------
    # Rank documents for queries
    # -----------------------------------
    def rank(self, queries):

        all_ranked_docs = []

        for query in queries:

            query_tokens = []

            for sentence in query:
                query_tokens.extend(sentence)

            query_vector = self.text_to_concept_vector(query_tokens)

            scores = {}

            for doc_id in self.docIDs:

                doc_vector = self.doc_concept_vectors[doc_id]

                similarity = self.cosine_similarity(
                    query_vector,
                    doc_vector
                )

                scores[doc_id] = similarity

            ranked_docs = sorted(
                scores.keys(),
                key=lambda x: scores[x],
                reverse=True
            )

            all_ranked_docs.append(ranked_docs)

        return all_ranked_docs