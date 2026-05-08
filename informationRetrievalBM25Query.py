from util import *
from Queryexpansion import QueryExpansion

import math
from collections import defaultdict

class InformationRetrieval():

    def __init__(self):
        self.index = None          # Inverted index: term -> {doc_id: tf}
        self.idf = None            # IDF values: term -> idf score
        self.docIDs = None         # List of document IDs
        self.doclengths = None     # Document lengths: doc_id -> length
        self.avgdl = None          # Average document length
        self.vocabulary = None     # Set of all corpus terms

    def buildIndex(self, docs, docIDs):
        """
        Builds the document index in terms of the document
        IDs and stores it in the 'index' class variable

        Parameters
        ----------
        arg1 : list
            A list of lists of lists where each sub-list is
            a document and each sub-sub-list is a sentence of the document
        arg2 : list
            A list of integers denoting IDs of the documents
        Returns
        -------
        None
        """
        print("===== BM25 Expanded buildIndex called =====")
        self.docIDs = docIDs
        N = len(docs)

        # Step 1: Build inverted index + doc lengths
        inverted_index = defaultdict(lambda: defaultdict(int))
        doclengths = {}

        for doc, doc_id in zip(docs, docIDs):
            tokens = [token for sentence in doc for token in sentence]
            doclengths[doc_id] = len(tokens)
            for token in tokens:
                inverted_index[token][doc_id] += 1

        # Step 2: Compute BM25 IDF
        idf = {}
        for term, doclist in inverted_index.items():
            df = len(doclist)
            idf[term] = math.log((N - df + 0.5) / (df + 0.5))
            idf[term] = max(0, idf[term])  # handle negative IDF

        # Store everything
        self.index = inverted_index
        self.idf = idf
        self.doclengths = doclengths
        self.avgdl = sum(doclengths.values()) / N if N > 0 else 0
        self.vocabulary = set(self.index.keys())  # ← vocabulary for expansion

    def rank(self, queries):
        """
        Rank the documents according to relevance for each query
        using BM25 scoring with WordNet Query Expansion

        Parameters
        ----------
        arg1 : list
            A list of lists of lists where each sub-list is a query and
            each sub-sub-list is a sentence of the query

        Returns
        -------
        list
            A list of lists of integers where the ith sub-list is a list of IDs
            of documents in their predicted order of relevance to the ith query
        """
        # BM25 parameters
        k1 = 1.6
        b = 0.4

        # Initialize query expander with corpus vocabulary
        expander = QueryExpansion(self.vocabulary)

        ranked_doc_ids = []

        for query in queries:
            # Step 1: Flatten query tokens
            query_tokens = [token for sentence in query for token in sentence]

            # Step 2: Expand query using WordNet synonyms
            query_tokens = expander.expandQuery(query_tokens)

            # Step 3: BM25 scoring
            doc_scores = defaultdict(float)

            for term in query_tokens:
                if term not in self.idf:
                    continue
                idf_score = self.idf[term]
                for doc_id, tf in self.index.get(term, {}).items():
                    dl = self.doclengths[doc_id]
                    score = idf_score * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / self.avgdl))))
                    doc_scores[doc_id] += score

            # Step 4: Sort documents by score descending
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            ranked_doc_ids.append([doc_id for doc_id, score in sorted_docs])

        return ranked_doc_ids