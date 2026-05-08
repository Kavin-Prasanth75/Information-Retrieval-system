from util import *

#all required libraries will be imported here
import math
from collections import defaultdict

class InformationRetrieval():

    def __init__(self):
        self.index = None          # Inverted index: term -> {doc_id: tf}
        self.idf = None            # IDF values: term -> idf score
        self.DocIds = None         # List of document IDs
        self.doclengths = None     # List of document lengths
        self.avgdl = None          # Average document length

    def buildIndex(self, docs, docIDs):
        print("===== BM25 buildIndex called =====") 
        self.docIDs = docIDs                          # fix case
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
            idf[term] = max(0, idf[term])             # handle negative IDF

        # Store everything
        self.index = inverted_index
        self.idf = idf
        self.doclengths = doclengths
        self.avgdl = sum(doclengths.values()) / N if N > 0 else 0

    def rank(self, queries):
        # BM25 parameters
        k1 = 1.5
        b = 0.75

        ranked_doc_ids = []

        for query in queries:
            query_tokens = [token for sentence in query for token in sentence]
            doc_scores = defaultdict(float)

            for term in query_tokens:
                if term not in self.idf:
                    continue
                idf_score = self.idf[term]
                for doc_id, tf in self.index.get(term, {}).items():
                    dl = self.doclengths[doc_id]
                    score = idf_score * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / self.avgdl))))
                    doc_scores[doc_id] += score

            # Sort documents by score
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            ranked_doc_ids.append([doc_id for doc_id, score in sorted_docs])

        return ranked_doc_ids