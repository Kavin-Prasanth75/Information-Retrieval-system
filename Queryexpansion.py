import nltk
from nltk.corpus import wordnet
from util import *

#all required libraries will be imported here
import math
from collections import defaultdict


class QueryExpansion():

    def __init__(self, vocabulary):
        # vocabulary = set of all terms in corpus index
        self.vocabulary = vocabulary

    def expandQuery(self, query_tokens):
        """
        Expand query tokens using WordNet synonyms

        Parameters
        ----------
        arg1 : list
            A list of query tokens

        Returns
        -------
        list
            Original tokens + synonym expansions
        """

        expanded = list(query_tokens)  # start with original tokens
        already_added = set(query_tokens)  # avoid duplicates

        for token in query_tokens:

            synonyms_added = 0  # limit to 2 synonyms per token

            # get wordnet synsets for this token
            synsets = wordnet.synsets(token)

            for synset in synsets:

                # only expand nouns and verbs
                # wordnet POS: n=noun, v=verb, a=adjective, r=adverb
                if synset.pos() not in ['n', 'v']:
                    continue

                for lemma in synset.lemmas():
                    synonym = lemma.name().lower().replace('_', ' ')

                    # only add if:
                    # 1. not already in query
                    # 2. exists in corpus vocabulary
                    # 3. not same as original token
                    if (synonym not in already_added and
                        synonym in self.vocabulary and
                        synonym != token):

                        expanded.append(synonym)
                        already_added.add(synonym)
                        synonyms_added += 1

                        if synonyms_added >= 2:  # max 2 synonyms per token
                            break

                if synonyms_added >= 2:
                    break

        return expanded