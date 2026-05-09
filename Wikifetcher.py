import os
import json
import bz2
import re
import urllib.request
import xml.etree.ElementTree as ET
from multiprocessing import Pool, cpu_count

import nltk
from nltk.tokenize import sent_tokenize, TreebankWordTokenizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# -----------------------------
# File and dataset settings
# -----------------------------
wiki_url = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles1.xml-p1p41242.bz2"
dump_file = "wiki_dump.xml.bz2"
output_file = "aerodynamics_articles.json"

min_article_length = 500
batch_size = 200


# -----------------------------
# Download required NLTK data
# -----------------------------
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

stop_words = set(stopwords.words("english"))
tokenizer = TreebankWordTokenizer()
lemmatizer = WordNetLemmatizer()


# -----------------------------
# Download wikipedia dump
# -----------------------------
def download_wiki_dump():
    if os.path.exists(dump_file):
        print("Wikipedia dump already exists.")
        return

    print("Downloading wikipedia dump...")

    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size / 1_000_000
        print(f"\rDownloaded: {downloaded:.1f} MB", end="")

    urllib.request.urlretrieve(wiki_url, dump_file, reporthook=progress)
    print("\nDownload completed.\n")


# -----------------------------
# Remove wikipedia markup
# -----------------------------
def clean_wiki_text(text):
    text = re.sub(r'\[\[(File|Image):[^\]]*\]\]', '', text, flags=re.IGNORECASE)

    for _ in range(3):
        text = re.sub(r'\{\{[^{}]*\}\}', '', text)

    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)

    text = re.sub(r'\[https?://\S+\s([^\]]+)\]', r'\1', text)
    text = re.sub(r'\[https?://\S+\]', '', text)

    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'={2,}[^=]+=+', '', text)
    text = re.sub(r"'{2,}", '', text)

    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# -----------------------------
# Tokenize and preprocess text
# -----------------------------
def preprocess_article(text):
    sentences = sent_tokenize(text)
    words = []

    for sentence in sentences:
        tokens = tokenizer.tokenize(sentence)

        for token in tokens:
            token = token.lower()

            if token.isalpha() and token not in stop_words:
                lemma = lemmatizer.lemmatize(token)
                words.append(lemma)

    return words


# -----------------------------
# Process a group of articles
# -----------------------------
def process_batch(batch):
    processed = []

    for title, text in batch:
        tokens = preprocess_article(text)
        processed.append((title, tokens))

    return processed


# -----------------------------
# Split batch for multiprocessing
# -----------------------------
def split_into_batches(items, num_parts):
    batch_len = max(1, len(items) // num_parts)
    batches = []

    for i in range(0, len(items), batch_len):
        batches.append(items[i:i + batch_len])

    return batches


# -----------------------------
# Parse wikipedia XML dump
# -----------------------------
def parse_dump():
    print("Reading dump file...")
    corpus = {}

    workers = max(1, cpu_count() - 1)
    print(f"Using {workers} CPU cores")

    current_batch = []

    with bz2.open(dump_file, "rb") as file, Pool(workers) as pool:
        context = ET.iterparse(file, events=("end",))

        title = None
        text = None

        for event, elem in context:
            tag = elem.tag.split("}")[-1]

            if tag == "title":
                title = elem.text or ""

            elif tag == "text":
                text = "".join(elem.itertext())

            elif tag == "page":
                if title and text:
                    
                    if ":" not in title:
                        cleaned_text = clean_wiki_text(text)

                        if len(cleaned_text) >= min_article_length:
                            current_batch.append((title, cleaned_text))

                            if len(current_batch) >= batch_size:
                                batches = split_into_batches(current_batch, workers)
                                results = pool.map(process_batch, batches)

                                for result in results:
                                    for article_title, tokens in result:
                                        corpus[article_title] = tokens

                                print(f"Processed {len(corpus)} articles")
                                current_batch = []

                elem.clear()
                title = None
                text = None

        if current_batch:
            batches = split_into_batches(current_batch, workers)
            results = pool.map(process_batch, batches)

            for result in results:
                for article_title, tokens in result:
                    corpus[article_title] = tokens

    return corpus
# -----------------------------
# Main corpus builder
# -----------------------------
def build_aerospace_corpus():
    if os.path.exists(output_file):
        print("Loading saved corpus...")

        with open(output_file, "r", encoding="utf-8") as file:
            corpus = json.load(file)

        print(f"Loaded {len(corpus)} articles.\n")
        return corpus

    download_wiki_dump()
    corpus = parse_dump()

    print("Saving processed corpus...")

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(corpus, file, ensure_ascii=False)

    print("Saved successfully.\n")
    return corpus


# -----------------------------
# Run program
# -----------------------------
if __name__ == "__main__":
    corpus = build_aerospace_corpus()

    print("Total articles:", len(corpus))

    sample_titles = list(corpus.keys())[:3]

    for title in sample_titles:
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50)
        print(corpus[title][:30])