# project.py


import pandas as pd
import numpy as np
from pathlib import Path
import re
import requests
import time


# ---------------------------------------------------------------------
# QUESTION 1
# ---------------------------------------------------------------------


def get_book(url):
    robots_url = "https://www.gutenberg.org/robots.txt"
    crawl_delay = 0.5
    try:
        resp = requests.get(robots_url)
        match = re.search(r"Crawl-delay:\s*(\d+(\.\d+)?)", resp.text)
        if match:
            crawl_delay = float(match.group(1))
    except Exception:
        pass

    time.sleep(crawl_delay)

    r = requests.get(url)
    r.encoding = "utf-8"
    text = r.text.replace("\r\n", "\n")

    start_pat = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG(.*?)\*\*\*", re.IGNORECASE)
    end_pat = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG(.*?)\*\*\*", re.IGNORECASE)

    start_match = start_pat.search(text)
    end_match = end_pat.search(text)

    if start_match and end_match:
        start = start_match.end()
        end = end_match.start()
        content = text[start:end]
    else:
        content = text

    content = content.replace("\r\n", "\n")
    return content


# ---------------------------------------------------------------------
# QUESTION 2
# ---------------------------------------------------------------------


def tokenize(book_string):
    START = '\x02'
    STOP = '\x03'

    text = book_string.replace("\r\n", "\n")

    text = text.strip()

    if text == "":
        return [START, STOP]

    text = START + "\n" + text + "\n" + STOP
    text = re.sub(r"\n\s*\n+", f"\n{STOP}\n{START}\n", text)

    tokens = re.findall(r"[A-Za-z0-9_]+|[^\w\s]", text)

    return tokens


# ---------------------------------------------------------------------
# QUESTION 3
# ---------------------------------------------------------------------


class UniformLM(object):


    def __init__(self, tokens):

        self.mdl = self.train(tokens)
        
    def train(self, tokens):
        unique_tokens = pd.Index(sorted(set(tokens)))
        N = len(unique_tokens)
        probs = pd.Series(
            data=np.full(N, 1.0 / N),
            index=unique_tokens
        )
        return probs
    
    def probability(self, words):
        p = 1.0
        for w in words:
            if w not in self.mdl:
                return 0.0
            p *= self.mdl[w]
        return p
        
    def sample(self, M):
        sampled = np.random.choice(
            self.mdl.index,
            size=M,
            replace=True,
            p=self.mdl.values
        )
        return " ".join(sampled)


# ---------------------------------------------------------------------
# QUESTION 4
# ---------------------------------------------------------------------


class UnigramLM(object):
    
    def __init__(self, tokens):
        self.mdl = self.train(tokens)
        
    def train(self, tokens):
        counts = pd.Series(tokens).value_counts()
        total = counts.sum()
        probs = counts / total
        
        return probs
    
    def probability(self, words):
        p = 1.0
        for w in words:
            if w not in self.mdl:
                return 0.0
            p *= self.mdl[w]
        return p
    
    def sample(self, M):
        sampled = np.random.choice(
            self.mdl.index,
            size=M,
            replace=True,
            p=self.mdl.values
        )
        return " ".join(sampled)


# ---------------------------------------------------------------------
# QUESTION 5
# ---------------------------------------------------------------------


class NGramLM(object):
    
    def __init__(self, N, tokens):
        # You don't need to edit the constructor,
        # but you should understand how it works!
        
        self.N = N

        ngrams = self.create_ngrams(tokens)

        self.ngrams = ngrams
        self.mdl = self.train(ngrams)

        if N < 2:
            raise Exception('N must be greater than 1')
        elif N == 2:
            self.prev_mdl = UnigramLM(tokens)
        else:
            self.prev_mdl = NGramLM(N-1, tokens)

    def create_ngrams(self, tokens):
        N = self.N
        ngrams = []
        for i in range(len(tokens) - N + 1):
            ngram = tuple(tokens[i:i+N])
            ngrams.append(ngram)
        return ngrams
        
    def train(self, ngrams):
        ngrams = list(ngrams)

        ngram_counts = pd.Series(ngrams).value_counts()
    
        
        n1grams_all = [ng[:-1] for ng in ngrams]
        n1gram_counts = pd.Series(n1grams_all).value_counts()
    
        ngram_index = ngram_counts.index
        n1grams_for_index = [ng[:-1] for ng in ngram_index]
    
        probs = [
            ngram_counts[ng] / n1gram_counts[ng[:-1]]
            for ng in ngram_index
        ]
    
        df = pd.DataFrame({
            "ngram": ngram_index,
            "n1gram": n1grams_for_index,
            "prob": probs
        })
    
        self.mdl = df
        return df
    
    def probability(self, words):
        words = tuple(words)

        if len(words) == 0:
            return 1.0
    
        if getattr(self, "N", 1) == 1:
            p = 1.0
            for w in words:
                if w not in self.mdl:
                    return 0.0
                p *= self.mdl[w]
            return p
    
        N = self.N
    
        
        if len(words) < N:
            return self.prev_mdl.probability(words)
    
        p = self.prev_mdl.probability(words[:N - 1])
        if p == 0:
            return 0.0
    
        for i in range(N - 1, len(words)):
            context = tuple(words[i - (N - 1): i])
            ngram = context + (words[i],)
    
            row = self.mdl[self.mdl["ngram"] == ngram]
            if row.empty:
                return 0.0
    
            prob_ngram = float(row["prob"].iloc[0])
            p *= prob_ngram

        return p

    def _next_token(self, history):
        START = '\x02'
        STOP = '\x03'
        N = self.N

        if N == 2:
            if not history:
                return STOP

            context = (history[-1],)
            rows = self.mdl[self.mdl["n1gram"] == context]

            if rows.empty:
                return STOP

            next_tokens = rows["ngram"].apply(lambda t: t[-1]).values
            probs = rows["prob"].values
            return np.random.choice(next_tokens, p=probs)

        if len(history) < N - 1:
            return self.prev_mdl._next_token(history)

        context = tuple(history[-(N - 1):])
        rows = self.mdl[self.mdl["n1gram"] == context]

        if rows.empty:
            return STOP

        next_tokens = rows["ngram"].apply(lambda t: t[-1]).values
        probs = rows["prob"].values
        return np.random.choice(next_tokens, p=probs)
    

    def sample(self, M):
        START = '\x02'
        STOP = '\x03'
        N = self.N

        if N == 1:
            sampled = np.random.choice(
                self.mdl.index,
                size=M,
                replace=True,
                p=self.mdl.values
            )
            tokens = [START] + list(sampled) + [STOP]
            return " ".join(tokens)

        tokens = [START]

        for _ in range(M - 1):
            next_tok = self._next_token(tokens)
            tokens.append(next_tok)

        tokens.append(STOP)

        return " ".join(tokens)