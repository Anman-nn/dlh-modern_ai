#!/usr/bin/env python3
"""Introduction to NLP
"""

import nltk


EMOTICON_MAP = {
    "<3":   "<EMO>", "</3": "<EMO>",
    ":)":   "<EMO>", ":-)": "<EMO>",
    ":(":   "<EMO>", ":-(": "<EMO>",
    ":d":   "<EMO>", ";)":  "<EMO>",
    ":|":   "<EMO>", ">:(": "<EMO>",
    ":p":   "<EMO>", "b)":  "<EMO>",
    "o:)":  "<EMO>",
}


def normalize_emoticons(tokens, emoticon_action="replace"):
    '''normalize_emoticons
    '''
    if not isinstance(tokens, list):
        return []

    result = []

    for token in tokens:
        mapped = EMOTICON_MAP.get(token.lower())

        if mapped:
            if emoticon_action == "replace":
                result.append(mapped)
        else:
            result.append(token)

    return result


def tokenize_text(text, method="tweet"):
    """tokenize_text()
    """
    if not isinstance(text, str):
        return []

    if method == "tweet":
        return nltk.tokenize.TweetTokenizer(reduce_len=True).tokenize(text)

    if method == "word":
        return nltk.word_tokenize(text, preserve_line=True)

    if method == "split":
        return text.split()

    raise ValueError("Invalid tokenizer method")
