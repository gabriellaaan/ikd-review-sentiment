"""Shared text preprocessing for the IKD review notebooks.

Order: cleaning -> slang normalisation -> stop-word removal -> stemming.
Each step reads the output of the previous one and writes its own column.
"""
import ast
import json
import re


def preprocess_text(text):
    """Lowercase, remove symbols and digits, collapse repeated characters, trim spaces."""
    text = str(text).lower()
    text = re.sub(r'[!$%^&*@#()_+|~=`{}\[\]%\-:";\'<>?,.\/]', ' ', text)
    text = re.sub(r'[0-9]+', '', text)
    text = re.sub(r'([a-zA-Z])\1{2,}', r'\1', text)   # kuyyyy -> kuy
    text = re.sub(' +', ' ', text)
    return text.strip()


def load_slang_dict(path='_json_colloquial-indonesian-lexicon.txt'):
    """Colloquial Indonesian Lexicon (Kamus Alay) stored as a JSON dictionary."""
    with open(path, encoding='utf-8') as f:
        raw = f.read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return ast.literal_eval(raw)


def normalize_slang(text, slang_dict):
    return ' '.join(slang_dict.get(word, word) for word in str(text).split())


def make_nlp_tools():
    """Sastrawi stop-word remover and stemmer (imported lazily)."""
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StopWordRemoverFactory().create_stop_word_remover(), StemmerFactory().create_stemmer()


def preprocess_reviews(df, slang_dict, text_col='content', progress=True):
    """Add content_clean, slang_clean, stopwords_clean and text_clean columns to a copy of df."""
    stopword, stemmer = make_nlp_tools()
    out = df.copy()
    out[text_col] = out[text_col].fillna('').astype(str)

    out['content_clean'] = out[text_col].apply(preprocess_text)
    out['slang_clean'] = out['content_clean'].apply(lambda t: normalize_slang(t, slang_dict))
    out['stopwords_clean'] = out['slang_clean'].apply(stopword.remove)
    if progress:
        from tqdm.auto import tqdm
        tqdm.pandas(desc='stemming')
        out['text_clean'] = out['stopwords_clean'].progress_apply(stemmer.stem)   # slowest step
    else:
        out['text_clean'] = out['stopwords_clean'].apply(stemmer.stem)
    return out


def mask_pii(text):
    """Mask e-mail addresses, phone numbers and long digit runs before a review is displayed."""
    text = str(text)
    text = re.sub(r'[\w.+-]+@[\w-]+\.[\w.-]+', '[email]', text)
    text = re.sub(r'(?<!\d)(?:\+?62|0)8\d{7,12}(?!\d)', '[phone]', text)
    text = re.sub(r'\d{6,}', '[number]', text)
    return text
