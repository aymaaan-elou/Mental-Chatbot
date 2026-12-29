"""Portable hashed TF-IDF features, without saving a sensitive text vocabulary."""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

FEATURE_VERSION=1
CONFIGS=(
    ("post_word",16384,"word",(1,2),0.45),
    ("response_word",32768,"word",(1,2),1.0),
    ("response_char",32768,"char_wb",(3,5),0.8),
)
TOTAL_FEATURES=sum(x[1] for x in CONFIGS)

def counts(posts,responses):
    for name,size,analyzer,ngram,weight in CONFIGS:
        source=posts if name=="post_word" else responses
        vectorizer=HashingVectorizer(n_features=size,analyzer=analyzer,ngram_range=ngram,
            norm=None,alternate_sign=False,lowercase=True,strip_accents="unicode",dtype=np.float64)
        yield vectorizer.transform(source).tocsr()

def fit_idfs(posts,responses):
    output=[]
    for matrix in counts(posts,responses):
        # Each CSR index is unique within one row, so counts per column give document frequency.
        df=np.bincount(matrix.indices,minlength=matrix.shape[1])
        output.append(np.log((1+matrix.shape[0])/(1+df))+1)
    return output

def transform(posts,responses,idfs):
    if len(posts)!=len(responses):
        raise ValueError("Mismatched post and response lists.")
    parts=[]
    for matrix,idf,config in zip(counts(posts,responses),idfs,CONFIGS):
        if idf.shape!=(config[1],):
            raise ValueError("Unexpected feature weights.")
        matrix.data=1+np.log(matrix.data)
        matrix=matrix.multiply(idf).tocsr()
        parts.append(normalize(matrix,norm="l2",copy=False)*config[4])
    return hstack(parts,format="csr")
