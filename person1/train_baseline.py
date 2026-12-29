"""TF-IDF + Logistic Regression baseline, trained exclusively on train.csv."""
import argparse
import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .audit_data import main as audit
from .common import MODELS, LABELS, SEED, read_splits, targets
from .evaluate import evaluate

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--max-fpr",type=float,default=0.25)
    args=parser.parse_args()
    if not 0 <= args.max_fpr <= 1:
        parser.error("--max-fpr must be between 0 and 1")
    audit()
    splits=read_splits()
    train=splits["train"]
    model=Pipeline([
        ("tfidf",TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True)),
        ("classifier",LogisticRegression(C=1.0,max_iter=1000,class_weight="balanced",random_state=SEED))
    ])
    model.fit(train.post.astype(str),targets(train))
    assert list(model.classes_) == list(range(len(LABELS)))
    MODELS.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,MODELS/"tfidf_logreg.joblib")
    evaluate("baseline",splits,model.decision_function(splits["val"].post.astype(str)),
        model.decision_function(splits["test"].post.astype(str)),
        {"model":"TF-IDF + Logistic Regression","training_rows":len(train),
        "training_split":"train.csv only","sklearn_version":sklearn.__version__,"random_seed":SEED,
        "features":"word unigrams/bigrams, max 30000, min_df=2, sublinear TF",
        "class_weight":"balanced", "C":1.0},args.max_fpr)

if __name__=="__main__":
    main()
