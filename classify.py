import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC


N_CLASSES = 24
RANDOM_STATE = 2026


def split_book_text(text):
    text = "" if pd.isna(text) else str(text)
    if "; Title:" in text:
        desc, title = text.rsplit("; Title:", 1)
        return title.strip(), desc.replace("Description:", " ").strip()
    return "", text.replace("Description:", " ").strip()


def make_text_columns(series):
    parts = series.map(split_book_text)
    title = parts.map(lambda item: item[0]).fillna("")
    desc = parts.map(lambda item: item[1]).fillna("")
    weighted_text = (title + " ") * 30 + desc
    return title, weighted_text


def parse_neighbors(value):
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return value
    try:
        return ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return []


def build_graph_scores(all_data, train_size):
    node_ids = all_data["node_id"].astype(int).to_numpy()
    node_pos = {node_id: pos for pos, node_id in enumerate(node_ids)}

    rows, cols = [], []
    for row_id, value in enumerate(all_data["neighbour"]):
        for nb in parse_neighbors(value):
            nb_pos = node_pos.get(int(nb))
            if nb_pos is not None:
                rows.append(row_id)
                cols.append(nb_pos)
                rows.append(nb_pos)
                cols.append(row_id)

    n_nodes = len(all_data)
    graph = sparse.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    graph.setdiag(1.0)
    graph.sum_duplicates()

    degree = np.asarray(graph.sum(axis=1)).ravel()
    graph = sparse.diags(1.0 / np.maximum(degree, 1.0)).dot(graph).tocsr()

    labels = all_data.loc[: train_size - 1, "label"].astype(int).to_numpy()
    y0 = np.zeros((n_nodes, N_CLASSES), dtype=np.float32)
    y0[np.arange(train_size), labels] = 1.0

    scores = y0.copy()
    for _ in range(3):
        scores = 0.85 * graph.dot(scores) + 0.15 * y0
        scores[:train_size] = y0[:train_size]

    return scores


def build_text_features(train_text, test_text):
    all_text = pd.concat([train_text, test_text], ignore_index=True)
    title, weighted_text = make_text_columns(all_text)

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.94,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        max_features=340000,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        lowercase=True,
        max_features=80000,
    )

    word_features = word_vec.fit_transform(weighted_text)
    title_features = char_vec.fit_transform(title)
    return sparse.hstack([word_features, title_features * 0.35], format="csr")


def predict_labels(train_data, test_data):
    train_size = len(train_data)
    all_data = pd.concat([train_data, test_data], ignore_index=True, sort=False)

    features = build_text_features(train_data["text"], test_data["text"])
    y = train_data["label"].astype(int).to_numpy()

    svm = LinearSVC(C=0.8, random_state=RANDOM_STATE, max_iter=5000)
    sgd = SGDClassifier(
        loss="modified_huber",
        alpha=3e-5,
        max_iter=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    svm.fit(features[:train_size], y)
    sgd.fit(features[:train_size], y)

    test_features = features[train_size:]
    text_scores = (
        0.8 * svm.decision_function(test_features)
        + 0.2 * sgd.decision_function(test_features)
    )
    prediction = text_scores.argmax(axis=1).astype(int)

    graph_scores = build_graph_scores(all_data, train_size)[train_size:]
    graph_prediction = graph_scores.argmax(axis=1).astype(int)

    text_order = np.sort(text_scores, axis=1)
    text_margin = text_order[:, -1] - text_order[:, -2]
    graph_order = np.sort(graph_scores, axis=1)
    graph_top = graph_order[:, -1]
    graph_margin = graph_order[:, -1] - graph_order[:, -2]

    use_graph = (text_margin <= 0.2) & (graph_top >= 0.38) & (graph_margin >= 0.1325)
    prediction[use_graph] = graph_prediction[use_graph]
    return prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "submission.csv")
    args = parser.parse_args()

    train_path = args.data_dir / "train.csv"
    test_path = args.data_dir / "test.csv"

    train_data = pd.read_csv(train_path, usecols=["text", "label", "node_id", "neighbour"])
    test_data = pd.read_csv(test_path, usecols=["text", "node_id", "neighbour"])

    labels = predict_labels(train_data, test_data)
    result = pd.DataFrame({"node_id": test_data["node_id"].astype(int), "label": labels})
    result.to_csv(args.output, index=False)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
