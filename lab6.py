import pandas as pd
import numpy as np
import ast
import math
from collections import Counter
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

file_path = "Coherence_bert_cls_embeddings(in) (1).csv"
df = pd.read_csv(file_path)

print("Original Data Shape:", df.shape)
print(df.head())

def parse_embedding(emb):
    """
    Convert embedding string like:
    "[0.1, 0.2, 0.3, ...]"
    into a Python list of floats.
    """
    if isinstance(emb, str):
        return ast.literal_eval(emb)
    return emb

df["embedding"] = df["embedding"].apply(parse_embedding)

embedding_matrix = np.array(df["embedding"].tolist())

feature_columns = [f"f{i}" for i in range(embedding_matrix.shape[1])]
X_df = pd.DataFrame(embedding_matrix, columns=feature_columns)

y = df["label"].astype(int)

print("Feature matrix shape:", X_df.shape)
print("Target shape:", y.shape)


# A4

def bin_feature(series, method="equal_width", bins=4):
    series = pd.Series(series)

    if method == "equal_width":
        # duplicates='drop' avoids problems if all values are almost same
        binned = pd.cut(series, bins=bins, labels=False, duplicates='drop')
    elif method == "equal_frequency":
        binned = pd.qcut(series, q=bins, labels=False, duplicates='drop')
    else:
        raise ValueError("method must be 'equal_width' or 'equal_frequency'")

    return binned


# A1

def entropy_from_labels(labels):
    labels = pd.Series(labels).dropna()
    total = len(labels)

    if total == 0:
        return 0.0

    counts = labels.value_counts()
    probs = counts / total

    entropy = 0.0
    for p in probs:
        if p > 0:
            entropy -= p * math.log2(p)

    return entropy

dataset_entropy = entropy_from_labels(y)
print("\nA1. Dataset Entropy =", dataset_entropy)

# A2

def gini_index(labels):
    """
    Gini = 1 - sum(pi^2)
    """
    labels = pd.Series(labels).dropna()
    total = len(labels)

    if total == 0:
        return 0.0

    counts = labels.value_counts()
    probs = counts / total

    gini = 1.0 - np.sum(probs ** 2)
    return gini

dataset_gini = gini_index(y)
print("A2. Dataset Gini Index =", dataset_gini)

def information_gain(data, feature, target_col):
    """
    Information Gain:
    IG(S, A) = Entropy(S) - sum( |Sv|/|S| * Entropy(Sv) )
    """
    total_entropy = entropy_from_labels(data[target_col])
    total_count = len(data)

    feature_values = data[feature].unique()
    weighted_entropy = 0.0

    for value in feature_values:
        subset = data[data[feature] == value]
        subset_entropy = entropy_from_labels(subset[target_col])
        weighted_entropy += (len(subset) / total_count) * subset_entropy

    gain = total_entropy - weighted_entropy
    return gain

def majority_class(labels):
    return pd.Series(labels).mode()[0]

def create_binned_feature_dataframe(X, method="equal_width", bins=4):
    """
    Convert all continuous features to categorical binned features.
    """
    X_binned = pd.DataFrame()

    for col in X.columns:
        X_binned[col] = bin_feature(X[col], method=method, bins=bins)

    return X_binned

# A3: DETECT ROOT NODE USING INFORMATION GAIN

def find_best_root_feature(X, y, method="equal_width", bins=4):
    X_binned = create_binned_feature_dataframe(X, method=method, bins=bins)

    data = X_binned.copy()
    data["target"] = y.values

    gains = {}
    for col in X_binned.columns:
        gains[col] = information_gain(data, col, "target")

    best_feature = max(gains, key=gains.get)
    return best_feature, gains, X_binned

best_root, all_gains, X_binned = find_best_root_feature(X_df, y, method="equal_width", bins=4)

print("\nA3. Best Root Feature =", best_root)
print("Top 10 Information Gains:")
for k, v in list(sorted(all_gains.items(), key=lambda x: x[1], reverse=True))[:10]:
    print(f"{k}: {v}")

# A5

class TreeNode:
    def __init__(self, feature=None, label=None):
        self.feature = feature      
        self.label = label          
        self.children = {}          

def id3_build_tree(data, features, target_col):

    if len(data[target_col].unique()) == 1:
        return TreeNode(label=data[target_col].iloc[0])

    if len(features) == 0:
        return TreeNode(label=majority_class(data[target_col]))

    gains = {}
    for feature in features:
        gains[feature] = information_gain(data, feature, target_col)

    best_feature = max(gains, key=gains.get)

    if gains[best_feature] <= 0:
        return TreeNode(label=majority_class(data[target_col]))

    root = TreeNode(feature=best_feature)

    for value in data[best_feature].unique():
        subset = data[data[best_feature] == value]

        if subset.empty:
            root.children[value] = TreeNode(label=majority_class(data[target_col]))
        else:
            remaining_features = [f for f in features if f != best_feature]
            root.children[value] = id3_build_tree(subset, remaining_features, target_col)

    return root

def predict_one(node, sample, default_class=None):
    while node.label is None:
        feature_value = sample[node.feature]

        if feature_value in node.children:
            node = node.children[feature_value]
        else:
            return default_class

    return node.label

def predict_tree(node, X):
    default_class = None
    preds = []
    for _, row in X.iterrows():
        preds.append(predict_one(node, row, default_class=default_class))
    return preds

def print_tree(node, depth=0):
    indent = "  " * depth

    if node.label is not None:
        print(indent + "Leaf -> Class:", node.label)
        return

    print(indent + f"[Feature: {node.feature}]")
    for value, child in node.children.items():
        print(indent + f"  Value = {value}")
        print_tree(child, depth + 2)

data_binned = X_binned.copy()
data_binned["target"] = y.values

selected_features = list(X_binned.columns[:10])  

my_tree = id3_build_tree(data_binned, selected_features, "target")

print("\nA5. CUSTOM DECISION TREE STRUCTURE")
print_tree(my_tree)

X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    data_binned[selected_features],
    data_binned["target"],
    test_size=0.2,
    random_state=42,
    stratify=data_binned["target"]
)

train_data_b = X_train_b.copy()
train_data_b["target"] = y_train_b.values

custom_tree_model = id3_build_tree(train_data_b, selected_features, "target")
custom_preds = predict_tree(custom_tree_model, X_test_b)

majority = majority_class(y_train_b)
custom_preds = [majority if p is None else p for p in custom_preds]

print("\nCustom Tree Accuracy:", accuracy_score(y_test_b, custom_preds))
print(classification_report(y_test_b, custom_preds))

# A6

X_small = X_df.iloc[:, :10] 

X_train, X_test, y_train, y_test = train_test_split(
    X_small, y, test_size=0.2, random_state=42, stratify=y
)

clf = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("\nA6. sklearn Decision Tree Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

plt.figure(figsize=(20, 10))
plot_tree(
    clf,
    feature_names=X_small.columns,
    class_names=[str(c) for c in sorted(y.unique())],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree Visualization")
plt.show()

# A7

pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_df)

X_2d_df = pd.DataFrame(X_2d, columns=["PC1", "PC2"])

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_2d_df, y, test_size=0.2, random_state=42, stratify=y
)

clf2 = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
clf2.fit(X_train2, y_train2)

y_pred2 = clf2.predict(X_test2)

print("\nA7. 2-Feature DT Accuracy:", accuracy_score(y_test2, y_pred2))
print(classification_report(y_test2, y_pred2))

x_min, x_max = X_2d_df["PC1"].min() - 1, X_2d_df["PC1"].max() + 1
y_min, y_max = X_2d_df["PC2"].min() - 1, X_2d_df["PC2"].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

Z = clf2.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(10, 8))
plt.contourf(xx, yy, Z, alpha=0.3)
scatter = plt.scatter(X_2d_df["PC1"], X_2d_df["PC2"], c=y, s=20)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Decision Boundary using 2 Features (PCA Components)")
plt.legend(*scatter.legend_elements(), title="Classes")
plt.show()