import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

# Helper: create small sample CSV (if user doesn't have dataset)

def create_sample_csv(path='german_credit_sample.csv', n=200, random_state=1):
    """Create a small synthetic German-credit-like CSV for testing."""
    rng = np.random.RandomState(random_state)
    age = rng.randint(18, 75, n)
    credit_amount = rng.randint(500, 20000, n)
    duration = rng.randint(4, 60, n)
    # Encoded categorical-like fields (small integer codes)
    saving_accounts = rng.choice(['little','moderate','quite rich','rich', None], n, p=[0.4,0.25,0.2,0.1,0.05])
    checking_account = rng.choice(['no','<0','0-200','>200'], n)
    job = rng.choice([0,1,2,3], n)  # job categories
    credit_history = rng.choice(['good','bad','critical','unknown'], n)
    purpose = rng.choice(['car','furniture','education','business','others'], n)
    # Simple target: 'good' if credit_amount/duration < threshold and credit_history good
    risk = []
    for ca, dur, ch in zip(credit_amount, duration, credit_history):
        score = ca/(dur+1)
        if ch == 'good' and score < 500:
            risk.append('good')
        elif score < 800 and ch != 'bad':
            risk.append('good')
        else:
            risk.append('bad')
    df = pd.DataFrame({
        'age': age,
        'credit_amount': credit_amount,
        'duration': duration,
        'saving_accounts': saving_accounts,
        'checking_account': checking_account,
        'job': job,
        'credit_history': credit_history,
        'purpose': purpose,
        'risk': risk
    })
    df.to_csv(path, index=False)
    print(f"Sample CSV created at: {path} ({n} rows)")
    return path


# Data loading & preprocessing

def load_and_preprocess(csv_path):
    df = pd.read_csv(csv_path)
    # standardise column names
    df.columns = [c.strip() for c in df.columns]
    # find target column
    target_candidates = [c for c in df.columns if c.lower() in ('risk','class','target','credit_risk')]
    target_col = target_candidates[0] if target_candidates else df.columns[-1]
    df = df.rename(columns={target_col: 'risk'})
    # normalise risk values
    if pd.api.types.is_numeric_dtype(df['risk']):
        unique_vals = sorted(df['risk'].unique())
        if set(unique_vals) == {1, 2}:
            df['risk'] = df['risk'].map({1: 'good', 2: 'bad'})
        elif set(unique_vals) == {0, 1}:
            df['risk'] = df['risk'].map({1: 'good', 0: 'bad'})
        else:
            df['risk'] = df['risk'].astype(str)
    else:
        df['risk'] = df['risk'].astype(str).str.lower().replace({
            'g': 'good', 'good': 'good', '1': 'good',
            'b': 'bad', 'bad': 'bad', '2': 'bad'
        })
    df = df[df['risk'].isin(['good', 'bad'])]  # keep only standard labels

    # choose features (all except risk)
    features = [c for c in df.columns if c != 'risk']

    # label-encode categorical features; fill numeric missing with median
    encoders = {}
    for col in features:
        if df[col].dtype == 'object' or pd.api.types.is_categorical_dtype(df[col]):
            df[col] = df[col].fillna('MISSING')
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            # numeric
            if df[col].isna().sum() > 0:
                df[col] = df[col].fillna(df[col].median())

    return df, features


# Manual rule-based classifier

def manual_rule_classifier(row):
  
    # safe extraction with defaults
    credit = float(row.get('credit_amount', 5000))
    duration = float(row.get('duration', 12))
    age = float(row.get('age', 35))
    saving = row.get('saving_accounts', None)
    checking = row.get('checking_account', None)
    job = row.get('job', None)
    credit_history = row.get('credit_history', None)

    # Rule 1: payment intensity proxy: credit / (duration+1)
    payment_intensity = credit / (duration + 1)
    if payment_intensity > 1200:
        return 'bad'

    # Rule 2: young and low job stability
    if age < 25 and job is not None and float(job) <= 1:
        return 'bad'

    # Rule 3: no savings (encoded low) and high credit
    # Because encodings vary, treat low encoded saving (0 or 1) as low savings
    if saving is not None:
        try:
            if int(saving) <= 1 and credit > 7000:
                return 'bad'
        except Exception:
            pass

    # Rule 4: short duration, small credit -> good
    if credit < 2500 and duration <= 12 and age >= 20:
        return 'good'

    # Rule 5: checking account positive proxy -> good
    if checking is not None:
        try:
            if int(checking) >= 2 and credit < 4000:
                return 'good'
        except Exception:
            pass

    # Rule 6: credit history proxy
    if credit_history is not None:
        try:
            # if encoded, larger value might indicate better history depending on encoding, so cautious:
            if isinstance(credit_history, (int, np.integer, float)) and int(credit_history) >= 2 and credit < 6000:
                return 'good'
            elif isinstance(credit_history, str) and 'good' in credit_history.lower():
                return 'good'
            elif isinstance(credit_history, str) and 'bad' in credit_history.lower():
                return 'bad'
        except Exception:
            pass

    # Default conservative rule
    return 'good' if credit < 5000 else 'bad'


# Data-driven rule induction (Decision Tree -> text rules)

def train_decision_tree_rules(X_train, y_train, max_depth=4, random_state=7):
    """Train a Decision Tree (shallow) and return model + textual rules."""
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    tree.fit(X_train, y_train)
    rules_text = export_text(tree, feature_names=list(X_train.columns))
    return tree, rules_text

# Evaluation helpers

def evaluate(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label='good', zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label='good', zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label='good', zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=['good','bad'])
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'cm': cm}

def plot_confusion(cm1, cm2, outpath='confusion_matrix.png'):
    fig, axes = plt.subplots(1, 2, figsize=(10,4))
    for ax, cm, title in zip(axes, [cm1, cm2], ['Manual RB','Data-driven (DT)']):
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(title)
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(['good','bad']); ax.set_yticklabels(['good','bad'])
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(int(cm[i,j]), 'd'),
                        ha="center", va="center",
                        color="white" if cm[i,j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


# Main experiment

def main():
    csv_name = 'german_credit_data.csv'
    if not os.path.exists(csv_name):
        print(f"Warning: '{csv_name}' not found in folder.")
        choice = input("Create a small synthetic sample CSV for testing? (Y/n): ").strip().lower()
        if choice in ('', 'y', 'yes'):
            csv_name = create_sample_csv()
        else:
            print("Place your dataset as 'german_credit_data.csv' and re-run. Exiting.")
            return

    df, features = load_and_preprocess(csv_name)
    print("Preprocessed dataset shape:", df.shape)

    # prepare X, y
    X = df[features]
    y = df['risk']

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=7, stratify=y)

    # Model 1: Manual RB
    y_pred_manual = X_test.apply(manual_rule_classifier, axis=1)
    results_manual = evaluate(y_test.tolist(), y_pred_manual.tolist())
    print("Manual RB metrics:", results_manual)

    # Model 2: Decision Tree (data-driven rule induction)
    dt_model, rules_text = train_decision_tree_rules(X_train, y_train, max_depth=4)
    y_pred_dt = dt_model.predict(X_test)
    results_dt = evaluate(y_test.tolist(), y_pred_dt.tolist())
    print("Data-driven (DT) metrics:", results_dt)

    # Save outputs
    with open('results_output.txt', 'w') as fout:
        fout.write("Credit Risk Rule-Based Models - Results Summary\n")
        fout.write(f"Dataset file: {csv_name}\n\n")
        fout.write("Manual Rule-Based Model Performance:\n")
        fout.write(f"  Accuracy: {results_manual['accuracy']:.4f}\n")
        fout.write(f"  Precision (good): {results_manual['precision']:.4f}\n")
        fout.write(f"  Recall (good): {results_manual['recall']:.4f}\n")
        fout.write(f"  F1-score (good): {results_manual['f1']:.4f}\n\n")
        fout.write("Data-driven Decision Tree Model Performance:\n")
        fout.write(f"  Accuracy: {results_dt['accuracy']:.4f}\n")
        fout.write(f"  Precision (good): {results_dt['precision']:.4f}\n")
        fout.write(f"  Recall (good): {results_dt['recall']:.4f}\n")
        fout.write(f"  F1-score (good): {results_dt['f1']:.4f}\n\n")
        fout.write("Manual model confusion matrix:\n")
        fout.write(np.array2string(results_manual['cm']) + "\n\n")
        fout.write("Data-driven model confusion matrix:\n")
        fout.write(np.array2string(results_dt['cm']) + "\n\n")
        fout.write("Extracted decision tree rules (text):\n")
        fout.write(rules_text + "\n\n")
        fout.write("Notes:\n- Manual rules are deterministic heuristics designed for interpretability.\n")
        fout.write("- Decision tree depth limited to 4 to improve interpretability.\n")
        fout.write("- ChatGPT was used only for code formatting/comments and declared in the methodology section of the report.\n")

    # Save confusion plot
    plot_confusion(results_manual['cm'], results_dt['cm'], outpath='confusion_matrix.png')

    print("Results saved to results_output.txt and confusion_matrix.png")
    print("\nDecision tree rules (preview):\n")
    print(rules_text[:2000])  # preview

if __name__ == '__main__':
    main()
