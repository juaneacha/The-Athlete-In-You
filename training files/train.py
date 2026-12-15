"""Train and evaluate the decision-tree sport classifier."""

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR / "training files" / "athlete_events.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "model_dt.pkl"
FEATURE_COLUMNS = ["Sex", "Age", "Height", "Weight", "Team", "Season"]
TARGET_COLUMN = "Sport"
SAMPLES_PER_SPORT = 4000
RANDOM_STATE = 1


def encode_categories(data, columns):
    """Encode categories by first-seen order to retain the app's input scheme."""
    data = data.copy()
    for column in columns:
        category_ids = {
            category: index
            for index, category in enumerate(data[column].unique())
        }
        data[column] = data[column].map(category_ids).astype(float)
    return data


def remove_outliers_iqr(data):
    lower_quartile = data.quantile(0.25)
    upper_quartile = data.quantile(0.75)
    interquartile_range = upper_quartile - lower_quartile
    inlier_mask = ~(
        (data < (lower_quartile - 1.5 * interquartile_range))
        | (data > (upper_quartile + 1.5 * interquartile_range))
    )
    return data[inlier_mask].dropna()


def balance_sports(data, samples_per_sport=SAMPLES_PER_SPORT):
    eligible_sports = set(
        data[TARGET_COLUMN]
        .value_counts()
        .loc[lambda counts: counts >= samples_per_sport]
        .index
    )
    balanced = [
        data.loc[data[TARGET_COLUMN] == sport].sample(
            n=samples_per_sport,
            random_state=RANDOM_STATE,
        )
        for sport in data[TARGET_COLUMN].unique()
        if sport in eligible_sports
    ]
    if not balanced:
        raise ValueError(
            f"No sport has at least {samples_per_sport} eligible observations."
        )
    return pd.concat(balanced, ignore_index=True)


def prepare_training_data(dataset_path):
    data = pd.read_csv(dataset_path)
    data = data.loc[
        :,
        ["Sex", "Age", "Height", "Weight", TARGET_COLUMN, "Team", "Season"],
    ]
    data["Team"] = data["Team"].fillna("No Team")
    data = data.dropna()
    data = encode_categories(data, ["Sex", TARGET_COLUMN, "Season", "Team"])
    data = remove_outliers_iqr(data)
    return balance_sports(data)


def train_model(dataset_path=DEFAULT_DATA_PATH, model_path=DEFAULT_MODEL_PATH):
    data = prepare_training_data(dataset_path)
    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model.fit(train_features, train_target)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as model_file:
        pickle.dump(model, model_file)

    predictions = model.predict(test_features)
    print(f"Classification Report:\n{classification_report(test_target, predictions)}")
    print(f"F1 Score: {f1_score(test_target, predictions, average=None)}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the Olympic athlete CSV dataset.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path where the trained model will be saved.",
    )
    arguments = parser.parse_args()
    train_model(arguments.data, arguments.model_output)


if __name__ == "__main__":
    main()
