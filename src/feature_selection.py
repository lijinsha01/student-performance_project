from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import LabelEncoder
import pandas as pd


def select_features(df):

    X = df.drop(
        columns=[
            'Name',
            'Grade'
        ]
    )

    y = df['Grade']

    le = LabelEncoder()
    y = le.fit_transform(y)

    X = pd.get_dummies(X, drop_first=True)

    selector = SelectKBest(
        score_func=f_classif,
        k=10
    )

    X_new = selector.fit_transform(X, y)

    selected_features = X.columns[
        selector.get_support()
    ]

    print("Selected Features:")
    print(selected_features)

    return X, y