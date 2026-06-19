from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler,
    MinMaxScaler
)
import pandas as pd


def transform_data(df):

    le = LabelEncoder()

    df['Grade'] = le.fit_transform(
        df['Grade']
    )

    df = pd.get_dummies(
        df,
        columns=[
            'Gender',
            'Major',
            'Living_Area',
            'Parent_Education',
            'Scholarship_Status'
        ],
        drop_first=True
    )

    scaler = StandardScaler()

    scale_cols = [
        'Study_Hours_Per_Day',
        'Sleep_Hours_Per_Day',
        'Attendance_Rate',
        'Stress_Level'
    ]

    df[scale_cols] = scaler.fit_transform(
        df[scale_cols]
    )

    mm = MinMaxScaler()

    score_cols = [
        'Math_Score',
        'Science_Score',
        'Language_Score',
        'History_Score'
    ]

    df[score_cols] = mm.fit_transform(
        df[score_cols]
    )

    return df