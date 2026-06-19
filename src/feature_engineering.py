def create_features(df):

    df['Major_Avg_Score'] = (
        df.groupby('Major')['Average_Score']
        .transform('mean')
    )

    df['Gender_Avg_Score'] = (
        df.groupby('Gender')['Average_Score']
        .transform('mean')
    )

    df['Scholarship_Avg_Score'] = (
        df.groupby('Scholarship_Status')['Average_Score']
        .transform('mean')
    )

    df['ParentEdu_Avg_Score'] = (
        df.groupby('Parent_Education')['Average_Score']
        .transform('mean')
    )

    return df