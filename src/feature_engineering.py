import pandas as pd
import numpy as np

def add_features(df):
    df["Amount_Log"] = df["Amount"].apply(lambda x: np.log1p(x))
    
    df["Amount_to_Mean"] = df["Amount"] / df["Amount"].mean()
    
    df["Hour"] = df["Time"] // 3600
    
    return df

def behavioral_features(df):
    df = df.copy()

    # Amount relative to average
    df["Amount_to_Mean"] = df["Amount"] / df["Amount"].mean()

    # Amount deviation
    df["Amount_Deviation"] = df["Amount"] - df["Amount"].median()

    return df

def time_based_features(df):
    df = df.copy()

    df["Transaction_Second"] = df["Time"] % 60

    return df

def create_features(df):
    df = add_features(df)
    df = behavioral_features(df)
    df = time_based_features(df)

    return df

