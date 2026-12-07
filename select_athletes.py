"""Selection of the GoldenCheetah athletes for the revision (athletes.csv from OSF
6hfpz, /INDEX/athletes.csv): age 20-40, >= 400 bike activities, and run + swim + other
activities <= 5% of the bike activities."""
import numpy as np
import pandas as pd

athletes = pd.read_csv("athletes.csv")

athletes_age = athletes[(athletes["age"] >= 20) & (athletes["age"] <= 40)].iloc[:,:-1]
athletes_wo = athletes_age[athletes_age["bike"] >= 400]
other_activities = athletes_wo[["run", "swim", "other"]].sum(axis=1)
athletes_q = athletes_wo[np.divide(other_activities, athletes_wo["bike"]) <= 0.05]

selected = list(athletes_q.sort_values("id")["id"])

if __name__ == "__main__":
    print(len(selected), "athletes selected")
    print(athletes_q.sort_values("id")[["id", "age", "gender", "bike", "run", "swim", "other"]].to_string(index=False))
