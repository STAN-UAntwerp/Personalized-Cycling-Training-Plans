import os
import click
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from progress.bar import ChargingBar

@click.command()
@click.option(
    "--base_dir",
    type=str,
    default="models",
    help="Base directory where model results are saved.",
)
def main(base_dir):
    model_name = "raffle"
    search_path = Path(base_dir)
    
    print(f"Searching for Feature Importance data for model: {model_name}...")
    
    fi_files = []
    
    for root, dirs, files in os.walk(search_path):
        if model_name in str(root).lower():
            if "feature_importances.csv" in files:
                fi_files.append(Path(root) / "feature_importances.csv")

    if not fi_files:
        print(f"No feature importance data found for RaFFLE.")
        return

    print(f"Found data for {len(fi_files)} athletes.")

    all_athlete_means = []

    bar = ChargingBar('Aggregating Data', max=len(fi_files))

    for f_file in fi_files:
        try:
            df_fold_imps = pd.read_csv(f_file)
            
            athlete_mean = df_fold_imps.mean()
            all_athlete_means.append(athlete_mean)
            
        except Exception as e:
            print(f"\nError loading {f_file.parent.name}: {e}")
        
        bar.next()
    
    bar.finish()

    if not all_athlete_means:
        print("No valid data loaded.")
        return

    global_df = pd.DataFrame(all_athlete_means).fillna(0)

    global_mean = global_df.mean().sort_values(ascending=True)

    print(f"Aggregated {len(global_df)} athletes. Generating global plot...")
    
    output_dir = Path("results_paper") / model_name
    output_dir.mkdir(parents = True, exist_ok = True)

    try:
        plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12})
        plt.figure(figsize=(8, 4))
        plt.grid(axis='x', linestyle='--', alpha=0.7, zorder=0)
        plt.barh(
            global_mean.index, 
            global_mean.values, 
            color = '#095aaa',
            edgecolor = 'black',
            zorder=3
        )
        
        plt.xlabel("Relative Importance (RSS Reduction)")
        plt.title("Feature Importance: RaFFLE")
        plt.grid(axis = 'x', linestyle = '--', alpha = 0.5)
        plt.tight_layout()
        
        save_path = output_dir / "global_feature_importance.png"
        plt.savefig(save_path, dpi = 300, bbox_inches = "tight")
        print(f"Global plot saved to: {save_path}")
        
    except Exception as e:
        print(f"Error plotting global importance: {e}")

if __name__ == "__main__":
    main()
    