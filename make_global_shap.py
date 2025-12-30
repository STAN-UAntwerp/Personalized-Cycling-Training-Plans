import os
import click
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from progress.bar import ChargingBar
from sklearn.preprocessing import MinMaxScaler
from matplotlib.colors import LinearSegmentedColormap

@click.command()
@click.option(
    "--model",
    type=click.Choice(
        ["lasso", "random_forest", "xgboost", "raffle"], case_sensitive = False
    ),
    required = True,
    help = "Name of the model to aggregate SHAP values for.",
)
@click.option(
    "--base_dir",
    type = str,
    default = "models",
    help = "Base directory where model results are saved.",
)
def main(model, base_dir):
    model_name = model.lower()
    search_path = Path(base_dir)
    
    print(f"Searching for SHAP data for model: {model_name}...")
    
    shap_value_files = []
    feature_files = []
    
    for root, dirs, files in os.walk(search_path):
        if model_name in str(root):
            if "shap_values.npy" in files and "shap_features.csv" in files:
                shap_value_files.append(Path(root) / "shap_values.npy")
                feature_files.append(Path(root) / "shap_features.csv")

    if not shap_value_files:
        print(f"No SHAP data found for model '{model_name}'. Run model_tests.py first.")
        return

    print(f"Found data for {len(shap_value_files)} athletes.")

    global_shap_values_list = []
    global_features_list = []

    bar = ChargingBar('Aggregating & Scaling Data', max=len(shap_value_files))

    for s_file, f_file in zip(shap_value_files, feature_files):
        try:
            s_vals = np.load(s_file)
            
            f_vals = pd.read_csv(f_file)
            
            if s_vals.shape != f_vals.shape:
                print(f"\nWarning: Shape mismatch in {s_file.parent.name}. Skipping.")
                continue

            scaler = MinMaxScaler(feature_range=(-1, 1))
            
            f_vals_scaled_np = scaler.fit_transform(f_vals)
            f_vals_scaled = pd.DataFrame(f_vals_scaled_np, columns = f_vals.columns, index = f_vals.index)
                
            global_shap_values_list.append(s_vals)
            global_features_list.append(f_vals_scaled)
            
        except Exception as e:
            print(f"\nError loading {s_file.parent.name}: {e}")
        
        bar.next()
    
    bar.finish()

    if not global_shap_values_list:
        print("No valid data loaded.")
        return

    total_shap_values = np.concatenate(global_shap_values_list, axis=0)
    total_features = pd.concat(global_features_list, axis=0, ignore_index=True)

    print(f"Combined dataset shape: {total_features.shape}")

    print("Generating global SHAP plot...")
    
    output_dir = Path("results_paper") / model_name
    output_dir.mkdir(parents = True, exist_ok = True)

    title_map = {
        "lasso": "Lasso",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "raffle": "RaFFLE"
    }
    pretty_name = title_map.get(model_name, model_name.title())

    try:
        explanation = shap.Explanation(
            values = total_shap_values,
            data = total_features.values,
            feature_names = total_features.columns
        )

        plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12})

        c_low = "#095aaa"  #blue
        c_high = "#d21f3c" #red

        my_cmap = LinearSegmentedColormap.from_list("custom_diverging", [c_low, "#f2f2f2", c_high])

        plt.figure(figsize = (8, 4))
        shap.plots.beeswarm(
            explanation,
            max_display = len(total_features.columns),
            show = False,
            plot_size = None,
            color_bar_label = "Feature Value",
            color = my_cmap,
            alpha = 1.0
        )

        ax = plt.gca()
        for collection in ax.collections:
            # Change '10' to a smaller number (e.g. 5) if these are still too big
            collection.set_sizes([12])
        
        plt.title(f"Feature Importance: {pretty_name}")
        plt.tight_layout()
        
        save_path = output_dir / "global_shap_summary.png"
        plt.savefig(save_path, dpi = 300, bbox_inches = "tight")
        print(f"Global plot saved to: {save_path}")
                
    except Exception as e:
        print(f"Error plotting global SHAP: {e}")

if __name__ == "__main__":
    main()
