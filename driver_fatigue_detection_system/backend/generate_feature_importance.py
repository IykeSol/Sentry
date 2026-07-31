import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from utils import FEATURE_COLUMNS, MODELS_DIR

# Using the personal model if available, else synthetic
import os
import shutil

# First copy confusion_matrix.png to docs
src_cm = MODELS_DIR / "confusion_matrix.png"
dst_cm = Path("../docs/confusion_matrix.png").resolve()
if src_cm.exists():
    shutil.copy(src_cm, dst_cm)
    print(f"Copied confusion matrix to {dst_cm}")

model_path = MODELS_DIR / "fatigue_model.joblib"
model = joblib.load(model_path)
importances = model.feature_importances_

df_imp = pd.DataFrame({'feature': FEATURE_COLUMNS, 'importance': importances})
df_imp = df_imp.sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(8, 6))
df_imp.plot.barh(x='feature', y='importance', ax=ax, color='#4f8cff')
ax.set_title("Driver Fatigue — Feature Importance")
ax.get_legend().remove()
fig.tight_layout()

out_path = Path("../docs/feature_importance.png").resolve()
fig.savefig(out_path, dpi=120)
print(f"Saved {out_path}")
