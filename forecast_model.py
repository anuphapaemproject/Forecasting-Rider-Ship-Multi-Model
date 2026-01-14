# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import json
import sys
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import matplotlib
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold

# --- Models ---
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

# ตั้งค่าการแสดงผล
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass

pd.set_option('future.no_silent_downcasting', True)
matplotlib.use('Agg')
plt.style.use('seaborn-v0_8-whitegrid')

# ====================================================================
# CONFIGURATION
# ====================================================================
CSV_PATH = Path("project_date_11_01_2026.csv")
TEST_YEAR = 2025
TEST_MONTHS = [6, 7, 8, 9, 10, 11, 12] # ระบุเดือนที่ต้องการทดสอบ (เช่น [1, 2, 3]) หรือใส่ None เพื่อเอาทั้งปี

TIERS = {
    "HIGH": ["BTS GREEN LINE", "MRT BLUE LINE"],
    "MEDIUM": ["MRT PURPLE LINE", "MRT YELLOW LINE", "MRT PINK LINE", "ARL","SRT","RED LINE"],
    "LOW": ["BTS GOLD LINE"]
}

MODELS_CONFIG = {
    "LightGBM": {
        "model_cls": LGBMRegressor,
        "default_params": {"random_state": 42, "verbose": -1},
        "tier_params": {
            "HIGH": {'objective': 'huber', 'n_estimators': 1200, 'learning_rate': 0.015, 'num_leaves': 40},
            "MEDIUM": {'objective': 'regression', 'n_estimators': 800, 'learning_rate': 0.05},
            "LOW": {'objective': 'regression', 'n_estimators': 800, 'learning_rate': 0.05, 'max_depth': 6}
        }
    },
    "XGBoost": {
        "model_cls": XGBRegressor,
        "default_params": {"random_state": 42, "verbosity": 0},
        "tier_params": {
            "HIGH": {'n_estimators': 1000, 'learning_rate': 0.02, 'max_depth': 6},
            "MEDIUM": {'n_estimators': 800, 'learning_rate': 0.05, 'max_depth': 5},
            "LOW": {'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 4}
        }
    },
    "CatBoost": {
        "model_cls": CatBoostRegressor,
        "default_params": {"random_state": 42, "verbose": 0, "allow_writing_files": False},
        "tier_params": {
            "HIGH": {'iterations': 1000, 'learning_rate': 0.02, 'depth': 6},
            "MEDIUM": {'iterations': 800, 'learning_rate': 0.05},
            "LOW": {'iterations': 300, 'learning_rate': 0.05}
        }
    },
    "GradientBoosting": {
        "model_cls": GradientBoostingRegressor,
        "default_params": {"random_state": 42},
        "tier_params": {
            "HIGH": {'n_estimators': 500, 'learning_rate': 0.05},
            "MEDIUM": {'n_estimators': 400, 'learning_rate': 0.05},
            "LOW": {'n_estimators': 200, 'learning_rate': 0.05}
        }
    },
    "RandomForest": {
        "model_cls": RandomForestRegressor,
        "default_params": {"random_state": 42, "n_jobs": -1},
        "tier_params": {
            "HIGH": {'n_estimators': 300},
            "MEDIUM": {'n_estimators': 200},
            "LOW": {'n_estimators': 100}
        }
    }
}

# ====================================================================
# PREPROCESSING
# ====================================================================

def preprocess_v46_26(df):
    cols = pd.Series(df.columns.str.strip())
    for dup in cols[cols.duplicated()].unique():
        cols[cols == dup] = [f"{dup}_{i}" if i != 0 else dup for i in range(cols[cols == dup].shape[0])]
    df.columns = cols

    target_col = "Number_Passenger"
    df["line"] = df["line"].astype(str).str.upper().str.strip()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=False, errors="coerce")
    df = df.dropna(subset=["Date", "line"])

    numeric_cols = [target_col, "Lag_1", "Lag_7", "Lag_30", "avg.7 Day", "avg.30 Day", "index", "oil"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

    df = df.sort_values(["line", "Date"]).fillna(0)
    features = ["mon", "tue", "wed", "thu", "fri", "sat", "sun", "jan", "feb", "mar",
                "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
                "Weekend", "Holiday", "Festival", "Summer", "Rainy", "Winter", "Lag_1", "Lag_7", "Lag_30",
                "avg.7 Day", "avg.30 Day", "index", "oil"]
    return df, features, target_col


# ====================================================================
# MAIN PROCESS
# ====================================================================

import shap

# ... (Previous imports)

# ... (Configuration and Preprocessing remain same)

# ====================================================================
# MAIN PROCESS
# ====================================================================

def main():
    print(f"🚀 เริ่มต้นระบบ Multi-Model Forecasting System V46.27 (with SHAP)")
    try:
        raw_df = pd.read_csv(CSV_PATH, encoding="tis-620")
        df, base_features, target_col = preprocess_v46_26(raw_df)

        all_metrics = []
        all_predictions_db = [] 
        shap_importance_db = [] # Store SHAP summary
        
        # Prepare Tier Map
        line_to_tier = {}
        for t, l_list in TIERS.items():
            for l in l_list:
                line_to_tier[l] = t

        for model_name, config in MODELS_CONFIG.items():
            print(f"\n🧠 กำลังประมวลผลโมเดล: {model_name.upper()}...")
            
            for tier_name, lines in TIERS.items():
                print(f"   🔹 Tier: {tier_name}")
                tier_df = df[df["line"].isin(lines)].copy()
                if tier_df.empty: continue

                tier_df_encoded = pd.get_dummies(tier_df, columns=["line"], prefix="LINE")
                line_cols = [c for c in tier_df_encoded.columns if c.startswith("LINE_")]
                current_features = base_features + line_cols

                X = tier_df_encoded[current_features].astype(float)
                y_raw = tier_df_encoded[target_col].astype(float)

                # Determine Params
                final_params = config["default_params"].copy()
                final_params.update(config["tier_params"].get(tier_name, {}))
                
                use_log = (tier_name in ["HIGH", "LOW"])
                if use_log:
                    y = np.log1p(y_raw)
                else:
                    y = y_raw

                # 1. K-Fold Validation (Stratified by Fri & Sat)
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
                # Ensure equal "fri" and "sat" distribution: Create a composite key
                strat_key = X["fri"].astype(str) + "_" + X["sat"].astype(str)
                
                for i, (train_idx, val_idx) in enumerate(skf.split(X, strat_key)):
                    if len(val_idx) == 0: continue
                    
                    model = config["model_cls"](**final_params)
                    model.fit(X.iloc[train_idx], y.iloc[train_idx])
                    
                    raw_preds = model.predict(X.iloc[val_idx])
                    if use_log:
                        preds = np.maximum(0, np.expm1(raw_preds))
                    else:
                        preds = np.maximum(0, raw_preds)
                        
                    y_val = y_raw.iloc[val_idx]
                    
                    all_metrics.append({
                        "Model": model_name,
                        "Tier": tier_name,
                        "Fold": i + 1,
                        "MAE": mean_absolute_error(y_val, preds),
                        "MSE": mean_squared_error(y_val, preds),
                        "RMSE": np.sqrt(mean_squared_error(y_val, preds)),
                        "R2": r2_score(y_val, preds)
                    })

                # 2. Final Prediction 2025 & SHAP Analysis
                train_m = tier_df_encoded["Date"].dt.year < TEST_YEAR
                
                # Filter Test Year & Months
                test_m = (tier_df_encoded["Date"].dt.year == TEST_YEAR)
                if TEST_MONTHS:
                    test_m &= (tier_df_encoded["Date"].dt.month.isin(TEST_MONTHS))
                
                if train_m.any() and test_m.any():
                    final_model = config["model_cls"](**final_params)
                    final_model.fit(X[train_m], y[train_m])
                    
                    p_2025 = final_model.predict(X[test_m])
                    if use_log:
                        final_preds = np.maximum(0, np.expm1(p_2025))
                    else:
                        final_preds = np.maximum(0, p_2025)
                        
                    res_df = tier_df[test_m].copy()
                    res_df["PRED"] = final_preds
                    res_df["MODEL"] = model_name
                    all_predictions_db.append(res_df)

                    # --- SHAP Calculation ---
                    # We compute SHAP on the test set (2025) to see what drove the predictions
                    # Note: TreeExplainer is fast for trees. KernelExplainer is slow.
                    # All our current models are Tree-based (LGBM, XGB, Cat, RF, GB).
                    # Exception: sklearn GradientBoosting/RandomForest might need specific handling or generic TreeExplainer.
                    try:
                        explainer = None
                        # Check model type for Explainers
                        if model_name in ["LightGBM", "XGBoost", "CatBoost"]:
                            explainer = shap.TreeExplainer(final_model)
                        elif model_name in ["RandomForest", "GradientBoosting"]:
                             # Sklearn trees supported by TreeExplainer? Yes usually.
                            explainer = shap.TreeExplainer(final_model)
                        
                        if explainer:
                            # Calculate shap values for test set
                            shap_values = explainer.shap_values(X[test_m])
                            
                            # Handle different output shapes (some models return list for regression? No, usually array)
                            # Catboost might return different shape.
                            if isinstance(shap_values, list): # RF sometimes returns list
                                shap_values = shap_values[0] # Take first usually if regression? Wait.
                                # For RF Regression, it shouldn't be a list unless classification.
                                pass

                            # If shap_values is 2D (samples, features), we compute mean absolute
                            if len(shap_values.shape) == 2:
                                # 1. Global Importance (Keep for backup/text)
                                global_importance = np.abs(shap_values).mean(0)
                                feature_names = X.columns.tolist()
                                
                                importance_list = []
                                for feat, val in zip(feature_names, global_importance):
                                    if not feat.startswith("LINE_"):
                                        importance_list.append({"feature": feat, "value": float(val)})
                                importance_list.sort(key=lambda x: x["value"], reverse=True)
                                
                                shap_importance_db.append({
                                    "Model": model_name,
                                    "Tier": tier_name,
                                    "Importances": importance_list[:10]
                                })

                    except Exception as shap_err:
                        print(f"   ⚠️ SHAP Error for {model_name}-{tier_name}: {shap_err}")


        # === Export Data for Web ===
        print("\n💾 กำลังบันทึกข้อมูลสำหรับหน้าเว็บ (forecast_data.js)...")
        
        predictions_export = []
        if all_predictions_db:
            full_pred_df = pd.concat(all_predictions_db)
            for _, row in full_pred_df.iterrows():
                predictions_export.append({
                    "date": row["Date"].strftime("%Y-%m-%d"),
                    "line": row["line"],
                    "tier": line_to_tier.get(row["line"], "UNKNOWN"),
                    "model": row["MODEL"],
                    "actual": float(row[target_col]),
                    "pred": float(row["PRED"])
                })
        
        # Generate Image Listing for JS
        # We know the naming convention: shap_{Model}_{Tier}.png
        # We can just tell JS to construct the URL.

        export_obj = {
            "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "metrics": all_metrics,
            "predictions": predictions_export,
            "models_available": list(MODELS_CONFIG.keys()),
            "shap_importance": shap_importance_db
        }

        with open("forecast_data.js", "w", encoding="utf-8") as f:
            f.write(f"window.forecastData = {json.dumps(export_obj, ensure_ascii=False)};")
            
        print("✅ เสร็จสิ้น! บันทึกไฟล์ forecast_data.js เรียบร้อย")
        
        # Summary
        met_df = pd.DataFrame(all_metrics)
        print("\n--- Model Performance Summary (Avg R2) ---")
        print(met_df.groupby(["Model", "Tier"])["R2"].mean().unstack())

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
