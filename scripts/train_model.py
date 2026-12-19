
import os
import json
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
    cross_val_predict
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier
from feature_engineering import create_features



# 1. PATH CONFIGURATION


INPUT_FILE = "data/reference.csv"

MODEL_DIR = "models"

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "credit_risk_model.pkl"
)

METADATA_FILE = os.path.join(
    MODEL_DIR,
    "model_metadata.json"
)

TARGET_COLUMN = "default_payment_next_month"

RANDOM_STATE = 42

CV_FOLDS = 5

N_ITERATIONS = 20

N_JOBS = 2


# 2. EVALUATION FUNCTION

def evaluate_model(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "auc": float(
            roc_auc_score(y_true, probabilities)
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities
            )
        )
    }



# 3. THRESHOLD OPTIMIZATION

def optimize_threshold(y_true, probabilities):

    thresholds = np.arange(
        0.25,
        0.651,
        0.01
    )

    best_threshold = 0.50
    best_accuracy = -1

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_true,
            predictions
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            best_threshold = threshold

    return float(round(best_threshold, 2))


# 4. MAIN TRAINING FUNCTION


def main():

   
    # LOAD REFERENCE DATASET


    print("\n[1] Loading reference dataset...")

    if not os.path.exists(INPUT_FILE):

        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"Dataset shape: {df.shape}")

    if TARGET_COLUMN not in df.columns:

        raise ValueError(
            f"Target '{TARGET_COLUMN}' not found."
        )

    if not df[TARGET_COLUMN].isin([0, 1]).all():

        raise ValueError(
            "Target must contain only 0 and 1."
        )


    # SEPARATE FEATURES AND TARGET
 

    print("\n[2] Separating features and target...")

    X = df.drop(columns=[TARGET_COLUMN])

    y = df[TARGET_COLUMN].astype(int)

    print(f"Original features: {X.shape[1]}")

    engineered_features = create_features(
        X.head(5)
    ).columns.tolist()

    print(
        f"Engineered features: "
        f"{len(engineered_features)}"
    )

    print("\nTarget distribution:")

    print(y.value_counts())

    print("\nTarget distribution percentage:")

    print(
        y.value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    baseline_accuracy = y.value_counts(
        normalize=True
    ).max()

    print(
        f"\nMajority-class baseline: "
        f"{baseline_accuracy:.4f}"
    )


    
    # TRAIN / VALIDATION SPLIT


    print("\n[3] Creating stratified split...")

    X_train, X_valid, y_train, y_valid = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    print(f"Training samples: {len(X_train)}")

    print(f"Validation samples: {len(X_valid)}")


    # STRATIFIED CROSS VALIDATION
   

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


   
    # RANDOM FOREST
    

    random_forest = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    rf_parameters = {

        "model__n_estimators": [
            200, 350, 500
        ],

        "model__max_depth": [
            5, 8, 12, 16
        ],

        "model__min_samples_split": [
            5, 10, 20
        ],

        "model__min_samples_leaf": [
            3, 8, 15, 30
        ],

        "model__max_features": [
            "sqrt", 0.5, 0.8
        ],

        "model__class_weight": [
            None,
            "balanced",
            "balanced_subsample"
        ]
    }


   
    # XGBOOST
  

    xgboost_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    xgb_parameters = {

        "model__n_estimators": [
            150, 250, 400
        ],

        "model__max_depth": [
            2, 3, 4, 5
        ],

        "model__learning_rate": [
            0.025, 0.04, 0.07
        ],

        "model__subsample": [
            0.8, 0.9, 1.0
        ],

        "model__colsample_bytree": [
            0.7, 0.85, 1.0
        ],

        "model__min_child_weight": [
            3, 7, 12
        ],

        "model__gamma": [
            0, 0.1, 0.3
        ],

        "model__reg_alpha": [
            0, 0.1, 1
        ],

        "model__reg_lambda": [
            1, 5, 10
        ]
    }



    # MODEL CONFIGURATION
   

    models = {

        "Random Forest": {
            "estimator": random_forest,
            "parameters": rf_parameters
        },

        "XGBoost": {
            "estimator": xgboost_model,
            "parameters": xgb_parameters
        }
    }



    # MLFLOW CONFIGURATION
 

    print("\n[4] Configuring MLflow...")

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        "Credit Risk Model Monitoring"
    )

    results = {}

    fitted_models = {}


    
    # TRAIN AND OPTIMIZE MODELS
  

    print("\n[5] Training and optimizing models...")

    for model_name, config in models.items():

        print("\n" + "=" * 60)

        print(f"TRAINING: {model_name}")

        print("=" * 60)

        pipeline = Pipeline([

            (
                "features",
                FunctionTransformer(
                    create_features,
                    validate=False
                )
            ),

            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),

            (
                "model",
                config["estimator"]
            )
        ])


        # Hyperparameter optimization

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=config["parameters"],
            n_iter=N_ITERATIONS,
            scoring="roc_auc",
            cv=cv,
            n_jobs=N_JOBS,
            verbose=1,
            random_state=RANDOM_STATE,
            refit=True,
            error_score="raise"
        )


        with mlflow.start_run(
            run_name=model_name
        ):

            print("\nSearching best parameters...")

            search.fit(
                X_train,
                y_train
            )

            best_model = search.best_estimator_

            best_parameters = search.best_params_

            cv_auc = float(search.best_score_)

            print("\nBest parameters:")

            print(best_parameters)

            print(f"\nBest CV ROC-AUC: {cv_auc:.4f}")


            
            # OUT-OF-FOLD PREDICTIONS
      

            print("\nOptimizing prediction threshold...")

            oof_probabilities = cross_val_predict(
                best_model,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=N_JOBS
            )[:, 1]

            best_threshold = optimize_threshold(
                y_train,
                oof_probabilities
            )

            print(
                f"Optimized threshold: "
                f"{best_threshold:.2f}"
            )


            
            # VALIDATION PREDICTIONS

            probabilities = (
                best_model.predict_proba(X_valid)[:, 1]
            )

            predictions = (
                probabilities >= best_threshold
            ).astype(int)


       
            # MODEL EVALUATION
          

            default_metrics = evaluate_model(
                y_valid,
                probabilities,
                0.50
            )

            optimized_metrics = evaluate_model(
                y_valid,
                probabilities,
                best_threshold
            )

            print("\nMODEL PERFORMANCE")

            for metric, value in optimized_metrics.items():

                print(
                    f"{metric:20s}: {value:.4f}"
                )

            print(
                f"\nDefault threshold accuracy: "
                f"{default_metrics['accuracy']:.4f}"
            )

            print(
                f"Optimized threshold accuracy: "
                f"{optimized_metrics['accuracy']:.4f}"
            )

            print("\nClassification report:")

            print(
                classification_report(
                    y_valid,
                    predictions,
                    zero_division=0
                )
            )

            print("\nConfusion matrix:")

            print(
                confusion_matrix(
                    y_valid,
                    predictions
                )
            )


           
            # STORE RESULTS
    

            fitted_models[model_name] = best_model

            results[model_name] = {

                "parameters": best_parameters,

                "cv_auc": cv_auc,

                "threshold": best_threshold,

                "metrics": optimized_metrics,

                "default_threshold_metrics":
                    default_metrics
            }



            # MLFLOW PARAMETER LOGGING
        

            mlflow.log_params(
                best_parameters
            )

            mlflow.log_params({

                "model_type": model_name,

                "random_state": RANDOM_STATE,

                "training_samples": len(X_train),

                "validation_samples": len(X_valid),

                "original_features": X.shape[1],

                "engineered_features":
                    len(engineered_features),

                "cv_folds": CV_FOLDS,

                "search_iterations": N_ITERATIONS,

                "threshold": best_threshold
            })


            # MLFLOW METRIC LOGGING
            

            mlflow.log_metrics(
                optimized_metrics
            )

            mlflow.log_metrics({

                "cv_auc": cv_auc,

                "default_accuracy":
                    default_metrics["accuracy"],

                "baseline_accuracy":
                    float(baseline_accuracy)
            })


           
            # MLFLOW MODEL LOGGING
            

            
            SCRIPT_DIR = os.path.dirname(
                os.path.abspath(__file__)
            )

            FEATURE_FILE = os.path.join(
                SCRIPT_DIR,
                "feature_engineering.py"
            )

            mlflow.sklearn.log_model(
                sk_model=best_model,
                name="model",
                serialization_format="cloudpickle",
                code_paths=[FEATURE_FILE]
            )


    # MODEL COMPARISON


    print("\n" + "=" * 60)

    print("MODEL COMPARISON")

    print("=" * 60)

    comparison_data = []

    for model_name, result in results.items():

        scores = result["metrics"]

        comparison_data.append({

            "Model": model_name,

            "Accuracy": scores["accuracy"],

            "Precision": scores["precision"],

            "Recall": scores["recall"],

            "F1 Score": scores["f1_score"],

            "ROC-AUC": scores["auc"],

            "CV ROC-AUC": result["cv_auc"],

            "Threshold": result["threshold"]
        })

    comparison_df = pd.DataFrame(
        comparison_data
    )

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )


    # SELECT BEST MODEL
    

    print("\n[6] Selecting best model...")

    # Selection is based on training CV,
    # not held-out validation performance.

    best_model_name = max(
        results,
        key=lambda name: results[name]["cv_auc"]
    )

    best_model = fitted_models[
        best_model_name
    ]

    best_result = results[
        best_model_name
    ]

    print(f"Selected model: {best_model_name}")

    print(
        f"CV ROC-AUC: "
        f"{best_result['cv_auc']:.4f}"
    )


    
    # SAVE SELECTED MODEL
 

    print("\n[7] Saving selected model...")

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    joblib.dump(
        best_model,
        MODEL_FILE
    )

    print(f"Model saved: {MODEL_FILE}")


   
    # SAVE MODEL METADATA
   

    metadata = {

        "selected_model": best_model_name,

        "target_column": TARGET_COLUMN,

        "features": X.columns.tolist(),

        "engineered_features": engineered_features,

        "training_samples": len(X_train),

        "validation_samples": len(X_valid),

        "selection_metric": "roc_auc",

        "selection_method": "cross_validation",

        "cv_folds": CV_FOLDS,

        "threshold": best_result["threshold"],

        "cv_auc": best_result["cv_auc"],

        "models_evaluated": results,

        "selected_model_metrics":
            best_result["metrics"]
    }

    with open(
        METADATA_FILE,
        "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    comparison_df.to_csv(
        os.path.join(
            MODEL_DIR,
            "model_comparison.csv"
        ),
        index=False
    )

    print(f"Metadata saved: {METADATA_FILE}")


    
    # FINAL SUMMARY
  

    print("\n" + "=" * 60)

    print("PHASE 4 COMPLETE")

    print("=" * 60)

    print(f"\nSelected model: {best_model_name}")

    print(
        f"Threshold: "
        f"{best_result['threshold']:.2f}"
    )

    print("\nSelected model metrics:")

    for metric, value in best_result["metrics"].items():

        print(f"{metric:20s}: {value:.4f}")

    print("\nGenerated files:")

    print("models/credit_risk_model.pkl")

    print("models/model_metadata.json")

    print("models/model_comparison.csv")

    print("\nMLflow experiment:")

    print("Credit Risk Model Monitoring")

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
