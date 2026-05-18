import numpy as np
from pathlib import Path
from .run_artifacts import RunArtifacts


def load_prediction_examples(model_dir):
    artifacts = RunArtifacts(model_dir)
    return artifacts.load_prediction_examples()


def load_model(model_dir):
    artifacts = RunArtifacts(model_dir)
    return artifacts.load_model()


def predict_with_examples(model, examples_data, return_input=False):
    examples = examples_data.examples
    X_examples = np.array(examples)
    
    predictions = model.predict(X_examples)
    
    result = {
        "model_type": examples_data.task_type,
        "num_samples": len(examples),
        "predictions": predictions.tolist(),
        "input_examples": examples,
        "feature_names": examples_data.feature_names
    }
    
    if hasattr(model, 'predict_proba') and examples_data.task_type == 'classification':
        probabilities = model.predict_proba(X_examples)
        result["confidence"] = {
            "probabilities": probabilities.tolist(),
            "max_probability": np.max(probabilities, axis=1).tolist(),
            "classes": model.classes_.tolist() if hasattr(model, 'classes_') else None
        }
    
    if return_input:
        return result, X_examples
    return result


def print_prediction_result(result):
    print("=" * 60)
    print(f"Model Type: {result['model_type']}")
    print(f"Number of Samples: {result['num_samples']}")
    if "feature_names" in result:
        print(f"Features: {', '.join(result['feature_names'])}")
    print("-" * 60)
    
    for i, (example, pred) in enumerate(zip(result["input_examples"], result["predictions"])):
        print(f"Sample {i + 1}:")
        if "feature_names" in result:
            feature_str = ", ".join([
                f"{name}={val:.3f}" 
                for name, val in zip(result["feature_names"], example)
            ])
            print(f"  Input: [{feature_str}]")
        else:
            print(f"  Input: {[round(v, 4) for v in example]}")
        print(f"  Prediction: {pred}")
        if "confidence" in result:
            conf = result["confidence"]
            max_prob = conf["max_probability"][i]
            print(f"  Confidence: {max_prob:.4f}")
    print("=" * 60)
