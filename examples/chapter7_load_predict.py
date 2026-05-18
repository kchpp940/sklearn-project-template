import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from utils import RunArtifacts


def find_latest_model_dir(base_dir="saved/Classification"):
    base_path = Path(base_dir)
    if not base_path.exists():
        return None
    
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if not subdirs:
        return None
    
    subdirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    return subdirs[0]


def main():
    model_dir = find_latest_model_dir()
    
    if model_dir is None:
        print(f"Model directory not found in saved/Classification")
        print("Please train a model first using: python main.py -c configs/config_classification.json")
        return
    
    print(f"Using model from: {model_dir}")
    
    artifacts = RunArtifacts(model_dir)
    
    print("\nChapter 7: Batch Prediction with Metadata Validation")
    print("=" * 60)
    
    schema = artifacts.load_data_schema()
    print(f"Task Type: {schema.task_type}")
    print(f"Number of Features: {schema.num_features}")
    print(f"Feature Names: {schema.feature_names}")
    
    examples = artifacts.load_prediction_examples()
    print(f"Number of Pre-generated Examples: {examples.num_samples}")
    print("-" * 60)
    
    model = artifacts.load_model()
    result = artifacts.predict_with_examples(model)
    
    print("\nPrediction Results:")
    print("-" * 60)
    for i, (example, pred) in enumerate(zip(result["input_examples"], result["predictions"])):
        feature_str = ", ".join([
            f"{name}={val:.3f}" 
            for name, val in zip(result["feature_names"], example)
        ])
        print(f"Sample {i + 1}: [{feature_str}] => Class {pred}")
    
    if "confidence" in result:
        print("\nConfidence Analysis:")
        for i, max_prob in enumerate(result["confidence"]["max_probability"]):
            print(f"Sample {i + 1}: {max_prob:.2%} confidence")
    
    output_path = Path("output/chapter7_result.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=4)
    print(f"\nResults saved to: {output_path}")
    
    return result


if __name__ == "__main__":
    main()
