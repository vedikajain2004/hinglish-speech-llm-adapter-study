"""Code to evaluate the predictions and gts stored on the disk"""

from src.utils import get_metrics
import os
import json
from pprint import pprint
import glob
if __name__ == "__main__":
    path_to_checkpoints_dir = "checkpoints"
    results = {}
    for model_dir in os.listdir(path_to_checkpoints_dir):
        
        if "artifacts" in model_dir:
            continue
        print("Processing model: ", model_dir)
        path_to_model_dir = os.path.join(path_to_checkpoints_dir, model_dir)
        # try to get predictions for blindtest_manifest, and test_manifest files
        for test_data_name in ["_blindtest_manifest", "_test_manifest"]:
            try:
                path_to_gt_file = glob.glob(path_to_model_dir + "/*" + test_data_name + "_ASR_gt")[0]
                path_to_pred_file = glob.glob(path_to_model_dir + "/*" + test_data_name + "_ASR_pred")[0]
            except:
                print(f"\n\nNo {test_data_name} files found for {model_dir}\n\n")
                continue

            if not os.path.exists(path_to_gt_file) or not os.path.exists(path_to_pred_file):
                continue
            word_mapping_file = "./mucs/inference/hin2engwords.txt"
            metrics = get_metrics(path_to_gt_file, path_to_pred_file, test_data_name[1:], word_mapping_file)
            results[model_dir] = {**results.get(model_dir, {}), **metrics}
    pprint(results)

    # save json file
    with open("./checkpoints/results.json", "w") as f:
        json.dump(results, f, indent=4)