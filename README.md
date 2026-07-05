# Gender Prediction with ArcFace and RBF SVM

This project uses ArcFace facial embeddings with an RBF kernel Support Vector Machine (SVM) to predict gender from an input image.

## Files

- `train_rbf_svm.py` — trains the SVM model on precomputed ArcFace embeddings.
- `inference.py` — loads the trained model and predicts gender for a supplied image.
- `arcface_embeddings_tta.npy` — precomputed ArcFace embeddings used for training.
- `gender_labels_tta.npy` — gender labels corresponding to the embeddings.
- `final-gender.ipynb` — notebook version of the workflow.

## Requirements

Install the required Python packages:

```bash
pip install numpy opencv-python joblib scikit-learn insightface
```

## Training

Run the training script to train and save the model:

```bash
python train_rbf_svm.py
```

This will:
- load the embedding and label arrays,
- split the data into train/test sets,
- train an RBF SVM classifier,
- evaluate the model,
- save the trained model as `gender_rbf_arcface.pkl`.

## Inference

Run the inference script and enter the path to an image when prompted:

```bash
python inference.py
```

The script will:
- detect and align the largest face in the image,
- extract ArcFace features,
- run the trained SVM model,
- display the predicted gender with confidence information.

## Notes

- The model expects a face to be present in the input image.
- The inference script uses InsightFace and OpenCV, so a working Python environment with the required dependencies is necessary.
- The output label is shown as either `Male` or `Female`.
