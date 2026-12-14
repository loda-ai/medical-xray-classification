# Health X-ray Pro: multi-class medical X-ray classification

Deep learning project that classifies medical X-ray images into nine classes covering
tuberculosis, pneumonia and knee osteoarthritis. It was built as a graduation project at the
Faculty of Artificial Intelligence, Kafr El-Sheikh University (class of 2026) by Khaled
Ibrahim and two teammates, supervised by Dr. Esraa Hassan.

This repository contains the notebook with the custom CNN experiments. The X-ray images are not
included here; the notebook expects the public datasets listed below.

## What the project does

- Loads three public X-ray datasets and preprocesses every image the same way: convert to
  grayscale, resize to 200x200 pixels, and scale pixel values to the 0-1 range.
- Merges them into one 9-class problem with 13,356 images in total.
- Trains three custom convolutional networks with TensorFlow/Keras:
  - a 4-class chest model (no tuberculosis, tuberculosis, normal, pneumonia)
  - a 5-class knee model (Kellgren-Lawrence grades 0 to 4)
  - a 9-class model trained on all three datasets together, which is the main model of the project
- Evaluates the models with confusion matrices and per-class precision, recall and F1.

## Data

| Dataset | Images used | Link |
| --- | --- | --- |
| Chest X-Ray Images (Pneumonia) | 5,856 (train, test and val folders) | https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia |
| Tuberculosis (TB) Chest X-ray Database | 4,200 | https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset |
| Digital Knee X-ray Images (MedicalExpert-I and MedicalExpert-II) | 3,300 | https://www.kaggle.com/datasets/orvile/digital-knee-x-ray-images |

The 13,356 images used by the 9-class model are the three sets above: 5,856 + 4,200 + 3,300.
The notebook also loads the Knee Osteoarthritis Dataset with Severity Grading
(https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity) in the
cells that display sample knee images.

None of the images are redistributed in this repository. Each dataset keeps its own license, so
check the dataset page before reusing the images in any form.

## Labels

The 9-class model uses these labels:

| Label | Meaning | Source |
| --- | --- | --- |
| 0 | Chest X-ray, no tuberculosis | TB Chest X-ray Database, Normal |
| 1 | Tuberculosis | TB Chest X-ray Database, Tuberculosis |
| 2 | Chest X-ray, normal | Chest X-Ray Images (Pneumonia), NORMAL |
| 3 | Pneumonia | Chest X-Ray Images (Pneumonia), PNEUMONIA |
| 4 | Knee, grade 0 (normal) | Digital Knee X-ray Images, 0Normal |
| 5 | Knee, grade 1 (doubtful) | Digital Knee X-ray Images, 1Doubtful |
| 6 | Knee, grade 2 (mild) | Digital Knee X-ray Images, 2Mild |
| 7 | Knee, grade 3 (moderate) | Digital Knee X-ray Images, 3Moderate |
| 8 | Knee, grade 4 (severe) | Digital Knee X-ray Images, 4Severe |

## Models and training

All three models are plain Keras `Sequential` convolutional networks with Adam, categorical
cross entropy and a softmax output layer.

- Chest model: three convolution and pooling blocks, a dense head and a 4-way softmax.
  80/20 train/test split, 10 epochs.
- Knee model: four convolution and pooling blocks, a dense head with dropout and a 5-way softmax.
  75/25 train/test split, 150 epochs.
- 9-class model: eight convolution layers with `he_normal` initialisation, batch normalisation
  and dropout in the dense head, 9-way softmax. 75/25 train/test split, 60 epochs.

Every split uses scikit-learn's `train_test_split` with `random_state=42`. Training was run on
Kaggle and Colab GPUs.

## Results

The project's reported results, including the comparison between the custom CNN, VGG-16 and
ResNet, are written up in the graduation thesis. The VGG-16 and ResNet runs were done outside
this notebook and their code is not part of this repository; what is published here is the
custom CNN work.

The confirmed result is VGG-16 at 94.48% test accuracy on the held-out test set, the best
result reported in the graduation project paper. No accuracy figure is quoted here for the
custom CNN or for ResNet, because those numbers are not confirmed.

## Repository contents

- `medical_xray_classification.ipynb`: the notebook with the data loading, preprocessing and
  the three CNN experiments. Saved outputs were removed before publishing, so the file is small
  and shows the code rather than a copy of the training logs.
- `requirements.txt`: the libraries the notebook imports.
- `.gitignore`: keeps checkpoints, model weights and dataset folders out of git.

## Running it

1. Download the datasets from the links above.
2. Update the dataset paths in the notebook. They currently point at `/kaggle/input/...`, which
   is where Kaggle mounts datasets.
3. `pip install -r requirements.txt`, then run the notebook.

The notebook is published as it was written during the project. Before publishing, a review pass
fixed a few bugs that stopped it running top to bottom: a `np.concatenate` call missing its
tuple, two cells using `x_train`/`x_test` where the variables are `X_train`/`X_test`, the chest
model's input shape (224 vs the 200x200 images), and the class labels on the dataset count plot.
Those changes are listed in the first commit. The dataset paths still need to be updated for a
new machine.

## How this was built

Development was AI-assisted. AI coding assistants were used to speed up writing and debugging
the code. The team chose the models and the preprocessing, ran the training, compared and
interpreted the results, and wrote the thesis.

## Limitations

- This is a research and learning project, not a medical device. It makes no diagnostic claim
  and is not meant for clinical use.
- The chest images come from two different datasets, and their "normal" cases are kept as two
  separate labels (0 and 2), so the 9-class setup has two labels for the same condition.
- Class sizes are uneven, and the knee grades are the smallest group.
- The three datasets differ in source, equipment and image quality, which limits how well one
  merged model generalises.

## Author and team

Author: Khaled Ibrahim, Faculty of Artificial Intelligence, Kafr El-Sheikh University, class of
2026. Built with two teammates. Supervisor: Dr. Esraa Hassan. The graduation thesis lists
the full author list.

## License

There is no license file yet. Until one is added, the code is under default copyright. The
datasets keep their own licenses.
