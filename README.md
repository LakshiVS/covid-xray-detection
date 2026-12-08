# Detecting COVID-19 from Chest X-Rays

Two image classifiers for chest X-rays, plus a Flask web app where a signed-in user uploads an X-ray and gets a predicted class.

<p align="center">
  <img src="assets/sample_xrays.png" alt="Sample chest X-rays from the training set with their labels" width="80%">
</p>

## Results

| Model | Task | Data | Validation accuracy |
| --- | --- | --- | --- |
| VGG16 transfer learning | COVID vs. normal | 288 training images, 60 validation images | 98.3% |
| Custom CNN | COVID, lung opacity, normal, viral pneumonia | 14,818 training images, 6,347 validation images | 82.0% |

<p align="center">
  <img src="assets/training_accuracy.png" alt="Training and validation accuracy of the VGG16 model over 25 epochs" width="60%">
</p>

**How to read these numbers**

- The VGG16 result comes from a validation set of only 60 images, so it is a promising signal and not a clinical-grade estimate.
- The four-class CNN is the harder and more realistic task. It uses the public [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).
- The per-class precision and recall tables in the notebooks were computed against a shuffled data generator, so their rows do not line up with the predictions. The accuracy figures above come from Keras evaluation and are the ones to trust. Recomputing the confusion matrix with `shuffle=False` is the next fix.

This is a student project and is not a diagnostic tool.

## How it works

**VGG16 binary classifier** ([notebook](notebooks/vgg16_binary_classifier.ipynb))
- ImageNet-pretrained VGG16 with the convolutional base frozen; only a small classification head is trained (443,626 of 15.2M parameters).
- Images resized to 331×331, with horizontal and vertical flips for augmentation.
- Adam optimizer, categorical cross-entropy, early stopping, 25 epochs.

**Four-class CNN** ([notebook](notebooks/cnn_four_class_classifier.ipynb))
- A compact convolutional network trained from scratch on 64×64 images.
- Zoom and horizontal-flip augmentation, 70/30 train/validation split, 10 epochs.
- This is the model the web app loads.

**Web app** ([`webapp/`](webapp))
- Flask with user registration and login (Flask-Login, bcrypt password hashing, SQLite through SQLAlchemy).
- An upload page that resizes the X-ray, runs the CNN and shows the predicted class.

## Repository layout

```
notebooks/
  vgg16_binary_classifier.ipynb      # transfer-learning model
  cnn_four_class_classifier.ipynb    # model used by the web app
webapp/
  run.py                             # entry point
  requirements.txt
  detection/                         # Flask package: routes, forms, models, templates, static
assets/                              # figures used in this README
```

## Running the web app

The trained weights are not stored in this repository. Train the four-class notebook first; it saves `xrayprediction.h5`.

```bash
cd webapp
pip install -r requirements.txt
# copy xrayprediction.h5 into this folder
python run.py
```

Then open http://127.0.0.1:5000. Set a `SECRET_KEY` environment variable to keep sessions across restarts. Some images and videos used by the page templates are also not included, so those spots will show as missing.

## Credits

Built together with [Karthik R](https://github.com/karthikr-0706), who worked on the four-class model and web app with me.

## Tech stack

Python · TensorFlow/Keras · scikit-learn · Flask · SQLAlchemy · Bootstrap
