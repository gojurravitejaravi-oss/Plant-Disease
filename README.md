# 🌱 Plant Disease Detector

A Streamlit app that classifies leaf images into 38 plant and condition classes.

🔗 **Live Demo:** [Vercel](https://plant-disease-swart-ten.vercel.app/) · [Streamlit](https://plant-disease-xbg5aptesufaeox4mnwxxh.streamlit.app/)

## 🧠 Model
- MobileNetV2, input 128 x 128 RGB
- Fine-tuned on a sample of [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) plus [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) field photos

## 📊 Results

| Test set | Images | Previous model | Current model |
|---|---|---|---|
| PlantDoc test (field photos) | 236 | 16.1% | 46.2% |
| PlantDoc test, top 3 | 236 | 38.1% | 73.3% |
| PlantVillage sample (plain background) | 1140 | 91.1% | 89.3% |

The PlantVillage sample may overlap the data used to train the original model.
PlantDoc test images cover only some of the 38 classes.

## 🧪 Sample Test: 5 of 8 Correct
Current model, run offline on the same preprocessing as the app. This is a small demo, not an accuracy measure.

| # | True label | Model prediction | Confidence | Result |
|---|---|---|---|---|
| 1 | Tomato healthy | Tomato healthy | 98.3% | ✅ |
| 2 | Potato healthy | Potato healthy | 99.5% | ✅ |
| 3 | Corn common rust | Corn common rust | 72.4% | ✅ |
| 4 | Tomato late blight (field) | Tomato late blight | 72.1% | ✅ |
| 5 | Strawberry healthy | Strawberry healthy | 98.9% | ✅ |
| 6 | Tomato late blight (plain) | Potato late blight | 64.2% | ❌ shown as unsure |
| 7 | Apple scab | Apple healthy | 49.7% | ❌ shown as unsure |
| 8 | Grape black rot | Apple cedar apple rust | 39.7% | ❌ shown as unsure |

### Correct predictions
| Tomato healthy (98.3%) | Potato healthy (99.5%) | Tomato late blight (72.1%) |
|---|---|---|
| <img src="results/tomato_healthy.jpg" width="220"> | <img src="results/potato_healthy.jpg" width="220"> | <img src="results/tomato_late_blight.jpg" width="220"> |

Sample images are from [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset).

## ⚠️ Limitations
- Accuracy on real field photos is low. Do not rely on it for treatment decisions.
- Results below 70% confidence are shown as unsure.
- Only the 38 trained classes are recognised.

## 🛠️ Tech Stack
Python · TensorFlow / Keras · Streamlit · NumPy · Pillow

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run plant.py
```

## 👤 Author
[gojurravitejaravi-oss](https://github.com/gojurravitejaravi-oss)
