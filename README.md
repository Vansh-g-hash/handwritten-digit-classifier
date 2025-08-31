# ✍️ Handwritten Digit Classifier

A deep learning web app that predicts handwritten digits (0–9) using a **Convolutional Neural Network (CNN)** trained on the MNIST dataset.

🌐 Live Demo: [Handwritten Digit Classifier](https://handwritten-digit-classifier-vansh-g-hash.streamlit.app)  
💻 GitHub Repo: [vansh-g-hash/handwritten-digit-classifier](https://github.com/vansh-g-hash/handwritten-digit-classifier)

## 🚀 Features
- Upload an image of a handwritten digit
- Model predicts the digit with a confidence score
- Probability distribution visualized with a bar chart
- Built for deployment with Streamlit

## 🛠️ Tech Stack
- Python, TensorFlow/Keras
- Streamlit
- NumPy, Pillow
- Joblib (for saving labels)

## ▶️ Run Locally
```bash
pip install -r requirements.txt
python model.py        # Train & save model
streamlit run app.py   # Launch app
