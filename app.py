import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
from PIL import Image

# Load model and labels
model = tf.keras.models.load_model("digit_model.h5")
labels = joblib.load("labels.pkl")

st.title("✍️ Handwritten Digit Classifier")
st.write("Upload an image of a digit (0–9), and the model will predict it.")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")  # grayscale
    image = image.resize((28,28))
    st.image(image, caption="Uploaded Digit", use_column_width=False)
    
    # Preprocess image
    img_array = np.array(image).reshape(1,28,28,1).astype("float32") / 255.0
    
    # Predict
    prediction = model.predict(img_array)
    predicted_label = labels[np.argmax(prediction)]
    confidence = np.max(prediction)
    
    st.success(f"Predicted Digit: {predicted_label} (Confidence: {confidence*100:.2f}%)")
    
    st.bar_chart(prediction[0])
