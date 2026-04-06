import streamlit as st
import cv2
import tensorflow as tf
import numpy as np
import base64

# ✅ Load TFLite model
@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(model_path="model.tflite")
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_model()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Preprocessing
def process_images(image):
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    image = tf.image.per_image_standardization(image)
    image = tf.image.resize(image, (227, 227))
    return image

# Prediction
def predict_parking_occupancy(image):
    img = process_images(image)
    img = np.array(img, dtype=np.float32)
    img = np.expand_dims(img, axis=0)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    prediction = interpreter.get_tensor(output_details[0]['index'])

    return "Full" if prediction[0][0] < 0.5 else "Free"

# Background
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        return base64.b64encode(f.read()).decode()

def set_background(img_file):
    b64 = get_base64_of_bin_file(img_file)
    st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{b64}");
            background-size: cover;
            background-position: center;
        }}
        </style>
    """, unsafe_allow_html=True)

set_background('car.png')

# UI
st.title("🚗 Car Parking Occupancy Prediction")
st.markdown("### Upload image to check parking availability")

uploaded = st.file_uploader("Upload a parking image", type=['jpg', 'png'])

if uploaded:
    image = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
    st.image(image, channels='BGR')

    with st.spinner("Analyzing parking..."):
        try:
            status = predict_parking_occupancy(image)
            st.success(f"Parking Status: {status}")
        except Exception as e:
            st.error("Error processing image")