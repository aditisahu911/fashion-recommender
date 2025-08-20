import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm
import pickle
from PIL import Image
import os

# Load embeddings and filenames once
features_array = np.array(pickle.load(open('embeddings.pkl', 'rb')))
image_file_paths = pickle.load(open('images/filenames.pkl', 'rb'))

# Build model
base_resnet_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_resnet_model.trainable = False

full_model = tf.keras.Sequential([
    base_resnet_model,
    GlobalMaxPooling2D()
])

# Fit nearest neighbors model once
knn_model = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
knn_model.fit(features_array)

st.title('Fashion Image Similarity Recommender')

def extract_image_features(img_path, model):
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, 0)
    preprocessed_img = preprocess_input(expanded_img_array)
    features = model.predict(preprocessed_img).flatten()
    norm_features = features / norm(features)
    return norm_features

def save_uploaded_file(uploaded_file):
    uploads_dir = 'uploads'
    if not os.path.exists(uploads_dir):
        os.makedirs(uploads_dir)
    file_path = os.path.join(uploads_dir, uploaded_file.name)
    with open(file_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    return file_path

uploaded_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    try:
        saved_path = save_uploaded_file(uploaded_file)
        st.image(uploaded_file, caption='Uploaded Image', use_container_width=True)

        query_features = extract_image_features(saved_path, full_model)
        distances, indices = knn_model.kneighbors([query_features])

        st.subheader('Recommended Similar Images')

        cols = st.columns(5)
        for i, col in enumerate(cols):
            img_path = image_file_paths[indices[0][i+1]]  # skip first index (query image)
            img = Image.open(img_path)
            col.image(img, use_container_width=True)
    except Exception as e:
        st.error(f"Error processing the image: {str(e)}")
