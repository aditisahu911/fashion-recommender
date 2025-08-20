import tensorflow as tf
import numpy as np
from numpy.linalg import norm
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tqdm import tqdm
import os
import pickle

# Load base ResNet50 model
base_resnet_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_resnet_model.trainable = False

# Wrap in Sequential model with GlobalMaxPooling2D
full_model = tf.keras.Sequential([
    base_resnet_model,
    GlobalMaxPooling2D()
])

def extract_image_features(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, 0)
    preprocessed_img = preprocess_input(expanded_img_array)
    result = model.predict(preprocessed_img).flatten()
    normalized_result = result / norm(result)
    return normalized_result

# Filter to include only images with valid extensions
image_file_paths = [
    os.path.join('images', f)
    for f in os.listdir('images')
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
]

extracted_features = []
for img_file in tqdm(image_file_paths):
    extracted_features.append(extract_image_features(img_file, full_model))

# Save embeddings.pkl and filenames.pkl in project root directory
with open('embeddings.pkl', 'wb') as f:
    pickle.dump(extracted_features, f)

with open('filenames.pkl', 'wb') as f:
    pickle.dump(image_file_paths, f)
