import streamlit as st
import numpy as np
import pickle, json, os
from PIL import Image
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.applications.efficientnet import preprocess_input
from sklearn.metrics.pairwise import euclidean_distances

st.set_page_config(page_title="KhetSevak - Unsupervised Paddy Disease Detector", layout="centered")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model_data.pkl")


# ---------------------------
# Load all saved model files
# ---------------------------
@st.cache_resource
def load_model_files():
    with open(MODEL_PATH, "rb") as f:
        md = pickle.load(f)

    # Support two possible saved formats:
    # 1) exporter saved raw arrays: keys like 'scaler_mean', 'pca_components', etc.
    # 2) exporter saved sklearn objects: keys 'scaler' (StandardScaler), 'pca' (PCA)
    if all(k in md for k in ("scaler_mean", "scaler_scale", "pca_components", "pca_mean")):
        scaler_mean = np.array(md["scaler_mean"])
        scaler_scale = np.array(md["scaler_scale"])
        pca_components = np.array(md["pca_components"])
        pca_mean = np.array(md["pca_mean"])
        training_features_pca = np.array(md["training_features_pca"])
        training_labels = np.array(md["training_labels"])
        cluster_mapping = md["cluster_mapping"]
    elif "scaler" in md and "pca" in md:
        scaler_obj = md["scaler"]
        pca_obj = md["pca"]
        scaler_mean = np.array(getattr(scaler_obj, "mean_", getattr(scaler_obj, "mean", None)))
        scaler_scale = np.array(getattr(scaler_obj, "scale_", getattr(scaler_obj, "scale", None)))
        pca_components = np.array(pca_obj.components_)
        pca_mean = np.array(pca_obj.mean_)
        training_features_pca = np.array(md["training_features_pca"])
        training_labels = np.array(md["training_labels"])
        cluster_mapping = md.get("cluster_mapping", {})
    else:
        raise KeyError(f"Unrecognized model_data.pkl format. Keys: {list(md.keys())}")

    return {
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "pca_components": pca_components,
        "pca_mean": pca_mean,
        "training_features_pca": training_features_pca,
        "training_labels": training_labels,
        "cluster_mapping": cluster_mapping
    }


model_data = load_model_files()


# ---------------------------
# Load EfficientNet Encoder
# ---------------------------
@st.cache_resource
def load_encoder():
    encoder = EfficientNetB4(weights="imagenet", include_top=False, pooling="avg")
    return encoder


encoder = load_encoder()


# ---------------------------
# Preprocess Image
# ---------------------------
def preprocess_image(img):
    img = img.convert("RGB")
    img = img.resize((224, 224))
    arr = np.array(img).astype(np.float32)
    arr = np.expand_dims(arr, 0)
    arr = preprocess_input(arr)
    return arr


# ---------------------------
# Predict Disease
# ---------------------------
def predict_disease(img):
    arr = preprocess_image(img)

    # Deep features
    features = encoder.predict(arr, verbose=0).flatten().reshape(1, -1)

    # Scaling
    scaled = (features - model_data["scaler_mean"]) / model_data["scaler_scale"]

    # PCA
    centered = scaled - model_data["pca_mean"]
    feat_pca = np.dot(centered, model_data["pca_components"].T)

    # Nearest Neighbor
    distances = euclidean_distances(feat_pca, model_data["training_features_pca"])[0]
    nearest_idx = np.argmin(distances)

    cluster_id = int(model_data["training_labels"][nearest_idx])
    disease_name = model_data["cluster_mapping"].get(cluster_id, "Unknown")

    return disease_name, distances[nearest_idx]


# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🌾 KhetSevak - Unsupervised Paddy Disease Detector")
st.write("Upload a leaf image to detect the disease using unsupervised learning.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    # `use_column_width` is deprecated; use `width` instead.
    # Set width to a reasonable default (adjust if you prefer a different size).
    st.image(img, caption="Uploaded Image", width=700)

    if st.button("Predict"):
        with st.spinner("Analyzing image..."):
            disease, dist = predict_disease(img)

        st.success(f"**Predicted Disease: {disease}**")
        st.write(f"Nearest Sample Distance: `{dist:.3f}`")


st.markdown("---")
st.caption("Model: EfficientNetB4 + PCA + Nearest Neighbor (Unsupervised Clustering)")
