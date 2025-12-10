import os
import numpy as np
import streamlit as st
import tensorflow as tf
import joblib

from tensorflow.keras.applications.efficientnet import preprocess_input as _pre
from tensorflow.keras import layers
from tensorflow.keras.utils import register_keras_serializable



# 1. KERAS-COMPATIBLE PREPROCESS + META BRANCH

@register_keras_serializable(package="Biomass")
def ef_pre(x):
    """EfficientNet preprocessing used in training."""
    return _pre(x)


@register_keras_serializable(package="Biomass")
def build_meta_branch(ndvi_in, height_in, state_id_in, species_id_in,
                      num_states, num_species):
    """Tabular metadata branch used in the training model."""
    # Embeddings
    state_emb = layers.Embedding(num_states, 4)(state_id_in)
    species_emb = layers.Embedding(num_species, 6)(species_id_in)

    # Flatten embedding dimensions
    state_emb = layers.Reshape((4,))(state_emb)
    species_emb = layers.Reshape((6,))(species_emb)

    # Concatenate numeric + embedded categorical
    meta = layers.Concatenate()([ndvi_in, height_in, state_emb, species_emb])

    # Dense + Dropout
    meta = layers.Dense(64, activation="relu")(meta)
    meta = layers.Dropout(0.2)(meta)
    return meta


# Display-friendly names (what the user sees)
TARGET_DISPLAY_NAMES = [
    "Dry Clover (g)",
    "Dry Dead (g)",
    "Dry Green (g)",
    "Dry Total (g)",
    "GDM (g)",
]


# 2. CACHED LOADERS (MODEL, PREPROCESSORS, TARGET STATS)

LAMBDA_R2 = 0.1  # global constant for how much we weight the R² term


def weighted_r2_metric(y_true, y_pred, weights=None):
    """Computes weighted R² across multiple regression targets."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Number of targets (5 in your case)
    num_targets = tf.shape(y_true)[1]

    if weights is None:
        weights = tf.ones(num_targets, dtype=tf.float32) / tf.cast(num_targets, tf.float32)
    else:
        weights = tf.constant(weights, dtype=tf.float32)

    # SSE and TSS per target
    sse = tf.reduce_sum(tf.square(y_true - y_pred), axis=0)
    y_mean = tf.reduce_mean(y_true, axis=0)
    tss = tf.reduce_sum(tf.square(y_true - y_mean), axis=0)

    eps = 1e-6
    r2 = 1.0 - sse / (tss + eps)

    weighted_r2 = tf.reduce_sum(r2 * weights)
    return weighted_r2


def weighted_r2_metric_fixed(y_true, y_pred):
    """Wrapper around weighted_r2_metric with fixed equal weights."""
    return weighted_r2_metric(y_true, y_pred, weights=[0.2] * 5)


def hybrid_mae_r2_loss(y_true, y_pred):
    """Hybrid loss: MAE - LAMBDA_R2 * weighted R²."""
    mae = tf.reduce_mean(tf.abs(y_true - y_pred))
    r2 = weighted_r2_metric_fixed(y_true, y_pred)
    return mae - LAMBDA_R2 * r2


def destandardize_targets(y_pred_std, means, stds):
    """Inverse of standardization: y = y_std * std + mean."""
    return y_pred_std * stds + means


@st.cache_resource
def load_model():
    model_path = "biomass_b4_multimodal_b4_best.keras"  # your best model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "ef_pre": ef_pre,
            "build_meta_branch": build_meta_branch,
            "hybrid_mae_r2_loss": hybrid_mae_r2_loss,
            "weighted_r2_metric_fixed": weighted_r2_metric_fixed,
            "weighted_r2_metric": weighted_r2_metric,
        },
        compile=False  # inference only
    )
    return model


@st.cache_resource
def load_preprocessors():
    """Loads category indices and numeric scaler from disk.

    Returns:
        tuple:
            - state_index (pd.Index)
            - species_index (pd.Index)
            - numeric_scaler (StandardScaler)
    """
    state_index_path = "state_index.pkl"
    species_index_path = "species_index.pkl"
    scaler_path = "numeric_scaler.pkl"

    if not os.path.exists(state_index_path):
        raise FileNotFoundError(f"Missing: {state_index_path}")
    if not os.path.exists(species_index_path):
        raise FileNotFoundError(f"Missing: {species_index_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Missing: {scaler_path}")

    state_index = joblib.load(state_index_path)       # pd.Index
    species_index = joblib.load(species_index_path)   # pd.Index
    numeric_scaler = joblib.load(scaler_path)         # StandardScaler

    return state_index, species_index, numeric_scaler


@st.cache_resource
def load_target_stats():
    """Loads target means/stds for destandardization."""
    stats_path = "target_stats.npz"
    if not os.path.exists(stats_path):
        raise FileNotFoundError(f"Missing: {stats_path}")

    stats = np.load(stats_path)
    y_means = stats["means"]       # (5,)
    y_stds = stats["stds"]         # (5,)
    target_internal_names = stats["target_names"]  # e.g. ["Dry_Clover_g", ...]

    return y_means, y_stds, target_internal_names


# 3. OOP WRAPPER FOR THE APP

class BiomassPredictorApp:
    """Encapsulates model loading, preprocessing, prediction and UI."""

    def __init__(self):
        self.model = load_model()
        (self.state_index,
         self.species_index,
         self.numeric_scaler) = load_preprocessors()
        (self.y_means,
         self.y_stds,
         self.target_internal_names) = load_target_stats()

    #  Core logic helpers
    def preprocess_image(self, uploaded_file):
        """Resize image to match model's image input and make a batch."""
        # model.input_shape[0] is like (None, H, W, 3) for the image input
        img_h, img_w = self.model.input_shape[0][1:3]

        img = tf.keras.utils.load_img(uploaded_file, target_size=(img_h, img_w))
        img = tf.keras.utils.img_to_array(img).astype("float32")
        # IMPORTANT: do NOT call ef_pre here; the model already has preprocessing
        img = np.expand_dims(img, axis=0)
        return img

    def preprocess_metadata(self, ndvi, height, state_label, species_label):
        """Scales numeric metadata and encodes categorical features."""
        # Scale numeric [NDVI, Height]
        numeric = np.array([[ndvi, height]], dtype=np.float32)
        numeric_scaled = self.numeric_scaler.transform(numeric)
        ndvi_scaled = numeric_scaled[:, [0]]     # (1,1)
        height_scaled = numeric_scaled[:, [1]]   # (1,1)

        # Map label → integer id using the original factorize order
        state_id = int(self.state_index.get_loc(state_label))
        species_id = int(self.species_index.get_loc(species_label))

        state_id = np.array([state_id], dtype=np.int32)
        species_id = np.array([species_id], dtype=np.int32)

        return ndvi_scaled, height_scaled, state_id, species_id

    def destandardize_targets(self, y_std):
        """Converts standardized targets back to real gram values."""
        y_std = np.asarray(y_std)
        return y_std * self.y_stds + self.y_means

    def predict(self, img_batch, ndvi_scaled, height_scaled, state_id, species_id):
        """Runs the model and returns real-valued predictions in grams."""
        # Model expects [image, ndvi, height, state_id, species_id]
        y_pred_std = self.model.predict(
            [img_batch, ndvi_scaled, height_scaled, state_id, species_id],
            verbose=0
        )  # (1, 5)

        y_pred = self.destandardize_targets(y_pred_std)[0]  # (5,)
        return y_pred

    # Streamlit UI
    def run(self):
        """Builds and executes the Streamlit UI."""
        st.title("🌱 Multimodal EfficientNetB4 Biomass Predictor")
        st.write(
            "Upload a pasture image and provide metadata to predict dry/wet biomass targets."
        )

        # Sidebar: info
        with st.sidebar:
            st.header("Model Info")
            st.write("• Backbone: EfficientNetB4 (image branch)")
            st.write("• Metadata: NDVI, Height, State, Species")
            st.write("• Output: 5 biomass targets (grams)")
            st.write(
                "• Targets were standardized during training and are "
                "destandardized here for human-readable outputs."
            )

            st.subheader("Targets (internal)")
            for name in self.target_internal_names:
                st.write(f"- {name}")

        # Main inputs
        uploaded_image = st.file_uploader(
            "Upload field sample image:",
            type=["jpg", "jpeg", "png"]
        )

        col1, col2 = st.columns(2)

        # Numeric inputs: NDVI + height
        with col1:
            ndvi = st.number_input(
                "NDVI (0–1)",
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                value=0.5
            )
            height = st.number_input(
                "Average Height (cm)",
                min_value=0.0,
                step=0.1,
                value=10.0
            )

        # Categorical inputs: State + Species, from saved indices
        with col2:
            state_options = list(self.state_index.values)
            species_options = list(self.species_index.values)

            state_label = st.selectbox("State", state_options)
            species_label = st.selectbox("Species", species_options)

        # Prediction button
        if uploaded_image and st.button("Predict Biomass"):
            with st.spinner("Running model..."):
                # 1) Preprocess image
                img_batch = self.preprocess_image(uploaded_image)

                # 2) Preprocess metadata
                (ndvi_scaled,
                 height_scaled,
                 state_id,
                 species_id) = self.preprocess_metadata(
                    ndvi, height, state_label, species_label
                )

                # 3) Predict
                y_pred = self.predict(
                    img_batch,
                    ndvi_scaled,
                    height_scaled,
                    state_id,
                    species_id
                )

            st.success("Prediction complete!")

            # --- Outputs ---
            st.subheader("Biomass Predictions (grams)")
            for display_name, value in zip(TARGET_DISPLAY_NAMES, y_pred):
                st.write(f"**{display_name}:** {value:.2f} g")

            st.image(
                uploaded_image,
                caption=f"Sample: {state_label}, {species_label}",
                use_column_width=True
            )


# 4. ENTRY POINT
if __name__ == "__main__":
    app = BiomassPredictorApp()
    app.run()
