"""
Embryo Viability Prediction Web App
====================================
Upload embryo images and get AI-powered viability predictions.

Performance:
- 40% recall on "good" embryos
- 77% recall on "not_good" embryos
- Best used as screening tool with human oversight
"""

import streamlit as st
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import joblib
import os
from io import BytesIO

# Page configuration
st.set_page_config(
    page_title="Embryo Viability Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
    }
    .danger-box {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# FEATURE EXTRACTION FUNCTIONS
# ============================================================================

def extract_embryo_features(img):
    """Extract morphological features from embryo image"""
    
    # Convert to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = (img * 255).astype(np.uint8)
    
    features = {}
    
    # 1. TEXTURE FEATURES
    features['std_dev'] = np.std(gray)
    features['mean_intensity'] = np.mean(gray)
    features['contrast'] = gray.max() - gray.min()
    
    # 2. EDGE FEATURES
    edges = cv2.Canny(gray, 50, 150)
    features['edge_density'] = np.sum(edges > 0) / edges.size
    
    # 3. ENTROPY
    hist = np.histogram(gray, bins=256)[0]
    hist = hist / (gray.size + 1e-10)
    features['entropy'] = -np.sum(hist * np.log2(hist + 1e-10))
    
    # 4. BLOB DETECTION
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    features['num_regions'] = len(contours)
    
    # 5. CIRCULARITY
    if len(contours) > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        features['circularity'] = 4 * np.pi * area / (perimeter ** 2 + 1e-10)
    else:
        features['circularity'] = 0
    
    # 6. GRADIENT FEATURES
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    features['gradient_magnitude'] = np.mean(np.sqrt(grad_x**2 + grad_y**2))
    
    return features


def preprocess_image(image, target_size=(224, 224)):
    """Preprocess uploaded image"""
    # Convert PIL to numpy
    img = np.array(image)
    
    # Convert to RGB if needed
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    
    # Resize
    img = cv2.resize(img, target_size)
    
    # Normalize
    img = img.astype('float32') / 255.0
    
    return img


# ============================================================================
# LOAD MODEL
# ============================================================================

@st.cache_resource
def load_model():
    """Load trained Random Forest model"""
    model_path = 'models/vision/embryo_classifier_smote_rf.pkl'
    
    if not os.path.exists(model_path):
        st.error(f"❌ Model not found at: {model_path}")
        st.info("Please train the model first using embryo_classifier_FINAL.ipynb")
        st.stop()
    
    model = joblib.load(model_path)
    return model


# ============================================================================
# PREDICTION FUNCTION
# ============================================================================

def predict_embryo(image, model, threshold=0.5):
    """Make prediction on embryo image"""
    
    # Preprocess
    img = preprocess_image(image)
    
    # Extract features
    features_dict = extract_embryo_features(img)
    features = np.array(list(features_dict.values())).reshape(1, -1)
    
    # Predict
    proba = model.predict_proba(features)[0]
    prediction = 'good' if proba[1] >= threshold else 'not_good'
    confidence = proba[1] if prediction == 'good' else proba[0]
    
    # Determine confidence level
    if confidence > 0.8:
        confidence_level = "High"
        confidence_color = "success"
    elif confidence > 0.6:
        confidence_level = "Medium"
        confidence_color = "warning"
    else:
        confidence_level = "Low"
        confidence_color = "danger"
    
    return {
        'prediction': prediction,
        'probability_good': proba[1],
        'probability_not_good': proba[0],
        'confidence': confidence,
        'confidence_level': confidence_level,
        'confidence_color': confidence_color,
        'features': features_dict
    }


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_probability_gauge(prob_good, prob_not_good):
    """Create probability gauge chart"""
    fig, ax = plt.subplots(figsize=(8, 4))
    
    categories = ['Not Good', 'Good']
    probabilities = [prob_not_good, prob_good]
    colors = ['#dc3545', '#28a745']
    
    bars = ax.barh(categories, probabilities, color=colors, alpha=0.7)
    
    # Add percentage labels
    for i, (bar, prob) in enumerate(zip(bars, probabilities)):
        width = bar.get_width()
        ax.text(width + 0.02, bar.get_y() + bar.get_height()/2, 
                f'{prob:.1%}', ha='left', va='center', fontweight='bold', fontsize=12)
    
    ax.set_xlim(0, 1)
    ax.set_xlabel('Probability', fontsize=12, fontweight='bold')
    ax.set_title('Prediction Confidence', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_feature_importance(features_dict, model):
    """Plot feature values and importance"""
    feature_names = list(features_dict.keys())
    feature_values = list(features_dict.values())
    
    # Normalize feature values for visualization
    feature_values_norm = (feature_values - np.min(feature_values)) / (np.max(feature_values) - np.min(feature_values) + 1e-10)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Feature values
    ax1.barh(feature_names, feature_values_norm, color='steelblue', alpha=0.7)
    ax1.set_xlabel('Normalized Value', fontsize=11, fontweight='bold')
    ax1.set_title('Extracted Feature Values', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Feature importance from model
    importance = model.feature_importances_
    ax2.barh(feature_names, importance, color='coral', alpha=0.7)
    ax2.set_xlabel('Importance', fontsize=11, fontweight='bold')
    ax2.set_title('Model Feature Importance', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    return fig


def get_recommendation(result):
    """Generate recommendation based on prediction"""
    pred = result['prediction']
    conf = result['confidence']
    prob_good = result['probability_good']
    
    if pred == 'not_good' and conf > 0.8:
        return {
            'action': '🚫 AUTO-REJECT',
            'message': 'High confidence that embryo is not viable. Can be safely rejected.',
            'color': 'danger',
            'next_step': 'Discard embryo and proceed to next sample.'
        }
    elif pred == 'good' and prob_good > 0.6:
        return {
            'action': '⚠️ HUMAN REVIEW REQUIRED',
            'message': 'Model predicts "good" but precision is only 23%. MANDATORY embryologist review needed.',
            'color': 'warning',
            'next_step': 'Send to senior embryologist for detailed manual assessment.'
        }
    elif pred == 'good':
        return {
            'action': '⚠️ UNCERTAIN - HUMAN REVIEW',
            'message': 'Low confidence prediction. Human expert assessment required.',
            'color': 'warning',
            'next_step': 'Manual evaluation by trained embryologist recommended.'
        }
    else:
        return {
            'action': '🔍 BORDERLINE - HUMAN REVIEW',
            'message': 'Model uncertain about classification. Requires expert judgment.',
            'color': 'warning',
            'next_step': 'Detailed microscopic examination by embryologist.'
        }


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.markdown('<h1 class="main-header">🧬 Embryo Viability AI Predictor</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style='text-align: center; color: #666; margin-bottom: 2rem;'>
        AI-powered screening tool for embryo viability assessment<br>
        <b>⚠️ For screening purposes only - Always requires human expert validation</b>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        threshold = st.slider(
            "Classification Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Probability threshold for 'good' classification"
        )
        
        st.markdown("---")
        
        st.header("📊 Model Performance")
        st.metric("Accuracy", "71.3%")
        st.metric("AUC-ROC", "0.58")
        st.metric("Recall (Good)", "40%")
        st.metric("Recall (Not Good)", "77%")
        
        st.markdown("---")
        
        st.header("ℹ️ About")
        st.info("""
        **Model:** Random Forest + SMOTE
        
        **Features Analyzed:**
        - Texture uniformity (entropy)
        - Pixel variance (std_dev)
        - Fragmentation (num_regions)
        - Contrast & brightness
        - Edge clarity
        - Circularity
        - Gradient smoothness
        
        **Use Case:**
        Screening tool to reduce embryologist workload by 40-60%.
        """)
        
        with st.expander("⚠️ Important Limitations"):
            st.warning("""
            - Only 40% of viable embryos detected
            - 23% precision for "good" predictions
            - Requires human validation for all "good" predictions
            - Not suitable as standalone classifier
            - Trained on limited dataset (15 positive samples)
            """)
    
    # Load model
    with st.spinner("Loading AI model..."):
        model = load_model()
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Embryo Image")
        
        uploaded_file = st.file_uploader(
            "Choose an embryo microscopy image",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear microscopy image of the embryo"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Predict button
            if st.button("🔮 Analyze Embryo", type="primary", use_container_width=True):
                with st.spinner("Analyzing image..."):
                    # Make prediction
                    result = predict_embryo(image, model, threshold)
                    
                    # Store in session state
                    st.session_state['result'] = result
                    st.session_state['image'] = image
    
    with col2:
        if 'result' in st.session_state:
            result = st.session_state['result']
            
            st.subheader("🎯 Prediction Results")
            
            # Main prediction
            if result['prediction'] == 'good':
                st.markdown(f"""
                <div class="success-box">
                    <h2 style='color: #28a745; margin: 0;'>✅ VIABLE ("Good")</h2>
                    <p style='margin: 0.5rem 0 0 0;'>Confidence: <b>{result['confidence']:.1%}</b> ({result['confidence_level']})</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="danger-box">
                    <h2 style='color: #dc3545; margin: 0;'>❌ NOT VIABLE ("Not Good")</h2>
                    <p style='margin: 0.5rem 0 0 0;'>Confidence: <b>{result['confidence']:.1%}</b> ({result['confidence_level']})</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Recommendation
            rec = get_recommendation(result)
            st.markdown(f"""
            <div class="{rec['color']}-box">
                <h3 style='margin: 0;'>{rec['action']}</h3>
                <p style='margin: 0.5rem 0;'>{rec['message']}</p>
                <p style='margin: 0; font-weight: bold;'>Next Step: {rec['next_step']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Probability metrics
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric(
                    "Probability: GOOD",
                    f"{result['probability_good']:.1%}",
                    delta=f"{result['probability_good'] - 0.5:.1%}",
                    delta_color="normal"
                )
            with col_b:
                st.metric(
                    "Probability: NOT GOOD",
                    f"{result['probability_not_good']:.1%}",
                    delta=f"{result['probability_not_good'] - 0.5:.1%}",
                    delta_color="inverse"
                )
    
    # Detailed analysis
    if 'result' in st.session_state:
        st.markdown("---")
        
        tab1, tab2, tab3 = st.tabs(["📊 Probability Analysis", "🔬 Feature Analysis", "📋 Detailed Report"])
        
        with tab1:
            st.subheader("Probability Distribution")
            fig = plot_probability_gauge(result['probability_good'], result['probability_not_good'])
            st.pyplot(fig)
            
            st.info("""
            **Interpretation:**
            - Values closer to 1.0 indicate higher confidence
            - Threshold (adjustable in sidebar) determines final classification
            - Consider human review for probabilities between 0.3-0.7
            """)
        
        with tab2:
            st.subheader("Morphological Features")
            fig = plot_feature_importance(result['features'], model)
            st.pyplot(fig)
            
            # Feature table
            st.subheader("Feature Values")
            feature_df = pd.DataFrame([result['features']]).T
            feature_df.columns = ['Value']
            feature_df.index.name = 'Feature'
            
            # Add descriptions
            descriptions = {
                'std_dev': 'Pixel intensity variance (higher = more fragmented)',
                'mean_intensity': 'Average brightness',
                'contrast': 'Brightness range',
                'edge_density': 'Proportion of edge pixels (clarity)',
                'entropy': 'Texture uniformity (lower = more uniform)',
                'num_regions': 'Number of detected regions (fragmentation)',
                'circularity': 'Shape roundness (1.0 = perfect circle)',
                'gradient_magnitude': 'Edge smoothness'
            }
            feature_df['Description'] = [descriptions[f] for f in feature_df.index]
            
            st.dataframe(feature_df, use_container_width=True)
        
        with tab3:
            st.subheader("Comprehensive Analysis Report")
            
            st.markdown(f"""
            ### Image Analysis Summary
            
            **Classification:** {result['prediction'].upper()}  
            **Confidence Level:** {result['confidence_level']} ({result['confidence']:.1%})  
            **Recommendation:** {rec['action']}
            
            ---
            
            ### Probability Scores
            - **Viable (Good):** {result['probability_good']:.3f} ({result['probability_good']:.1%})
            - **Not Viable (Not Good):** {result['probability_not_good']:.3f} ({result['probability_not_good']:.1%})
            
            ---
            
            ### Key Morphological Features
            """)
            
            for feature, value in result['features'].items():
                st.markdown(f"- **{feature}:** {value:.4f}")
            
            st.markdown(f"""
            ---
            
            ### Clinical Recommendation
            {rec['message']}
            
            **Next Step:** {rec['next_step']}
            
            ---
            
            ### Model Limitations
            - Trained on limited dataset (15 positive samples)
            - Precision for "good" predictions: 23% (requires human validation)
            - Best used as screening tool, not diagnostic tool
            - All classifications should be verified by trained embryologist
            
            ---
            
            ### Timestamp
            Analysis completed at: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
            """)
            
            # Download report
            if st.button("📥 Download Report as PDF", use_container_width=True):
                st.info("PDF export feature coming soon! For now, use browser print function.")


# ============================================================================
# RUN APP
# ============================================================================

if __name__ == "__main__":
    main()
