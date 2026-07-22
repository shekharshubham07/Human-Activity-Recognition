import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import os

# Set page config for a widescreen layout and premium title
st.set_page_config(
    page_title="Human Activity Recognition (HAR) Dashboard",
    page_icon="🚶",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for modern premium dashboard look
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* Main container and font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Elegant Title Styling */
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        padding-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #64748b;
        margin-bottom: 2rem;
    }
    
    /* Card Container */
    .metric-card {
        background-color: #ffffff;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
        border: 1px solid #f1f5f9;
        margin-bottom: 1rem;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
    }
    
    /* Styling for dark-mode cards */
    .dark-card {
        background: linear-gradient(135deg, #1e1e38 0%, #151528 100%);
        color: #ffffff;
        border: 1px solid #2e2e50;
    }
    
    /* Highlight card for prediction */
    .prediction-card {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        color: #ffffff;
        border: none;
    }
    
    .prediction-title {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        opacity: 0.8;
        font-weight: 600;
    }
    
    .prediction-value {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 10px 0;
    }
    
    .confidence-label {
        font-size: 1.1rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.2);
        padding: 4px 12px;
        border-radius: 20px;
        display: inline-block;
    }
    
    /* Expanders styling */
    .streamlit-expanderHeader {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    
    /* Hide default streamlit hamburger menu and footer for clean look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# Helper function to load model and features
@st.cache_resource
def load_assets():
    model_path = 'har_model.pkl'
    feature_path = 'feature_names.pkl'
    samples_path = 'sample_test_data.csv'
    
    if not os.path.exists(model_path) or not os.path.exists(feature_path):
        st.error("Missing har_model.pkl or feature_names.pkl. Please run model training first.")
        return None, None, None
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(feature_path, 'rb') as f:
        feature_names = pickle.load(f)
        
    samples = None
    if os.path.exists(samples_path):
        samples = pd.read_csv(samples_path)
        
    return model, feature_names, samples

model, feature_names, samples = load_assets()

# Dictionary mapping for target labels
activity_labels = {
    0: "Walking",
    1: "Walking Upstairs",
    2: "Walking Downstairs",
    3: "Sitting",
    4: "Standing",
    5: "Laying"
}

activity_emojis = {
    "Walking": "🚶",
    "Walking Upstairs": "🧗",
    "Walking Downstairs": "🏃",
    "Sitting": "🪑",
    "Standing": "🧍",
    "Laying": "🛌"
}

activity_colors = {
    "Walking": "#3b82f6",          # blue
    "Walking Upstairs": "#06b6d4", # cyan
    "Walking Downstairs": "#0ea5e9",# light blue
    "Sitting": "#f59e0b",          # amber
    "Standing": "#f97316",         # orange
    "Laying": "#10b981"            # emerald
}

# Sidebar Content
with st.sidebar:
    if os.path.exists("logo.png"):
        st.image("logo.png", width=120)
    else:
        st.markdown("<h1 style='text-align: center; margin: 0;'>⌚</h1>", unsafe_allow_html=True)
    st.markdown("### **HAR Analytics Engine**")
    st.markdown("An AI-powered system that classifies physical activities based on smartphone accelerometer and gyroscope data.")
    
    st.markdown("---")
    
    # Navigation mode selection
    app_mode = st.radio(
        "Select Application Mode",
        ["Single Observation Predictor", "Batch CSV Predictor"],
        index=0
    )
    
    st.markdown("---")
    
    # Model details
    st.markdown("#### **Model Insights**")
    st.markdown("""
    - **Algorithm:** XGBoost Classifier
    - **Accuracy:** ~93.52% (Test Set)
    - **Macro F1-Score:** ~93.40%
    - **Features Used:** 54 Selected Features
    """)
    st.markdown("---")
    st.markdown("<p style='font-size: 0.8rem; color: #94a3b8;'>Streamlit HAR App v1.0.0</p>", unsafe_allow_html=True)


if model is None or feature_names is None:
    st.stop()

# Layout
st.markdown("<h1 class='main-title'>Human Activity Recognition</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Production-grade activity classifier using optimized smartphone sensor signals</p>", unsafe_allow_html=True)

# ----------------- SINGLE OBSERVATION PREDICTOR -----------------
if app_mode == "Single Observation Predictor":
    
    # Create columns
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### **Input Controls**")
        
        # Load Samples Selector
        input_type = st.radio(
            "Select Input Source",
            ["Preset Activity Profiles (Recommended)", "Manual Adjustment Mode"],
            index=0
        )
        
        # We will initialize state variables for features
        current_values = {}
        
        if input_type == "Preset Activity Profiles (Recommended)" and samples is not None:
            # Let user select one of the activities from the presets
            selected_preset_label = st.selectbox(
                "Choose Activity Profile Template",
                list(activity_labels.values()),
                index=0
            )
            
            # Select sample row for that activity
            activity_samples = samples[samples['activity'] == selected_preset_label.upper().replace(" ", "_")]
            
            if len(activity_samples) > 0:
                sample_index = st.selectbox(
                    "Select Sample Profile Record",
                    options=range(len(activity_samples)),
                    format_func=lambda x: f"Sample Record #{x+1}",
                    index=0
                )
                
                selected_row = activity_samples.iloc[sample_index]
                # Prepopulate feature values
                for col in feature_names:
                    current_values[col] = float(selected_row[col])
                
                st.success(f"Loaded '{selected_preset_label}' profile. You can tweak parameters below.")
            else:
                st.warning("No samples found. Defaulting to median values.")
                for col in feature_names:
                    current_values[col] = 0.0
        else:
            # Manual mode or no samples - populate with median/zeros
            for col in feature_names:
                current_values[col] = 0.0
                
        st.markdown("---")
        
        # Expander groups for features to make sliders visually clean
        st.markdown("#### **Signal Configurations**")
        
        gravity_cols = [c for c in feature_names if 'GravityAcc' in c or 'gravityMean' in c]
        angle_cols = [c for c in feature_names if 'angle' in c and c not in gravity_cols]
        gyro_cols = [c for c in feature_names if 'Gyro' in c]
        acc_cols = [c for c in feature_names if c not in gravity_cols and c not in angle_cols and c not in gyro_cols]
        
        # We store sliders values in session_state or directly update current_values
        with st.expander("📡 Gravity Sensor Signals", expanded=False):
            st.markdown("<p style='font-size:0.85rem;color:#64748b;'>Low-frequency gravity component signals</p>", unsafe_allow_html=True)
            for col in gravity_cols:
                current_values[col] = st.slider(
                    col, min_value=-1.0, max_value=1.0, value=current_values.get(col, 0.0), step=0.01, key=f"slide_{col}"
                )
                
        with st.expander("🏃 Body Acceleration Signals", expanded=False):
            st.markdown("<p style='font-size:0.85rem;color:#64748b;'>High-frequency body movement acceleration signals</p>", unsafe_allow_html=True)
            for col in acc_cols:
                current_values[col] = st.slider(
                    col, min_value=-1.0, max_value=1.0, value=current_values.get(col, 0.0), step=0.01, key=f"slide_{col}"
                )
                
        with st.expander("🔄 Gyroscope & Angular Signals", expanded=False):
            st.markdown("<p style='font-size:0.85rem;color:#64748b;'>Angular velocity signals measured by smartphone gyroscope</p>", unsafe_allow_html=True)
            for col in gyro_cols:
                current_values[col] = st.slider(
                    col, min_value=-1.0, max_value=1.0, value=current_values.get(col, 0.0), step=0.01, key=f"slide_{col}"
                )
                
        with st.expander("📐 Angles & Reference Features", expanded=False):
            st.markdown("<p style='font-size:0.85rem;color:#64748b;'>Derived vector angle features relative to gravity</p>", unsafe_allow_html=True)
            for col in angle_cols:
                current_values[col] = st.slider(
                    col, min_value=-1.0, max_value=1.0, value=current_values.get(col, 0.0), step=0.01, key=f"slide_{col}"
                )

    with col2:
        st.markdown("### **Real-time Prediction Results**")
        
        # Build input vector for prediction
        input_data = pd.DataFrame([[current_values[col] for col in feature_names]], columns=feature_names)
        
        # Run prediction
        pred_class = model.predict(input_data)[0]
        pred_probs = model.predict_proba(input_data)[0]
        
        predicted_activity = activity_labels[pred_class]
        confidence = pred_probs[pred_class] * 100
        
        # Display Prediction Card
        emoji = activity_emojis.get(predicted_activity, "🚶")
        color = activity_colors.get(predicted_activity, "#4f46e5")
        
        st.markdown(f"""
            <div style="background: linear-gradient(135deg, {color} 0%, #1e1b4b 100%); color: white; border-radius: 16px; padding: 30px; box-shadow: 0 10px 20px rgba(0,0,0,0.15); margin-bottom: 25px;">
                <p style="text-transform: uppercase; font-size: 0.85rem; letter-spacing: 0.15em; font-weight: 600; opacity: 0.8; margin-bottom: 5px;">Classified Activity</p>
                <div style="display: flex; align-items: center; gap: 15px; margin: 15px 0;">
                    <span style="font-size: 3.5rem;">{emoji}</span>
                    <span style="font-size: 2.6rem; font-weight: 800; line-height: 1.1;">{predicted_activity}</span>
                </div>
                <div style="margin-top: 15px;">
                    <span style="background: rgba(255, 255, 255, 0.2); padding: 6px 16px; border-radius: 20px; font-size: 1.1rem; font-weight: 600; letter-spacing: 0.02em;">
                        Confidence Score: {confidence:.2f}%
                    </span>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Probabilities chart using Plotly
        st.markdown("#### **Prediction Probabilities**")
        
        prob_df = pd.DataFrame({
            'Activity': list(activity_labels.values()),
            'Probability': pred_probs
        })
        # Sort values for nicer chart representation
        prob_df = prob_df.sort_values(by='Probability', ascending=True)
        
        # Color mapping array for the chart
        colors_mapped = [activity_colors.get(act, '#6366f1') for act in prob_df['Activity']]
        
        fig = go.Figure(go.Bar(
            x=prob_df['Probability'] * 100,
            y=prob_df['Activity'],
            orientation='h',
            marker_color=colors_mapped,
            text=[f"{v*100:.1f}%" for v in prob_df['Probability']],
            textposition='auto',
            textfont=dict(color='white', size=11, family='Inter')
        ))
        
        fig.update_layout(
            xaxis_title="Confidence Percentage (%)",
            yaxis_title=None,
            xaxis=dict(range=[0, 105], gridcolor='#f1f5f9'),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=340,
            margin=dict(l=0, r=0, t=10, b=0),
            font=dict(family='Inter', size=12)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Radar/Radar chart for physical signature representation
        st.markdown("#### **Physical Sensor Signature Profile**")
        st.markdown("<p style='font-size:0.9rem;color:#64748b;margin-bottom:15px;'>Comparison of selected sensor features showing signature patterns for current movement state.</p>", unsafe_allow_html=True)
        
        # Selected key features for visualization signature
        key_viz_features = {
            'tGravityAcc-min()-X_52': 'Gravity X (Min)',
            'tGravityAcc-mean()-Y_41': 'Gravity Y (Mean)',
            'tBodyAccMag-std()_201': 'Body Acc Magnitude (Std)',
            'tBodyGyroMag-entropy()_247': 'Gyro Magnitude Entropy',
            'tBodyGyro-sma()_135': 'Gyro SMA',
            'angle(Y,gravityMean)_559': 'Gravity Angle Y'
        }
        
        # Find if these features exist in the loaded 54 feature set
        available_viz = [f for f in key_viz_features.keys() if f in feature_names]
        
        if len(available_viz) >= 3:
            radar_labels = [key_viz_features[f] for f in available_viz]
            radar_values = [current_values[f] for f in available_viz]
            
            # Map normalized range [-1, 1] to positive scale [0, 2] for better radar visualization
            radar_values_positive = [v + 1.0 for v in radar_values]
            
            radar_fig = go.Figure()
            
            radar_fig.add_trace(go.Scatterpolar(
                r=radar_values_positive + [radar_values_positive[0]],
                theta=radar_labels + [radar_labels[0]],
                fill='toself',
                fillcolor=f"rgba({int(color[1:3], 16) if len(color) > 3 else 79}, {int(color[3:5], 16) if len(color) > 5 else 70}, {int(color[5:7], 16) if len(color) > 6 else 229}, 0.25)",
                line=dict(color=color, width=3),
                name='Current Sensor Profile'
            ))
            
            radar_fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 2.1],
                        showticklabels=False,
                        gridcolor='#e2e8f0'
                    ),
                    angularaxis=dict(
                        gridcolor='#e2e8f0'
                    )
                ),
                showlegend=False,
                height=320,
                margin=dict(l=50, r=50, t=30, b=30)
            )
            
            st.plotly_chart(radar_fig, use_container_width=True)

# ----------------- BATCH CSV PREDICTOR -----------------
else:
    st.markdown("### **Batch Inference Engine**")
    st.markdown("Upload a CSV file containing smartphone sensor measurements to predict multiple records at once.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### **Upload Instructions**")
        st.markdown("""
        1. Your CSV must contain the **54 specific sensor features** in the exact same format.
        2. Download the template below to see the required structure.
        """)
        
        # Download Sample Template Button
        if samples is not None:
            # Create a template by dropping activity columns
            template_df = samples.drop(columns=['activity', 'activity_code'])
            template_csv = template_df.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label="📥 Download CSV Template",
                data=template_csv,
                file_name="har_sensor_template.csv",
                mime="text/csv"
            )
            
        uploaded_file = st.file_uploader("Upload Sensor Readings CSV", type=["csv"])
        
    with col2:
        if uploaded_file is not None:
            try:
                # Read uploaded CSV
                df_upload = pd.read_csv(uploaded_file)
                
                # Check for Unnamed: 0 or index column and remove it
                if 'Unnamed: 0' in df_upload.columns:
                    df_upload = df_upload.drop(columns=['Unnamed: 0'])
                
                # Verify that all required features exist in the uploaded file
                missing_features = [col for col in feature_names if col not in df_upload.columns]
                
                if missing_features:
                    st.error(f"Missing {len(missing_features)} required columns! Make sure you use the template format.")
                    st.warning(f"Examples of missing features: {missing_features[:5]}")
                else:
                    # Select only the required columns and keep correct ordering
                    df_predict = df_upload[feature_names]
                    
                    # Make batch predictions
                    predictions = model.predict(df_predict)
                    pred_probabilities = model.predict_proba(df_predict)
                    
                    # Map predictions to label names
                    predicted_names = [activity_labels[p] for p in predictions]
                    max_probs = [probs[p] for p, probs in zip(predictions, pred_probabilities)]
                    
                    # Build results table
                    df_results = df_upload.copy()
                    df_results.insert(0, 'Predicted_Activity', predicted_names)
                    df_results.insert(1, 'Confidence', [f"{p*100:.2f}%" for p in max_probs])
                    
                    st.success(f"Successfully processed {len(df_predict)} observations!")
                    
                    # Highlight cards
                    st.markdown("#### **Prediction Distribution Summary**")
                    
                    dist_df = pd.DataFrame({'Activity': predicted_names}).value_counts().reset_index()
                    dist_df.columns = ['Activity', 'Count']
                    
                    # Plot distribution chart
                    fig_dist = px.bar(
                        dist_df,
                        x='Count',
                        y='Activity',
                        orientation='h',
                        color='Activity',
                        color_discrete_map=activity_colors,
                        text='Count',
                        title="Predicted Activities Distribution"
                    )
                    fig_dist.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        height=280,
                        margin=dict(l=0, r=0, t=40, b=0),
                        showlegend=False
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)
                    
                    # Download Results
                    results_csv = df_results.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Predictions CSV",
                        data=results_csv,
                        file_name="har_predictions_output.csv",
                        mime="text/csv"
                    )
                    
                    # View Preview Table
                    st.markdown("#### **Data Preview (Top 10 Predictions)**")
                    st.dataframe(df_results.head(10), use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error processing CSV file: {str(e)}")
        else:
            st.info("Waiting for CSV file upload... Use 'Preset Activity Profiles' mode above to try out real-time prediction.")
