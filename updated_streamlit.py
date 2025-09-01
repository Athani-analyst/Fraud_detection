# Healthcare Provider Fraud Detection - Streamlit Web Application
# Run with: streamlit run fraud_detection_app.py

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Healthcare Fraud Detection System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load required functions
def create_feature_vector(input_data):
    """Create feature vector from user inputs"""
    features = {}
    
    # Direct mappings from user inputs
    features['total_inpatient_claims'] = input_data['total_inpatient_claims']
    features['total_outpatient_claims'] = input_data['total_outpatient_claims']
    features['total_claims'] = input_data['total_inpatient_claims'] + input_data['total_outpatient_claims']
    features['unique_beneficiaries'] = input_data['unique_beneficiaries']
    
    # Financial features
    features['total_inpatient_reimbursed'] = input_data['total_inpatient_reimbursed']
    features['total_outpatient_reimbursed'] = input_data['total_outpatient_reimbursed']
    features['total_reimbursed'] = input_data['total_inpatient_reimbursed'] + input_data['total_outpatient_reimbursed']
    
    features['avg_inpatient_claim_amount'] = input_data['avg_inpatient_claim_amount']
    features['avg_outpatient_claim_amount'] = input_data['avg_outpatient_claim_amount']
    features['max_inpatient_claim'] = input_data['max_inpatient_claim']
    features['max_outpatient_claim'] = input_data['max_outpatient_claim']
    
    # Behavioral features (calculated)
    features['claims_per_beneficiary'] = features['total_claims'] / max(features['unique_beneficiaries'], 1)
    features['reimbursement_per_beneficiary'] = features['total_reimbursed'] / max(features['unique_beneficiaries'], 1)
    features['ip_op_claim_ratio'] = features['total_inpatient_claims'] / max(features['total_outpatient_claims'], 1)
    features['ip_op_reimbursement_ratio'] = features['total_inpatient_reimbursed'] / max(features['total_outpatient_reimbursed'], 1)
    
    # Temporal features
    features['avg_length_of_stay'] = input_data['avg_length_of_stay']
    features['max_length_of_stay'] = input_data['max_length_of_stay']
    features['avg_inpatient_claim_duration'] = input_data['avg_inpatient_claim_duration']
    
    # Physician features
    features['unique_physicians'] = input_data['unique_physicians']
    features['claims_per_physician'] = features['total_claims'] / max(features['unique_physicians'], 1)
    
    # Diagnosis features
    features['unique_diagnosis_codes'] = input_data['unique_diagnosis_codes']
    
    # Demographic features
    features['avg_beneficiary_age'] = input_data['avg_beneficiary_age']
    features['male_beneficiary_ratio'] = input_data['male_beneficiary_ratio']
    features['chronic_conditions_avg'] = input_data['chronic_conditions_avg']
    
    # Risk indicators
    features['high_value_claims_ratio'] = input_data['high_value_claims_ratio']
    features['total_deductible_paid'] = input_data['total_deductible_paid']
    features['avg_deductible_per_claim'] = input_data['total_deductible_paid'] / max(features['total_claims'], 1)
    
    return features

def predict_fraud(features, model, scaler, imputer, metadata):
    """Make fraud prediction using the trained model"""
    try:
        # Convert to DataFrame
        feature_df = pd.DataFrame([features])
        
        # Handle missing values and infinite values
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        
        # Add any missing columns that were in training
        for col in metadata['feature_columns_after_imputation']:
            if col not in feature_df.columns:
                feature_df[col] = 0
        
        # Reorder to match training
        feature_df = feature_df[metadata['feature_columns_after_imputation']]
        
        # Apply imputation
        feature_imputed = imputer.transform(feature_df)
        feature_imputed_df = pd.DataFrame(feature_imputed, columns=feature_df.columns)
        
        # Select same features as training
        feature_selected = feature_imputed_df[metadata['selected_features']]
        
        # Apply scaling if needed
        if metadata['model_name'] == 'Logistic Regression':
            feature_final = scaler.transform(feature_selected)
        else:
            feature_final = feature_selected
        
        # Make prediction
        probability = model.predict_proba(feature_final)[0, 1]
        prediction = model.predict(feature_final)[0]
        
        return probability, prediction
    
    except Exception as e:
        st.error(f"Error in prediction: {str(e)}")
        return None, None

def extract_provider_features_for_prediction(inpatient_df, outpatient_df, beneficiary_df):
    """
    Extract comprehensive features for each provider (same as training)
    """
    features = []
    
    # Get all unique providers
    all_providers = set(inpatient_df['Provider'].unique()) | set(outpatient_df['Provider'].unique())
    
    for provider in all_providers:
        # Filter data for this provider
        ip_claims = inpatient_df[inpatient_df['Provider'] == provider]
        op_claims = outpatient_df[outpatient_df['Provider'] == provider]
        
        # Get beneficiaries for this provider
        provider_benes = set(ip_claims['BeneID'].unique()) | set(op_claims['BeneID'].unique())
        provider_bene_data = beneficiary_df[beneficiary_df['BeneID'].isin(provider_benes)]
        
        # Initialize feature dictionary
        feature_dict = {'Provider': provider}
        
        # === CLAIM VOLUME FEATURES ===
        feature_dict['total_inpatient_claims'] = len(ip_claims)
        feature_dict['total_outpatient_claims'] = len(op_claims)
        feature_dict['total_claims'] = len(ip_claims) + len(op_claims)
        feature_dict['unique_beneficiaries'] = len(provider_benes)
        
        # === FINANCIAL FEATURES ===
        feature_dict['total_inpatient_reimbursed'] = ip_claims['InscClaimAmtReimbursed'].sum()
        feature_dict['total_outpatient_reimbursed'] = op_claims['InscClaimAmtReimbursed'].sum()
        feature_dict['total_reimbursed'] = feature_dict['total_inpatient_reimbursed'] + feature_dict['total_outpatient_reimbursed']
        
        feature_dict['avg_inpatient_claim_amount'] = ip_claims['InscClaimAmtReimbursed'].mean() if len(ip_claims) > 0 else 0
        feature_dict['avg_outpatient_claim_amount'] = op_claims['InscClaimAmtReimbursed'].mean() if len(op_claims) > 0 else 0
        
        feature_dict['max_inpatient_claim'] = ip_claims['InscClaimAmtReimbursed'].max() if len(ip_claims) > 0 else 0
        feature_dict['max_outpatient_claim'] = op_claims['InscClaimAmtReimbursed'].max() if len(op_claims) > 0 else 0
        
        # === BEHAVIORAL FEATURES ===
        feature_dict['claims_per_beneficiary'] = feature_dict['total_claims'] / max(feature_dict['unique_beneficiaries'], 1)
        feature_dict['reimbursement_per_beneficiary'] = feature_dict['total_reimbursed'] / max(feature_dict['unique_beneficiaries'], 1)
        feature_dict['ip_op_claim_ratio'] = feature_dict['total_inpatient_claims'] / max(feature_dict['total_outpatient_claims'], 1)
        feature_dict['ip_op_reimbursement_ratio'] = feature_dict['total_inpatient_reimbursed'] / max(feature_dict['total_outpatient_reimbursed'], 1)
        
        # === TEMPORAL FEATURES ===
        if len(ip_claims) > 0:
            ip_claims_copy = ip_claims.copy()
            ip_claims_copy['length_of_stay'] = (ip_claims_copy['DischargeDt'] - ip_claims_copy['AdmissionDt']).dt.days
            feature_dict['avg_length_of_stay'] = ip_claims_copy['length_of_stay'].mean()
            feature_dict['max_length_of_stay'] = ip_claims_copy['length_of_stay'].max()
            
            ip_claims_copy['claim_duration'] = (ip_claims_copy['ClaimEndDt'] - ip_claims_copy['ClaimStartDt']).dt.days
            feature_dict['avg_inpatient_claim_duration'] = ip_claims_copy['claim_duration'].mean()
        else:
            feature_dict['avg_length_of_stay'] = 0
            feature_dict['max_length_of_stay'] = 0
            feature_dict['avg_inpatient_claim_duration'] = 0
        
        # === PHYSICIAN FEATURES ===
        all_physicians = set()
        for col in ['AttendingPhysician', 'OperatingPhysician', 'OtherPhysician']:
            if col in ip_claims.columns:
                physicians = ip_claims[col].dropna().unique()
                all_physicians.update(physicians)
            if col in op_claims.columns:
                physicians = op_claims[col].dropna().unique()
                all_physicians.update(physicians)
        
        feature_dict['unique_physicians'] = len(all_physicians)
        feature_dict['claims_per_physician'] = feature_dict['total_claims'] / max(len(all_physicians), 1)
        
        # === DIAGNOSIS FEATURES ===
        unique_diagnoses = set()
        if len(ip_claims) > 0:
            unique_diagnoses.update(ip_claims['ClmAdmitDiagnosisCode'].dropna().unique())
        
        for i in range(1, 11):
            diag_col = f'ClmDiagnosisCode_{i}'
            if diag_col in ip_claims.columns:
                unique_diagnoses.update(ip_claims[diag_col].dropna().unique())
            if diag_col in op_claims.columns:
                unique_diagnoses.update(op_claims[diag_col].dropna().unique())
        
        feature_dict['unique_diagnosis_codes'] = len(unique_diagnoses)
        
        # === BENEFICIARY DEMOGRAPHIC FEATURES ===
        if len(provider_bene_data) > 0:
            feature_dict['avg_beneficiary_age'] = (datetime.now() - provider_bene_data['DOB']).dt.days.mean() / 365.25
            feature_dict['male_beneficiary_ratio'] = (provider_bene_data['Gender'] == 1).mean()
            feature_dict['chronic_conditions_avg'] = provider_bene_data[[col for col in provider_bene_data.columns if 'ChronicCond' in col]].mean().mean()
        else:
            feature_dict['avg_beneficiary_age'] = 0
            feature_dict['male_beneficiary_ratio'] = 0
            feature_dict['chronic_conditions_avg'] = 0
        
        # === RISK INDICATORS ===
        all_claims = pd.concat([ip_claims[['InscClaimAmtReimbursed']], op_claims[['InscClaimAmtReimbursed']]], ignore_index=True)
        if len(all_claims) > 0:
            high_value_threshold = all_claims['InscClaimAmtReimbursed'].quantile(0.9)
            feature_dict['high_value_claims_ratio'] = (all_claims['InscClaimAmtReimbursed'] > high_value_threshold).sum() / len(all_claims)
        else:
            feature_dict['high_value_claims_ratio'] = 0
        
        feature_dict['total_deductible_paid'] = ip_claims['DeductibleAmtPaid'].sum() + op_claims['DeductibleAmtPaid'].sum()
        feature_dict['avg_deductible_per_claim'] = feature_dict['total_deductible_paid'] / max(feature_dict['total_claims'], 1)
        
        features.append(feature_dict)
    
    return pd.DataFrame(features)

def predict_fraud_from_features(feature_dict, model, scaler, imputer, metadata):
    """Make fraud prediction from extracted features"""
    try:
        # Convert to DataFrame
        feature_df = pd.DataFrame([feature_dict])
        
        # Handle missing values and infinite values
        feature_df = feature_df.replace([np.inf, -np.inf], np.nan)
        
        # Add any missing columns that were in training
        for col in metadata['feature_columns_after_imputation']:
            if col not in feature_df.columns:
                feature_df[col] = 0
        
        # Reorder to match training
        feature_df = feature_df[metadata['feature_columns_after_imputation']]
        
        # Apply imputation
        feature_imputed = imputer.transform(feature_df)
        feature_imputed_df = pd.DataFrame(feature_imputed, columns=feature_df.columns)
        
        # Select same features as training
        feature_selected = feature_imputed_df[metadata['selected_features']]
        
        # Apply scaling if needed
        if metadata['model_name'] == 'Logistic Regression':
            feature_final = scaler.transform(feature_selected)
        else:
            feature_final = feature_selected
        
        # Make prediction
        probability = model.predict_proba(feature_final)[0, 1]
        prediction = model.predict(feature_final)[0]
        
        return probability, prediction
    
    except Exception as e:
        st.error(f"Error in prediction for provider: {str(e)}")
        return None, None

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .fraud-alert {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #f44336;
    }
    .safe-alert {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

@st.cache_resource
def load_trained_model():
    """Load the trained model and preprocessors"""
    try:
        models_dir = "saved_models"
        
        # Load model
        model_files = [f for f in os.listdir(models_dir) if f.startswith("best_fraud_detection_model")]
        if not model_files:
            st.error("❌ No trained model found! Please run the training script first.")
            return None, None, None, None
        
        model_filename = os.path.join(models_dir, model_files[0])
        with open(model_filename, 'rb') as f:
            model = pickle.load(f)
        
        # Load preprocessors
        with open(os.path.join(models_dir, "feature_scaler.pkl"), 'rb') as f:
            scaler = pickle.load(f)
        
        with open(os.path.join(models_dir, "feature_imputer.pkl"), 'rb') as f:
            imputer = pickle.load(f)
        
        # Load metadata
        with open(os.path.join(models_dir, "model_metadata.pkl"), 'rb') as f:
            metadata = pickle.load(f)
        
        return model, scaler, imputer, metadata
    
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None, None, None

# Load model
model, scaler, imputer, metadata = load_trained_model()

# Main app
st.markdown('<div class="main-header">🏥 Healthcare Fraud Detection System</div>', unsafe_allow_html=True)

if model is None:
    st.stop()

# Display model information
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Model Type", metadata['model_name'])
with col2:
    st.metric("Training AUC", f"{metadata['auc_score']:.3f}")
with col3:
    st.metric("Features Used", len(metadata['selected_features']))

st.markdown("---")

# Sidebar for input method selection
st.sidebar.header("📊 Input Method")
input_method = st.sidebar.radio(
    "Choose how to input provider data:",
    ["Upload CSV File", "Manual Input"]
)

# Initialize prediction variables
fraud_probability = None
fraud_prediction = None
provider_id = None

if input_method == "Manual Input":
    st.header("📝 Manual Provider Data Input")
    
    with st.form("provider_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Basic Information")
            provider_id = st.text_input("Provider ID", value="PRV_MANUAL_001")
            
            st.subheader("Claim Volumes")
            total_inpatient_claims = st.number_input("Total Inpatient Claims", min_value=0, value=50)
            total_outpatient_claims = st.number_input("Total Outpatient Claims", min_value=0, value=200)
            unique_beneficiaries = st.number_input("Unique Beneficiaries", min_value=1, value=75)
            
            st.subheader("Financial Data")
            total_inpatient_reimbursed = st.number_input("Total Inpatient Reimbursed ($)", min_value=0.0, value=500000.0)
            total_outpatient_reimbursed = st.number_input("Total Outpatient Reimbursed ($)", min_value=0.0, value=150000.0)
            avg_inpatient_claim_amount = st.number_input("Average Inpatient Claim ($)", min_value=0.0, value=10000.0)
            avg_outpatient_claim_amount = st.number_input("Average Outpatient Claim ($)", min_value=0.0, value=750.0)
        
        with col2:
            st.subheader("Operational Metrics")
            max_inpatient_claim = st.number_input("Maximum Inpatient Claim ($)", min_value=0.0, value=50000.0)
            max_outpatient_claim = st.number_input("Maximum Outpatient Claim ($)", min_value=0.0, value=5000.0)
            unique_physicians = st.number_input("Unique Physicians", min_value=1, value=10)
            unique_diagnosis_codes = st.number_input("Unique Diagnosis Codes", min_value=1, value=25)
            
            st.subheader("Temporal Patterns")
            avg_length_of_stay = st.number_input("Average Length of Stay (days)", min_value=0.0, value=4.5)
            max_length_of_stay = st.number_input("Maximum Length of Stay (days)", min_value=0.0, value=15.0)
            avg_inpatient_claim_duration = st.number_input("Average Claim Duration (days)", min_value=0.0, value=3.0)
            
            st.subheader("Beneficiary Demographics")
            avg_beneficiary_age = st.number_input("Average Beneficiary Age", min_value=0.0, max_value=120.0, value=68.0)
            male_beneficiary_ratio = st.slider("Male Beneficiary Ratio", min_value=0.0, max_value=1.0, value=0.45)
            chronic_conditions_avg = st.slider("Average Chronic Conditions", min_value=0.0, max_value=1.0, value=0.3)
            
            st.subheader("Risk Indicators")
            high_value_claims_ratio = st.slider("High Value Claims Ratio", min_value=0.0, max_value=1.0, value=0.1)
            total_deductible_paid = st.number_input("Total Deductible Paid ($)", min_value=0.0, value=25000.0)
        
        submitted = st.form_submit_button("🔍 Analyze Provider", use_container_width=True)
        
        if submitted:
            input_data = {
                'total_inpatient_claims': total_inpatient_claims,
                'total_outpatient_claims': total_outpatient_claims,
                'unique_beneficiaries': unique_beneficiaries,
                'total_inpatient_reimbursed': total_inpatient_reimbursed,
                'total_outpatient_reimbursed': total_outpatient_reimbursed,
                'avg_inpatient_claim_amount': avg_inpatient_claim_amount,
                'avg_outpatient_claim_amount': avg_outpatient_claim_amount,
                'max_inpatient_claim': max_inpatient_claim,
                'max_outpatient_claim': max_outpatient_claim,
                'avg_length_of_stay': avg_length_of_stay,
                'max_length_of_stay': max_length_of_stay,
                'avg_inpatient_claim_duration': avg_inpatient_claim_duration,
                'unique_physicians': unique_physicians,
                'unique_diagnosis_codes': unique_diagnosis_codes,
                'avg_beneficiary_age': avg_beneficiary_age,
                'male_beneficiary_ratio': male_beneficiary_ratio,
                'chronic_conditions_avg': chronic_conditions_avg,
                'high_value_claims_ratio': high_value_claims_ratio,
                'total_deductible_paid': total_deductible_paid
            }
            
            features = create_feature_vector(input_data)
            fraud_probability, fraud_prediction = predict_fraud(features, model, scaler, imputer, metadata)

elif input_method == "Upload CSV File":
    st.header("📂 Upload Multiple Dataset Files")
    
    st.info("Upload all required datasets: Inpatient, Outpatient, Beneficiary, and Provider list files")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Required Files")
        inpatient_file = st.file_uploader("Inpatient Data CSV", type="csv", key="inpatient")
        outpatient_file = st.file_uploader("Outpatient Data CSV", type="csv", key="outpatient")
    
    with col2:
        st.subheader("📋 Additional Files")
        beneficiary_file = st.file_uploader("Beneficiary Data CSV", type="csv", key="beneficiary")
        provider_list_file = st.file_uploader("Provider List CSV", type="csv", key="providers")
    
    # Check if all required files are uploaded
    all_files_uploaded = all([inpatient_file, outpatient_file, beneficiary_file, provider_list_file])
    
    if all_files_uploaded:
        try:
            # Load all datasets
            unseen_inpatient = pd.read_csv(inpatient_file)
            unseen_outpatient = pd.read_csv(outpatient_file)
            unseen_beneficiary = pd.read_csv(beneficiary_file)
            provider_list_df = pd.read_csv(provider_list_file)
            
            # Convert date columns
            def convert_dates(df, date_cols):
                for col in date_cols:
                    if col in df.columns:
                        df[col] = pd.to_datetime(df[col], format='%d-%m-%y', errors='coerce')
                return df
            
            unseen_inpatient = convert_dates(unseen_inpatient, ['ClaimStartDt', 'ClaimEndDt', 'AdmissionDt', 'DischargeDt'])
            unseen_outpatient = convert_dates(unseen_outpatient, ['ClaimStartDt', 'ClaimEndDt'])
            unseen_beneficiary['DOB'] = pd.to_datetime(unseen_beneficiary['DOB'], format='%d-%m-%y', errors='coerce')
            
            # Display data overview
            st.success("✅ All files uploaded successfully!")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Inpatient Claims", len(unseen_inpatient))
            with col2:
                st.metric("Outpatient Claims", len(unseen_outpatient))
            with col3:
                st.metric("Beneficiaries", len(unseen_beneficiary))
            with col4:
                st.metric("Providers to Analyze", len(provider_list_df))
            
            # Show data previews
            with st.expander("📋 Data Preview"):
                tab1, tab2, tab3, tab4 = st.tabs(["Inpatient", "Outpatient", "Beneficiary", "Providers"])
                with tab1:
                    st.dataframe(unseen_inpatient.head())
                with tab2:
                    st.dataframe(unseen_outpatient.head())
                with tab3:
                    st.dataframe(unseen_beneficiary.head())
                with tab4:
                    st.dataframe(provider_list_df.head())
            
            if st.button("🔍 Analyze All Providers", use_container_width=True):
                with st.spinner("🔄 Extracting features and generating predictions..."):
                    
                    # Extract features using the same function from training
                    unseen_features = extract_provider_features_for_prediction(
                        unseen_inpatient, unseen_outpatient, unseen_beneficiary
                    )
                    
                    # Filter for providers in the provider list
                    providers_to_predict = provider_list_df['Provider'].tolist()
                    unseen_features = unseen_features[unseen_features['Provider'].isin(providers_to_predict)]
                    
                    if len(unseen_features) == 0:
                        st.error("❌ No matching providers found in the uploaded data!")
                        st.stop()
                    
                    # Generate predictions for all providers
                    results = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, (_, row) in enumerate(unseen_features.iterrows()):
                        status_text.text(f"Processing provider {i+1}/{len(unseen_features)}: {row['Provider']}")
                        
                        # Convert row to feature dict (excluding Provider column)
                        feature_dict = row.drop('Provider').to_dict()
                        
                        # Make prediction
                        prob, pred = predict_fraud_from_features(feature_dict, model, scaler, imputer, metadata)
                        
                        if prob is not None:
                            risk_level = (
                                'Very High' if prob >= 0.8 else
                                'High' if prob >= 0.6 else
                                'Medium' if prob >= 0.4 else
                                'Low'
                            )
                            
                            results.append({
                                'Provider': row['Provider'],
                                'Fraud_Probability': prob,
                                'Predicted_Class': 'Yes' if pred == 1 else 'No',
                                'Risk_Level': risk_level
                            })
                        
                        progress_bar.progress((i + 1) / len(unseen_features))
                    
                    status_text.empty()
                    progress_bar.empty()
                    
                    if results:
                        results_df = pd.DataFrame(results)
                        
                        # Display results summary
                        st.success(f"✅ Analysis Complete! Processed {len(results)} providers.")
                        
                        # Summary metrics
                        fraud_count = (results_df['Predicted_Class'] == 'Yes').sum()
                        high_risk_count = (results_df['Risk_Level'].isin(['High', 'Very High'])).sum()
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Analyzed", len(results_df))
                        with col2:
                            st.metric("Predicted Fraudulent", fraud_count)
                        with col3:
                            st.metric("High Risk Providers", high_risk_count)
                        with col4:
                            st.metric("Fraud Rate", f"{fraud_count/len(results_df):.1%}")
                        
                        # Results table with color coding
                        st.subheader("📊 Detailed Results")
                        
                        # Color code the results
                        def color_risk_level(val):
                            if val == 'Very High':
                                return 'background-color: #ffcdd2'
                            elif val == 'High':
                                return 'background-color: #ffe0b2'
                            elif val == 'Medium':
                                return 'background-color: #fff9c4'
                            else:
                                return 'background-color: #c8e6c9'
                        
                        styled_df = results_df.style.applymap(color_risk_level, subset=['Risk_Level'])
                        st.dataframe(styled_df, use_container_width=True)
                        
                        # Download results
                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="💾 Download Complete Results",
                            data=csv,
                            file_name=f"fraud_analysis_results_{timestamp}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                        
                        # Visualization
                        st.subheader("📈 Risk Distribution")
                        
                        # Risk level distribution pie chart
                        risk_counts = results_df['Risk_Level'].value_counts()
                        fig_pie = px.pie(
                            values=risk_counts.values,
                            names=risk_counts.index,
                            title="Provider Risk Level Distribution",
                            color_discrete_map={
                                'Low': '#4CAF50',
                                'Medium': '#FF9800',
                                'High': '#FF5722',
                                'Very High': '#F44336'
                            }
                        )
                        st.plotly_chart(fig_pie, use_container_width=True)
                        
                        # Probability distribution histogram
                        fig_hist = px.histogram(
                            results_df,
                            x='Fraud_Probability',
                            nbins=20,
                            title="Fraud Probability Distribution",
                            labels={'Fraud_Probability': 'Fraud Probability', 'count': 'Number of Providers'}
                        )
                        fig_hist.add_vline(x=0.5, line_dash="dash", line_color="red", 
                                         annotation_text="Decision Threshold")
                        st.plotly_chart(fig_hist, use_container_width=True)
                    else:
                        st.error("❌ No predictions could be generated. Please check your data format.")
        
        except Exception as e:
            st.error(f"❌ Error processing files: {str(e)}")
            st.write("Please ensure your CSV files have the correct format and column names.")
    
    else:
        st.warning("⚠️ Please upload all four required CSV files to proceed with analysis.")
        
        with st.expander("📋 Required File Formats"):
            st.write("""
            **1. Inpatient Data:** Should contain columns like Provider, BeneID, ClaimStartDt, ClaimEndDt, InscClaimAmtReimbursed, etc.
            **2. Outpatient Data:** Should contain columns like Provider, BeneID, ClaimStartDt, ClaimEndDt, InscClaimAmtReimbursed, etc.
            **3. Beneficiary Data:** Should contain columns like BeneID, DOB, Gender, and chronic condition indicators.
            **4. Provider List:** Should contain a 'Provider' column with the provider IDs to analyze.
            """)

# Display results if prediction was made
if fraud_probability is not None:
    st.markdown("---")
    st.header("📋 Analysis Results")
    
    # Risk level determination
    if fraud_probability >= 0.8:
        risk_level = "🔴 VERY HIGH RISK"
        risk_color = "#ff4444"
        alert_class = "fraud-alert"
    elif fraud_probability >= 0.6:
        risk_level = "🟠 HIGH RISK"
        risk_color = "#ff8800"
        alert_class = "fraud-alert"
    elif fraud_probability >= 0.4:
        risk_level = "🟡 MEDIUM RISK"
        risk_color = "#ffaa00"
        alert_class = "metric-card"
    else:
        risk_level = "🟢 LOW RISK"
        risk_color = "#44ff44"
        alert_class = "safe-alert"
    
    # Main results display
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Provider ID",
            provider_id,
            delta=None
        )
    
    with col2:
        st.metric(
            "Fraud Probability",
            f"{fraud_probability:.1%}",
            delta=None
        )
    
    with col3:
        st.metric(
            "Risk Classification",
            risk_level.split()[-2:][0] + " " + risk_level.split()[-1],
            delta=None
        )
    
    # Risk gauge visualization
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = fraud_probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Fraud Risk Score (%)"},
        delta = {'reference': 50},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': risk_color},
            'steps': [
                {'range': [0, 40], 'color': "lightgreen"},
                {'range': [40, 60], 'color': "yellow"},
                {'range': [60, 80], 'color': "orange"},
                {'range': [80, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Recommendations
    st.subheader("💡 Recommendations")
    
    if fraud_probability >= 0.8:
        recommendation = """
        🚨 IMMEDIATE ACTION REQUIRED
        - Suspend all pending payments immediately
        - Initiate formal fraud investigation
        - Review all claims from past 12 months
        - Contact regulatory authorities if needed
        """
        st.markdown(f'<div class="fraud-alert">{recommendation}</div>', unsafe_allow_html=True)
    
    elif fraud_probability >= 0.6:
        recommendation = """
        ⚠ ENHANCED MONITORING REQUIRED
        - Manual review of all new claims
        - Audit recent high-value claims
        - Increase documentation requirements
        - Schedule provider interview
        """
        st.markdown(f'<div class="fraud-alert">{recommendation}</div>', unsafe_allow_html=True)
    
    elif fraud_probability >= 0.4:
        recommendation = """
        👀 INCREASED SURVEILLANCE
        - Random sampling of claims for review
        - Monitor for pattern changes
        - Quarterly compliance check
        - Standard processing continues
        """
        st.markdown(f'<div class="metric-card">{recommendation}</div>', unsafe_allow_html=True)
    
    else:
        recommendation = """
        ✅ STANDARD PROCESSING
        - Continue normal operations
        - Routine monitoring sufficient
        - Annual compliance review
        - No immediate concerns identified
        """
        st.markdown(f'<div class="safe-alert">{recommendation}</div>', unsafe_allow_html=True)
    
    # Add to history
    st.session_state.prediction_history.append({
        'timestamp': datetime.now(),
        'provider_id': provider_id,
        'probability': fraud_probability,
        'prediction': 'Yes' if fraud_prediction == 1 else 'No',
        'risk_level': risk_level
    })

# Sidebar - Prediction History
if st.session_state.prediction_history:
    st.sidebar.markdown("---")
    st.sidebar.header("📈 Recent Predictions")
    
    history_df = pd.DataFrame(st.session_state.prediction_history)
    
    # Display last 5 predictions
    for i, row in history_df.tail(5).iterrows():
        with st.sidebar.expander(f"{row['provider_id'][:10]}... ({row['probability']:.1%})"):
            st.write(f"Risk: {row['risk_level']}")
            st.write(f"Time: {row['timestamp'].strftime('%H:%M:%S')}")
            st.write(f"Prediction: {row['prediction']}")

# Footer with feature importance
if model is not None and hasattr(model, 'feature_importances_'):
    st.markdown("---")
    st.header("🎯 Model Feature Importance")
    
    feature_importance = pd.DataFrame({
        'Feature': metadata['selected_features'],
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    # Create horizontal bar chart
    fig = px.bar(
        feature_importance.head(10),
        x='Importance',
        y='Feature',
        orientation='h',
        title="Top 10 Most Important Features",
        color='Importance',
        color_continuous_scale='RdYlBu_r'
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

# System information
with st.expander("ℹ System Information"):
    st.write(f"Model Training Date: {metadata['training_date']}")
    st.write(f"Total Features: {len(metadata['selected_features'])}")
    st.write(f"Model Performance: AUC = {metadata['auc_score']:.3f}")
    st.write("Data Requirements: All fields must be completed for accurate predictions")
    st.write("Update Frequency: Model should be retrained monthly with new data")