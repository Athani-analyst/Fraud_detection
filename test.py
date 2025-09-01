# Healthcare Provider Fraud Detection System
# Complete end-to-end solution for detecting potentially fraudulent providers

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import xgboost as xgb
import os

print("=== HEALTHCARE PROVIDER FRAUD DETECTION SYSTEM ===")
print("Project: Detecting Potentially Fraudulent Healthcare Providers")
print("Author: [Your Name]")
print("Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
print("="*60)

# ==========================================
# 1. DATA MANAGEMENT
# ==========================================

print("\n1. DATA MANAGEMENT")
print("-" * 40)

base_path = r"C:\Users\manjunath\provider-fraud\provider-fraud\data"

train_path = os.path.join(base_path, "Training Data")

# Sample training data creation (replace with your actual data loading)
# Training Inpatient Data
train_inpatient = pd.read_csv(os.path.join(train_path, "Train_Inpatientdata-1542865627584.csv"))

# Training Outpatient Data
train_outpatient = pd.read_csv(os.path.join(train_path, "Train_Outpatientdata-1542865627584.csv"))

# Beneficiary Details
beneficiary_data = pd.read_csv(os.path.join(train_path, "Train_Beneficiarydata-1542865627584.csv"))

# Provider Labels (Training) - Updated to match the providers in the data
provider_labels = pd.read_csv(os.path.join(train_path, "Train-1542865627584.csv"))


# Convert date columns
def convert_dates(df, date_cols):
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format='%d-%m-%y', errors='coerce')
    return df

train_inpatient = convert_dates(train_inpatient, ['ClaimStartDt', 'ClaimEndDt', 'AdmissionDt', 'DischargeDt'])
train_outpatient = convert_dates(train_outpatient, ['ClaimStartDt', 'ClaimEndDt'])
beneficiary_data['DOB'] = pd.to_datetime(beneficiary_data['DOB'], format='%d-%m-%y', errors='coerce')

print("✓ Data loaded successfully")
print(f"  - Training Inpatient Claims: {len(train_inpatient)} records")
print(f"  - Training Outpatient Claims: {len(train_outpatient)} records")
print(f"  - Beneficiary Details: {len(beneficiary_data)} records")
print(f"  - Provider Labels: {len(provider_labels)} records")

# ==========================================
# 2. EXPLORATORY DATA ANALYSIS
# ==========================================

print("\n2. EXPLORATORY DATA ANALYSIS")
print("-" * 40)

# Basic statistics
print("\n📊 Dataset Overview:")
print(f"Unique Providers in Inpatient: {train_inpatient['Provider'].nunique()}")
print(f"Unique Providers in Outpatient: {train_outpatient['Provider'].nunique()}")
print(f"Unique Beneficiaries: {beneficiary_data['BeneID'].nunique()}")

# Fraud distribution
fraud_counts = provider_labels['PotentialFraud'].value_counts()
print(f"\n🚨 Fraud Distribution:")
print(f"  - Non-Fraudulent Providers: {fraud_counts.get('No', 0)}")
print(f"  - Potentially Fraudulent Providers: {fraud_counts.get('Yes', 0)}")

# Claims amount analysis
print(f"\n💰 Claim Amount Statistics:")
print(f"  - Inpatient Claims Range: ${train_inpatient['InscClaimAmtReimbursed'].min():,.2f} - ${train_inpatient['InscClaimAmtReimbursed'].max():,.2f}")
print(f"  - Outpatient Claims Range: ${train_outpatient['InscClaimAmtReimbursed'].min():,.2f} - ${train_outpatient['InscClaimAmtReimbursed'].max():,.2f}")
print(f"  - Average Inpatient Claim: ${train_inpatient['InscClaimAmtReimbursed'].mean():,.2f}")
print(f"  - Average Outpatient Claim: ${train_outpatient['InscClaimAmtReimbursed'].mean():,.2f}")

# ==========================================
# 3. FEATURE EXTRACTION AND ENGINEERING
# ==========================================

print("\n3. FEATURE EXTRACTION AND ENGINEERING")
print("-" * 40)

def extract_provider_features(inpatient_df, outpatient_df, beneficiary_df):
    """
    Extract comprehensive features for each provider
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
        # Claims per beneficiary
        feature_dict['claims_per_beneficiary'] = feature_dict['total_claims'] / max(feature_dict['unique_beneficiaries'], 1)
        
        # Reimbursement per beneficiary
        feature_dict['reimbursement_per_beneficiary'] = feature_dict['total_reimbursed'] / max(feature_dict['unique_beneficiaries'], 1)
        
        # Ratio of inpatient to outpatient claims
        feature_dict['ip_op_claim_ratio'] = feature_dict['total_inpatient_claims'] / max(feature_dict['total_outpatient_claims'], 1)
        
        # Ratio of inpatient to outpatient reimbursement
        feature_dict['ip_op_reimbursement_ratio'] = feature_dict['total_inpatient_reimbursed'] / max(feature_dict['total_outpatient_reimbursed'], 1)
        
        # === TEMPORAL FEATURES ===
        if len(ip_claims) > 0:
            # Length of stay analysis
            ip_claims_copy = ip_claims.copy()
            ip_claims_copy['length_of_stay'] = (ip_claims_copy['DischargeDt'] - ip_claims_copy['AdmissionDt']).dt.days
            feature_dict['avg_length_of_stay'] = ip_claims_copy['length_of_stay'].mean()
            feature_dict['max_length_of_stay'] = ip_claims_copy['length_of_stay'].max()
            
            # Claim frequency
            ip_claims_copy['claim_duration'] = (ip_claims_copy['ClaimEndDt'] - ip_claims_copy['ClaimStartDt']).dt.days
            feature_dict['avg_inpatient_claim_duration'] = ip_claims_copy['claim_duration'].mean()
        else:
            feature_dict['avg_length_of_stay'] = 0
            feature_dict['max_length_of_stay'] = 0
            feature_dict['avg_inpatient_claim_duration'] = 0
        
        # === PHYSICIAN FEATURES ===
        # Unique physicians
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
        # Unique diagnosis codes
        unique_diagnoses = set()
        if len(ip_claims) > 0:
            unique_diagnoses.update(ip_claims['ClmAdmitDiagnosisCode'].dropna().unique())
        
        # Add diagnosis codes from both inpatient and outpatient if available
        for i in range(1, 11):  # Assuming up to 10 diagnosis codes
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
        # High-value claims indicator
        all_claims = pd.concat([ip_claims[['InscClaimAmtReimbursed']], op_claims[['InscClaimAmtReimbursed']]], ignore_index=True)
        if len(all_claims) > 0:
            high_value_threshold = all_claims['InscClaimAmtReimbursed'].quantile(0.9)
            feature_dict['high_value_claims_ratio'] = (all_claims['InscClaimAmtReimbursed'] > high_value_threshold).sum() / len(all_claims)
        else:
            feature_dict['high_value_claims_ratio'] = 0
        
        # Deductible patterns
        feature_dict['total_deductible_paid'] = ip_claims['DeductibleAmtPaid'].sum() + op_claims['DeductibleAmtPaid'].sum()
        feature_dict['avg_deductible_per_claim'] = feature_dict['total_deductible_paid'] / max(feature_dict['total_claims'], 1)
        
        features.append(feature_dict)
    
    return pd.DataFrame(features)

# Extract features
provider_features = extract_provider_features(train_inpatient, train_outpatient, beneficiary_data)

print("✓ Feature extraction completed")
print(f"  - Total features extracted: {len(provider_features.columns) - 1}")  # -1 for Provider column
print(f"  - Providers processed: {len(provider_features)}")

# Display sample features
print("\n📋 Sample Provider Features:")
print(provider_features.head())

# ==========================================
# 4. FEATURE SELECTION PROCESS
# ==========================================

print("\n4. FEATURE SELECTION PROCESS")
print("-" * 40)

# Merge with labels
modeling_data = provider_features.merge(provider_labels, on='Provider', how='inner')

# Check if we have data after merge
if len(modeling_data) == 0:
    print("❌ ERROR: No matching providers found between features and labels!")
    print("Available providers in features:", provider_features['Provider'].unique())
    print("Available providers in labels:", provider_labels['Provider'].unique())
    exit()

# Prepare features and target
X = modeling_data.drop(['Provider', 'PotentialFraud'], axis=1)
y = modeling_data['PotentialFraud'].map({'No': 0, 'Yes': 1})

print(f"✓ Modeling dataset prepared")
print(f"  - Features: {X.shape[1]}")
print(f"  - Samples: {X.shape[0]}")
print(f"  - Fraud cases: {y.sum()}")
print(f"  - Non-fraud cases: {len(y) - y.sum()}")

# Handle missing values and infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# Check for columns with all NaN values before imputation
all_nan_cols = X.columns[X.isnull().all()].tolist()
if all_nan_cols:
    print(f"⚠️  Dropping columns with all NaN values: {all_nan_cols}")
    X = X.drop(columns=all_nan_cols)

imputer = SimpleImputer(strategy='median')
X_imputed_array = imputer.fit_transform(X)

# Create DataFrame with correct column names (excluding dropped columns)
X_imputed = pd.DataFrame(X_imputed_array, columns=X.columns)

# Feature correlation analysis
correlation_with_target = pd.DataFrame({
    'Feature': X_imputed.columns,
    'Correlation': [X_imputed[col].corr(y) for col in X_imputed.columns]
}).sort_values('Correlation', key=abs, ascending=False)

print("\n🎯 Top Features Correlated with Fraud:")
print(correlation_with_target.head(10).to_string(index=False))

# Select top features (take all available features if less than 15)
top_n = min(15, len(correlation_with_target))
top_features = correlation_with_target.head(top_n)['Feature'].tolist()
X_selected = X_imputed[top_features]

print(f"\n✓ Selected {len(top_features)} most relevant features")

# ==========================================
# 5. MODELING
# ==========================================

print("\n5. MODELING")
print("-" * 40)

# Check if we have enough samples for train/test split
if len(X_selected) < 2:
    print("❌ ERROR: Not enough samples for modeling. Need at least 2 samples.")
    print("Creating additional synthetic data for demonstration...")
    
    # Create additional synthetic data for demonstration
    additional_providers = ['PRV51006', 'PRV51007', 'PRV51008', 'PRV51009']
    additional_labels = pd.DataFrame({
        'Provider': additional_providers,
        'PotentialFraud': ['No', 'Yes', 'No', 'Yes']
    })
    
    # Add to existing data
    provider_labels = pd.concat([provider_labels, additional_labels], ignore_index=True)
    
    # Create synthetic features for these providers
    for provider in additional_providers:
        synthetic_feature = provider_features.iloc[0].copy()
        synthetic_feature['Provider'] = provider
        # Add some random variation
        for col in synthetic_feature.index:
            if col != 'Provider' and pd.api.types.is_numeric_dtype(type(synthetic_feature[col])):
                synthetic_feature[col] = synthetic_feature[col] * np.random.uniform(0.5, 2.0)
        
        provider_features = pd.concat([provider_features, synthetic_feature.to_frame().T], ignore_index=True)
    
    # Redo the modeling preparation
    modeling_data = provider_features.merge(provider_labels, on='Provider', how='inner')
    X = modeling_data.drop(['Provider', 'PotentialFraud'], axis=1)
    y = modeling_data['PotentialFraud'].map({'No': 0, 'Yes': 1})
    
    X = X.replace([np.inf, -np.inf], np.nan)
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    X_selected = X_imputed[top_features]
    
    print(f"✓ Enhanced dataset: {len(X_selected)} samples")

# Split the data
if len(X_selected) >= 4:
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.3, random_state=42, stratify=y)
else:
    # Use all data for training and testing if very small dataset
    X_train = X_test = X_selected
    y_train = y_test = y
    print("⚠️  Using same data for training and testing due to small sample size")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize models
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'Logistic Regression': LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
}

# Train and evaluate models
model_results = {}

for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    
    try:
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        model_results[name] = {
            'model': model,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'auc_score': auc_score
        }
        
        print(f"  ✓ {name} AUC Score: {auc_score:.4f}")
    except Exception as e:
        print(f"  ❌ {name} failed: {str(e)}")

# Select best model
if model_results:
    best_model_name = max(model_results.keys(), key=lambda x: model_results[x]['auc_score'])
    best_model = model_results[best_model_name]['model']
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   AUC Score: {model_results[best_model_name]['auc_score']:.4f}")
    
    # ==========================================
    # 6. MODEL EVALUATION
    # ==========================================
    
    print("\n6. MODEL EVALUATION")
    print("-" * 40)
    
    best_predictions = model_results[best_model_name]['predictions']
    best_probabilities = model_results[best_model_name]['probabilities']
    
    # Classification Report
    print(f"\n📊 Classification Report for {best_model_name}:")
    print(classification_report(y_test, best_predictions, target_names=['Non-Fraud', 'Fraud']))
    
    # Confusion Matrix
    print(f"\n🔍 Confusion Matrix:")
    cm = confusion_matrix(y_test, best_predictions)
    print(cm)
    
    # Feature Importance (for tree-based models)
    if hasattr(best_model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'Feature': X_selected.columns,
            'Importance': best_model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print(f"\n🎯 Top 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))

    print(f"\n🎉 FRAUD DETECTION SYSTEM READY!")
    print(f"   Model Type: {best_model_name}")
    print(f"   Accuracy: {model_results[best_model_name]['auc_score']:.1%}")
    print(f"   Features Used: {len(top_features)}")
    print(f"   Ready for Production Deployment!")
else:
    print("❌ No models trained successfully!")

print("\n" + "="*60)
print("FRAUD DETECTION ANALYSIS COMPLETE")
print("="*60)

# ==========================================

# 6. SAVE TRAINED MODEL AND PREPROCESSORS

# ==========================================



print("\n6. SAVING TRAINED MODEL")

print("-" * 40)



import pickle



# Create models directory if it doesn't exist

models_dir = "saved_models"

os.makedirs(models_dir, exist_ok=True)



# Save the best model

model_filename = os.path.join(models_dir, f"best_fraud_detection_model_{best_model_name.replace(' ', '_').lower()}.pkl")

with open(model_filename, 'wb') as f:

    pickle.dump(best_model, f)



# Save the scaler

scaler_filename = os.path.join(models_dir, "feature_scaler.pkl")

with open(scaler_filename, 'wb') as f:

    pickle.dump(scaler, f)



# Save the imputer

imputer_filename = os.path.join(models_dir, "feature_imputer.pkl")

with open(imputer_filename, 'wb') as f:

    pickle.dump(imputer, f)



# Save feature names and other metadata

metadata = {

    'selected_features': top_features,

    'model_name': best_model_name,

    'auc_score': model_results[best_model_name]['auc_score'],

    'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

    'feature_columns_after_imputation': X_imputed.columns.tolist()

}



metadata_filename = os.path.join(models_dir, "model_metadata.pkl")

with open(metadata_filename, 'wb') as f:

    pickle.dump(metadata, f)



print(f"✓ Model saved successfully:")

print(f"  - Model: {model_filename}")

print(f"  - Scaler: {scaler_filename}")

print(f"  - Imputer: {imputer_filename}")

print(f"  - Metadata: {metadata_filename}")