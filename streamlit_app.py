import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #0066cc;
        color: white;
        font-weight: bold;
        padding: 0.5rem;
        border-radius: 5px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 20px 0;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    .survived {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #c3e6cb;
    }
    .not-survived {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #f5c6cb;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and preprocessing objects
@st.cache_resource
def load_model():
    try:
        model = joblib.load('model/titanic_survival_model.pkl')
        scaler = joblib.load('model/scaler.pkl')
        le_sex = joblib.load('model/label_encoder_sex.pkl')
        le_embarked = joblib.load('model/label_encoder_embarked.pkl')
        return model, scaler, le_sex, le_embarked
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None

model, scaler, le_sex, le_embarked = load_model()

# Title and description
st.title("🚢 Titanic Survival Prediction System")
st.markdown("### Predict whether a passenger would have survived the Titanic disaster")
st.markdown("---")

if model is not None:
    # Create two columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        # Pclass input
        pclass = st.selectbox(
            "Passenger Class",
            options=[1, 2, 3],
            help="1 = First Class, 2 = Second Class, 3 = Third Class"
        )
        
        # Sex input
        sex = st.selectbox(
            "Sex",
            options=["male", "female"],
            help="Passenger's gender"
        )
        
        # Age input
        age = st.slider(
            "Age",
            min_value=0,
            max_value=80,
            value=30,
            help="Passenger's age in years"
        )
    
    with col2:
        # Fare input
        fare = st.number_input(
            "Fare",
            min_value=0.0,
            max_value=600.0,
            value=32.0,
            step=0.5,
            help="Ticket fare in British pounds"
        )
        
        # Embarked input
        embarked = st.selectbox(
            "Port of Embarkation",
            options=["C", "Q", "S"],
            index=2,
            help="C = Cherbourg, Q = Queenstown, S = Southampton"
        )
    
    st.markdown("---")
    
    # Predict button
    if st.button("🔮 Predict Survival"):
        # Create input dataframe
        input_data = pd.DataFrame({
            'Pclass': [pclass],
            'Sex': [sex],
            'Age': [age],
            'Fare': [fare],
            'Embarked': [embarked]
        })
        
        # Display input data
        with st.expander("📊 View Input Data"):
            st.dataframe(input_data, use_container_width=True)
        
        # Preprocess input
        try:
            input_data['Sex'] = le_sex.transform(input_data['Sex'])
            input_data['Embarked'] = le_embarked.transform(input_data['Embarked'])
            input_scaled = scaler.transform(input_data)
            
            # Make prediction
            prediction = model.predict(input_scaled)
            probability = model.predict_proba(input_scaled)
            
            # Display result
            st.markdown("### Prediction Result")
            
            if prediction[0] == 1:
                st.markdown(
                    '<div class="prediction-box survived">✅ SURVIVED</div>',
                    unsafe_allow_html=True
                )
                st.success(f"Survival Probability: **{probability[0][1]:.2%}**")
            else:
                st.markdown(
                    '<div class="prediction-box not-survived">❌ DID NOT SURVIVE</div>',
                    unsafe_allow_html=True
                )
                st.error(f"Survival Probability: **{probability[0][1]:.2%}**")
            
            # Additional information
            st.markdown("---")
            st.info("💡 **Model Info**: Random Forest Classifier trained on historical Titanic passenger data")
            
        except Exception as e:
            st.error(f"Prediction error: {e}")

else:
    st.error("⚠️ Model files not found. Please ensure all model files are in the 'model/' directory.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>Built with Streamlit | ML Algorithm: Random Forest</div>",
    unsafe_allow_html=True
)