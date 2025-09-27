# titanic_app_enhanced.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Titanic Survival Analysis | ML Dashboard",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern, professional CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main-header {
        font-family: 'Inter', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1.5rem;
        padding: 1rem;
    }
    
    .section-header {
        font-family: 'Inter', sans-serif;
        font-size: 2rem;
        font-weight: 600;
        color: #2d3748;
        margin-bottom: 1.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #667eea;
    }
    
    .prediction-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        border-left: 5px solid;
        margin: 1rem 0;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .prediction-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(0,0,0,0.15);
    }
    
    .survived {
        border-left-color: #48bb78;
        background: linear-gradient(135deg, #f0fff4, #ffffff);
    }
    
    .not-survived {
        border-left-color: #f56565;
        background: linear-gradient(135deg, #fff5f5, #ffffff);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 0.5rem;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
    
    .feature-highlight {
        background: #f7fafc;
        border-left: 4px solid #4299e1;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 8px;
        font-family: 'Inter', sans-serif;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 12px 30px;
        border-radius: 8px;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        font-size: 1rem;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    .input-section {
        background: #f8fafc;
        padding: 2rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
    
    .result-section {
        background: white;
        padding: 2rem;
        border-radius: 12px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.08);
        border: 1px solid #e2e8f0;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f7fafc 0%, #edf2f7 100%);
    }
    
    .data-point {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.5rem 0;
        border-bottom: 1px solid #e2e8f0;
    }
    
    .data-point:last-child {
        border-bottom: none;
    }
</style>
""", unsafe_allow_html=True)

class TitanicPredictor:
    def __init__(self):
        self.model = None
        self.is_trained = False
        self.train_df = None
        
    def load_dataset(self):
        """Load the dataset with multiple possible filenames"""
        possible_filenames = [
            'train (1).csv',
            'train.csv',
            'titanic_train.csv',
            'titanic.csv'
        ]
        
        for filename in possible_filenames:
            try:
                df = pd.read_csv('train (1).csv')
                st.success(f"✅ Dataset loaded successfully")
                return df
            except FileNotFoundError:
                continue
        
        st.warning("⚠️ Using demo data for demonstration purposes")
        return self.create_demo_data()
    
    def create_demo_data(self):
        """Create demo training data if no file is available"""
        data = {
            'PassengerId': range(1, 101),
            'Survived': [0,1,1,1,0,0,0,0,1,1] * 10,
            'Pclass': [3,1,3,1,3,3,2,3,3,2] * 10,
            'Name': ['Demo'] * 100,
            'Sex': ['male','female','female','female','male','male','male','male','female','female'] * 10,
            'Age': [22,38,26,35,35,28,54,2,27,14] * 10,
            'SibSp': [1,1,0,1,0,0,0,3,0,1] * 10,
            'Parch': [0,0,0,0,0,0,0,1,2,0] * 10,
            'Ticket': ['A'] * 100,
            'Fare': [7.25,71.28,7.92,53.10,8.05,8.46,51.86,21.08,11.13,30.07] * 10,
            'Cabin': [None] * 100,
            'Embarked': ['S','C','S','S','S','Q','S','S','S','C'] * 10
        }
        return pd.DataFrame(data)
    
    def preprocess_features(self, df):
        """Preprocess features for training/prediction"""
        df_processed = df.copy()
        
        # Feature engineering
        df_processed['Title'] = df_processed['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
        title_mapping = {
            'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
            'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
            'Mlle': 'Miss', 'Ms': 'Miss', 'Lady': 'Rare', 'Sir': 'Rare',
            'Mme': 'Mrs', 'Capt': 'Rare', 'Countess': 'Rare', 'Don': 'Rare', 'Jonkheer': 'Rare'
        }
        df_processed['Title'] = df_processed['Title'].map(title_mapping)
        df_processed['Title'].fillna('Rare', inplace=True)
        
        df_processed['FamilySize'] = df_processed['SibSp'] + df_processed['Parch'] + 1
        df_processed['IsAlone'] = (df_processed['FamilySize'] == 1).astype(int)
        
        # Handle missing values
        df_processed['Age'].fillna(df_processed['Age'].median(), inplace=True)
        df_processed['Fare'].fillna(df_processed['Fare'].median(), inplace=True)
        df_processed['Embarked'].fillna('S', inplace=True)
        
        return df_processed
    
    def encode_features(self, df):
        """Encode categorical features"""
        df_encoded = df.copy()
        
        # Encode categorical variables
        df_encoded['Sex'] = df_encoded['Sex'].map({'male': 0, 'female': 1})
        df_encoded['Embarked'] = df_encoded['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
        df_encoded['Title'] = df_encoded['Title'].map({'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Rare': 4})
        
        # Select final features
        feature_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 
                          'Title', 'FamilySize', 'IsAlone']
        
        # Ensure all columns exist
        for col in feature_columns:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
                
        return df_encoded[feature_columns]
    
    def train_model(self):
        """Train the model with available data"""
        # Load dataset
        self.train_df = self.load_dataset()
        
        # Display dataset info
        st.sidebar.markdown(f"""
        <div style='background: white; padding: 1rem; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05);'>
            <h4 style='color: #2d3748; margin-bottom: 1rem;'>📊 Dataset Overview</h4>
            <div class="data-point">
                <span>Total Passengers:</span>
                <strong>{len(self.train_df)}</strong>
            </div>
            <div class="data-point">
                <span>Survival Rate:</span>
                <strong>{self.train_df['Survived'].mean():.1%}</strong>
            </div>
            <div class="data-point">
                <span>Features Available:</span>
                <strong>{len(self.train_df.columns)}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Preprocess data
        train_processed = self.preprocess_features(self.train_df)
        X_train = self.encode_features(train_processed)
        y_train = self.train_df['Survived']
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            min_samples_split=5,
            min_samples_leaf=2
        )
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Calculate accuracy
        train_accuracy = self.model.score(X_train, y_train)
        st.sidebar.success(f"✅ Model trained successfully (Accuracy: {train_accuracy:.1%})")
        
        return train_accuracy, self.train_df
    
    def predict(self, passenger_data):
        """Make prediction for a single passenger"""
        if not self.is_trained:
            self.train_model()
        
        try:
            # Preprocess and encode passenger data
            passenger_processed = self.preprocess_features(passenger_data)
            passenger_encoded = self.encode_features(passenger_processed)
            
            # Make prediction
            prediction = self.model.predict(passenger_encoded)[0]
            probability = self.model.predict_proba(passenger_encoded)[0][1]
            
            return prediction, probability
            
        except Exception as e:
            st.error(f"❌ Prediction error: {str(e)}")
            return 0, 0.5

def main():
    st.markdown('<h1 class="main-header">Titanic Survival Predictor ⚓</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #4a5568; margin-bottom: 2rem;">A Machine Learning Dashboard for Historical Data Analysis</p>', unsafe_allow_html=True)
    
    # Initialize predictor
    predictor = TitanicPredictor()
    
    # Sidebar navigation
    st.sidebar.markdown("""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 1.5rem; border-radius: 10px; text-align: center; margin-bottom: 2rem;'>
        <h2 style='margin: 0; font-family: Inter, sans-serif;'>Navigation</h2>
    </div>
    """, unsafe_allow_html=True)
    
    app_mode = st.sidebar.radio("Select Analysis Mode", 
                               ["🧠 Survival Prediction", 
                                "📈 Data Exploration", 
                                "🤖 Model Insights"])
    
    if app_mode == "🧠 Survival Prediction":
        show_prediction_interface(predictor)
    elif app_mode == "📈 Data Exploration":
        show_data_analysis(predictor)
    else:
        show_model_info(predictor)

def show_prediction_interface(predictor):
    st.markdown('<h2 class="section-header">Passenger Survival Analysis</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("""
        <div class="input-section">
            <h3 style='color: #2d3748; margin-bottom: 1.5rem;'>📝 Passenger Information</h3>
        """, unsafe_allow_html=True)
        
        with st.form("prediction_form"):
            # Personal Information
            st.subheader("Personal Details")
            name = st.text_input("Full Name", "Margaret Brown")
            
            col1a, col1b = st.columns(2)
            with col1a:
                age = st.slider("Age", 0, 100, 35)
                sex = st.selectbox("Gender", ["female", "male"])
            
            with col1b:
                pclass = st.selectbox("Passenger Class", [1, 2, 3], 
                                    format_func=lambda x: f"Class {x}",
                                    help="Higher classes had better survival rates")
                embarked = st.selectbox("Embarkation Port", 
                                      ["S", "C", "Q"],
                                      format_func=lambda x: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[x])
            
            # Family Information
            st.subheader("Family & Travel Details")
            col2a, col2b = st.columns(2)
            with col2a:
                sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
            with col2b:
                parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
            
            fare = st.slider("Ticket Fare (£)", 0, 200, 50, 5)
            cabin = st.text_input("Cabin Number (Optional)", "")
            
            submitted = st.form_submit_button("🚀 Analyze Survival Probability")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="result-section">
            <h3 style='color: #2d3748; margin-bottom: 1.5rem;'>📊 Analysis Results</h3>
        """, unsafe_allow_html=True)
        
        if submitted:
            with st.spinner("Analyzing survival factors..."):
                # Create passenger data
                passenger_data = pd.DataFrame([{
                    'PassengerId': 999,
                    'Name': name,
                    'Pclass': pclass,
                    'Sex': sex,
                    'Age': age,
                    'SibSp': sibsp,
                    'Parch': parch,
                    'Fare': fare,
                    'Embarked': embarked,
                    'Cabin': cabin
                }])
                
                # Make prediction
                prediction, probability = predictor.predict(passenger_data)
                
                # Display results
                if prediction == 1:
                    st.markdown(f"""
                    <div class="prediction-card survived">
                        <div style="display: flex; align-items: center; margin-bottom: 1rem;">
                            <span style="font-size: 2rem; margin-right: 1rem;">✅</span>
                            <div>
                                <h3 style="margin: 0; color: #22543d;">High Survival Probability</h3>
                                <p style="margin: 0; color: #38a169;">This passenger profile suggests likely survival</p>
                            </div>
                        </div>
                        <div style="background: white; padding: 1rem; border-radius: 8px; text-align: center;">
                            <h2 style="margin: 0; color: #22543d; font-size: 2.5rem;">{probability:.1%}</h2>
                            <p style="margin: 0; color: #4a5568;">Survival Probability</p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="prediction-card not-survived">
                        <div style="display: flex; align-items: center; margin-bottom: 1rem;">
                            <span style="font-size: 2rem; margin-right: 1rem;">❌</span>
                            <div>
                                <h3 style="margin: 0; color: #742a2a;">Low Survival Probability</h3>
                                <p style="margin: 0; color: #e53e3e;">This passenger profile suggests unlikely survival</p>
                            </div>
                        </div>
                        <div style="background: white; padding: 1rem; border-radius: 8px; text-align: center;">
                            <h2 style="margin: 0; color: #742a2a; font-size: 2.5rem;">{probability:.1%}</h2>
                            <p style="margin: 0; color: #4a5568;">Survival Probability</p>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Probability gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Survival Confidence", 'font': {'size': 16}},
                    gauge={
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#4c51bf"},
                        'steps': [
                            {'range': [0, 30], 'color': "#fed7d7"},
                            {'range': [30, 70], 'color': "#feebc8"},
                            {'range': [70, 100], 'color': "#c6f6d5"}],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50}
                    }))
                
                fig.update_layout(height=250)
                st.plotly_chart(fig, use_container_width=True)
                
                # Key influencing factors
                st.subheader("Key Survival Factors")
                factors = []
                
                if sex == "female":
                    factors.append(("Female passenger", "+62% average survival rate", "positive"))
                if pclass == 1:
                    factors.append(("First Class ticket", "+59% survival advantage", "positive"))
                if age < 16:
                    factors.append(("Child passenger", "+45% survival rate", "positive"))
                if age > 50:
                    factors.append(("Senior passenger", "-25% survival rate", "negative"))
                if sibsp + parch > 0:
                    factors.append(("Traveling with family", "Variable impact", "neutral"))
                if fare > 100:
                    factors.append(("Expensive ticket", "+40% survival correlation", "positive"))
                
                for factor, impact, trend in factors:
                    icon = {"positive": "📈", "negative": "📉", "neutral": "⚖️"}[trend]
                    st.markdown(f"""
                    <div class="feature-highlight">
                        <div style="display: flex; align-items: center;">
                            <span style="font-size: 1.2rem; margin-right: 0.5rem;">{icon}</span>
                            <div>
                                <strong>{factor}</strong>
                                <div style="color: #718096; font-size: 0.9rem;">{impact}</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        else:
            st.info("👆 Enter passenger details and click 'Analyze Survival Probability' to see results")
        
        st.markdown("</div>", unsafe_allow_html=True)

def show_data_analysis(predictor):
    st.markdown('<h2 class="section-header">Titanic Dataset Exploration</h2>', unsafe_allow_html=True)
    
    # Train model first to get data
    accuracy, train_df = predictor.train_model()
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>Total Passengers</h3>
            <h2 style="font-size: 2.5rem; margin: 0.5rem 0;">{len(train_df)}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        survival_rate = train_df['Survived'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Overall Survival Rate</h3>
            <h2 style="font-size: 2.5rem; margin: 0.5rem 0;">{survival_rate:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_age = train_df['Age'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Average Age</h3>
            <h2 style="font-size: 2.5rem; margin: 0.5rem 0;">{avg_age:.1f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_fare = train_df['Fare'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Average Fare</h3>
            <h2 style="font-size: 2.5rem; margin: 0.5rem 0;">£{avg_fare:.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Data preview
    st.subheader("Dataset Preview")
    st.dataframe(train_df.head(8), use_container_width=True)
    
    # Interactive charts
    st.subheader("Survival Analysis by Category")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Survival by class
        if 'Pclass' in train_df.columns:
            class_survival = train_df.groupby('Pclass')['Survived'].mean()
            fig1 = px.bar(
                x=['First Class', 'Second Class', 'Third Class'],
                y=class_survival.values,
                title="Survival Rate by Passenger Class",
                labels={'x': 'Passenger Class', 'y': 'Survival Rate'},
                color=class_survival.values,
                color_continuous_scale='Blues'
            )
            fig1.update_layout(showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # Survival by gender
        if 'Sex' in train_df.columns:
            gender_survival = train_df.groupby('Sex')['Survived'].mean()
            fig2 = px.pie(
                values=gender_survival.values,
                names=['Male', 'Female'],
                title="Survival Distribution by Gender",
                color_discrete_sequence=px.colors.sequential.RdBu
            )
            st.plotly_chart(fig2, use_container_width=True)
    
    # Additional insights
    col1, col2 = st.columns(2)
    
    with col1:
        # Age distribution
        if 'Age' in train_df.columns:
            fig3 = px.histogram(
                train_df, 
                x='Age', 
                color='Survived', 
                title="Age Distribution by Survival Status",
                nbins=20,
                color_discrete_sequence=['#e53e3e', '#38a169']
            )
            st.plotly_chart(fig3, use_container_width=True)
    
    with col2:
        # Fare analysis
        if 'Fare' in train_df.columns:
            fig4 = px.box(
                train_df, 
                x='Survived', 
                y='Fare', 
                title="Ticket Fare Distribution by Survival",
                color='Survived',
                color_discrete_sequence=['#e53e3e', '#38a169']
            )
            fig4.update_xaxes(tickvals=[0, 1], ticktext=['Perished', 'Survived'])
            st.plotly_chart(fig4, use_container_width=True)

def show_model_info(predictor):
    st.markdown('<h2 class="section-header">Machine Learning Model Details</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: #f7fafc; padding: 2rem; border-radius: 12px; border-left: 4px solid #4299e1;'>
        <h3 style='color: #2d3748; margin-bottom: 1rem;'>Model Architecture & Methodology</h3>
        <p>This predictive model uses ensemble learning techniques to analyze historical passenger data and estimate survival probabilities based on key demographic and travel factors.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style='background: white; padding: 1.5rem; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin: 1rem 0;'>
            <h4>🔄 Algorithm</h4>
            <p><strong>Random Forest Classifier</strong></p>
            <p>An ensemble method that combines multiple decision trees to improve predictive accuracy and control over-fitting.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style='background: white; padding: 1.5rem; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin: 1rem 0;'>
            <h4>🎯 Key Features</h4>
            <ul>
            <li>Passenger class and demographic information</li>
            <li>Age, gender, and family relationships</li>
            <li>Ticket fare and embarkation details</li>
            <li>Engineered features (titles, family size)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='background: white; padding: 1.5rem; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin: 1rem 0;'>
            <h4>⚙️ Technical Specifications</h4>
            <p>• <strong>100 decision trees</strong> in the ensemble</p>
            <p>• <strong>Maximum depth: 10 levels</strong> per tree</p>
            <p>• <strong>Advanced feature engineering</strong> pipeline</p>
            <p>• <strong>Robust data preprocessing</strong> for missing values</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Train and show model performance
    accuracy, train_df = predictor.train_model()
    
    st.markdown(f"""
    <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 2rem; border-radius: 12px; text-align: center; margin: 2rem 0;'>
        <h3>Model Performance Metrics</h3>
        <h1 style='font-size: 3rem; margin: 1rem 0;'>{accuracy:.1%}</h1>
        <p>Training Accuracy Score</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature importance visualization
    if predictor.model is not None:
        st.subheader("Feature Importance Analysis")
        feature_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'Title', 'FamilySize', 'IsAlone']
        importance_df = pd.DataFrame({
            'Feature': feature_columns,
            'Importance': predictor.model.feature_importances_
        }).sort_values('Importance', ascending=True)
        
        fig = px.bar(
            importance_df, 
            x='Importance', 
            y='Feature', 
            title='Relative Importance of Predictive Features',
            orientation='h',
            color='Importance',
            color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Model interpretation
        st.markdown("""
        <div style='background: #f0fff4; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #38a169; margin: 1rem 0;'>
            <h4>📊 Interpretation Notes</h4>
            <p>Feature importance indicates which factors most significantly influence the model's predictions. 
            Higher values suggest stronger predictive power for determining survival outcomes.</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()