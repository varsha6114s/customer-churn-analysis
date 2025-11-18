"""
Interactive Streamlit Dashboard for Customer Churn Analysis
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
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
        border-left: 4px solid #1f77b4;
    }
    .risk-high {
        color: #e74c3c;
        font-weight: bold;
    }
    .risk-medium {
        color: #f39c12;
        font-weight: bold;
    }
    .risk-low {
        color: #2ecc71;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load customer data"""
    if os.path.exists('data/customer_data_segmented.csv'):
        df = pd.read_csv('data/customer_data_segmented.csv')
    else:
        df = pd.read_csv('data/customer_data.csv')
        df['segment'] = 0
    return df

@st.cache_resource
def load_model():
    """Load trained churn prediction model"""
    try:
        model = joblib.load('models/best_churn_model.joblib')
        scaler = joblib.load('models/scaler.joblib')
        return model, scaler
    except:
        return None, None

def main():
    """Main dashboard function"""
    
    # Header
    st.markdown('<p class="main-header">📊 Customer Retention & Churn Analysis Dashboard</p>', 
                unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    model, scaler = load_model()
    
    # Sidebar
    st.sidebar.title("🎛️ Dashboard Controls")
    
    page = st.sidebar.radio(
        "Select View",
        ["📈 Overview", "👥 Customer Segments", "🔮 Churn Prediction", "💡 Recommendations"]
    )
    
    # Overview Page
    if page == "📈 Overview":
        show_overview(df)
    
    # Segments Page
    elif page == "👥 Customer Segments":
        show_segments(df)
    
    # Prediction Page
    elif page == "🔮 Churn Prediction":
        show_prediction(df, model, scaler)
    
    # Recommendations Page
    elif page == "💡 Recommendations":
        show_recommendations(df)

def show_overview(df):
    """Display overview metrics and charts"""
    st.header("📈 Business Overview")
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Customers",
            value=f"{len(df):,}",
            delta=None
        )
    
    with col2:
        churn_rate = df['churn'].mean()
        st.metric(
            label="Overall Churn Rate",
            value=f"{churn_rate:.1%}",
            delta=f"{churn_rate - 0.25:.1%}" if churn_rate < 0.25 else f"+{churn_rate - 0.25:.1%}",
            delta_color="inverse"
        )
    
    with col3:
        avg_revenue = df['monthly_charges'].mean()
        st.metric(
            label="Avg Monthly Revenue",
            value=f"${avg_revenue:.2f}",
            delta=None
        )
    
    with col4:
        at_risk = len(df[df['churn'] == 1])
        st.metric(
            label="Churned Customers",
            value=f"{at_risk:,}",
            delta=f"{at_risk/len(df):.1%}",
            delta_color="inverse"
        )
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Churn distribution
        churn_counts = df['churn'].value_counts()
        fig = go.Figure(data=[go.Pie(
            labels=['Retained', 'Churned'],
            values=churn_counts.values,
            hole=0.4,
            marker_colors=['#2ecc71', '#e74c3c']
        )])
        fig.update_layout(
            title="Customer Retention Status",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Churn by contract type
        churn_contract = df.groupby('contract_type')['churn'].mean().reset_index()
        fig = px.bar(
            churn_contract,
            x='contract_type',
            y='churn',
            title="Churn Rate by Contract Type",
            labels={'churn': 'Churn Rate', 'contract_type': 'Contract Type'},
            color='churn',
            color_continuous_scale='Reds'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Additional charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Satisfaction vs Churn
        satisfaction_churn = df.groupby('satisfaction_score')['churn'].mean().reset_index()
        fig = px.line(
            satisfaction_churn,
            x='satisfaction_score',
            y='churn',
            title="Churn Rate by Satisfaction Score",
            markers=True,
            labels={'churn': 'Churn Rate', 'satisfaction_score': 'Satisfaction Score'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Monthly charges distribution
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df[df['churn'] == 0]['monthly_charges'],
            name='Retained',
            marker_color='#2ecc71',
            opacity=0.7
        ))
        fig.add_trace(go.Histogram(
            x=df[df['churn'] == 1]['monthly_charges'],
            name='Churned',
            marker_color='#e74c3c',
            opacity=0.7
        ))
        fig.update_layout(
            title="Monthly Charges Distribution",
            xaxis_title="Monthly Charges ($)",
            yaxis_title="Count",
            barmode='overlay',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

def show_segments(df):
    """Display customer segmentation analysis"""
    st.header("👥 Customer Segments")
    
    if 'segment' not in df.columns:
        st.warning("⚠️ Segmentation data not available. Please run segmentation.py first.")
        return
    
    # Segment selector
    segments = sorted(df['segment'].unique())
    selected_segment = st.sidebar.selectbox("Select Segment", ["All"] + [f"Segment {s}" for s in segments])
    
    if selected_segment == "All":
        df_filtered = df
    else:
        seg_num = int(selected_segment.split()[-1])
        df_filtered = df[df['segment'] == seg_num]
    
    # Segment metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Customers", f"{len(df_filtered):,}")
    
    with col2:
        st.metric("Churn Rate", f"{df_filtered['churn'].mean():.1%}")
    
    with col3:
        st.metric("Avg Satisfaction", f"{df_filtered['satisfaction_score'].mean():.2f}")
    
    with col4:
        st.metric("Avg Usage Score", f"{df_filtered['feature_usage_score'].mean():.1f}")
    
    st.markdown("---")

    # Segment comparison
    col1, col2 = st.columns(2)
    
    with col1:
        # Segment sizes
        segment_sizes = df.groupby('segment').size().reset_index(name='count')
        fig = px.bar(
            segment_sizes,
            x='segment',
            y='count',
            title="Customer Distribution by Segment",
            labels={'segment': 'Segment', 'count': 'Number of Customers'},
            color='count',
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Churn by segment
        churn_by_segment = df.groupby('segment')['churn'].mean().reset_index()
        fig = px.bar(
            churn_by_segment,
            x='segment',
            y='churn',
            title="Churn Rate by Segment",
            labels={'segment': 'Segment', 'churn': 'Churn Rate'},
            color='churn',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Segment characteristics
    st.subheader("Segment Characteristics")
    
    segment_features = [
        'account_age_days', 'monthly_charges', 'login_frequency',
        'feature_usage_score', 'satisfaction_score', 'days_since_last_login'
    ]
    
    segment_profiles = df.groupby('segment')[segment_features].mean()
    
    # Normalize for heatmap
    segment_profiles_norm = (segment_profiles - segment_profiles.min()) / (segment_profiles.max() - segment_profiles.min())
    
    fig = px.imshow(
        segment_profiles_norm.T,
        labels=dict(x="Segment", y="Feature", color="Normalized Value"),
        x=[f"Segment {i}" for i in segment_profiles_norm.index],
        y=[f.replace('_', ' ').title() for f in segment_features],
        color_continuous_scale='YlOrRd',
        title="Normalized Segment Profiles"
    )
    st.plotly_chart(fig, use_container_width=True)

def show_prediction(df, model, scaler):
    """Display churn prediction interface"""
    st.header("🔮 Churn Prediction")
    
    if model is None:
        st.warning("⚠️ Model not available. Please run churn_model.py first.")
        return
    
    st.subheader("Predict Customer Churn Risk")
    
    col1, col2 = st.columns(2)
    
    with col1:
        account_age = st.number_input("Account Age (days)", min_value=1, max_value=2000, value=365)
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=200.0, value=50.0)
        total_charges = st.number_input("Total Charges ($)", min_value=10.0, max_value=10000.0, value=600.0)
        login_frequency = st.number_input("Login Frequency (per month)", min_value=0, max_value=100, value=15)
        session_duration = st.number_input("Avg Session Duration (min)", min_value=0.0, max_value=200.0, value=30.0)
    
    with col2:
        feature_usage = st.slider("Feature Usage Score", min_value=0.0, max_value=100.0, value=50.0)
        support_tickets = st.number_input("Support Tickets", min_value=0, max_value=20, value=2)
        satisfaction = st.selectbox("Satisfaction Score", [1, 2, 3, 4, 5], index=2)
        days_since_login = st.number_input("Days Since Last Login", min_value=0, max_value=90, value=5)
        contract_type = st.selectbox("Contract Type", ['Month-to-Month', 'One Year', 'Two Year'])
        payment_method = st.selectbox("Payment Method", 
                                      ['Electronic Check', 'Credit Card', 'Bank Transfer', 'Mailed Check'])
    
    if st.button("🎯 Predict Churn Risk", type="primary"):
        # Encode categorical variables
        contract_encoding = {'Month-to-Month': 0, 'One Year': 1, 'Two Year': 2}
        payment_encoding = {'Bank Transfer': 0, 'Credit Card': 1, 'Electronic Check': 2, 'Mailed Check': 3}
        
        # Create feature array
        features = np.array([[
            account_age, monthly_charges, total_charges, login_frequency,
            session_duration, feature_usage, support_tickets, satisfaction,
            days_since_login, contract_encoding[contract_type], payment_encoding[payment_method]
        ]])
        
        # Make prediction
        try:
            churn_proba = model.predict_proba(features)[0][1]
            
            st.markdown("---")
            st.subheader("Prediction Results")
            
            # Risk level
            if churn_proba > 0.7:
                risk_level = "🔴 HIGH RISK"
                risk_class = "risk-high"
                recommendation = "Immediate intervention required. Assign dedicated account manager."
            elif churn_proba > 0.4:
                risk_level = "🟡 MEDIUM RISK"
                risk_class = "risk-medium"
                recommendation = "Proactive engagement needed. Increase touchpoints."
            else:
                risk_level = "🟢 LOW RISK"
                risk_class = "risk-low"
                recommendation = "Customer is stable. Focus on upselling opportunities."
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f'<p class="{risk_class}" style="font-size: 2rem;">{risk_level}</p>', 
                           unsafe_allow_html=True)
                st.metric("Churn Probability", f"{churn_proba:.1%}")
            
            with col2:
                # Gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=churn_proba * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Churn Risk Score"},
                    gauge={
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 40], 'color': "#2ecc71"},
                            {'range': [40, 70], 'color': "#f39c12"},
                            {'range': [70, 100], 'color': "#e74c3c"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 70
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            st.info(f"💡 **Recommendation:** {recommendation}")
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
    
    # Batch prediction
    st.markdown("---")
    st.subheader("📊 Batch Churn Analysis")
    
    # Top at-risk customers
    if 'churn' in df.columns:
        at_risk_df = df[df['churn'] == 1].sort_values('monthly_charges', ascending=False).head(10)
        
        st.write("**Top 10 High-Value At-Risk Customers**")
        display_df = at_risk_df[['customer_id', 'monthly_charges', 'satisfaction_score', 
                                  'days_since_last_login', 'contract_type']].copy()
        display_df.columns = ['Customer ID', 'Monthly Charges', 'Satisfaction', 
                              'Days Since Login', 'Contract']
        st.dataframe(display_df, use_container_width=True)

def show_recommendations(df):
    """Display actionable recommendations"""
    st.header("💡 Retention Strategies & Recommendations")
    
    # Overall recommendations
    st.subheader("🎯 Key Insights")
    
    churn_rate = df['churn'].mean()
    avg_satisfaction = df['satisfaction_score'].mean()
    
    insights = []
    
    if churn_rate > 0.25:
        insights.append("⚠️ **High churn rate detected** - Overall churn is above industry average (25%)")
    
    if avg_satisfaction < 3.5:
        insights.append("📉 **Low satisfaction scores** - Customer satisfaction needs improvement")
    
    # Contract type analysis
    month_to_month_churn = df[df['contract_type'] == 'Month-to-Month']['churn'].mean()
    if month_to_month_churn > 0.4:
        insights.append("📝 **Month-to-month contracts are high risk** - Consider incentivizing longer contracts")
    
    # Engagement analysis
    low_engagement = df[df['login_frequency'] < 5]['churn'].mean()
    if low_engagement > 0.4:
        insights.append("📱 **Low engagement correlates with churn** - Implement re-engagement campaigns")
    
    for insight in insights:
        st.markdown(insight)
    
    st.markdown("---")
    
    # Segment-specific recommendations
    if 'segment' in df.columns:
        st.subheader("📋 Segment-Specific Action Plans")
        
        for segment in sorted(df['segment'].unique()):
            segment_data = df[df['segment'] == segment]
            churn_rate = segment_data['churn'].mean()
            
            with st.expander(f"**Segment {segment}** - {len(segment_data)} customers ({churn_rate:.1%} churn rate)"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Segment Characteristics:**")
                    st.write(f"- Avg Account Age: {segment_data['account_age_days'].mean():.0f} days")
                    st.write(f"- Avg Monthly Charges: ${segment_data['monthly_charges'].mean():.2f}")
                    st.write(f"- Avg Satisfaction: {segment_data['satisfaction_score'].mean():.2f}/5")
                    st.write(f"- Avg Usage Score: {segment_data['feature_usage_score'].mean():.1f}/100")
                
                with col2:
                    st.write("**Recommended Actions:**")
                    
                    if churn_rate > 0.3:
                        st.write("🔴 **Priority: HIGH**")
                        st.write("- Assign dedicated account managers")
                        st.write("- Offer retention discounts (10-20%)")
                        st.write("- Schedule quarterly business reviews")
                    elif churn_rate > 0.2:
                        st.write("🟡 **Priority: MEDIUM**")
                        st.write("- Increase communication frequency")
                        st.write("- Provide product training")
                        st.write("- Send personalized content")
                    else:
                        st.write("🟢 **Priority: LOW**")
                        st.write("- Focus on upselling opportunities")
                        st.write("- Request referrals")
                        st.write("- Maintain current engagement")
    
    # Action items
    st.markdown("---")
    st.subheader("✅ Immediate Action Items")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Short-term (1-3 months):**")
        st.write("1. Contact high-risk customers immediately")
        st.write("2. Launch satisfaction survey")
        st.write("3. Implement automated engagement emails")
        st.write("4. Create customer success playbook")
    
    with col2:
        st.write("**Long-term (3-12 months):**")
        st.write("1. Develop loyalty program")
        st.write("2. Enhance product features based on feedback")
        st.write("3. Build predictive early warning system")
        st.write("4. Establish customer advisory board")

if __name__ == "__main__":
    main()
