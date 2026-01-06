import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- 1. SETUP & LOAD ---
st.set_page_config(page_title="Profit AI Dashboard", layout="wide")

@st.cache_resource
def load_assets():
    try:
        model = joblib.load('profit_model.pkl')
        scaler = joblib.load('scaler.pkl')
        features = joblib.load('model_features.pkl')
        return model, scaler, features
    except FileNotFoundError:
        st.error("⚠️ Error: Model files not found. Please make sure 'profit_model.pkl', 'scaler.pkl', and 'model_features.pkl' are in the same folder.")
        return None, None, None

model, scaler, features = load_assets()

# --- 2. SIDEBAR NAVIGATION ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["💰 Profit Predictor", "🧠 AI Explainability"])

if model is not None:
    
    # --- SHARED PREDICTION FUNCTION ---
    def make_prediction_raw(row_df):
        # 1. Encode
        encoded = pd.get_dummies(row_df)
        # 2. Align
        aligned = encoded.reindex(columns=features, fill_value=0)
        # 3. Scale
        scaled = scaler.transform(aligned)
        return scaled

    def make_prediction(sales_in, qty_in, disc_in, reg_in, cat_in, state_in):
        row = pd.DataFrame({
            'Sales': [sales_in], 'Quantity': [qty_in], 'Discount': [disc_in],
            'Region': [reg_in], 'Category': [cat_in], 'State': [state_in],
            'Ship Mode': ['Standard Class'], 'Segment': ['Consumer']
        })
        scaled_data = make_prediction_raw(row)
        pred = model.predict(scaled_data)[0]
        return pred, scaled_data

    # --- SHARED INPUTS (Sidebar) ---
    st.sidebar.header("🛠️ Deal Parameters")
    sales = st.sidebar.number_input("Sales Amount ($)", min_value=0.0, value=500.0, step=10.0)
    quantity = st.sidebar.number_input("Quantity", min_value=1, value=2)
    discount = st.sidebar.slider("Discount", 0.0, 0.8, 0.0, step=0.05)
    region = st.sidebar.selectbox("Region", ["West", "East", "Central", "South"])
    category = st.sidebar.selectbox("Category", ["Technology", "Furniture", "Office Supplies"])
    state = st.sidebar.selectbox("State", ["California", "New York", "Texas", "Washington", "Florida"])

    # Calculate current status
    current_profit, current_scaled_input = make_prediction(sales, quantity, discount, region, category, state)

    # ==========================================
    # PAGE 1: THE PREDICTOR (Dashboard)
    # ==========================================
    if page == "💰 Profit Predictor":
        
        st.title("🚀 Smart Profit Predictor")
        st.markdown("### AI-Powered Deal Analysis")
        st.divider()

        # --- KPIS ---
        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Profit", f"${current_profit:.2f}", delta_color="normal")
        col2.metric("Profit Margin", f"{(current_profit/sales)*100:.1f}%" if sales > 0 else "0%")
        col3.metric("Risk Level", "High" if current_profit < 0 else "Low", delta_color="inverse")

        st.divider()

        # --- CHARTS ---
        left_chart, right_chart = st.columns(2)

        with left_chart:
            st.subheader("📉 Discount Sensitivity")
            discounts_to_test = np.linspace(0, 0.8, 10)
            profits_simulated = []
            for d in discounts_to_test:
                p, _ = make_prediction(sales, quantity, d, region, category, state)
                profits_simulated.append(p)
            
            fig1, ax1 = plt.subplots(figsize=(5, 3))
            ax1.plot(discounts_to_test, profits_simulated, marker='o', color='teal')
            ax1.axhline(0, color='red', linestyle='--')
            ax1.plot(discount, current_profit, marker='*', color='gold', markersize=15, label="Current")
            ax1.set_xlabel("Discount Rate")
            ax1.set_ylabel("Profit ($)")
            ax1.legend()
            st.pyplot(fig1)

        with right_chart:
            st.subheader("📊 Deal Health")
            status = "Great!" if current_profit > 100 else ("Profitable" if current_profit > 0 else "LOSS")
            color = 'green' if current_profit > 100 else ('blue' if current_profit > 0 else 'red')
            
            fig2, ax2 = plt.subplots(figsize=(5, 3))
            ax2.barh(["Deal"], [current_profit], color=color)
            ax2.set_xlim(-500, 500)
            ax2.axvline(0, color='black')
            ax2.set_title(f"Status: {status}")
            st.pyplot(fig2)

    # ==========================================
    # PAGE 2: AI EXPLAINABILITY (Advanced)
    # ==========================================
    elif page == "🧠 AI Explainability":
        
        st.title("🧠 Inside the Brain of the AI")
        st.markdown("Understanding **why** the model predicts what it predicts.")
        st.divider()

        # --- TAB 1: FEATURE IMPORTANCE ---
        tab1, tab2, tab3 = st.tabs(["Global Importance", "Feature Explorer", "Confidence Check"])

        with tab1:
            st.subheader("🌎 Global Feature Importance")
            st.caption("Which factors affect profit the most across ALL data?")
            
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feature_imp_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)
                
                fig3, ax3 = plt.subplots(figsize=(8, 4))
                sns.barplot(data=feature_imp_df.head(8), x='Importance', y='Feature', palette='viridis', ax=ax3)
                st.pyplot(fig3)
                st.info(f"💡 The AI says **{feature_imp_df.iloc[0]['Feature']}** is the #1 driver of profit.")
            else:
                st.warning("Model does not support feature importance.")

        with tab2:
            st.subheader("📈 Interactive Feature Explorer")
            st.caption("See how changing ONE variable affects the profit (while holding others constant).")
            
            # Dropdown to choose feature
            feature_to_explore = st.selectbox("Select a Feature to Analyze:", ["Sales", "Quantity", "Discount", "Category"])
            
            fig4, ax4 = plt.subplots(figsize=(8, 4))
            
            if feature_to_explore in ["Sales", "Quantity", "Discount"]:
                # Numerical Simulation
                if feature_to_explore == "Sales":
                    x_vals = np.linspace(0, 5000, 20)
                    y_vals = [make_prediction(x, quantity, discount, region, category, state)[0] for x in x_vals]
                    current_x = sales
                elif feature_to_explore == "Quantity":
                    x_vals = range(1, 15)
                    y_vals = [make_prediction(sales, x, discount, region, category, state)[0] for x in x_vals]
                    current_x = quantity
                else: # Discount
                    x_vals = np.linspace(0, 0.8, 20)
                    y_vals = [make_prediction(sales, quantity, x, region, category, state)[0] for x in x_vals]
                    current_x = discount

                ax4.plot(x_vals, y_vals, marker='o', color='purple', linewidth=2)
                ax4.axhline(0, color='red', linestyle='--', alpha=0.5)
                ax4.plot(current_x, current_profit, marker='*', color='gold', markersize=20, label="Current Deal")
                ax4.set_xlabel(feature_to_explore)
                ax4.set_ylabel("Predicted Profit")
                ax4.legend()
                
            else:
                # Categorical Simulation (Category)
                cats = ["Furniture", "Office Supplies", "Technology"]
                y_vals = [make_prediction(sales, quantity, discount, region, c, state)[0] for c in cats]
                
                colors = ['red' if y < 0 else 'green' for y in y_vals]
                ax4.bar(cats, y_vals, color=colors)
                ax4.axhline(0, color='black')
                ax4.set_ylabel("Predicted Profit")
            
            st.pyplot(fig4)
            st.write("This chart helps you understand the **Trend** or **Relationship** the model has learned.")

        with tab3:
            st.subheader("🗳️ Prediction Confidence (Tree Voting)")
            st.caption("The Random Forest is made of 100 trees. Do they all agree?")
            
            # Access individual trees in the forest
            if hasattr(model, 'estimators_'):
                # Get predictions from all 100 trees
                all_tree_preds = [tree.predict(current_scaled_input)[0] for tree in model.estimators_]
                
                fig5, ax5 = plt.subplots(figsize=(8, 4))
                sns.histplot(all_tree_preds, kde=True, color="blue", ax=ax5)
                ax5.axvline(0, color='red', linestyle='--', label="Zero Profit")
                ax5.axvline(current_profit, color='gold', linewidth=3, label="Final Prediction")
                ax5.set_xlabel("Profit Prediction per Tree")
                ax5.legend()
                st.pyplot(fig5)
                
                # Logic for interpretation
                spread = np.std(all_tree_preds)
                if spread > 50:
                    st.warning(f"⚠️ **High Uncertainty:** The trees are disagreeing significantly (Spread: {spread:.0f}). Be careful.")
                else:
                    st.success(f"✅ **High Confidence:** Most trees agree on the outcome (Spread: {spread:.0f}).")
            else:
                st.write("Confidence visualization not available for this model type.")