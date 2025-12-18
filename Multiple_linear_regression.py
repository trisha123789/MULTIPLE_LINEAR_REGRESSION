
import streamlit as st
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Page config
st.set_page_config(page_title="Multiple Linear Regression App", layout="centered")

# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# Title
st.markdown("""
<div class="card">
    <h1>Multiple Linear Regression App</h1>
    <p>Predict <b>Tip Amount</b> using <b>Total Bill & Group Size</b></p>
</div>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    return sns.load_dataset("tips")

df = load_data()

# Dataset preview
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df[['total_bill', 'size', 'tip']].head())
st.markdown("</div>", unsafe_allow_html=True)

# Features & Target
X = df[['total_bill', 'size']]
y = df['tip']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
adj_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1)

# Visualization (Actual vs Predicted)
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("Actual vs Predicted Tip Amount")

fig, ax = plt.subplots()
ax.scatter(y_test, y_pred, alpha=0.6)
ax.plot([y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        linestyle="--")
ax.set_xlabel("Actual Tip ($)")
ax.set_ylabel("Predicted Tip ($)")
st.pyplot(fig)

st.markdown("</div>", unsafe_allow_html=True)

# Performance metrics
st.subheader("📊 Model Performance")

c1, c2 = st.columns(2)
with c1:
    st.markdown(f"""
    <div class="card">
        <h3>📉 MAE</h3>
        <h2>{mae:.2f}</h2>
        <p>Average prediction error</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="card">
        <h3>📐 RMSE</h3>
        <h2>{rmse:.2f}</h2>
        <p>Penalizes large errors</p>
    </div>
    """, unsafe_allow_html=True)

c3, c4 = st.columns(2)
with c3:
    st.markdown(f"""
    <div class="card">
        <h3>📈 R² Score</h3>
        <h2>{r2:.2f}</h2>
        <p>Explained variance</p>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="card">
        <h3>🧠 Adjusted R²</h3>
        <h2>{adj_r2:.2f}</h2>
        <p>Model reliability</p>
    </div>
    """, unsafe_allow_html=True)

# Model interpretation
# Beautiful Model Interpretation as individual cards
st.subheader("🧠 Model Interpretation")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="card">
        <h4>Total Bill</h4>
        <h2 style='color:#FF5733;'>{model.coef_[0]:.3f}</h2>
        <p>Coefficient</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="card">
        <h4>Group Size</h4>
        <h2 style='color:#33C1FF;'>{model.coef_[1]:.3f}</h2>
        <p>Coefficient</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="card">
        <h4>Intercept</h4>
        <h2 style='color:#28A745;'>{model.intercept_:.3f}</h2>
        <p>Bias Term</p>
    </div>
    """, unsafe_allow_html=True)

































# Prediction section
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("Predict Tip Amount")

bill_input = st.number_input(
    "Total Bill ($)",
    min_value=float(df.total_bill.min()),
    max_value=float(df.total_bill.max()),
    value=30.0,
    step=1.0
)

size_input = st.number_input(
    "Group Size",
   
    min_value=int(df['size'].min()),
max_value=int(df['size'].max()),

    
    
    value=2,
    step=1
)

if st.button("💸 Predict Tip"):
    input_scaled = scaler.transform([[bill_input, size_input]])
    tip_pred = model.predict(input_scaled)

    st.markdown(
        f"""
        <div class='prediction-box'>
            Predicted tip for <b>${bill_input:.2f}</b> with
            <b>{size_input} people</b> is
            <b>${tip_pred[0]:.2f}</b>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("</div>", unsafe_allow_html=True)
