import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy.integrate import quad

T_END = 6.0
# -----------------------------
# Model parameters
# -----------------------------
G0 = 90.0       # fasting baseline glucose in mg/dL
ALPHA = 0.5     # mg/dL per gram of carbs, used to scale A
K = 1.2         # decay rate in 1/hour

# :contentReference[oaicite:0]{index=0} = 6.0

# Display bands / thresholds
LOW_ALERT = 70.0          # common low blood sugar alert threshold
GENERAL_HIGH = 100.0      # healthy-population upper reference; fasting prediabetes starts at 100 mg/dL


# -----------------------------
# Core calculus model
# G(t) = G0 + A * t * e^(-k t)
# -----------------------------
def glucose_curve(t: np.ndarray, carbs_g: float) -> np.ndarray:
    """Evaluate the glucose model G(t) for a NumPy array of times t."""
    A = ALPHA * carbs_g
    return G0 + A * t * np.exp(-K * t)


def glucose_prime(t: np.ndarray, carbs_g: float) -> np.ndarray:
    """
    First derivative:
        G'(t) = A * e^(-k t) * (1 - k t)

    In calculus, setting G'(t) = 0 helps find both local maxima and local minima.
    For this glucose model, the biologically meaningful critical point is the maximum,
    which corresponds to the glucose peak.
    """
    A = ALPHA * carbs_g
    return A * np.exp(-K * t) * (1.0 - K * t)


def glucose_double_prime(t: np.ndarray, carbs_g: float) -> np.ndarray:
    """
    Second derivative:
        G''(t) = A * k * e^(-k t) * (k t - 2)

    An inflection point is a point on a curve where the concavity changes.
    """
    A = ALPHA * carbs_g
    return A * K * np.exp(-K * t) * (K * t - 2.0)


def peak_time() -> float:
    """Analytic peak time from G'(t)=0."""
    return 1.0 / K


def inflection_time() -> float:
    """Analytic inflection time from G''(t)=0."""
    return 2.0 / K


def auc(carbs_g: float, t_end: float = T_END) -> float:
    """
    Total area under the curve:
        AUC = ∫_0^T G(t) dt
    computed numerically using scipy.integrate.quad.
    """
    integrand = lambda t: float(glucose_curve(np.array([t]), carbs_g)[0])
    value, _ = quad(integrand, 0.0, t_end)
    return value


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Glucose Surge Model", layout="wide")

st.title("Interactive Glucose Surge Model")
st.write(
    "This app models post-meal blood glucose using "
    r"$G(t) = G_0 + A t e^{-kt}$, where $A$ scales with carbohydrate intake."
)

with st.sidebar:
    st.header("Meal Input")
    carbs = st.number_input(
        "How many grams of carbs did you eat?",
        min_value=0,
        max_value=500,
        value=50,
        step=1,
    )

    # Key metrics under the input on the left side.
    t_peak = peak_time()
    t_inflect = inflection_time()

    G_peak = float(glucose_curve(np.array([t_peak]), carbs)[0])
    G_inflect = float(glucose_curve(np.array([t_inflect]), carbs)[0])
    total_auc = auc(carbs, T_END)

    st.subheader("Key Metrics")
    st.metric("Peak Glucose", f"{G_peak:.2f} mg/dL")
    st.metric("Time to Peak", f"{t_peak:.2f} hours")
    st.metric("Total AUC (0–6h)", f"{total_auc:.2f} mg·h/dL")


# Time grid for plotting
t = np.linspace(0.0, T_END, 600)
G = glucose_curve(t, carbs)

# Analytic points
t_peak = peak_time()
t_inflect = inflection_time()

G_peak = float(glucose_curve(np.array([t_peak]), carbs)[0])
G_inflect = float(glucose_curve(np.array([t_inflect]), carbs)[0])
total_auc = auc(carbs, T_END)

# -----------------------------
# Interactive Plotly figure
# -----------------------------
fig = go.Figure()

# Main glucose curve
fig.add_trace(
    go.Scatter(
        x=t,
        y=G,
        mode="lines",
        name="Glucose G(t)",
        line=dict(width=3),
    )
)

# Peak marker
fig.add_trace(
    go.Scatter(
        x=[t_peak],
        y=[G_peak],
        mode="markers+text",
        name="Peak",
        marker=dict(size=12, symbol="circle"),
        text=["Peak"],
        textposition="top center",
    )
)

# Inflection marker
fig.add_trace(
    go.Scatter(
        x=[t_inflect],
        y=[G_inflect],
        mode="markers+text",
        name="Inflection Point",
        marker=dict(size=12, symbol="diamond"),
        text=["Inflection"],
        textposition="top center",
    )
)

# General reference band: 70 to 100 mg/dL
# Kept unlabeled on the chart to reduce clutter.
fig.add_hrect(
    y0=LOW_ALERT,
    y1=GENERAL_HIGH,
    fillcolor="green",
    opacity=0.12,
    line_width=0,
)

# Low threshold
fig.add_hline(
    y=LOW_ALERT,
    line_width=2,
    line_dash="dot",
    annotation_text="70 mg/dL low-alert threshold",
    annotation_position="bottom right",
)

# Upper end of the general reference band
fig.add_hline(
    y=GENERAL_HIGH,
    line_width=2,
    line_dash="dot",
    annotation_text="100 mg/dL healthy reference upper limit",
    annotation_position="top right",
)

# Vertical line for peak
fig.add_vline(
    x=t_peak,
    line_width=2,
    line_dash="dash",
)

# Vertical line for inflection
fig.add_vline(
    x=t_inflect,
    line_width=2,
    line_dash="dot",
)

fig.update_layout(
    title="Blood Glucose Over Time",
    xaxis_title="Time (hours)",
    yaxis_title="Glucose (mg/dL)",
    hovermode="x unified",
    height=580,
    legend_title_text="Curve Features",
)

# Keep only the requested controls: pan, zoom, zoom in/out, reset axis, fullscreen, and photo.
st.plotly_chart(
    fig,
    use_container_width=True,
    config={
        "displaylogo": False,
        "modeBarButtonsToRemove": [
            "autoScale2d",
            "lasso2d",
            "select2d",
            "toggleSpikelines",
            "hoverClosestCartesian",
            "hoverCompareCartesian",
            "sendDataToCloud",
        ],
        "modeBarButtonsToAdd": [
            "pan2d",
            "zoom2d",
            "zoomIn2d",
            "zoomOut2d",
            "resetScale2d",
            "toImage",
            "resetViews",
        ],
    },
)

# -----------------------------
# Educational section
# -----------------------------
st.subheader("What the Calculus Means")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Surge Function", "Peak", "Crash", "Glycemic Load"]
)

with tab1:
    st.latex(r"G(t) = G_0 + A \cdot t \cdot e^{-k t}")
    st.write(
        'This equation models how the body processes food. The "A * t" portion '
        "represents glucose rapidly absorbing into the bloodstream from the digestive tract. "
        'The exponential decay portion, "e^(-k*t)", represents the body\'s insulin response '
        "working to clear that glucose and push it into cells."
    )
    st.caption(
        f"Parameters used: G0 = {G0:.1f} mg/dL, alpha = {ALPHA:.2f} mg/dL per gram, k = {K:.2f} 1/hour."
    )

with tab2:
    st.latex(r"G'(t) = 0")
    st.write(
        "In calculus, setting the first derivative to zero helps find local maxima and local minima. "
        "For this glucose model, the biologically meaningful critical point is the maximum, which is the glucose peak. "
        "Biologically, this is the exact moment when the rate of glucose entering the blood perfectly matches the rate "
        "of insulin clearing it out. Immediately after this point, insulin takes over and blood sugar starts to fall."
    )
    st.latex(r"t_{\mathrm{peak}} = \frac{1}{k}")

with tab3:
    st.latex(r"G''(t) = 0")
    st.write(
        "An inflection point is a point on a curve where the concavity changes. "
        "In the real world, this is the point where the curve changes from bending one way to bending the other way. "
        "For this model, it marks the moment the glucose drop stops getting steeper and begins to slow down."
    )
    st.latex(r"t_{\mathrm{inflection}} = \frac{2}{k}")

with tab4:
    st.latex(r"\mathrm{AUC} = \int_{0}^{6} G(t)\,dt")
    st.write(
        "Taking the definite integral of the function over a set time (like 6 hours) calculates the Total Area "
        "Under the Curve (AUC). In biology, this area represents the 'Glycemic Load' or the total amount of glucose "
        "exposure the body had to process. It is a useful measure of the total metabolic workload placed on the body "
        "by a specific meal."
    )

# -----------------------------
# Plain text sections
# -----------------------------
st.subheader("Meal Timing and Glucose Reference Bands")

st.write(
    "A practical meal-spacing window is often 4–6 hours, but eat according to your own hunger and the healthy reference upper limit. "
)

st.write(
    "The green band from 70 to 100 mg/dL is shown as a healthy-population reference band. "
"The 70 mg/dL line marks the usual low-blood-sugar alert threshold, while 100 mg/dL "
"is where fasting prediabetes begins if measured under fasting conditions. Values above "
"this range indicate elevated glucose levels relative to a healthy baseline."
)

st.write(
    "That means the 70–100 band is useful as a broad healthy reference."
)
