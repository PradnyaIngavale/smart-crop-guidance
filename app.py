
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="Smart Crop Guidance System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {

    background:
    linear-gradient(
        rgba(5,45,20,0.82),
        rgba(10,75,30,0.88)
    ),
    url("assets/farm_background.jpg");

    background-size:cover;
    background-position:center;
    background-attachment:fixed;
}


/* Main content */

.block-container {

    max-width:1100px;

    padding-top:25px;

    padding-left:20px;
    padding-right:20px;
}


/* Header */

.hero {

    text-align:center;

    padding:28px 15px;

    border-radius:25px;

    background:
    linear-gradient(
        135deg,
        rgba(20,100,50,.95),
        rgba(45,145,75,.90)
    );

    color:white;

    box-shadow:
    0 12px 35px
    rgba(0,0,0,.30);

    margin-bottom:25px;
}


.hero h1 {

    font-size:42px;

    font-weight:800;

    margin-bottom:8px;

}


.hero p {

    font-size:18px;

}


/* Cards */

.card {

    background:
    rgba(255,255,255,.96);

    padding:25px;

    border-radius:22px;

    box-shadow:
    0 10px 30px
    rgba(0,0,0,.25);

    margin-bottom:20px;

}


/* Recommendation */

.recommend {

    background:
    linear-gradient(
        135deg,
        #effff3,
        #ffffff
    );

    border-radius:22px;

    padding:30px;

    text-align:center;

    border:
    2px solid #ccebd5;

}


/* Crop name */

.crop-title {

    color:#146b35;

    font-size:42px;

    font-weight:900;

}


/* Score */

.score {

    color:#198754;

    font-size:23px;

    font-weight:700;

}


/* Info boxes */

.info {

    background:#f5faf6;

    border-radius:15px;

    padding:18px;

    text-align:center;

    border:1px solid #d9ecdf;

}


.info-title {

    color:#777;

    font-size:14px;

}


.info-value {

    color:#146b35;

    font-size:20px;

    font-weight:800;

}


/* Button */

.stButton > button {

    width:100%;

    border-radius:14px;

    height:55px;

    background:#16833b;

    color:white;

    font-size:18px;

    font-weight:700;

}


/* Mobile */

@media(max-width:700px) {

    .hero h1 {

        font-size:28px;

    }

    .crop-title {

        font-size:34px;

    }

}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="hero">

<h1>🌾 Smart Crop Guidance System</h1>

<p>
AI-Powered Crop Recommendation for Farmers
</p>

<p>
📍 Satara, Maharashtra
</p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# CROP DATA
# ============================================================

crop_ranges = {

    "Rice": {
        "N":(60,110),
        "P":(30,60),
        "K":(30,60),
        "temperature":(20,32),
        "humidity":(70,95),
        "ph":(5.5,7.2),
        "rainfall":(700,1500),
        "availability":"Medium",
        "requirement":"High",
        "demand":"High",
        "season":"June - July"
    },

    "Sugarcane": {
        "N":(80,140),
        "P":(35,70),
        "K":(40,80),
        "temperature":(20,35),
        "humidity":(60,90),
        "ph":(6.0,8.0),
        "rainfall":(750,1500),
        "availability":"High",
        "requirement":"Very High",
        "demand":"Very High",
        "season":"June - August"
    },

    "Wheat": {
        "N":(50,100),
        "P":(25,55),
        "K":(25,55),
        "temperature":(15,26),
        "humidity":(40,70),
        "ph":(6.0,7.5),
        "rainfall":(400,800),
        "availability":"High",
        "requirement":"High",
        "demand":"High",
        "season":"October - November"
    },

    "Jowar": {
        "N":(30,80),
        "P":(20,45),
        "K":(20,45),
        "temperature":(20,33),
        "humidity":(40,70),
        "ph":(6.0,8.0),
        "rainfall":(400,800),
        "availability":"High",
        "requirement":"Medium",
        "demand":"High",
        "season":"June - July"
    },

    "Maize": {
        "N":(60,120),
        "P":(30,55),
        "K":(30,65),
        "temperature":(20,32),
        "humidity":(50,80),
        "ph":(5.5,7.5),
        "rainfall":(500,1000),
        "availability":"Medium",
        "requirement":"High",
        "demand":"High",
        "season":"June - July"
    },

    "Onion": {
        "N":(50,100),
        "P":(25,55),
        "K":(30,65),
        "temperature":(15,30),
        "humidity":(50,75),
        "ph":(6.0,7.2),
        "rainfall":(400,800),
        "availability":"High",
        "requirement":"Very High",
        "demand":"Very High",
        "season":"Kharif / Rabi"
    }
}


# ============================================================
# CREATE TRAINING DATA
# ============================================================

np.random.seed(42)

rows = []

for crop, info in crop_ranges.items():

    for i in range(80):

        row = {}

        for feature in [
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall"
        ]:

            low, high = info[feature]

            row[feature] = np.random.uniform(
                low,
                high
            )

        row["crop"] = crop

        rows.append(row)


dataset = pd.DataFrame(rows)


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

features = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

X = dataset[features]

encoder = LabelEncoder()

y = encoder.fit_transform(
    dataset["crop"]
)

model = RandomForestClassifier(
    n_estimators=120,
    random_state=42
)

model.fit(X,y)


# ============================================================
# INPUT SECTION
# ============================================================

st.markdown(
"""
<div class="card">

<h2>🌱 Enter Your Farm Details</h2>

<p>
Enter your soil and weather information below.
The system will suggest suitable crops for your farm.
</p>

</div>
""",
unsafe_allow_html=True
)


col1, col2 = st.columns(2)


with col1:

    N = st.number_input(
        "🌿 Nitrogen (N)",
        min_value=0.0,
        max_value=150.0,
        value=70.0
    )

    P = st.number_input(
        "🌿 Phosphorus (P)",
        min_value=0.0,
        max_value=100.0,
        value=35.0
    )

    K = st.number_input(
        "🌿 Potassium (K)",
        min_value=0.0,
        max_value=120.0,
        value=35.0
    )

    ph = st.number_input(
        "🧪 Soil pH",
        min_value=3.0,
        max_value=10.0,
        value=6.5
    )


with col2:

    temperature = st.number_input(
        "🌡️ Temperature (°C)",
        min_value=5.0,
        max_value=45.0,
        value=25.0
    )

    humidity = st.number_input(
        "💧 Humidity (%)",
        min_value=10.0,
        max_value=100.0,
        value=70.0
    )

    rainfall = st.number_input(
        "🌧️ Rainfall (mm)",
        min_value=100.0,
        max_value=2000.0,
        value=700.0
    )

    st.info(
        "📍 Location: Satara, Maharashtra"
    )


# ============================================================
# RECOMMENDATION
# ============================================================

if st.button(
    "🌾 GET SMART CROP RECOMMENDATION"
):

    input_data = pd.DataFrame(
        [[
            N,
            P,
            K,
            temperature,
            humidity,
            ph,
            rainfall
        ]],
        columns=features
    )


    probabilities = model.predict_proba(
        input_data
    )[0]


    top_indices = np.argsort(
        probabilities
    )[::-1][:5]


    recommendations = []


    for index in top_indices:

        crop = encoder.inverse_transform(
            [index]
        )[0]

        confidence = probabilities[index] * 100

        recommendations.append(
            (
                crop,
                confidence
            )
        )


    best_crop = recommendations[0][0]

    best_score = recommendations[0][1]

    info = crop_ranges[best_crop]


    # ========================================================
    # MAIN RESULT
    # ========================================================

    st.markdown(
    f"""
    <div class="recommend">

    <h2>🌱 Recommended Crop</h2>

    <div class="crop-title">
    {best_crop}
    </div>

    <div class="score">
    ⭐ Suitability Score: {best_score:.1f}%
    </div>

    </div>
    """,
    unsafe_allow_html=True
    )


    # ========================================================
    # CROP IMAGE
    # ========================================================

    image_file = (
        "assets/" +
        best_crop.lower() +
        ".png"
    )

    if os.path.exists(image_file):

        st.image(
            image_file,
            width=400
        )


    # ========================================================
    # INFORMATION
    # ========================================================

    st.markdown(
        "### 📊 Crop Guidance"
    )


    c1,c2,c3,c4 = st.columns(4)


    with c1:

        st.markdown(
        f"""
        <div class="info">

        <div class="info-title">
        📦 Availability
        </div>

        <div class="info-value">
        {info["availability"]}
        </div>

        </div>
        """,
        unsafe_allow_html=True
        )


    with c2:

        st.markdown(
        f"""
        <div class="info">

        <div class="info-title">
        📈 Requirement
        </div>

        <div class="info-value">
        {info["requirement"]}
        </div>

        </div>
        """,
        unsafe_allow_html=True
        )


    with c3:

        st.markdown(
        f"""
        <div class="info">

        <div class="info-title">
        💰 Market Demand
        </div>

        <div class="info-value">
        {info["demand"]}
        </div>

        </div>
        """,
        unsafe_allow_html=True
        )


    with c4:

        st.markdown(
        f"""
        <div class="info">

        <div class="info-title">
        🗓️ Season
        </div>

        <div class="info-value">
        {info["season"]}
        </div>

        </div>
        """,
        unsafe_allow_html=True
        )


    # ========================================================
    # TOP 5
    # ========================================================

    st.markdown(
        "### 🌾 Top 5 Recommended Crops"
    )


    table_data = []


    for crop, confidence in recommendations:

        table_data.append({

            "Crop": crop,

            "ML Suitability":
            f"{confidence:.1f}%",

            "Availability":
            crop_ranges[crop]["availability"],

            "Requirement":
            crop_ranges[crop]["requirement"],

            "Demand":
            crop_ranges[crop]["demand"]

        })


    st.dataframe(
        pd.DataFrame(table_data),
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # FARMER MESSAGE
    # ========================================================

    st.success(
        f"""
        🌱 **Farmer Guidance**

        Based on the entered soil and weather conditions,
        **{best_crop}** is the highest-ranked crop in this
        demonstration system for the selected conditions.

        Please verify soil testing, water availability,
        local agricultural advice and current market prices
        before making a farming decision.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
"""
<br>

<div style="
text-align:center;
color:white;
padding:20px;
">

🌾 <b>Smart Crop Guidance System</b>

<br>

AI & Data Science Project

<br>

📍 Satara, Maharashtra

</div>
""",
unsafe_allow_html=True
)
