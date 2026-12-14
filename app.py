import os
import pandas as pd
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

# Load variables from a local .env file, if present.
load_dotenv()

st.set_page_config(
    page_title="Crop Yield Advisory Assistant",
    page_icon="🌾",
    layout="wide"
)

REQUIRED_COLUMNS = [
    "farm_id",
    "district",
    "crop",
    "season",
    "rainfall_mm",
    "fertilizer_kg",
    "yield_qtl",
]

st.title("🌾 Crop Yield Advisory Assistant")
st.write(
    "Upload farm data to compare crop yields, identify low-yield farms, "
    "and generate a cautious advisory in English and a selected regional language."
)

def get_groq_api_key():
    """Read the API key from Streamlit secrets or an environment/.env variable."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""
    return secret_key or os.getenv("GROQ_API_KEY", "")


def call_groq(prompt: str) -> str:
    api_key = get_groq_api_key()
    if not api_key:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY in Streamlit App "
            "Settings → Secrets, or in a local .env file."
        )

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful agricultural data assistant. "
                    "Use only the supplied farm data. Do not claim a definite cause. "
                    "Use phrases such as 'the data suggests' and 'may be associated with'. "
                    "Never recommend a specific pesticide, chemical, or dose. "
                    "Mention that local agricultural experts must confirm any action."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=900,
    )
    return response.choices[0].message.content.strip()


uploaded_file = st.file_uploader("Upload crop_yield.csv", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read this CSV file: {exc}")
        st.stop()

    if df.empty:
        st.error("The uploaded CSV is empty. Please upload a CSV containing farm records.")
        st.stop()

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        st.error("Missing required columns: " + ", ".join(missing_columns))
        st.info("Required columns: " + ", ".join(REQUIRED_COLUMNS))
        st.stop()

    # Convert numeric columns safely; invalid values become missing values.
    for col in ["rainfall_mm", "fertilizer_kg", "yield_qtl"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows that cannot be used for yield calculations.
    df["district"] = df["district"].astype("string").str.strip()
    df["crop"] = df["crop"].astype("string").str.strip()
    df["farm_id"] = df["farm_id"].astype("string").str.strip()
    df = df.dropna(subset=["district", "crop", "yield_qtl"])
    df = df[
        (df["district"] != "")
        & (df["crop"] != "")
        & (df["yield_qtl"] >= 0)
    ].copy()

    if df.empty:
        st.error("No valid farm rows remain after checking district, crop, and yield values.")
        st.stop()

    st.subheader("Uploaded data preview")
    st.dataframe(df, use_container_width=True)

    st.subheader("Crop and district yield comparisons")

    crop_average = (
        df.groupby("crop", as_index=False)["yield_qtl"]
        .mean()
        .rename(columns={"yield_qtl": "average_yield_qtl"})
        .sort_values("average_yield_qtl", ascending=False)
    )
    district_crop_average = (
        df.groupby(["district", "crop"], as_index=False)["yield_qtl"]
        .mean()
        .rename(columns={"yield_qtl": "district_average_yield_qtl"})
    )
    district_average = (
        df.groupby("district", as_index=False)["yield_qtl"]
        .mean()
        .rename(columns={"yield_qtl": "district_average_yield_qtl"})
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Average yield by crop**")
        st.dataframe(crop_average, use_container_width=True)
    with right:
        st.markdown("**Average yield by district**")
        st.dataframe(district_average, use_container_width=True)

    st.markdown("**District comparison chart**")
    chart_data = district_average.set_index("district")
    st.bar_chart(chart_data)

    # Compare each farm with the overall average yield for its district,
    # as required by the assignment.
    df = df.merge(district_average, on="district", how="left")
    df["low_yield_limit_qtl"] = df["district_average_yield_qtl"] * 0.80
    df["low_yield"] = df["yield_qtl"] < df["low_yield_limit_qtl"]

    low_yield_farms = df[df["low_yield"]].copy()

    st.subheader("Low-yield farm check")
    st.caption(
        "A farm is flagged when its yield is below 80% of the overall "
        "average yield for its district."
    )
    if low_yield_farms.empty:
        st.success("No farms are below the 80% comparison threshold in this dataset.")
    else:
        display_columns = [
            "farm_id", "district", "crop", "season", "rainfall_mm",
            "fertilizer_kg", "yield_qtl", "district_average_yield_qtl",
            "low_yield_limit_qtl",
        ]
        st.dataframe(
            low_yield_farms[display_columns].round(2),
            use_container_width=True
        )

        st.subheader("Generate a farm advisory")
        farm_options = low_yield_farms["farm_id"].astype(str).tolist()
        selected_farm_id = st.selectbox("Select a low-yield farm", farm_options)
        language = st.selectbox("Translate advisory into", ["Tamil", "Hindi"])

        selected_rows = low_yield_farms[
            low_yield_farms["farm_id"].astype(str) == selected_farm_id
        ]
        selected_farm = selected_rows.iloc[0]

        if st.button("Generate advisory", type="primary"):
            # Only the selected farm and the relevant comparison values are sent to Groq.
            farm_context = {
                "farm_id": str(selected_farm["farm_id"]),
                "district": str(selected_farm["district"]),
                "crop": str(selected_farm["crop"]),
                "season": str(selected_farm["season"]),
                "rainfall_mm": (
                    None if pd.isna(selected_farm["rainfall_mm"])
                    else float(selected_farm["rainfall_mm"])
                ),
                "fertilizer_kg": (
                    None if pd.isna(selected_farm["fertilizer_kg"])
                    else float(selected_farm["fertilizer_kg"])
                ),
                "farm_yield_qtl_per_acre": float(selected_farm["yield_qtl"]),
                "district_crop_average_qtl_per_acre": float(
                    selected_farm["district_average_yield_qtl"]
                ),
                "comparison_threshold_80_percent": float(
                    selected_farm["low_yield_limit_qtl"]
                ),
            }

            prompt = f"""
Prepare a short, simple advisory for an agriculture officer to share with a farmer.

Selected farm data:
{farm_context}

Return these sections:
1. English advisory: 3 to 5 short sentences. Explain only what the supplied data shows.
2. {language} translation: translate the English advisory accurately into {language}.
3. Questions to ask the farmer: list 4 to 6 practical questions that may help investigate
   the situation (for example, water availability, soil condition, sowing date, or pest/disease
   observations). Do not assume any answer.

Important rules:
- Say "the data suggests" or similarly cautious wording.
- Do not state a definite cause.
- Do not recommend specific pesticides, chemicals, or doses.
- Do not invent missing rainfall or fertilizer values.
- State that local agricultural experts must confirm any action.
"""
            with st.spinner("Generating advisory with Groq..."):
                try:
                    advisory = call_groq(prompt)
                    st.markdown("### Advisory results")
                    st.markdown(advisory)
                except Exception as exc:
                    st.error(f"Could not generate the advisory: {exc}")

else:
    st.info("Upload a CSV file with at least these columns:")
    st.code(", ".join(REQUIRED_COLUMNS))
    st.write("The assignment dataset should contain at least 100 farm records.")
    st.write("A sample file named `crop_yield.csv` can be placed in your repository's `data/` folder.")

st.divider()
st.caption(
    "Responsible-use note: This tool summarizes uploaded data; it does not establish "
    "the cause of low yield. Local agricultural experts must confirm any action. "
    "Do not upload real personal or confidential data."
)
