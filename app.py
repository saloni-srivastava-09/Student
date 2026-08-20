import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide"
)

# ================= CUSTOM CSS =================

st.markdown("""
<style>

.main {
    background-color: #f7f8fc;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(135deg, #1746d2, #6c2bd9);
    padding: 30px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    margin-bottom: 8px;
}

.hero p {
    font-size: 18px;
}

.result-pass {
    padding: 25px;
    border-radius: 16px;
    background: #dcfce7;
    border: 1px solid #86efac;
    text-align: center;
}

.result-fail {
    padding: 25px;
    border-radius: 16px;
    background: #fee2e2;
    border: 1px solid #fca5a5;
    text-align: center;
}

.info-card {
    padding: 18px;
    border-radius: 14px;
    background: white;
    border: 1px solid #e5e7eb;
    margin-top: 10px;
}

.footer {
    text-align: center;
    color: #777;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# ================= SIDEBAR =================

with st.sidebar:

    st.title("🎓 EduPredict AI")

    st.write("### Student Performance Predictor")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "",
        [
            "🏠 Dashboard",
            "🔮 Prediction",
            "📊 Dataset",
            "🧠 Model Insights",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.info(
        "Algorithm Used\n\n"
        "**Decision Tree Classifier**"
    )

    st.success("Model Status: Trained")


# ================= LOAD DATA =================

try:

    df = pd.read_csv("student_data.csv")

except FileNotFoundError:

    st.error(
        "❌ student_data.csv file not found!"
    )

    st.info(
        "Make sure student_data.csv is inside the same folder as app.py."
    )

    st.stop()


# ================= CHECK COLUMNS =================

required_columns = [
    "StudyHours",
    "Attendance",
    "PreviousMarks",
    "AssignmentScore",
    "Result"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"❌ Missing columns: {missing_columns}"
    )

    st.info(
        "CSV columns should be: "
        "StudyHours, Attendance, PreviousMarks, "
        "AssignmentScore, Result"
    )

    st.stop()


# ================= FEATURES =================

X = df[
    [
        "StudyHours",
        "Attendance",
        "PreviousMarks",
        "AssignmentScore"
    ]
]

y = df["Result"]


# ================= TRAIN MODEL =================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier(
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)


# ================= DATASET STATS =================

total_students = len(df)

pass_students = (
    df["Result"] == "Pass"
).sum()

fail_students = (
    df["Result"] == "Fail"
).sum()


# ================= WHY FUNCTION =================

def show_explanation(
    study_hours,
    attendance,
    previous_marks,
    assignment_score
):

    st.subheader("💡 Why this prediction?")

    col1, col2 = st.columns(2)

    with col1:

        if study_hours >= 5:
            st.success(
                f"📚 Study Hours: {study_hours} hours — Good"
            )
        else:
            st.warning(
                f"📚 Study Hours: {study_hours} hours — Needs Improvement"
            )

        if attendance >= 75:
            st.success(
                f"📅 Attendance: {attendance}% — Good"
            )
        else:
            st.warning(
                f"📅 Attendance: {attendance}% — Low"
            )

    with col2:

        if previous_marks >= 60:
            st.success(
                f"📝 Previous Marks: {previous_marks}% — Good"
            )
        else:
            st.warning(
                f"📝 Previous Marks: {previous_marks}% — Needs Improvement"
            )

        if assignment_score >= 60:
            st.success(
                f"📋 Assignment Score: {assignment_score}% — Good"
            )
        else:
            st.warning(
                f"📋 Assignment Score: {assignment_score}% — Needs Improvement"
            )


# ==================================================
# DASHBOARD
# ==================================================

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">

        <h1>🎓 Student Performance Prediction</h1>

        <p>
        Predict whether a student is likely to Pass or Fail
        using Machine Learning and Decision Tree Algorithm.
        </p>

    </div>
    """, unsafe_allow_html=True)


    # ================= KPI CARDS =================

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "👨‍🎓 Total Students",
            total_students
        )

    with col2:

        st.metric(
            "🎯 Model Accuracy",
            f"{accuracy * 100:.1f}%"
        )

    with col3:

        st.metric(
            "🌳 Algorithm",
            "Decision Tree"
        )

    with col4:

        st.metric(
            "✅ Model Status",
            "Active"
        )


    st.write("")


    # ================= INPUT + RESULT =================

    left, right = st.columns(2)


    # ================= INPUT =================

    with left:

        st.subheader("👤 Enter Student Details")

        study_hours = st.number_input(
            "📚 Study Hours per Day",
            min_value=0.0,
            max_value=24.0,
            value=5.0,
            step=0.5
        )

        attendance = st.number_input(
            "📅 Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=1.0
        )

        previous_marks = st.number_input(
            "📝 Previous Marks (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            step=1.0
        )

        assignment_score = st.number_input(
            "📋 Assignment Score (%)",
            min_value=0.0,
            max_value=100.0,
            value=65.0,
            step=1.0
        )

        predict = st.button(
            "🔮 Predict Result",
            use_container_width=True
        )


    # ================= RESULT =================

    with right:

        st.subheader("📊 Prediction Result")

        if predict:

            new_student = pd.DataFrame(
                [[
                    study_hours,
                    attendance,
                    previous_marks,
                    assignment_score
                ]],
                columns=X.columns
            )


            prediction = model.predict(
                new_student
            )[0]


            # ================= CONFIDENCE =================

            probabilities = model.predict_proba(
                new_student
            )[0]

            confidence = max(
                probabilities
            ) * 100


            # ================= PASS =================

            if prediction == "Pass":

                st.markdown("""
                <div class="result-pass">

                    <h1>✅ PASS</h1>

                    <h3>Great! 🎉</h3>

                    <p>
                    The Decision Tree model predicts
                    that the student is likely to pass.
                    </p>

                </div>
                """, unsafe_allow_html=True)

            # ================= FAIL =================

            else:

                st.markdown("""
                <div class="result-fail">

                    <h1>❌ FAIL</h1>

                    <h3>Needs Improvement</h3>

                    <p>
                    The Decision Tree model predicts
                    that the student may need more preparation.
                    </p>

                </div>
                """, unsafe_allow_html=True)


            st.write("")


            # ================= CONFIDENCE =================

            st.metric(
                "🎯 Prediction Confidence",
                f"{confidence:.1f}%"
            )


            # ================= WHY =================

            show_explanation(
                study_hours,
                attendance,
                previous_marks,
                assignment_score
            )


            st.caption(
                "Note: The PASS/FAIL prediction is generated "
                "by the Decision Tree model. The 'Why' section "
                "provides rule-based academic feedback."
            )


        else:

            st.info(
                "Enter student details and click "
                "**Predict Result**."
            )


    st.write("")


    # ================= CHARTS =================

    chart1, chart2 = st.columns(2)


    with chart1:

        st.subheader(
            "📈 Student Result Distribution"
        )

        result_count = (
            df["Result"]
            .value_counts()
        )

        st.bar_chart(
            result_count
        )


    with chart2:

        st.subheader(
            "📊 Feature Importance"
        )

        importance = pd.DataFrame({

            "Feature": X.columns,

            "Importance":
                model.feature_importances_

        })

        importance = importance.set_index(
            "Feature"
        )

        st.bar_chart(
            importance
        )


# ==================================================
# PREDICTION PAGE
# ==================================================

elif page == "🔮 Prediction":

    st.title(
        "🔮 Student Prediction"
    )

    st.write(
        "Enter student academic details "
        "to predict performance."
    )


    study_hours = st.slider(
        "📚 Study Hours",
        0.0,
        24.0,
        5.0
    )


    attendance = st.slider(
        "📅 Attendance (%)",
        0.0,
        100.0,
        75.0
    )


    previous_marks = st.slider(
        "📝 Previous Marks (%)",
        0.0,
        100.0,
        60.0
    )


    assignment_score = st.slider(
        "📋 Assignment Score (%)",
        0.0,
        100.0,
        65.0
    )


    if st.button(
        "🚀 Predict Performance",
        use_container_width=True
    ):

        new_student = pd.DataFrame(
            [[
                study_hours,
                attendance,
                previous_marks,
                assignment_score
            ]],
            columns=X.columns
        )


        prediction = model.predict(
            new_student
        )[0]


        probabilities = model.predict_proba(
            new_student
        )[0]

        confidence = max(
            probabilities
        ) * 100


        if prediction == "Pass":

            st.success(
                "🎉 Predicted Result: PASS"
            )

        else:

            st.error(
                "⚠️ Predicted Result: FAIL"
            )


        st.metric(
            "🎯 Prediction Confidence",
            f"{confidence:.1f}%"
        )


        show_explanation(
            study_hours,
            attendance,
            previous_marks,
            assignment_score
        )


        st.caption(
            "The prediction comes from the Decision Tree model. "
            "The explanation provides academic feedback based "
            "on predefined performance thresholds."
        )


# ==================================================
# DATASET PAGE
# ==================================================

elif page == "📊 Dataset":

    st.title(
        "📊 Dataset Overview"
    )

    st.write(
        "Student performance dataset used "
        "for training the model."
    )


    st.dataframe(
        df,
        use_container_width=True
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Total Records",
            total_students
        )


    with col2:

        st.metric(
            "Pass Records",
            pass_students
        )


    with col3:

        st.metric(
            "Fail Records",
            fail_students
        )


# ==================================================
# MODEL INSIGHTS
# ==================================================

elif page == "🧠 Model Insights":

    st.title(
        "🧠 Model Insights"
    )


    st.subheader(
        "🤖 Machine Learning Algorithm"
    )

    st.info(
        "Decision Tree Classifier"
    )


    st.subheader(
        "🎯 Model Accuracy"
    )

    st.progress(
        float(accuracy)
    )

    st.write(
        f"Accuracy: **{accuracy * 100:.2f}%**"
    )


    st.subheader(
        "📊 Feature Importance"
    )


    importance = pd.DataFrame({

        "Feature": X.columns,

        "Importance":
            model.feature_importances_

    })


    importance["Importance"] = (
        importance["Importance"] * 100
    ).round(2)


    st.dataframe(
        importance,
        use_container_width=True
    )


# ==================================================
# ABOUT PROJECT
# ==================================================

elif page == "ℹ️ About Project":

    st.title(
        "ℹ️ About Project"
    )


    st.markdown("""
    ## 🎓 Student Performance Prediction

    This project uses Machine Learning to predict
    whether a student is likely to **Pass or Fail**.

    ### 🤖 Machine Learning Algorithm

    **Decision Tree Classifier**

    ### 📥 Input Features

    - 📚 Study Hours
    - 📅 Attendance
    - 📝 Previous Marks
    - 📋 Assignment Score

    ### 📤 Output

    - ✅ Pass
    - ❌ Fail
    - 🎯 Prediction Confidence
    - 💡 Why this prediction?

    ### 🛠️ Technologies

    - Python
    - Pandas
    - Scikit-learn
    - Streamlit

    ### 🎯 Project Objective

    The objective is to identify student performance
    using academic data and provide an early prediction
    along with understandable feedback.
    """)


    st.success(
        "🎓 Machine Learning based Student Performance Predictor"
    )


# ================= FOOTER =================

st.markdown("""
<div class="footer">

    <hr>

    🎓 EduPredict AI |
    Built with Python, Streamlit & Scikit-learn

    <br>

    Student Performance Prediction Mini Project

</div>
""", unsafe_allow_html=True)