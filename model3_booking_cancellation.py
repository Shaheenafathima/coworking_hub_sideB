# ============================================
# BOOKING CANCELLATION PREDICTION
# Random Forest Classifier
# With Explainability and Visualizations
# ============================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import joblib


# ============================================
# 1. CREATE OUTPUT FOLDER
# ============================================

OUTPUT_DIR = "models_ml/booking_cancellation"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================
# 2. LOAD DATASET
# ============================================

DATA_PATH = "workspace_bookings_v2.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("BOOKING CANCELLATION PREDICTION")
print("=" * 60)

print("\nDataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ============================================
# 3. REMOVE DUPLICATES
# ============================================

df = df.drop_duplicates()

print(
    "\nAfter removing duplicates:",
    df.shape
)


# ============================================
# 4. KEEP ONLY COMPLETED AND CANCELLED
# ============================================

df = df[
    df["booking_status"].isin(
        ["Completed", "Cancelled"]
    )
].copy()

print(
    "\nAfter keeping Completed and Cancelled:",
    df.shape
)


# ============================================
# 5. DATE FEATURE ENGINEERING
# ============================================

df["booking_date"] = pd.to_datetime(
    df["booking_date"],
    errors="coerce"
)

df["booking_month"] = (
    df["booking_date"].dt.month
)

df["booking_day_of_month"] = (
    df["booking_date"].dt.day
)

df["booking_weekday_num"] = (
    df["booking_date"].dt.weekday
)

df["is_weekend"] = (
    df["booking_weekday_num"].isin([5, 6])
).astype(int)


# ============================================
# 6. TIME FEATURE
# ============================================

df["booking_hour"] = pd.to_datetime(
    df["booking_time"],
    format="%H:%M",
    errors="coerce"
).dt.hour


# ============================================
# 7. TARGET VARIABLE
# ============================================

df["cancelled"] = (
    df["booking_status"] == "Cancelled"
).astype(int)

print("\nTarget distribution:")
print(
    df["cancelled"].value_counts()
)


# ============================================
# 8. FEATURES
# ============================================

features = [
    "workspace_type",
    "booking_day",
    "booking_hour",
    "booking_month",
    "booking_day_of_month",
    "booking_weekday_num",
    "is_weekend",
    "duration_hours",
    "advance_booking_days",
    "membership_type",
    "previous_bookings",
    "previous_cancellations",
    "previous_attendance_rate",
    "available_capacity",
    "booked_capacity",
    "occupancy_rate",
    "event_flag"
]

X = df[features]

y = df["cancelled"]


# ============================================
# 9. CATEGORICAL AND NUMERICAL FEATURES
# ============================================

categorical_features = [
    "workspace_type",
    "booking_day",
    "membership_type",
    "event_flag"
]

numerical_features = [
    "booking_hour",
    "booking_month",
    "booking_day_of_month",
    "booking_weekday_num",
    "is_weekend",
    "duration_hours",
    "advance_booking_days",
    "previous_bookings",
    "previous_cancellations",
    "previous_attendance_rate",
    "available_capacity",
    "booked_capacity",
    "occupancy_rate"
]


# ============================================
# 10. NUMERICAL PIPELINE
# ============================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )
    ]
)


# ============================================
# 11. CATEGORICAL PIPELINE
# ============================================

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


# ============================================
# 12. PREPROCESSOR
# ============================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_pipeline,
            numerical_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================
# 13. RANDOM FOREST MODEL
# ============================================

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=18,
    min_samples_split=4,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# ============================================
# 14. COMPLETE PIPELINE
# ============================================

pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            model
        )
    ]
)


# ============================================
# 15. TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(
    "\nTraining samples:",
    len(X_train)
)

print(
    "Testing samples :",
    len(X_test)
)


# ============================================
# 16. TRAIN MODEL
# ============================================

print(
    "\nTraining Random Forest..."
)

pipeline.fit(
    X_train,
    y_train
)


# ============================================
# 17. PREDICTIONS
# ============================================

y_pred = pipeline.predict(
    X_test
)

y_probability = pipeline.predict_proba(
    X_test
)

# Probability of cancellation
cancel_probability = (
    y_probability[:, 1]
)

# Probability of NOT cancellation
not_cancel_probability = (
    y_probability[:, 0]
)


# ============================================
# 18. MODEL RESULTS
# ============================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 60)
print("MODEL RESULTS")
print("=" * 60)

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Not Cancelled",
            "Cancelled"
        ],
        digits=4
    )
)


# ============================================
# 19. CONFUSION MATRIX
# ============================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)


# ============================================
# 20. CONFUSION MATRIX VISUALIZATION
# ============================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Not Cancelled",
        "Cancelled"
    ]
)

disp.plot(
    ax=ax,
    cmap="Purples",
    values_format="d"
)

plt.title(
    "Booking Cancellation - Confusion Matrix"
)

plt.tight_layout()

confusion_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)

plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================
# 21. OVERALL PREDICTION PERCENTAGE
# ============================================

predicted_cancelled_count = np.sum(
    y_pred == 1
)

predicted_not_cancelled_count = np.sum(
    y_pred == 0
)

total_predictions = len(
    y_pred
)

predicted_cancelled_percentage = (
    predicted_cancelled_count
    / total_predictions
) * 100

predicted_not_cancelled_percentage = (
    predicted_not_cancelled_count
    / total_predictions
) * 100


print("\n" + "=" * 60)
print("PREDICTED BOOKING OUTCOMES")
print("=" * 60)

print(
    f"\nPredicted Not Cancelled : "
    f"{predicted_not_cancelled_count} "
    f"({predicted_not_cancelled_percentage:.2f}%)"
)

print(
    f"Predicted Cancelled     : "
    f"{predicted_cancelled_count} "
    f"({predicted_cancelled_percentage:.2f}%)"
)


# ============================================
# 22. AVERAGE PROBABILITIES
# ============================================

average_cancel_probability = (
    cancel_probability.mean() * 100
)

average_not_cancel_probability = (
    not_cancel_probability.mean() * 100
)

print("\nAverage prediction probabilities:")

print(
    f"Not Cancelled : "
    f"{average_not_cancel_probability:.2f}%"
)

print(
    f"Cancelled     : "
    f"{average_cancel_probability:.2f}%"
)


# ============================================
# 23. PROBABILITY VISUALIZATION
# ============================================

probability_values = [
    predicted_not_cancelled_percentage,
    predicted_cancelled_percentage
]

probability_labels = [
    "Not Cancelled",
    "Cancelled"
]

plt.figure(
    figsize=(8, 6)
)

bars = plt.bar(
    probability_labels,
    probability_values
)

plt.title(
    "Predicted Booking Outcomes"
)

plt.ylabel(
    "Percentage (%)"
)

plt.ylim(
    0,
    100
)

for bar, value in zip(
    bars,
    probability_values
):
    plt.text(
        bar.get_x()
        + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

probability_path = os.path.join(
    OUTPUT_DIR,
    "prediction_percentage.png"
)

plt.savefig(
    probability_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================
# 24. FEATURE IMPORTANCE
# ============================================

classifier = pipeline.named_steps[
    "classifier"
]

preprocessor_fitted = (
    pipeline.named_steps[
        "preprocessor"
    ]
)

feature_names = (
    preprocessor_fitted
    .get_feature_names_out()
)

importances = (
    classifier.feature_importances_
)


feature_importance_df = pd.DataFrame(
    {
        "feature": feature_names,
        "importance": importances
    }
)

feature_importance_df = (
    feature_importance_df
    .sort_values(
        by="importance",
        ascending=False
    )
)


# ============================================
# 25. GROUP ENCODED FEATURES
# ============================================

def get_original_feature(
    feature_name
):

    for feature in features:

        if feature_name.endswith(
            "__" + feature
        ):
            return feature

        if feature_name.startswith(
            "num__" + feature
        ):
            return feature

        if feature_name.startswith(
            "cat__" + feature
        ):
            return feature

    return feature_name


feature_importance_df[
    "original_feature"
] = feature_importance_df[
    "feature"
].apply(
    get_original_feature
)


grouped_importance = (
    feature_importance_df
    .groupby(
        "original_feature"
    )["importance"]
    .sum()
    .sort_values(
        ascending=False
    )
)


# ============================================
# 26. PRINT TOP IMPORTANT FEATURES
# ============================================

print("\n" + "=" * 60)
print("IMPORTANT FEATURES")
print("=" * 60)

for i, (
    feature,
    importance
) in enumerate(
    grouped_importance.head(10).items(),
    start=1
):

    print(
        f"{i}. {feature} : "
        f"{importance:.4f}"
    )


# ============================================
# 27. FEATURE IMPORTANCE GRAPH
# ============================================

top_features = (
    grouped_importance
    .head(10)
    .sort_values()
)

plt.figure(
    figsize=(9, 6)
)

plt.barh(
    top_features.index,
    top_features.values
)

plt.title(
    "Top Features Contributing to "
    "Booking Cancellation Prediction"
)

plt.xlabel(
    "Feature Importance"
)

plt.ylabel(
    "Feature"
)

plt.tight_layout()

feature_path = os.path.join(
    OUTPUT_DIR,
    "feature_importance.png"
)

plt.savefig(
    feature_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

plt.close()


# ============================================
# 28. CREATE TEST PREDICTION TABLE
# ============================================

prediction_results = X_test.copy()

prediction_results[
    "Actual_Status"
] = y_test.values

prediction_results[
    "Predicted_Status"
] = y_pred

prediction_results[
    "Not_Cancelled_Probability"
] = (
    not_cancel_probability * 100
)

prediction_results[
    "Cancelled_Probability"
] = (
    cancel_probability * 100
)


prediction_results[
    "Actual_Status"
] = (
    prediction_results[
        "Actual_Status"
    ].map(
        {
            0: "Not Cancelled",
            1: "Cancelled"
        }
    )
)

prediction_results[
    "Predicted_Status"
] = (
    prediction_results[
        "Predicted_Status"
    ].map(
        {
            0: "Not Cancelled",
            1: "Cancelled"
        }
    )
)


# ============================================
# 29. SAVE PREDICTION RESULTS
# ============================================

prediction_file = os.path.join(
    OUTPUT_DIR,
    "booking_prediction_results.csv"
)

prediction_results.to_csv(
    prediction_file,
    index=False
)


# ============================================
# 30. SAMPLE BOOKING PREDICTIONS WITH BOOKING ID
# ============================================

print("\n" + "=" * 60)
print("INDIVIDUAL BOOKING PREDICTIONS")
print("=" * 60)

# Get the original booking IDs using the test-set indices
test_booking_ids = df.loc[
    X_test.index,
    "booking_id"
].values

# Show first 4 test bookings
sample_count = min(4, len(X_test))

for i in range(sample_count):

    booking_id = test_booking_ids[i]

    cancel_prob = (
        cancel_probability[i] * 100
    )

    not_cancel_prob = (
        not_cancel_probability[i] * 100
    )

    prediction = y_pred[i]

    print("\n" + "-" * 60)

    print(
        f"Booking ID                : {booking_id}"
    )

    print(
        f"Not-Cancelled Probability : "
        f"{not_cancel_prob:.2f}%"
    )

    print(
        f"Cancelled Probability     : "
        f"{cancel_prob:.2f}%"
    )

    if prediction == 1:

        print(
            "Prediction                : CANCELLED"
        )

    else:

        print(
            "Prediction                : NOT CANCELLED"
        )


# ============================================
# 31. INDIVIDUAL BOOKING EXPLANATION
# ============================================

print("\n" + "=" * 60)
print("BOOKING PREDICTION WITH EXPLANATION")
print("=" * 60)


# Select 4 bookings:
# 2 predicted cancelled
# 2 predicted not cancelled

cancelled_indices = np.where(
    y_pred == 1
)[0]

not_cancelled_indices = np.where(
    y_pred == 0
)[0]


selected_indices = []

selected_indices.extend(
    cancelled_indices[:2]
)

selected_indices.extend(
    not_cancelled_indices[:2]
)


for index in selected_indices:

    row = X_test.iloc[index]

    booking_id = test_booking_ids[index]

    cancel_prob = (
        cancel_probability[index] * 100
    )

    not_cancel_prob = (
        not_cancel_probability[index] * 100
    )

    prediction = y_pred[index]

    print("\n" + "-" * 60)

    print(
        f"Booking ID                : {booking_id}"
    )

    print(
        f"Cancellation Probability : "
        f"{cancel_prob:.2f}%"
    )

    print(
        f"Not-Cancelled Probability : "
        f"{not_cancel_prob:.2f}%"
    )

    if prediction == 1:

        print(
            "Prediction                : CANCELLED"
        )

    else:

        print(
            "Prediction                : NOT CANCELLED"
        )


    # ========================================
    # POSSIBLE CONTRIBUTING FACTORS
    # ========================================

    reasons = []


    # Previous cancellations
    if (
        pd.notna(
            row["previous_cancellations"]
        )
        and
        row["previous_cancellations"] > 0
    ):

        reasons.append(
            f"Previous cancellations: "
            f"{int(row['previous_cancellations'])}"
        )


    # Previous attendance rate
    if (
        pd.notna(
            row["previous_attendance_rate"]
        )
        and
        row[
            "previous_attendance_rate"
        ] < 0.70
    ):

        reasons.append(
            f"Previous attendance rate: "
            f"{row['previous_attendance_rate'] * 100:.1f}%"
        )


    # Advance booking
    if (
        pd.notna(
            row["advance_booking_days"]
        )
        and
        row["advance_booking_days"] > 14
    ):

        reasons.append(
            f"Advance booking: "
            f"{int(row['advance_booking_days'])} days"
        )


    # Duration
    if (
        pd.notna(
            row["duration_hours"]
        )
        and
        row["duration_hours"] > 4
    ):

        reasons.append(
            f"Booking duration: "
            f"{row['duration_hours']} hours"
        )


    # Occupancy
    if (
        pd.notna(
            row["occupancy_rate"]
        )
        and
        row["occupancy_rate"] < 0.30
    ):

        reasons.append(
            f"Occupancy rate: "
            f"{row['occupancy_rate'] * 100:.1f}%"
        )


    # Previous bookings
    if (
        pd.notna(
            row["previous_bookings"]
        )
        and
        row["previous_bookings"] < 3
    ):

        reasons.append(
            f"Previous bookings: "
            f"{int(row['previous_bookings'])}"
        )


    # Weekend
    if row["is_weekend"] == 1:

        reasons.append(
            "Booking falls on a weekend"
        )


    # If no rule-based factors are found
    if len(reasons) == 0:

        reasons.append(
            "The prediction is based on the "
            "combined pattern of the booking features."
        )


    print(
        "\nPossible contributing factors:"
    )

    for reason in reasons[:5]:

        print(
            f"• {reason}"
        )


    # ========================================
    # NATURAL INTERPRETATION
    # ========================================

    print(
        "\nInterpretation:"
    )

    if prediction == 1:

        print(
            f"Booking {booking_id} has a "
            f"{cancel_prob:.2f}% predicted probability "
            f"of cancellation. The booking characteristics "
            f"match patterns associated with cancelled "
            f"bookings in the training data."
        )

    else:

        print(
            f"Booking {booking_id} has a "
            f"{not_cancel_prob:.2f}% predicted probability "
            f"of being completed. The booking characteristics "
            f"match patterns associated with bookings that "
            f"were not cancelled in the training data."
        )

# ============================================
# 32. MODEL INTERPRETATION
# ============================================

print("\n" + "=" * 60)
print("INTERPRETATION")
print("=" * 60)

print(
    "\nRandom Forest is used here to predict "
    "whether a workspace booking will be "
    "Cancelled or Not Cancelled."
)

print(
    "The model uses booking details, "
    "member history, workspace information, "
    "occupancy information and event details."
)

print(
    "The cancellation probability shows "
    "how strongly the model expects a booking "
    "to be cancelled."
)

print(
    "The feature importance graph shows "
    "which factors contribute most to the "
    "model's overall predictions."
)

print(
    "The confusion matrix shows the number "
    "of correct and incorrect predictions "
    "for both booking outcomes."
)

print(
    "The listed contributing factors are "
    "possible reasons associated with the "
    "prediction and should not be interpreted "
    "as definite causes of cancellation."
)


# ============================================
# 33. SAVE MODEL
# ============================================

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "booking_cancellation_model.joblib"
)

joblib.dump(
    pipeline,
    MODEL_PATH
)


# ============================================
# 34. FINAL OUTPUT
# ============================================

print("\n" + "=" * 60)
print("FILES SAVED")
print("=" * 60)

print(
    "\nModel:"
)

print(
    MODEL_PATH
)

print(
    "\nConfusion Matrix:"
)

print(
    confusion_path
)

print(
    "\nFeature Importance:"
)

print(
    feature_path
)

print(
    "\nPrediction Percentage:"
)

print(
    probability_path
)

print(
    "\nPrediction Results:"
)

print(
    prediction_file
)

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)
# ============================================
# 35. CHECK ANY BOOKING ID
# ============================================

print("\n" + "=" * 60)
print("CHECK ANY BOOKING ID")
print("=" * 60)

print(
    "\nYou can enter any Booking ID from the dataset "
    "to check its cancellation probability."
)

while True:

    user_booking_id = input(
        "\nEnter Booking ID "
        "(or type EXIT to stop): "
    ).strip()

    # Exit option
    if user_booking_id.upper() == "EXIT":
        print(
            "\nBooking ID checking completed."
        )
        break

    # Search for booking ID
    matching_rows = df[
        df["booking_id"].astype(str)
        == user_booking_id
    ]

    # Booking ID not found
    if matching_rows.empty:

        print(
            "\nBooking ID not found."
        )

        print(
            "Please enter a valid Booking ID "
            "from the dataset."
        )

        continue

    # Get the booking record
    booking_row = matching_rows.iloc[0]

    # Create input data for the model
    booking_input = booking_row[
        features
    ].to_frame().T

    # Get prediction
    booking_prediction = pipeline.predict(
        booking_input
    )[0]

    # Get probabilities
    booking_probabilities = (
        pipeline.predict_proba(
            booking_input
        )[0]
    )

    not_cancelled_probability = (
        booking_probabilities[0] * 100
    )

    cancelled_probability = (
        booking_probabilities[1] * 100
    )


    # ========================================
    # DISPLAY RESULT
    # ========================================

    print("\n" + "-" * 60)

    print(
        f"Booking ID                : "
        f"{booking_row['booking_id']}"
    )

    print(
        f"Not-Cancelled Probability : "
        f"{not_cancelled_probability:.2f}%"
    )

    print(
        f"Cancellation Probability  : "
        f"{cancelled_probability:.2f}%"
    )

    if booking_prediction == 1:

        print(
            "Prediction                : CANCELLED"
        )

    else:

        print(
            "Prediction                : NOT CANCELLED"
        )


    # ========================================
    # BOOKING DETAILS
    # ========================================

    print(
        "\nBooking Details:"
    )

    print(
        f"Workspace Type            : "
        f"{booking_row['workspace_type']}"
    )

    print(
        f"Booking Day               : "
        f"{booking_row['booking_day']}"
    )

    print(
        f"Booking Time              : "
        f"{booking_row['booking_time']}"
    )

    print(
        f"Duration                  : "
        f"{booking_row['duration_hours']} hours"
    )

    print(
        f"Advance Booking           : "
        f"{booking_row['advance_booking_days']} days"
    )

    print(
        f"Membership Type           : "
        f"{booking_row['membership_type']}"
    )

    print(
        f"Previous Bookings         : "
        f"{booking_row['previous_bookings']}"
    )

    print(
        f"Previous Cancellations    : "
        f"{booking_row['previous_cancellations']}"
    )

    print(
        f"Previous Attendance Rate  : "
        f"{booking_row['previous_attendance_rate'] * 100:.1f}%"
    )

    print(
        f"Occupancy Rate            : "
        f"{booking_row['occupancy_rate'] * 100:.1f}%"
    )


    # ========================================
    # POSSIBLE CONTRIBUTING FACTORS
    # ========================================

    reasons = []


    if (
        pd.notna(
            booking_row["previous_cancellations"]
        )
        and
        booking_row[
            "previous_cancellations"
        ] > 0
    ):

        reasons.append(
            f"Previous cancellations: "
            f"{int(booking_row['previous_cancellations'])}"
        )


    if (
        pd.notna(
            booking_row[
                "previous_attendance_rate"
            ]
        )
        and
        booking_row[
            "previous_attendance_rate"
        ] < 0.70
    ):

        reasons.append(
            f"Previous attendance rate is "
            f"{booking_row['previous_attendance_rate'] * 100:.1f}%"
        )


    if (
        pd.notna(
            booking_row[
                "advance_booking_days"
            ]
        )
        and
        booking_row[
            "advance_booking_days"
        ] > 14
    ):

        reasons.append(
            f"Booking was made "
            f"{int(booking_row['advance_booking_days'])} "
            f"days in advance"
        )


    if (
        pd.notna(
            booking_row["duration_hours"]
        )
        and
        booking_row["duration_hours"] > 4
    ):

        reasons.append(
            f"Long booking duration: "
            f"{booking_row['duration_hours']} hours"
        )


    if (
        pd.notna(
            booking_row["occupancy_rate"]
        )
        and
        booking_row["occupancy_rate"] < 0.30
    ):

        reasons.append(
            f"Relatively low occupancy rate: "
            f"{booking_row['occupancy_rate'] * 100:.1f}%"
        )


    if (
        pd.notna(
            booking_row["previous_bookings"]
        )
        and
        booking_row["previous_bookings"] < 3
    ):

        reasons.append(
            f"Few previous bookings: "
            f"{int(booking_row['previous_bookings'])}"
        )


    if booking_row["is_weekend"] == 1:

        reasons.append(
            "Booking falls on a weekend"
        )


    print(
        "\nPossible contributing factors:"
    )

    if len(reasons) > 0:

        for reason in reasons[:5]:

            print(
                f"• {reason}"
            )

    else:

        print(
            "• The prediction is based on the "
            "combined pattern of the booking features."
        )


    # ========================================
    # INTERPRETATION
    # ========================================

    print(
        "\nInterpretation:"
    )

    if booking_prediction == 1:

        print(
            f"Booking {booking_row['booking_id']} "
            f"has a {cancelled_probability:.2f}% "
            f"predicted probability of cancellation. "
            f"The booking characteristics match patterns "
            f"associated with cancelled bookings in the "
            f"training data."
        )

    else:

        print(
            f"Booking {booking_row['booking_id']} "
            f"has a {not_cancelled_probability:.2f}% "
            f"predicted probability of being completed. "
            f"The booking characteristics match patterns "
            f"associated with bookings that were not "
            f"cancelled in the training data."
        )

    print(
        "\nYou can enter another Booking ID "
        "to check another prediction."
    )