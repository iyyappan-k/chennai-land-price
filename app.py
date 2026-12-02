from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Project files location
project_path = r"C:\Users\iyyap\OneDrive\Documents\Land Price Prediction In Chennai"

# Load trained model
model_path = project_path + r"\chennai_land_price_model.pkl"

with open(model_path, "rb") as file:
    model = pickle.load(file)

print("Model loaded successfully!")

# Load dataset
dataset_path = project_path + r"\chennai_land_price_dataset_1000.csv"
df = pd.read_csv(dataset_path)

# Get unique values from dataset
localities = sorted(df["Locality"].dropna().unique())
plot_types = sorted(df["Plot_Type"].dropna().unique())
facing_directions = sorted(df["Facing_Direction"].dropna().unique())
infrastructures = sorted(df["Nearby_Infrastructure"].dropna().unique())


# Home page
@app.route("/")
def home():
    return render_template(
        "index.html",
        localities=localities,
        plot_types=plot_types,
        facing_directions=facing_directions,
        infrastructures=infrastructures
    )


# Prediction
@app.route("/predict", methods=["POST"])
def predict():

    locality = request.form["locality"]
    land_area = int(request.form["land_area"])
    plot_type = request.form["plot_type"]
    road_width = int(request.form["road_width"])
    facing = request.form["facing"]
    infrastructure = request.form["infrastructure"]

    # Create input DataFrame
    input_data = pd.DataFrame({
        "Locality": [locality],
        "Land_Area_sqft": [land_area],
        "Plot_Type": [plot_type],
        "Road_Width_ft": [road_width],
        "Facing_Direction": [facing],
        "Nearby_Infrastructure": [infrastructure]
    })

    # Make prediction
    prediction = model.predict(input_data)

    price = prediction[0]

    # Display result
    return render_template(
        "index.html",
        localities=localities,
        plot_types=plot_types,
        facing_directions=facing_directions,
        infrastructures=infrastructures,
        prediction=f"₹{price:,.0f}"
    )


# Run application
if __name__ == "__main__":
    app.run(debug=True)