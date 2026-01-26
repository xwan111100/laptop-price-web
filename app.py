from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__, template_folder="templates")

# =====================
# LOAD MODEL
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "laptop_price_pipeline.pkl"))


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        input_data = pd.DataFrame(
            [
                {
                    "Brand": request.form["brand"],
                    "TypeName": request.form["type_name"],
                    "Inches": float(request.form["inches"]),
                    "ScreenResolution": request.form["screen"],
                    "CPU": request.form["cpu"],
                    "RAM": request.form["ram"],
                    "Memory": request.form["memory"],
                    "GPU": request.form["gpu"],
                    "OS": request.form["os"],
                    "Weight": float(request.form["weight"]),
                }
            ]
        )

        prediction = model.predict(input_data)[0]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=False)
