"""FastAPI application for the Athlete In You sport predictor."""

import math
import pickle
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "model_dt.pkl"

SPORTS = (
    "Basketball",
    "Judo",
    "Badminton",
    "Sailing",
    "Gymnastics",
    "Wrestling",
    "Rowing",
    "Athletics",
    "Swimming",
    "Football",
    "Equestrianism",
    "Shooting",
    "Taekwondo",
    "Boxing",
    "Weightlifting",
    "Fencing",
    "Diving",
    "Canoeing",
    "Handball",
    "Water Polo",
    "Tennis",
    "Cycling",
    "Hockey",
    "Softball",
    "Volleyball",
    "Synchronized Swimming",
    "Modern Pentathlon",
    "Table Tennis",
    "Baseball",
    "Rhythmic Gymnastics",
    "Rugby Sevens",
    "Archery",
    "Trampolining",
    "Beach Volleyball",
    "Ice Hockey",
    "Figure Skating",
)

app = FastAPI()
templates = Jinja2Templates(directory=str(ROOT_DIR / "templates"))


@lru_cache(maxsize=1)
def get_model():
    """Load the model once, using a path independent of the launch directory."""
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


def _form_number(form, field):
    try:
        value = float(form[field])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Enter a valid {field}.") from None

    if not math.isfinite(value):
        raise ValueError(f"Enter a valid {field}.")
    return value


def height_to_centimeters(value):
    """Convert the form's compact feet/inches value (for example, 56) to cm."""
    height = str(value).strip()
    if not height.isdigit() or len(height) not in (2, 3):
        raise ValueError("Enter height as feet followed by inches, such as 56 for 5 ft 6 in.")

    feet = int(height[0])
    inches = int(height[1:])
    if inches >= 12:
        raise ValueError("Enter a valid height; inches must be less than 12.")

    return (feet * 12 + inches) * 2.54


def form_to_features(form):
    """Parse form fields in the feature order used to train the saved model."""
    height = height_to_centimeters(form.get("height", ""))
    weight_kg = _form_number(form, "weight") / 2.205
    age = _form_number(form, "age")
    sex = _form_number(form, "sex")
    season = _form_number(form, "season")
    team = _form_number(form, "team")

    return [sex, age, height, weight_kg, team, season]


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request):
    form = await request.form()
    try:
        features = form_to_features(form)
    except ValueError as error:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"request": request, "error_message": str(error)},
            status_code=400,
        )

    prediction = get_model().predict([features])[0]
    sport_index = int(prediction)
    if sport_index < 0 or sport_index >= len(SPORTS):
        raise ValueError(f"Model returned an unknown sport class: {prediction}")

    return templates.TemplateResponse(
        request=request,
        name="results_page.html",
        context={
            "request": request,
            "sport_to_play": f"Your Body Was Meant For {SPORTS[sport_index]}",
        },
    )
