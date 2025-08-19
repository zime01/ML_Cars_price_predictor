from flask import Flask, request, jsonify #Flask je web framework za python, omogucava definisanja HTTP ruta i obradu zahtjeva. request se koristi za dohvacanje podataka iz zahtjeva npr. JSON. jsonify se koristi za pretvaranje python dictionary u JSON odgovor za klijenta
from flask_cors import CORS # Cross-Origin Resource Sharing da bi mogao frontend i backend na razlictim domenama komunicirati
import pandas as pd #biblioteka za obradu i analizu podataka
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor # XGBoost je napredni algoritam baziran na gradijentnom pojačanju, često daje bolje rezultate od RF.
from sklearn.pipeline import Pipeline# Pipeline omogućava lančanje preprocessing koraka i modela u jednu cjelinu.
from sklearn.compose import ColumnTransformer# Omogućava obradu različitih kolona različitim metodama scale brojevi i onehot kategorije
from sklearn.preprocessing import OneHotEncoder, StandardScaler #onehot pretvara tekst u brojeve standard scaler skalira numericke podatke
from sklearn.model_selection import train_test_split #dijeli podatke na train i test skupove
from sklearn.metrics import mean_squared_error, classification_report, mean_absolute_error, r2_score
import numpy as np #numpy za matematicke operacije 
import joblib # za cuvanje i ucitavanje modela dump/load
import os #os za rad sa fajlovima i direktorijima

app = Flask(__name__)# Kreiramo Flask aplikaciju
CORS(app) # Dozvoljavamo CORS za sve domene
#CORS(app, resources={r"/*": {"origins": "http://localhost:5173"}})# Dodatno specificiramo da dopuštamo zahtjeve sa React frontenda

FEATURES = [ # ulazne varijable koje koristimo za treniranje modela
    "brand", "model", "model_year", "milage", "fuel_type","engine",
    "transmission", "ext_col", "int_col", "has_accident", "is_clean_title"
]

MODEL_PATH = "model.pkl" #ovdje cuvamo trenirani regresioni mode;
CSV_PATH = "used_cars.csv"  #csv fajl

def clean_dataset(df): #funkcija koja cisti sirove podatke
    df = df.copy()

    #popravka zbog mse
    df["price"] = df["price"].str.replace(",", "").str.replace("$", "").astype(float) #uklanja $ i , iz cijene i pretvara u float

    # Milage: "51,000 mi." -> 51000
    df["milage"] = df["milage"].str.replace(",", "").str.replace(" mi.", "").astype(float)

    

    # clean_title: prazno -> "No"
    df["clean_title"] = df["clean_title"].fillna("No")

    # fuel_type: prazno -> "Unknown"
    df["fuel_type"] = df["fuel_type"].fillna("Unknown")

    # accident: prazno -> "None reported"
    df["accident"] = df["accident"].fillna("None reported")

    # int_col: makni tačku na kraju ako postoji
    df["int_col"] = df["int_col"].str.replace(".", "", regex=False)

    return df

def load_dataset():#ucitavamo i pripremamo dataset
    df = pd.read_csv(CSV_PATH, sep=';' , on_bad_lines='skip')
    print("kolone u datasetu", df.columns)

    df = clean_dataset(df)

    df['is_expensive'] = df['price'].apply(lambda x: 1 if x > 20000 else 0) #ovo je za klasifikaciju da vidimo da li je auto skuplji od 20k

    df['has_accident'] = df['accident'].apply(lambda x: 0 if x in ['No accidents or damage reported', 'None reported', 'No'] else 1)
    df['is_clean_title'] = df['clean_title'].apply(lambda x: 1 if str(x).lower() == 'Yes' else 0)
    return df

def create_pipeline():#krerira se pipeline koji obuhvata prepocesiranje i model
    categorical = [ #dijelimo varijable na kategoricke i numericke
        "brand", "model", "fuel_type", 
        "transmission", "ext_col", "int_col","engine"
        
    ]
    numerical = ["model_year", "milage",  "has_accident", "is_clean_title", ]

    preprocessor = ColumnTransformer( #kombinuje obradu kolona
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numerical)
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", XGBRegressor(n_estimators=100, random_state=42))
        #("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
        
    ])

    return pipeline

@app.route("/train", methods=["POST"])
def train():
    try:
        df = load_dataset()
        print(df.columns)

        print("Prvih 5 redova sa novim kolonama:")
        print(df[['has_accident', 'is_clean_title']].head())

        print("Engine column sample values:", df['engine'].head())
        print("Engine column type:", df['engine'].dtype)

        X = df[FEATURES]
        y = df["price"]

        # Log-transformacija cijena
        y_log = np.log1p(y)  # log(1 + y) da pokriješ i cijene koje su 0 ili blizu 0


        #podjela na test train
        X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.5, random_state=42 )

        pipeline = create_pipeline()
        pipeline.fit(X_train, y_train)

        y_log_pred = pipeline.predict(X_test)
        mse = mean_squared_error(y_test, y_log_pred)

        rmse = np.sqrt(mse);

        mae = mean_absolute_error(y_test, y_log_pred)

        r2 = r2_score(y_test, y_log_pred)
        #report = classification_report(y, y_log_pred, output_dict=True)

        joblib.dump(pipeline, MODEL_PATH)

        return jsonify({
           "message": "Model treniran uspješno!",
           "samples_used": len(df),
            "mse": mse,
            "rmse": rmse,
            "mae":mae,
            "r2":r2
            
        })
    except Exception as e:
        print("greska u train funkciji",e )
        return jsonify({
            "status":"error",
            "message":str(e)
        }), 500



@app.route("/predict", methods=["POST"]) #api za predikciju
def predict():
    try:
        data = request.get_json() #dohvacanje podataka sa frontenda

        if not os.path.exists(MODEL_PATH):
            return jsonify({"error": "Model nije treniran još."}), 400
    
        if not data:
            return jsonify({"error": "Invalid JSON"}), 400

        print("Primljeni podaci:", data)

        model = joblib.load(MODEL_PATH)

        data_prepared = { #priprema podataka
            'brand': str(data['brand']),
            'model': str(data['model']),
            'model_year': int(data['model_year']),
            'milage': float(data['milage']),
            'fuel_type': str(data['fuel_type']),
            'engine': str(data['engine_size']),  # pretpostavka da je engine string "2.0"
            'transmission': str(data['transmission']),
            'ext_col': str(data['ext_col']),
            'int_col': str(data['int_col']),
            'has_accident': 1 if 'accident' in data and data['accident'] != 'No accidents or damage reported' else 0,
            'is_clean_title': 1 if data.get('clean_title', '').lower() == 'clean' else 0,
            # 'engine_hp': data['engine_hp']  # ako nemaš, možda staviš 0 ili traži iz frontenda
        }
        print("Engine value received:", data['engine_size'])
        print("Engine value after preparation:", data_prepared['engine'])

    # Format podataka
        df = pd.DataFrame([data_prepared]) #pretvaranje u dataframe jer pipeline to trazi

        print("DataFrame za predikciju:", df)

    
        prediction_log = model.predict(df)[0]
        prediction = np.expm1(prediction_log)

        return jsonify({"predicted_price": float(round(prediction, 2))})
    
    except Exception as e:
        print("Greška u predict funkciji:", e)
        return jsonify({"error": str(e)}), 500

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

@app.route("/train_classifier", methods=["POST"]) #endpoint za klasifikaciju da li je auto skup bonus
def train_classifier():
    try:
        df = load_dataset()

        X = df[FEATURES] #ulazne varijable
        y = df["is_expensive"] #target varijabla

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42 )

        pipeline = create_pipeline()
        classifier_pipeline = Pipeline([
            ("preprocessor", pipeline.named_steps["preprocessor"]),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
        ])

        classifier_pipeline.fit(X_train, y_train)
        y_pred = classifier_pipeline.predict(X_test)

        report = classification_report(y_test, y_pred, output_dict=True)
        acc = accuracy_score(y_test, y_pred)

        joblib.dump(classifier_pipeline, "classifier_model.pkl")

        print(pd.DataFrame(report).transpose().round(2))

        return jsonify({
            "message": "Klasifikacijski model treniran uspješno!",
            "samples_used": len(df),
            "accuracy": acc,
            "report": report
        })

    except Exception as e:
        print("Greška u train_classifier:", e)
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/")
def index():
    return "Car Price Prediction API.v2"

if __name__ == "__main__":
    app.run(debug=True)