from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import sqlite3
import json
import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = FastAPI()

# Global model and scaler
model = None
scaler = None
feature_names = None
target_names = None

# Pydantic models for request/response
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_class_id: int
    probabilities: dict
    confidence: float

# Initialize database
def init_db():
    conn = sqlite3.connect(':memory:')
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS iris_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sepal_length REAL,
            sepal_width REAL,
            petal_length REAL,
            petal_width REAL,
            species TEXT,
            species_id INTEGER
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sepal_length REAL,
            sepal_width REAL,
            petal_length REAL,
            petal_width REAL,
            predicted_species TEXT,
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            accuracy REAL,
            cross_val_mean REAL,
            cross_val_std REAL,
            trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    return conn

# Global database connection
db_conn = init_db()

def load_data_to_db():
    """Load iris dataset into SQLite database"""
    global feature_names, target_names
    
    iris = load_iris()
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    df = pd.DataFrame(iris.data, columns=feature_names)
    df['species'] = [target_names[i] for i in iris.target]
    df['species_id'] = iris.target
    
    cursor = db_conn.cursor()
    
    # Clear existing data
    cursor.execute('DELETE FROM iris_data')
    
    # Insert data
    for _, row in df.iterrows():
        cursor.execute('''
            INSERT INTO iris_data (sepal_length, sepal_width, petal_length, petal_width, species, species_id)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (row['sepal length (cm)'], row['sepal width (cm)'], 
              row['petal length (cm)'], row['petal width (cm)'],
              row['species'], row['species_id']))
    
    db_conn.commit()
    return df

def train_model():
    """Train the Random Forest model"""
    global model, scaler
    
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5)
    
    # Store metrics in database
    cursor = db_conn.cursor()
    cursor.execute('''
        INSERT INTO model_metrics (accuracy, cross_val_mean, cross_val_std)
        VALUES (?, ?, ?)
    ''', (accuracy, cv_scores.mean(), cv_scores.std()))
    db_conn.commit()
    
    # Get classification report
    report = classification_report(y_test, y_pred, target_names=iris.target_names, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()
    
    return {
        'accuracy': accuracy,
        'cross_val_mean': cv_scores.mean(),
        'cross_val_std': cv_scores.std(),
        'classification_report': report,
        'confusion_matrix': conf_matrix
    }

# Initialize on startup
@app.on_event("startup")
async def startup_event():
    load_data_to_db()
    train_model()

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/data/summary")
def get_data_summary():
    """Get summary statistics of the iris dataset"""
    cursor = db_conn.cursor()
    
    # Get count by species
    cursor.execute('''
        SELECT species, COUNT(*) as count,
               AVG(sepal_length) as avg_sepal_length,
               AVG(sepal_width) as avg_sepal_width,
               AVG(petal_length) as avg_petal_length,
               AVG(petal_width) as avg_petal_width
        FROM iris_data
        GROUP BY species
    ''')
    
    species_stats = []
    for row in cursor.fetchall():
        species_stats.append({
            'species': row[0],
            'count': row[1],
            'avg_sepal_length': round(row[2], 2),
            'avg_sepal_width': round(row[3], 2),
            'avg_petal_length': round(row[4], 2),
            'avg_petal_width': round(row[5], 2)
        })
    
    # Get overall statistics
    cursor.execute('''
        SELECT 
            MIN(sepal_length), MAX(sepal_length),
            MIN(sepal_width), MAX(sepal_width),
            MIN(petal_length), MAX(petal_length),
            MIN(petal_width), MAX(petal_width),
            COUNT(*)
        FROM iris_data
    ''')
    
    overall = cursor.fetchone()
    
    return {
        'total_samples': overall[8],
        'features': ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
        'species': ['setosa', 'versicolor', 'virginica'],
        'species_statistics': species_stats,
        'ranges': {
            'sepal_length': {'min': overall[0], 'max': overall[1]},
            'sepal_width': {'min': overall[2], 'max': overall[3]},
            'petal_length': {'min': overall[4], 'max': overall[5]},
            'petal_width': {'min': overall[6], 'max': overall[7]}
        }
    }

@app.get("/data/all")
def get_all_data():
    """Get all iris data from database"""
    cursor = db_conn.cursor()
    cursor.execute('SELECT * FROM iris_data')
    
    columns = ['id', 'sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species', 'species_id']
    data = [dict(zip(columns, row)) for row in cursor.fetchall()]
    
    return {'data': data}

@app.get("/model/metrics")
def get_model_metrics():
    """Get the latest model metrics"""
    cursor = db_conn.cursor()
    cursor.execute('''
        SELECT accuracy, cross_val_mean, cross_val_std, trained_at
        FROM model_metrics
        ORDER BY id DESC
        LIMIT 1
    ''')
    
    row = cursor.fetchone()
    if row:
        return {
            'accuracy': round(row[0] * 100, 2),
            'cross_val_mean': round(row[1] * 100, 2),
            'cross_val_std': round(row[2] * 100, 2),
            'trained_at': row[3]
        }
    return {'error': 'No metrics found'}

@app.get("/model/feature-importance")
def get_feature_importance():
    """Get feature importance from the trained model"""
    if model is None:
        return {'error': 'Model not trained'}
    
    importance = model.feature_importances_
    features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    
    feature_importance = [
        {'feature': feat, 'importance': round(float(imp), 4)}
        for feat, imp in sorted(zip(features, importance), key=lambda x: x[1], reverse=True)
    ]
    
    return {'feature_importance': feature_importance}

@app.post("/predict", response_model=PredictionResponse)
def predict(input_data: PredictionInput):
    """Make a prediction for new iris measurements"""
    if model is None or scaler is None:
        return JSONResponse(status_code=500, content={'error': 'Model not trained'})
    
    # Prepare input
    features = np.array([[
        input_data.sepal_length,
        input_data.sepal_width,
        input_data.petal_length,
        input_data.petal_width
    ]])
    
    # Scale and predict
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    species_names = ['setosa', 'versicolor', 'virginica']
    predicted_species = species_names[prediction]
    confidence = float(max(probabilities))
    
    # Store prediction in database
    cursor = db_conn.cursor()
    cursor.execute('''
        INSERT INTO predictions (sepal_length, sepal_width, petal_length, petal_width, predicted_species, confidence)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (input_data.sepal_length, input_data.sepal_width, 
          input_data.petal_length, input_data.petal_width,
          predicted_species, confidence))
    db_conn.commit()
    
    return PredictionResponse(
        predicted_class=predicted_species,
        predicted_class_id=int(prediction),
        probabilities={name: round(float(prob), 4) for name, prob in zip(species_names, probabilities)},
        confidence=round(confidence, 4)
    )

@app.get("/predictions/history")
def get_prediction_history():
    """Get prediction history"""
    cursor = db_conn.cursor()
    cursor.execute('''
        SELECT id, sepal_length, sepal_width, petal_length, petal_width, 
               predicted_species, confidence, created_at
        FROM predictions
        ORDER BY id DESC
        LIMIT 20
    ''')
    
    columns = ['id', 'sepal_length', 'sepal_width', 'petal_length', 'petal_width', 
               'predicted_species', 'confidence', 'created_at']
    history = [dict(zip(columns, row)) for row in cursor.fetchall()]
    
    return {'predictions': history}

@app.get("/visualizations/scatter")
def get_scatter_plot():
    """Generate scatter plot of iris data"""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])
    df['species'] = iris.target
    
    # Prepare data for frontend visualization
    scatter_data = []
    species_names = ['setosa', 'versicolor', 'virginica']
    colors = ['#ef4444', '#22c55e', '#3b82f6']
    
    for species_id, (species, color) in enumerate(zip(species_names, colors)):
        species_data = df[df['species'] == species_id]
        for _, row in species_data.iterrows():
            scatter_data.append({
                'sepal_length': round(row['sepal_length'], 2),
                'sepal_width': round(row['sepal_width'], 2),
                'petal_length': round(row['petal_length'], 2),
                'petal_width': round(row['petal_width'], 2),
                'species': species,
                'color': color
            })
    
    return {'scatter_data': scatter_data}

@app.get("/visualizations/correlation")
def get_correlation_matrix():
    """Get correlation matrix data"""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])
    
    corr = df.corr()
    
    correlation_data = []
    features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    
    for i, f1 in enumerate(features):
        for j, f2 in enumerate(features):
            correlation_data.append({
                'x': f1,
                'y': f2,
                'value': round(corr.iloc[i, j], 3)
            })
    
    return {'correlation': correlation_data, 'features': features}

@app.get("/visualizations/distribution")
def get_distribution_data():
    """Get distribution data for each feature by species"""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])
    df['species'] = [['setosa', 'versicolor', 'virginica'][i] for i in iris.target]
    
    distribution_data = {}
    features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    species_list = ['setosa', 'versicolor', 'virginica']
    
    for feature in features:
        distribution_data[feature] = {}
        for species in species_list:
            species_data = df[df['species'] == species][feature]
            distribution_data[feature][species] = {
                'mean': round(species_data.mean(), 2),
                'std': round(species_data.std(), 2),
                'min': round(species_data.min(), 2),
                'max': round(species_data.max(), 2),
                'values': species_data.tolist()
            }
    
    return {'distributions': distribution_data}
