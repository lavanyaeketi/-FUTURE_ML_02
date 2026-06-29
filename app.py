import os
import io
import pandas as pd
from flask import Flask, request, jsonify, render_template
from triage_engine import TicketClassifier, get_default_dataset, clean_text

app = Flask(__name__)

# File path to save our persistent dataset
DATABASE_PATH = "tickets_db.csv"

# Global classifier instance
classifier = TicketClassifier()
tickets_df = pd.DataFrame()

def load_or_init_db():
    """Load the dataset from CSV or create it using the default dataset if missing."""
    global tickets_df
    if os.path.exists(DATABASE_PATH):
        try:
            tickets_df = pd.read_csv(DATABASE_PATH)
            # Ensure required columns are present
            for col in ['text', 'category', 'priority']:
                if col not in tickets_df.columns:
                    raise ValueError(f"Missing required column: {col}")
        except Exception as e:
            print(f"Error reading database file: {e}. Reinitializing default database.")
            tickets_df = get_default_dataset()
            tickets_df.to_csv(DATABASE_PATH, index=False)
    else:
        tickets_df = get_default_dataset()
        tickets_df.to_csv(DATABASE_PATH, index=False)

    # Train model on startup
    success, msg = classifier.train(tickets_df)
    print(f"Startup Model Training: {msg}")

# Initialize database and train models
load_or_init_db()

@app.route('/')
def home():
    """Serves the main single page dashboard."""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predicts category and priority for a single ticket."""
    if not classifier.is_trained:
        return jsonify({"error": "Model is not trained. Please train the model first."}), 500

    data = request.get_json() or {}
    text = data.get('text', '').strip()

    if not text:
        return jsonify({"error": "Empty text provided"}), 400

    try:
        prediction = classifier.predict(text)
        return jsonify(prediction)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Returns classification model statistics and feature importances."""
    if not classifier.is_trained:
        return jsonify({"error": "Model is not trained"}), 500
    
    # Calculate category counts for current dataframe
    cat_counts = tickets_df['category'].value_counts().to_dict()
    prio_counts = tickets_df['priority'].value_counts().to_dict()
    
    response = {
        "metrics": classifier.metrics,
        "categories": classifier.categories_list,
        "priorities": classifier.priorities_list,
        "distribution": {
            "category": cat_counts,
            "priority": prio_counts
        }
    }
    return jsonify(response)

@app.route('/api/tickets', methods=['GET'])
def get_tickets():
    """Returns the list of tickets in our database."""
    search = request.args.get('search', '').lower().strip()
    category = request.args.get('category', '').strip()
    priority = request.args.get('priority', '').strip()

    df_filtered = tickets_df.copy()
    
    if search:
        df_filtered = df_filtered[df_filtered['text'].str.lower().str.contains(search, na=False)]
    if category:
        df_filtered = df_filtered[df_filtered['category'] == category]
    if priority:
        df_filtered = df_filtered[df_filtered['priority'] == priority]

    # Add a temporary ID field for frontend convenience
    df_filtered['id'] = df_filtered.index
    
    # Sort in reverse index order so newest tickets appear at the top
    df_filtered = df_filtered.iloc[::-1]

    tickets_list = df_filtered.to_dict(orient='records')
    return jsonify(tickets_list)

@app.route('/api/tickets', methods=['POST'])
def add_ticket():
    """Adds a single hand-labeled ticket to our database."""
    global tickets_df
    data = request.get_json() or {}
    text = data.get('text', '').strip()
    category = data.get('category', '').strip()
    priority = data.get('priority', '').strip()

    if not text or not category or not priority:
        return jsonify({"error": "text, category, and priority are required"}), 400

    new_row = pd.DataFrame([{"text": text, "category": category, "priority": priority}])
    tickets_df = pd.concat([tickets_df, new_row], ignore_index=True)
    tickets_df.to_csv(DATABASE_PATH, index=False)

    return jsonify({"success": True, "message": "Ticket added successfully to dataset."})

@app.route('/api/tickets/<int:ticket_id>', methods=['DELETE'])
def delete_ticket(ticket_id):
    """Deletes a ticket from the database."""
    global tickets_df
    if ticket_id < 0 or ticket_id >= len(tickets_df):
        return jsonify({"error": "Invalid ticket ID"}), 404

    tickets_df = tickets_df.drop(ticket_id).reset_index(drop=True)
    tickets_df.to_csv(DATABASE_PATH, index=False)

    return jsonify({"success": True, "message": "Ticket deleted successfully."})

@app.route('/api/train', methods=['POST'])
def train_model():
    """Triggers retraining of the model on the current dataset."""
    global tickets_df
    success, msg = classifier.train(tickets_df)
    if success:
        return jsonify({"success": True, "message": msg, "metrics": classifier.metrics})
    else:
        return jsonify({"success": False, "error": msg}), 400

@app.route('/api/reset', methods=['POST'])
def reset_db():
    """Resets the dataset to default seed records and retrains."""
    global tickets_df
    tickets_df = get_default_dataset()
    tickets_df.to_csv(DATABASE_PATH, index=False)
    
    success, msg = classifier.train(tickets_df)
    if success:
        return jsonify({"success": True, "message": "Database reset and model retrained."})
    else:
        return jsonify({"success": False, "error": msg}), 400

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Allows uploading a CSV file to import custom support tickets."""
    global tickets_df
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if not file.filename.endswith('.csv'):
        return jsonify({"error": "Only CSV files are supported"}), 400

    try:
        stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
        uploaded_df = pd.read_csv(stream)
        
        # Check required columns
        required = ['text', 'category', 'priority']
        for col in required:
            if col not in uploaded_df.columns:
                return jsonify({"error": f"Uploaded CSV is missing required column: '{col}'"}), 400

        # Validate that category and priority values are clean
        uploaded_df = uploaded_df[required].dropna()
        
        if len(uploaded_df) == 0:
            return jsonify({"error": "Uploaded CSV contains no valid rows"}), 400

        # Merge with existing dataframe
        tickets_df = pd.concat([tickets_df, uploaded_df], ignore_index=True)
        tickets_df.to_csv(DATABASE_PATH, index=False)

        # Retrain model
        success, msg = classifier.train(tickets_df)
        
        return jsonify({
            "success": True,
            "message": f"Successfully imported {len(uploaded_df)} tickets. Model retraining: {msg}"
        })
    except Exception as e:
        return jsonify({"error": f"Failed to parse CSV: {str(e)}"}), 500

if __name__ == '__main__':
    # Run the server on port 5001
    app.run(debug=True, port=5001)
