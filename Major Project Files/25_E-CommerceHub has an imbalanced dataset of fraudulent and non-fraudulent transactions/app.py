from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model and label encoders
loaded_model = joblib.load('fraud_detection_model.joblib')
le_product_category = joblib.load('label_encoder_product_category.joblib')
le_payment_method = joblib.load('label_encoder_payment_method.joblib')

# Define function to preprocess input data
def preprocess_input(transaction_amount, product_category, payment_method, customer_id, hour):
    try:
        product_category_encoded = le_product_category.transform([product_category])[0]
        payment_method_encoded = le_payment_method.transform([payment_method])[0]
    except KeyError as e:
        return None, str(e)
    
    input_data = pd.DataFrame([{
        'Transaction Amount': transaction_amount,
        'Product Category': product_category_encoded,
        'Payment Method': payment_method_encoded,
        'Customer ID': customer_id,
        'Hour': hour
    }])
    
    return input_data, None

# Define route to render the HTML form
@app.route('/')
def index():
    return render_template('index.html')

# Define route to handle form submission and display prediction result
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        transaction_amount = float(request.form['transaction_amount'])
        product_category = request.form['product_category']
        payment_method = request.form['payment_method']
        customer_id = int(request.form['customer_id'])
        hour = int(request.form['hour'])
        
        input_data, error = preprocess_input(transaction_amount, product_category, payment_method, customer_id, hour)
        if error:
            return render_template('index.html', prediction_error=error)
        
        prediction = loaded_model.predict(input_data)
        
        return render_template('index.html', prediction=prediction[0])

if __name__ == '__main__':
    app.run(debug=True)
