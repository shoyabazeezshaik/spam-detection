from flask import Flask, url_for, redirect, render_template, request, session
from joblib import load

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Load trained model and vectorizer
vectorizer = load('vectorizer.joblib')
modelNaive = load('modelNaive.joblib')


@app.route('/')
def home():
    # Get result and type from session (and remove after reading)
    res = session.pop('res', '')
    res_type = session.pop('res_type', '')
    return render_template('index.html', res=res, res_type=res_type)


@app.route('/submit', methods=['POST'])
def submit():
    text = request.form.get('data', '').strip()

    if text:
        transformed = vectorizer.transform([text])
        prediction = modelNaive.predict(transformed)[0]
        print("Prediction:", prediction)

        if prediction == "spam":
            session['res'] = "⚠️ Warning: This message may contain harmful content or phishing links."
            session['res_type'] = "spam"
        else:
            session['res'] = "✅ This message does not contain any signs of spam or harmful content."
            session['res_type'] = "ham"

    return redirect(url_for('home'))


if __name__ == '__main__':
    app.run(debug=True)
