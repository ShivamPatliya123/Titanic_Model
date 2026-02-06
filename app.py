from flask import Flask,render_template,request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("titanicModel.pkl", "rb"))


@app.route("/",methods=["GET","POST"])

def home():
    Prediction = None

    if request.method == "POST":
        Pclass = int(request.form.get("Pclass"))
        Sex = int(request.form.get("Sex"))
        Age = int(request.form.get("Age"))
        SibSp = int(request.form.get("SibSp"))
        Parch = int(request.form.get("Parch"))
        # Fare = int(request.form.get("Fare"))
        Embarked = int(request.form.get("Embarked"))

        data = np.array([[Pclass, Sex, Age, SibSp, Parch, Embarked]])
        result = model.predict(data)[0]

        Prediction = "Survived 🟢" if result == 1 else "Not Survived 🔴"
    return render_template("index.html",Prediction=Prediction)

app.run(debug=True)


