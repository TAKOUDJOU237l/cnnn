# app.py
# Serveur Flask pour l'upload d'images et la prédiction.
# Placez votre template HTML dans templates/index.html (remplacez le HTML existant par celui que vous avez fourni).

from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
from werkzeug.utils import secure_filename
import os
import uuid
from PIL import Image
import numpy as np

# Tentative d'import de tensorflow/keras (optionnel)
try:
    from tensorflow.keras.models import load_model
    KERAS_AVAILABLE = True
except Exception:
    KERAS_AVAILABLE = False

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
MODEL_PATH = 'mnist_cnn_model.h5'  # si vous avez un modèle Keras, placez-le ici

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'changez_cette_cle_secret_pour_la_prod'  # nécessaire pour flash

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Chargement du modèle si disponible
model = None
model_input_shape = None
if KERAS_AVAILABLE and os.path.isfile(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
        model_input_shape = getattr(model, 'input_shape', None)
        # model_input_shape peut être (None, h, w, c) ou (None, features)
    except Exception as e:
        model = None
        print("Impossible de charger le modèle:", e)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def prepare_image_for_model(pil_img, target_size=(28, 28)):
    """
    Prépare une image PIL pour modèle (1, 28, 28, 1).
    - Convertit en niveaux de gris
    - Redimensionne en 28x28
    - Normalise entre 0 et 1
    - Reshape en (1, 28, 28, 1)
    """
    pil_img = pil_img.convert('L')  # niveaux de gris
    pil_img = pil_img.resize(target_size, Image.Resampling.LANCZOS)
    arr = np.array(pil_img).astype('float32') / 255.0
    arr = arr.reshape(1, 28, 28, 1)  # Batch=1, H=28, W=28, C=1
    return arr

        


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    img_url = None

    if request.method == 'POST':
        if 'file' not in request.files:
            flash('Aucun fichier reçu.')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('Aucun fichier sélectionné.')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            # Sauvegarde sécurisée avec identifiant unique
            filename = secure_filename(file.filename)
            unique_name = f"{uuid.uuid4().hex}_{filename}"
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
            file.save(save_path)

            # Préparer l'image
            try:
                pil_img = Image.open(save_path).convert('RGB')  # convert en RGB pour stabilité
            except Exception as e:
                flash(f"Impossible d'ouvrir l'image: {e}")
                return redirect(request.url)

            # Si un modèle est chargé, on prépare selon son input_shape
            if model is not None and model_input_shape:
                # Déduire cible (w,h) depuis model_input_shape si possible
                try:
                    # model_input_shape attend souvent (None, h, w, c)
                    shape = list(model_input_shape)
                    if len(shape) == 4:
                        _, h, w, c = shape
                        target_size = (w, h)
                    elif len(shape) == 2:
                        # modèle 1D ou fully-connected: on redimensionne en 28x28 par défaut
                        target_size = (28, 28)
                    else:
                        target_size = (28, 28)
                except Exception:
                    target_size = (28, 28)

                arr = prepare_image_for_model(pil_img, target_size=target_size)
                try:
                    preds = model.predict(arr)
                    # Interprétation simple des prédictions
                    if preds.ndim == 2 and preds.shape[1] > 1:
                        classe = int(np.argmax(preds, axis=1)[0])
                        proba = float(np.max(preds, axis=1)[0])
                        prediction = f" Label prédite: {classe} "
                    elif preds.ndim == 2 and preds.shape[1] == 1:
                        prob = float(preds[0,0])
                        label = 1 if prob >= 0.5 else 0
                        prediction = f"Classe binaire: {label} (score {prob:.2f})"
                    else:
                        # sortie inattendue
                        prediction = f"Prédiction brute: {preds.tolist()}"
                except Exception as e:
                    prediction = f"Erreur lors de la prédiction: {e}"
                    flash(prediction)
            else:
                # Pas de modèle chargé: réponse par défaut
                prediction = "Aucun modèle chargé. Image sauvegardée."
                flash("Aucun modèle Keras chargé. Placez un fichier model.h5 pour activer la prédiction.")

            img_url = url_for('uploaded_file', filename=unique_name)
        else:
            flash('Format de fichier non autorisé.')
            return redirect(request.url)

    return render_template('index.html', prediction=prediction, img_path=img_url)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    # Déploiement local pour développement
    app.run(host='0.0.0.0', port=5000, debug=True)

